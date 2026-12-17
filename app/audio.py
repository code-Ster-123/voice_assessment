"""In-memory audio decoding and hybrid Silero VAD + acoustic quality assessment.

All caller audio is processed strictly in memory (``io.BytesIO``, NumPy arrays,
and ``ffmpeg`` stdin/stdout pipes). No caller audio is ever written to disk.
"""
from __future__ import annotations

import io
import logging
import math
import os
import subprocess
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

logger = logging.getLogger(__name__)

TARGET_SR = 16000
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB safety cap for in-memory uploads
MAX_AUDIO_DURATION_S = 15.0  # Bound decode length so VAD + inference stay <500 ms
FFMPEG_TIMEOUT_S = 5.0

SILERO_VAD_URL = (
    "https://github.com/snakers4/silero-vad/raw/v5.1.2/src/silero_vad/data/silero_vad.onnx"
)
_SUPPORTED_VAD_RATES = (8000, 16000)


class AudioDecodeError(ValueError):
    """Raised when uploaded bytes cannot be decoded into a valid waveform."""


@dataclass(frozen=True)
class SpeechSegment:
    """Detected speech interval in sample indices relative to the assessed waveform."""

    start_sample: int
    end_sample: int

    def duration_s(self, sr: int) -> float:
        return max(0, self.end_sample - self.start_sample) / float(sr)


@dataclass(frozen=True)
class QualityThresholds:
    """Configurable thresholds for audio quality classification.

    Defaults are an initial engineering baseline and should be validated
    against real telephony and microphone recordings.
    """

    # Waveform-level signal checks (independent of VAD)
    min_duration_s: float = 0.5
    degraded_duration_s: float = 1.5
    silence_peak: float = 1e-4
    silence_rms_db: float = -60.0
    degraded_rms_db: float = -45.0

    # Digital clipping vs. near-clipping checks (independent of VAD)
    digital_clip_rail: float = 0.999
    flat_top_rail: float = 0.98
    flat_top_delta: float = 1e-4
    near_clip_rail: float = 0.95
    insufficient_clipping_ratio: float = 0.05
    degraded_clipping_ratio: float = 0.005
    degraded_near_clipping_ratio: float = 0.02

    # Silero VAD speech detection parameters
    vad_threshold: float = 0.5
    vad_min_speech_ms: int = 250
    vad_min_silence_ms: int = 100
    vad_speech_pad_ms: int = 30
    min_speech_duration_s: float = 0.4
    degraded_speech_duration_s: float = 1.2

    # VAD-guided SNR estimation
    near_silence_db: float = -65.0
    min_noise_frames: int = 5
    min_noise_frame_ratio: float = 0.05
    insufficient_snr_db: float = 3.0
    degraded_snr_db: float = 12.0


DEFAULT_QUALITY_THRESHOLDS = QualityThresholds()


@dataclass(frozen=True)
class AudioQualityReport:
    """Detailed acoustic and VAD quality signals for a decoded waveform."""

    quality: str  # "good" | "degraded" | "insufficient"
    duration_s: float
    speech_duration_s: float
    speech_ratio: float
    rms_db: float
    peak: float
    snr_db: float | None
    clipping_ratio: float
    near_clipping_ratio: float
    speech_segments: tuple[SpeechSegment, ...]


class SpeechActivityDetector(Protocol):
    """Protocol allowing Silero VAD to be swapped or mocked in unit tests."""

    def detect_speech(
        self,
        wave: np.ndarray,
        sr: int,
        *,
        threshold: float = 0.5,
        min_speech_ms: int = 250,
        min_silence_ms: int = 100,
        speech_pad_ms: int = 30,
    ) -> tuple[SpeechSegment, ...]:
        """Return detected speech segments in sample coordinates of ``wave``."""


def _default_vad_cache_path() -> Path:
    env_path = os.environ.get("SILERO_VAD_MODEL_PATH")
    if env_path:
        return Path(env_path)
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache_root / "voice-attribute-assessment" / "silero_vad.onnx"


def ensure_silero_vad_model(model_path: Path | None = None) -> Path:
    """Return path to cached ``silero_vad.onnx``, downloading it if absent."""
    target = model_path or _default_vad_cache_path()
    if target.is_file() and target.stat().st_size > 0:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".onnx.tmp")
    logger.info("Downloading Silero VAD ONNX model to %s", target)
    try:
        urllib.request.urlretrieve(SILERO_VAD_URL, tmp_path)
        tmp_path.replace(target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def _resample_waveform(wave: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or wave.size == 0:
        return wave.astype(np.float32, copy=False)
    gcd = math.gcd(orig_sr, target_sr)
    up = target_sr // gcd
    down = orig_sr // gcd
    resampled = resample_poly(wave, up, down)
    return np.asarray(resampled, dtype=np.float32)


class SileroVadDetector:
    """Thread-safe ONNX-only Silero VAD v5 detector (no PyTorch dependency)."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        resolved = ensure_silero_vad_model(Path(model_path) if model_path else None)
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(resolved),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def frame_probabilities(self, wave: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        """Run Silero VAD v5 over ``wave`` and return ``(probs, chunk_size)``."""
        if sr not in _SUPPORTED_VAD_RATES:
            raise ValueError(f"Silero VAD requires 8000 or 16000 Hz, got {sr}")
        if wave.size == 0:
            return np.empty(0, dtype=np.float32), 512 if sr == 16000 else 256

        chunk_size = 512 if sr == 16000 else 256
        context_size = 64 if sr == 16000 else 32

        audio = np.asarray(wave, dtype=np.float32)
        remainder = audio.shape[0] % chunk_size
        if remainder:
            pad_len = chunk_size - remainder
            audio = np.pad(audio, (0, pad_len), mode="constant", constant_values=0.0)

        # Allocate per-call state/context locally so concurrent requests never race.
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, context_size), dtype=np.float32)
        sr_arr = np.array(sr, dtype=np.int64)

        num_chunks = audio.shape[0] // chunk_size
        probs = np.empty(num_chunks, dtype=np.float32)

        for idx in range(num_chunks):
            start = idx * chunk_size
            chunk = audio[start : start + chunk_size].reshape(1, chunk_size)
            model_input = np.concatenate((context, chunk), axis=1)
            out, state = self._session.run(
                None,
                {"input": model_input, "state": state, "sr": sr_arr},
            )
            probs[idx] = float(out[0, 0])
            context = model_input[:, -context_size:]

        return probs, chunk_size

    def detect_speech(
        self,
        wave: np.ndarray,
        sr: int,
        *,
        threshold: float = 0.5,
        min_speech_ms: int = 250,
        min_silence_ms: int = 100,
        speech_pad_ms: int = 30,
    ) -> tuple[SpeechSegment, ...]:
        """Convert Silero frame probabilities into speech segments via hysteresis."""
        if wave.size == 0:
            return ()

        vad_sr = sr if sr in _SUPPORTED_VAD_RATES else TARGET_SR
        vad_wave = wave if vad_sr == sr else _resample_waveform(wave, sr, vad_sr)

        probs, chunk_size = self.frame_probabilities(vad_wave, vad_sr)
        if probs.size == 0:
            return ()

        segments_vad = _probs_to_speech_segments(
            probs=probs,
            num_samples=vad_wave.shape[0],
            sr=vad_sr,
            chunk_size=chunk_size,
            threshold=threshold,
            min_speech_ms=min_speech_ms,
            min_silence_ms=min_silence_ms,
            speech_pad_ms=speech_pad_ms,
        )

        if vad_sr == sr:
            return segments_vad

        scale = float(sr) / float(vad_sr)
        max_len = wave.shape[0]
        return tuple(
            SpeechSegment(
                start_sample=max(0, min(max_len, int(round(seg.start_sample * scale)))),
                end_sample=max(0, min(max_len, int(round(seg.end_sample * scale)))),
            )
            for seg in segments_vad
            if int(round(seg.end_sample * scale)) > int(round(seg.start_sample * scale))
        )


def _probs_to_speech_segments(
    *,
    probs: np.ndarray,
    num_samples: int,
    sr: int,
    chunk_size: int,
    threshold: float,
    min_speech_ms: int,
    min_silence_ms: int,
    speech_pad_ms: int,
) -> tuple[SpeechSegment, ...]:
    """Hysteresis state machine matching Silero VAD ``get_speech_timestamps``."""
    neg_threshold = max(threshold - 0.15, 0.01)
    min_speech_samples = int(sr * min_speech_ms / 1000.0)
    min_silence_samples = int(sr * min_silence_ms / 1000.0)
    speech_pad_samples = int(sr * speech_pad_ms / 1000.0)

    triggered = False
    current_start = 0
    temp_end = 0
    raw_segments: list[list[int]] = []

    for idx, prob in enumerate(probs):
        pos = idx * chunk_size
        if prob >= threshold and temp_end:
            temp_end = 0
        if prob >= threshold and not triggered:
            triggered = True
            current_start = pos
            continue
        if prob < neg_threshold and triggered:
            if not temp_end:
                temp_end = pos
            if pos - temp_end >= min_silence_samples:
                if temp_end - current_start >= min_speech_samples:
                    raw_segments.append([current_start, temp_end])
                triggered = False
                temp_end = 0

    if triggered and (num_samples - current_start) >= min_speech_samples:
        raw_segments.append([current_start, num_samples])

    if not raw_segments:
        return ()

    # Apply padding and merge segments whose padded boundaries overlap.
    padded: list[list[int]] = []
    for start, end in raw_segments:
        p_start = max(0, start - speech_pad_samples)
        p_end = min(num_samples, end + speech_pad_samples)
        if padded and p_start <= padded[-1][1]:
            padded[-1][1] = max(padded[-1][1], p_end)
        else:
            padded.append([p_start, p_end])

    return tuple(SpeechSegment(start_sample=s, end_sample=e) for s, e in padded)


_VAD_LOCK = threading.Lock()
_DEFAULT_VAD: SileroVadDetector | None = None


def get_default_vad_detector() -> SileroVadDetector:
    """Return a lazily initialized singleton Silero VAD ONNX detector."""
    global _DEFAULT_VAD
    if _DEFAULT_VAD is None:
        with _VAD_LOCK:
            if _DEFAULT_VAD is None:
                _DEFAULT_VAD = SileroVadDetector()
    return _DEFAULT_VAD


def _decode_with_soundfile(
    raw: bytes,
    target_sr: int,
    max_duration_s: float,
) -> tuple[np.ndarray, int]:
    with io.BytesIO(raw) as buf:
        data, orig_sr = sf.read(buf, dtype="float32", always_2d=True)

    if data.size == 0 or orig_sr <= 0:
        raise AudioDecodeError("Decoded audio stream is empty.")

    max_orig_samples = int(round(max_duration_s * orig_sr))
    if max_orig_samples > 0 and data.shape[0] > max_orig_samples:
        data = data[:max_orig_samples]

    mono = np.mean(data, axis=1, dtype=np.float32)
    wave = _resample_waveform(mono, orig_sr, target_sr)
    return wave, target_sr


def _decode_with_ffmpeg(
    raw: bytes,
    target_sr: int,
    max_duration_s: float,
) -> tuple[np.ndarray, int]:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-vn",
        "-sn",
        "-dn",
        "-t",
        f"{max_duration_s:.3f}",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=raw,
            capture_output=True,
            timeout=FFMPEG_TIMEOUT_S,
            check=False,
        )
    except FileNotFoundError as exc:
        raise AudioDecodeError("ffmpeg binary is not available for fallback decoding.") from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError("ffmpeg timed out while decoding audio.") from exc
    except OSError as exc:
        raise AudioDecodeError("Failed to invoke ffmpeg decoder.") from exc

    if proc.returncode != 0 or not proc.stdout:
        raise AudioDecodeError("ffmpeg failed to decode uploaded audio bytes.")

    usable_bytes = len(proc.stdout) - (len(proc.stdout) % 4)
    if usable_bytes == 0:
        raise AudioDecodeError("ffmpeg returned no valid PCM samples.")

    wave = np.frombuffer(proc.stdout[:usable_bytes], dtype="<f4").copy()
    return wave, target_sr


def load_audio(
    raw: bytes,
    target_sr: int = TARGET_SR,
    *,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
    max_duration_s: float = MAX_AUDIO_DURATION_S,
) -> tuple[np.ndarray, int]:
    """Decode raw bytes strictly in memory to a mono float32 waveform at ``target_sr``.

    Raises ``AudioDecodeError`` for empty, oversized, corrupt, or unsupported payloads.
    """
    if not isinstance(raw, (bytes, bytearray)) or len(raw) == 0:
        raise AudioDecodeError("Audio payload is empty.")
    if len(raw) > max_upload_bytes:
        raise AudioDecodeError(f"Audio payload exceeds max size of {max_upload_bytes} bytes.")
    if target_sr <= 0:
        raise ValueError("target_sr must be positive.")

    raw_bytes = bytes(raw)
    try:
        wave, sr = _decode_with_soundfile(raw_bytes, target_sr, max_duration_s)
    except AudioDecodeError:
        raise
    except Exception:
        wave, sr = _decode_with_ffmpeg(raw_bytes, target_sr, max_duration_s)

    if wave.size == 0:
        raise AudioDecodeError("Decoded waveform has zero samples.")
    if not np.all(np.isfinite(wave)):
        raise AudioDecodeError("Decoded waveform contains non-finite values.")

    max_samples = int(round(max_duration_s * sr))
    if max_samples > 0 and wave.shape[0] > max_samples:
        wave = wave[:max_samples]

    return np.ascontiguousarray(wave, dtype=np.float32), sr


def _compute_clipping_metrics(
    wave: np.ndarray,
    thresholds: QualityThresholds,
) -> tuple[float, float]:
    """Distinguish confirmed digital clipping from near-clipping hot peaks."""
    if wave.size == 0:
        return 0.0, 0.0

    abs_wave = np.abs(wave)
    hard_rail = abs_wave >= thresholds.digital_clip_rail

    flat_top = np.zeros(wave.shape[0], dtype=bool)
    if wave.shape[0] >= 2:
        adjacent_flat = np.abs(np.diff(wave)) <= thresholds.flat_top_delta
        high_pair = (
            (abs_wave[:-1] >= thresholds.flat_top_rail)
            & (abs_wave[1:] >= thresholds.flat_top_rail)
            & adjacent_flat
        )
        flat_top[:-1] |= high_pair
        flat_top[1:] |= high_pair

    confirmed_clipped = hard_rail | flat_top
    near_clipped = (abs_wave >= thresholds.near_clip_rail) & (~confirmed_clipped)

    n = float(wave.shape[0])
    return float(np.count_nonzero(confirmed_clipped)) / n, float(np.count_nonzero(near_clipped)) / n


def _estimate_vad_guided_snr(
    wave: np.ndarray,
    sr: int,
    speech_segments: tuple[SpeechSegment, ...],
    thresholds: QualityThresholds,
) -> float | None:
    """Estimate SNR using VAD speech vs. non-silent non-speech frames.

    Returns ``None`` when insufficient non-silent background frames exist so
    continuous speech is not unfairly penalized.
    """
    if wave.size == 0 or not speech_segments:
        return None

    frame_len = max(1, int(round(0.02 * sr)))  # 20 ms analysis frames
    usable_len = (wave.shape[0] // frame_len) * frame_len
    if usable_len == 0:
        return None

    num_frames = usable_len // frame_len
    frames = wave[:usable_len].reshape(num_frames, frame_len)
    frame_power = np.mean(frames * frames, axis=1, dtype=np.float64)
    frame_db = 10.0 * np.log10(np.maximum(frame_power, 1e-20))

    # Build a sample-level speech mask aligned with the exact same frames.
    speech_mask = np.zeros(usable_len, dtype=bool)
    for seg in speech_segments:
        start = max(0, min(usable_len, seg.start_sample))
        end = max(0, min(usable_len, seg.end_sample))
        if end > start:
            speech_mask[start:end] = True

    frame_speech = np.any(speech_mask.reshape(num_frames, frame_len), axis=1)
    speech_powers = frame_power[frame_speech]
    noise_candidates = (~frame_speech) & (frame_db >= thresholds.near_silence_db)
    noise_powers = frame_power[noise_candidates]

    min_required_noise = max(
        thresholds.min_noise_frames,
        int(math.ceil(num_frames * thresholds.min_noise_frame_ratio)),
    )
    if speech_powers.size == 0 or noise_powers.size < min_required_noise:
        return None

    mean_speech_power = float(np.mean(speech_powers))
    mean_noise_power = float(np.mean(noise_powers))
    return float(10.0 * np.log10(max(mean_speech_power, 1e-20) / max(mean_noise_power, 1e-20)))


def _classify_quality(
    *,
    duration_s: float,
    speech_duration_s: float,
    rms_db: float,
    peak: float,
    snr_db: float | None,
    clipping_ratio: float,
    near_clipping_ratio: float,
    thresholds: QualityThresholds,
) -> str:
    # Insufficient checks (short-circuit inference to "unknown").
    if duration_s < thresholds.min_duration_s:
        return "insufficient"
    if peak < thresholds.silence_peak or rms_db < thresholds.silence_rms_db:
        return "insufficient"
    if speech_duration_s < thresholds.min_speech_duration_s:
        return "insufficient"
    if clipping_ratio > thresholds.insufficient_clipping_ratio:
        return "insufficient"
    if snr_db is not None and snr_db < thresholds.insufficient_snr_db:
        return "insufficient"

    # Degraded checks (usable for inference, confidence should be tempered).
    if duration_s < thresholds.degraded_duration_s:
        return "degraded"
    if speech_duration_s < thresholds.degraded_speech_duration_s:
        return "degraded"
    if rms_db < thresholds.degraded_rms_db:
        return "degraded"
    if clipping_ratio >= thresholds.degraded_clipping_ratio:
        return "degraded"
    if near_clipping_ratio >= thresholds.degraded_near_clipping_ratio:
        return "degraded"
    if snr_db is not None and snr_db < thresholds.degraded_snr_db:
        return "degraded"

    return "good"


def analyze_audio_quality(
    wave: np.ndarray,
    sr: int = TARGET_SR,
    *,
    vad: SpeechActivityDetector | None = None,
    thresholds: QualityThresholds = DEFAULT_QUALITY_THRESHOLDS,
) -> AudioQualityReport:
    """Assess audio quality over the full waveform passed to downstream inference."""
    if sr <= 0 or wave.size == 0 or not np.all(np.isfinite(wave)):
        return AudioQualityReport(
            quality="insufficient",
            duration_s=0.0,
            speech_duration_s=0.0,
            speech_ratio=0.0,
            rms_db=-120.0,
            peak=0.0,
            snr_db=None,
            clipping_ratio=0.0,
            near_clipping_ratio=0.0,
            speech_segments=(),
        )

    audio = np.asarray(wave, dtype=np.float32)
    duration_s = float(audio.shape[0]) / float(sr)

    # Waveform-level signal checks (independent of VAD).
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio * audio, dtype=np.float64)))
    rms_db = float(20.0 * np.log10(max(rms, 1e-10)))
    clipping_ratio, near_clipping_ratio = _compute_clipping_metrics(audio, thresholds)

    # Skip VAD on pure digital silence or ultra-short clips for early return.
    if (
        duration_s < thresholds.min_duration_s
        or peak < thresholds.silence_peak
        or rms_db < thresholds.silence_rms_db
    ):
        return AudioQualityReport(
            quality="insufficient",
            duration_s=duration_s,
            speech_duration_s=0.0,
            speech_ratio=0.0,
            rms_db=rms_db,
            peak=peak,
            snr_db=None,
            clipping_ratio=clipping_ratio,
            near_clipping_ratio=near_clipping_ratio,
            speech_segments=(),
        )

    detector = vad if vad is not None else get_default_vad_detector()
    speech_segments = detector.detect_speech(
        audio,
        sr,
        threshold=thresholds.vad_threshold,
        min_speech_ms=thresholds.vad_min_speech_ms,
        min_silence_ms=thresholds.vad_min_silence_ms,
        speech_pad_ms=thresholds.vad_speech_pad_ms,
    )

    speech_duration_s = sum(seg.duration_s(sr) for seg in speech_segments)
    speech_ratio = min(1.0, speech_duration_s / duration_s) if duration_s > 0 else 0.0
    snr_db = _estimate_vad_guided_snr(audio, sr, speech_segments, thresholds)

    quality = _classify_quality(
        duration_s=duration_s,
        speech_duration_s=speech_duration_s,
        rms_db=rms_db,
        peak=peak,
        snr_db=snr_db,
        clipping_ratio=clipping_ratio,
        near_clipping_ratio=near_clipping_ratio,
        thresholds=thresholds,
    )

    return AudioQualityReport(
        quality=quality,
        duration_s=duration_s,
        speech_duration_s=speech_duration_s,
        speech_ratio=speech_ratio,
        rms_db=rms_db,
        peak=peak,
        snr_db=snr_db,
        clipping_ratio=clipping_ratio,
        near_clipping_ratio=near_clipping_ratio,
        speech_segments=speech_segments,
    )


def extract_speech_audio(
    wave: np.ndarray,
    report: AudioQualityReport,
    sr: int = TARGET_SR,
    *,
    max_duration_s: float | None = None,
) -> np.ndarray:
    """Concatenate VAD-detected speech segments from ``wave`` for downstream inference."""
    if wave.size == 0 or not report.speech_segments:
        return np.empty(0, dtype=np.float32)

    chunks: list[np.ndarray] = []
    for seg in report.speech_segments:
        start = max(0, min(wave.shape[0], seg.start_sample))
        end = max(0, min(wave.shape[0], seg.end_sample))
        if end > start:
            chunks.append(wave[start:end])

    if not chunks:
        return np.empty(0, dtype=np.float32)

    speech = np.concatenate(chunks).astype(np.float32, copy=False)
    if max_duration_s is not None and sr > 0:
        max_samples = int(round(max_duration_s * sr))
        if max_samples > 0 and speech.shape[0] > max_samples:
            speech = speech[:max_samples]
    return np.ascontiguousarray(speech, dtype=np.float32)


def assess_quality(
    wave: np.ndarray,
    sr: int = TARGET_SR,
    *,
    vad: SpeechActivityDetector | None = None,
    thresholds: QualityThresholds = DEFAULT_QUALITY_THRESHOLDS,
) -> str:
    """Return 'good' | 'degraded' | 'insufficient' for the provided waveform."""
    return analyze_audio_quality(wave, sr, vad=vad, thresholds=thresholds).quality
