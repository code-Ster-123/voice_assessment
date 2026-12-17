"""Tests for in-memory audio decoding and Silero VAD + acoustic quality assessment."""
from __future__ import annotations

import io
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from app.audio import (
    TARGET_SR,
    AudioDecodeError,
    QualityThresholds,
    SileroVadDetector,
    SpeechSegment,
    analyze_audio_quality,
    assess_quality,
    extract_speech_audio,
    load_audio,
)


class _StubVad:
    """Deterministic VAD stub for testing SNR, thresholds, and speech extraction."""

    def __init__(self, segments: tuple[SpeechSegment, ...]) -> None:
        self._segments = segments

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
        return self._segments


def _encode_wav_bytes(wave: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def _make_speech_like_wave(duration_s: float = 2.0, sr: int = TARGET_SR, amp: float = 0.2) -> np.ndarray:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    carrier = 0.6 * np.sin(2 * np.pi * 150 * t) + 0.4 * np.sin(2 * np.pi * 300 * t)
    syllable_env = 0.5 * (1.0 + np.sin(2 * np.pi * 3.5 * t))
    return (amp * carrier * syllable_env).astype(np.float32)


def test_torch_not_required_for_audio_module() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", "import app.audio, sys; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_load_audio_resamples_stereo_wav_in_memory() -> None:
    orig_sr = 48000
    duration_s = 1.5
    t = np.linspace(0.0, duration_s, int(orig_sr * duration_s), endpoint=False, dtype=np.float32)
    left = 0.3 * np.sin(2 * np.pi * 220 * t)
    right = 0.1 * np.sin(2 * np.pi * 440 * t)
    stereo = np.stack([left, right], axis=1)

    raw = _encode_wav_bytes(stereo, orig_sr)
    wave, sr = load_audio(raw)

    assert sr == TARGET_SR
    assert wave.dtype == np.float32
    assert wave.ndim == 1
    assert abs(wave.shape[0] - int(duration_s * TARGET_SR)) <= 8


def test_load_audio_caps_duration() -> None:
    long_wave = _make_speech_like_wave(duration_s=5.0, sr=TARGET_SR)
    raw = _encode_wav_bytes(long_wave, TARGET_SR)

    wave, sr = load_audio(raw, max_duration_s=2.0)
    assert sr == TARGET_SR
    assert wave.shape[0] == int(2.0 * TARGET_SR)


def test_load_audio_rejects_empty_and_oversized() -> None:
    with pytest.raises(AudioDecodeError):
        load_audio(b"")
    with pytest.raises(AudioDecodeError):
        load_audio(b"x" * 1024, max_upload_bytes=512)


def test_load_audio_ffmpeg_fallback_success() -> None:
    pcm = np.linspace(-0.2, 0.2, TARGET_SR, dtype=np.float32).tobytes()
    fake_proc = subprocess.CompletedProcess(args=["ffmpeg"], returncode=0, stdout=pcm, stderr=b"")

    with patch("app.audio.subprocess.run", return_value=fake_proc) as mock_run:
        wave, sr = load_audio(b"not-a-wav-container-opus-bytes")

    assert sr == TARGET_SR
    assert wave.shape[0] == TARGET_SR
    assert mock_run.called


def test_load_audio_corrupt_bytes_raises_audio_decode_error() -> None:
    fake_proc = subprocess.CompletedProcess(args=["ffmpeg"], returncode=1, stdout=b"", stderr=b"invalid")
    with patch("app.audio.subprocess.run", return_value=fake_proc):
        with pytest.raises(AudioDecodeError):
            load_audio(b"completely-corrupt-garbage")


def test_load_audio_ffmpeg_timeout_and_missing_binary() -> None:
    with patch("app.audio.subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="ffmpeg", timeout=5.0)):
        with pytest.raises(AudioDecodeError):
            load_audio(b"compressed-bytes")

    with patch("app.audio.subprocess.run", side_effect=FileNotFoundError()):
        with pytest.raises(AudioDecodeError):
            load_audio(b"compressed-bytes")


def test_quality_distinguishes_digital_clipping_from_near_clipping() -> None:
    sr = TARGET_SR
    wave = _make_speech_like_wave(duration_s=2.0, sr=sr, amp=0.25)
    vad = _StubVad((SpeechSegment(0, wave.shape[0]),))

    # Inject 1% hot near-clipping peaks (0.96, single-sample spikes, not flat-topped)
    near_clip_wave = wave.copy()
    near_clip_wave[100:3100:10] = 0.96
    report_near = analyze_audio_quality(near_clip_wave, sr, vad=vad)
    assert report_near.clipping_ratio == 0.0
    assert 0.005 < report_near.near_clipping_ratio < 0.02
    assert report_near.quality == "good"

    # Inject 3% near-clipping -> degraded (still not insufficient)
    hot_wave = wave.copy()
    hot_wave[100:10100:10] = 0.96
    report_hot = analyze_audio_quality(hot_wave, sr, vad=vad)
    assert report_hot.clipping_ratio == 0.0
    assert report_hot.near_clipping_ratio >= 0.02
    assert report_hot.quality == "degraded"

    # Inject 6% flat-top digital clipping (at 0.985 constant rail) -> insufficient
    clipped_wave = wave.copy()
    clipped_wave[1000:3000] = 0.985
    report_clipped = analyze_audio_quality(clipped_wave, sr, vad=vad)
    assert report_clipped.clipping_ratio > 0.05
    assert report_clipped.quality == "insufficient"


def test_vad_guided_snr_excludes_near_silence_and_handles_continuous_speech() -> None:
    sr = TARGET_SR
    speech = _make_speech_like_wave(duration_s=2.0, sr=sr, amp=0.25)

    # Case 1: Continuous speech covering 100% of clip -> snr_db is None, NOT penalized
    continuous_vad = _StubVad((SpeechSegment(0, speech.shape[0]),))
    report_cont = analyze_audio_quality(speech, sr, vad=continuous_vad)
    assert report_cont.snr_db is None
    assert report_cont.quality == "good"

    # Case 2: Speech surrounded by digital zero-padding (near-silent frames <-65 dBFS)
    padded = np.concatenate([np.zeros(sr, dtype=np.float32), speech, np.zeros(sr, dtype=np.float32)])
    padded_vad = _StubVad((SpeechSegment(sr, 3 * sr),))
    report_padded = analyze_audio_quality(padded, sr, vad=padded_vad)
    assert report_padded.snr_db is None
    assert report_padded.quality == "good"

    # Case 3: Speech + non-silent background noise (~18 dB SNR -> good)
    rng = np.random.default_rng(42)
    bg_noise = rng.normal(0.0, 0.01, size=padded.shape[0]).astype(np.float32)
    noisy_good = padded + bg_noise
    report_good_snr = analyze_audio_quality(noisy_good, sr, vad=padded_vad)
    assert report_good_snr.snr_db is not None
    assert report_good_snr.snr_db > 12.0
    assert report_good_snr.quality == "good"

    # Case 4: Speech + moderate noise (~6 dB SNR -> degraded)
    mod_noise = rng.normal(0.0, 0.045, size=padded.shape[0]).astype(np.float32)
    report_degraded_snr = analyze_audio_quality(padded + mod_noise, sr, vad=padded_vad)
    assert report_degraded_snr.snr_db is not None
    assert 3.0 <= report_degraded_snr.snr_db < 12.0
    assert report_degraded_snr.quality == "degraded"

    # Case 5: Speech buried in heavy noise (<3 dB SNR -> insufficient)
    heavy_noise = rng.normal(0.0, 0.12, size=padded.shape[0]).astype(np.float32)
    report_bad_snr = analyze_audio_quality(padded + heavy_noise, sr, vad=padded_vad)
    assert report_bad_snr.snr_db is not None
    assert report_bad_snr.snr_db < 3.0
    assert report_bad_snr.quality == "insufficient"


def test_configurable_quality_thresholds_and_speech_extraction() -> None:
    sr = TARGET_SR
    wave = _make_speech_like_wave(duration_s=1.0, sr=sr, amp=0.2)
    wave[:1600] = 0.0
    wave[14400:] = 0.0
    vad = _StubVad((SpeechSegment(1600, 14400),))

    # Under defaults, 1.0s duration (<1.5s) is degraded
    assert assess_quality(wave, sr, vad=vad) == "degraded"

    # With relaxed duration thresholds, the exact same clip is good
    relaxed = QualityThresholds(degraded_duration_s=0.8, degraded_speech_duration_s=0.6)
    report = analyze_audio_quality(wave, sr, vad=vad, thresholds=relaxed)
    assert report.quality == "good"
    assert report.speech_segments == (SpeechSegment(1600, 14400),)

    extracted = extract_speech_audio(wave, report, sr=sr, max_duration_s=0.5)
    assert extracted.shape[0] == int(0.5 * sr)


def test_silence_and_too_short_return_insufficient() -> None:
    sr = TARGET_SR
    silence = np.zeros(sr * 2, dtype=np.float32)
    assert assess_quality(silence, sr) == "insufficient"

    too_short = _make_speech_like_wave(duration_s=0.2, sr=sr, amp=0.2)
    assert assess_quality(too_short, sr) == "insufficient"


@pytest.fixture(scope="module")
def real_vad() -> SileroVadDetector:
    return SileroVadDetector()


def test_silero_vad_rejects_non_speech_signals(real_vad: SileroVadDetector) -> None:
    sr = TARGET_SR
    duration_s = 3.0
    n = int(sr * duration_s)
    rng = np.random.default_rng(123)

    # 1. White noise (test quality/speech_duration rather than asserting prob == 0.0)
    white = rng.normal(0.0, 0.05, size=n).astype(np.float32)
    white_report = analyze_audio_quality(white, sr, vad=real_vad)
    assert white_report.quality == "insufficient"
    assert white_report.speech_duration_s < 0.4

    # 2. Traffic / road rumble (low-pass brown-like noise with slow amplitude swell)
    raw_noise = rng.normal(0.0, 1.0, size=n)
    rumble = np.cumsum(raw_noise)
    rumble = rumble - np.mean(rumble)
    rumble = (0.08 * rumble / (np.max(np.abs(rumble)) + 1e-6)).astype(np.float32)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float32)
    rumble *= 0.6 + 0.4 * np.sin(2 * np.pi * 0.5 * t)
    rumble_report = analyze_audio_quality(rumble, sr, vad=real_vad)
    assert rumble_report.quality == "insufficient"
    assert rumble_report.speech_duration_s < 0.4

    # 3. Hold music / polyphonic harmonic chord
    music = (
        0.08 * np.sin(2 * np.pi * 261.63 * t)
        + 0.08 * np.sin(2 * np.pi * 329.63 * t)
        + 0.08 * np.sin(2 * np.pi * 392.00 * t)
        + 0.05 * np.sin(2 * np.pi * 523.25 * t)
    ).astype(np.float32)
    music_report = analyze_audio_quality(music, sr, vad=real_vad)
    assert music_report.quality == "insufficient"
    assert music_report.speech_duration_s < 0.4

    # 4. Keyboard clicks (short percussive bursts)
    clicks = np.zeros(n, dtype=np.float32)
    for pos in range(800, n - 400, int(0.14 * sr)):
        burst = rng.normal(0.0, 0.25, size=120).astype(np.float32)
        burst *= np.exp(-np.linspace(0.0, 6.0, 120, dtype=np.float32))
        clicks[pos : pos + 120] = burst
    clicks_report = analyze_audio_quality(clicks, sr, vad=real_vad)
    assert clicks_report.quality == "insufficient"
    assert clicks_report.speech_duration_s < 0.4

    # 5. Cough-like brief noisy bursts (<200 ms separated by 1s gaps)
    coughs = np.zeros(n, dtype=np.float32)
    for start_s in (0.4, 1.6):
        s_idx = int(start_s * sr)
        burst_len = int(0.15 * sr)
        env = np.hanning(burst_len).astype(np.float32)
        coughs[s_idx : s_idx + burst_len] = (
            0.25 * env * rng.normal(0.0, 1.0, size=burst_len).astype(np.float32)
        )
    cough_report = analyze_audio_quality(coughs, sr, vad=real_vad)
    assert cough_report.quality == "insufficient"
    assert cough_report.speech_duration_s < 0.4


def test_silero_vad_cpu_latency_within_budget(real_vad: SileroVadDetector) -> None:
    sr = TARGET_SR
    clip_5s = np.random.default_rng(7).normal(0.0, 0.02, size=5 * sr).astype(np.float32)

    # Warmup once (mirrors service startup)
    analyze_audio_quality(clip_5s[:sr], sr, vad=real_vad)

    t0 = time.perf_counter()
    analyze_audio_quality(clip_5s, sr, vad=real_vad)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 200.0, f"Silero VAD + quality check took {elapsed_ms:.1f} ms on 5s clip"
