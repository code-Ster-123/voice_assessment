"""Gender attribute inference using ECAPA-TDNN with VAD-gated confidence calibration.

Primary model: ``JaesungHuh/voice-gender-classifier`` (MIT license, 15.5M params,
VoxCeleb2-trained ECAPA-TDNN loaded from public ``model.safetensors`` weights).
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as load_safetensors

from app.audio import (
    TARGET_SR,
    AudioQualityReport,
    analyze_audio_quality,
    extract_speech_audio,
)
from app.models import Attribute

logger = logging.getLogger(__name__)

GENDER_LABELS: dict[int, str] = {0: "male", 1: "female"}


@dataclass(frozen=True)
class InferenceConfig:
    """Configuration for ECAPA-TDNN gender inference and confidence calibration."""

    model_id: str = "JaesungHuh/voice-gender-classifier"
    model_filename: str = "model.safetensors"
    model_revision: str = "db1222153bd60337e900be22add7af180452adc0"
    max_speech_seconds: float = 5.0
    temperature: float = 1.5
    degraded_max_factor: float = 0.85
    min_quality_factor: float = 0.40


DEFAULT_INFERENCE_CONFIG = InferenceConfig()


class SEModule(nn.Module):
    def __init__(self, channels: int, bottleneck: int = 128) -> None:
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, bottleneck, kernel_size=1, padding=0),
            nn.ReLU(),
            nn.Conv1d(bottleneck, channels, kernel_size=1, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs * self.se(inputs)


class Bottle2neck(nn.Module):
    def __init__(
        self,
        inplanes: int,
        planes: int,
        kernel_size: int = 3,
        dilation: int = 1,
        scale: int = 8,
    ) -> None:
        super().__init__()
        width = int(math.floor(planes / scale))
        self.conv1 = nn.Conv1d(inplanes, width * scale, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(width * scale)
        self.nums = scale - 1
        num_pad = math.floor(kernel_size / 2) * dilation
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    width,
                    width,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    padding=num_pad,
                )
                for _ in range(self.nums)
            ]
        )
        self.bns = nn.ModuleList([nn.BatchNorm1d(width) for _ in range(self.nums)])
        self.conv3 = nn.Conv1d(width * scale, planes, kernel_size=1)
        self.bn3 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU()
        self.width = width
        self.se = SEModule(planes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.bn1(self.relu(self.conv1(x)))
        spx = torch.split(out, self.width, 1)

        parts: list[torch.Tensor] = []
        sp = spx[0]
        for idx in range(self.nums):
            sp = spx[idx] if idx == 0 else sp + spx[idx]
            sp = self.bns[idx](self.relu(self.convs[idx](sp)))
            parts.append(sp)
        parts.append(spx[self.nums])

        out = self.bn3(self.relu(self.conv3(torch.cat(parts, dim=1))))
        out = self.se(out)
        return out + residual


class EcapaGenderNet(nn.Module):
    """ECAPA-TDNN architecture matching ``JaesungHuh/voice-gender-classifier``."""

    def __init__(self, channels: int = 1024) -> None:
        super().__init__()
        self.C = channels
        self.conv1 = nn.Conv1d(80, channels, kernel_size=5, stride=1, padding=2)
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm1d(channels)
        self.layer1 = Bottle2neck(channels, channels, kernel_size=3, dilation=2, scale=8)
        self.layer2 = Bottle2neck(channels, channels, kernel_size=3, dilation=3, scale=8)
        self.layer3 = Bottle2neck(channels, channels, kernel_size=3, dilation=4, scale=8)
        self.layer4 = nn.Conv1d(3 * channels, 1536, kernel_size=1)

        self.attention = nn.Sequential(
            nn.Conv1d(4608, 256, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Tanh(),
            nn.Conv1d(256, 1536, kernel_size=1),
            nn.Softmax(dim=2),
        )

        self.bn5 = nn.BatchNorm1d(3072)
        self.fc6 = nn.Linear(3072, 192)
        self.bn6 = nn.BatchNorm1d(192)
        self.fc7 = nn.Linear(192, 2)

        # Non-persistent feature extraction buffers/modules (not in checkpoint state_dict).
        self.register_buffer(
            "_preemph_filter",
            torch.tensor([[[-0.97, 1.0]]], dtype=torch.float32),
            persistent=False,
        )
        # Bypass nn.Module.__setattr__ so MelSpectrogram buffers aren't added to state_dict.
        object.__setattr__(
            self,
            "_mel_spec",
            torchaudio.transforms.MelSpectrogram(
                sample_rate=TARGET_SR,
                n_fft=512,
                win_length=400,
                hop_length=160,
                f_min=20.0,
                f_max=7600.0,
                n_mels=80,
                window_fn=torch.hamming_window,
            ),
        )

    def log_mel_fbank(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = F.pad(x, (1, 0), mode="reflect")
        x = F.conv1d(x, self._preemph_filter).squeeze(1)
        features = (self._mel_spec(x) + 1e-6).log()
        return features - torch.mean(features, dim=-1, keepdim=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = self.log_mel_fbank(x)
        elif x.dim() == 3 and x.size(1) == 1:
            x = self.log_mel_fbank(x.squeeze(1))

        x = self.bn1(self.relu(self.conv1(x)))
        x1 = self.layer1(x)
        x2 = self.layer2(x + x1)
        x3 = self.layer3(x + x1 + x2)

        x = self.relu(self.layer4(torch.cat((x1, x2, x3), dim=1)))

        frames = x.size(-1)
        mean = torch.mean(x, dim=2, keepdim=True).expand(-1, -1, frames)
        std = torch.sqrt(torch.var(x, dim=2, keepdim=True, unbiased=False) + 1e-4).expand(
            -1, -1, frames
        )
        w = self.attention(torch.cat((x, mean, std), dim=1))
        mu = torch.sum(x * w, dim=2)
        sg = torch.sqrt(torch.clamp(torch.sum((x**2) * w, dim=2) - mu**2, min=0.0) + 1e-4)

        x = self.bn5(torch.cat((mu, sg), dim=1))
        x = self.relu(self.bn6(self.fc6(x)))
        return self.fc7(x)


class GenderClassifierBackend(Protocol):
    """Protocol for gender logit backends so calibration is independently testable."""

    def predict_logits(self, wave: np.ndarray, sr: int) -> tuple[float, float]:
        """Return raw ``(male_logit, female_logit)`` for a 16 kHz mono float32 speech clip."""


def resolve_ecapa_weights(
    model_id: str = DEFAULT_INFERENCE_CONFIG.model_id,
    filename: str = DEFAULT_INFERENCE_CONFIG.model_filename,
    revision: str = DEFAULT_INFERENCE_CONFIG.model_revision,
) -> Path:
    """Resolve local or Hugging Face cached ``model.safetensors`` path."""
    env_path = os.environ.get("ECAPA_GENDER_MODEL_PATH")
    if env_path:
        path = Path(env_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"ECAPA_GENDER_MODEL_PATH is set to '{env_path}', but the file does not exist."
            )
        return path

    logger.info("Resolving ECAPA gender weights from %s/%s@%s", model_id, filename, revision)
    downloaded = hf_hub_download(repo_id=model_id, filename=filename, revision=revision)
    return Path(downloaded)


class EcapaGenderBackend:
    """CPU-optimized PyTorch backend wrapping ``EcapaGenderNet``."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        config: InferenceConfig = DEFAULT_INFERENCE_CONFIG,
    ) -> None:
        resolved = (
            Path(weights_path)
            if weights_path
            else resolve_ecapa_weights(
                config.model_id,
                config.model_filename,
                config.model_revision,
            )
        )
        self._model = EcapaGenderNet()
        state_dict = load_safetensors(str(resolved), device="cpu")
        self._model.load_state_dict(state_dict, strict=True)
        self._model.eval()
        self._warmup()

    def _warmup(self) -> None:
        # Flush denormals to zero per-thread (MXCSR FTZ/DAZ is thread-local, so
        # pool threads must enable it on each call / worker initialization).
        torch.set_flush_denormal(True)
        dummy = torch.zeros((1, TARGET_SR), dtype=torch.float32)
        with torch.inference_mode():
            _ = self._model(dummy)

    def predict_logits(self, wave: np.ndarray, sr: int) -> tuple[float, float]:
        # Re-assert per-thread flush_denormal on every call because worker pool
        # threads do not inherit the main thread's floating-point control flags.
        torch.set_flush_denormal(True)
        if sr != TARGET_SR:
            raise ValueError(f"Expected {TARGET_SR} Hz audio for inference, got {sr}")
        if wave.size < 400:
            raise ValueError("Waveform too short for STFT window (400 samples).")

        tensor = torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32)).unsqueeze(0)
        with torch.inference_mode():
            logits = self._model(tensor)[0]
        return float(logits[0].item()), float(logits[1].item())


def _softmax_pair(male_logit: float, female_logit: float, temperature: float) -> tuple[float, float]:
    t = max(temperature, 1e-3)
    m = male_logit / t
    f = female_logit / t
    peak = max(m, f)
    exp_m = math.exp(m - peak)
    exp_f = math.exp(f - peak)
    denom = exp_m + exp_f
    return exp_m / denom, exp_f / denom


def _quality_confidence_factor(
    report: AudioQualityReport,
    config: InferenceConfig,
) -> float:
    """Compute a [min_quality_factor, 1.0] multiplier to dampen degraded confidence."""
    if report.quality == "good":
        return 1.0
    if report.quality == "insufficient":
        return 0.0

    factor = config.degraded_max_factor
    if report.speech_duration_s < 1.2:
        factor = min(factor, max(config.min_quality_factor, report.speech_duration_s / 1.2))
    if report.snr_db is not None and report.snr_db < 12.0:
        snr_scale = 0.5 + 0.5 * max(0.0, (report.snr_db - 3.0) / 9.0)
        factor = min(factor, max(config.min_quality_factor, snr_scale))
    if report.clipping_ratio >= 0.005 or report.near_clipping_ratio >= 0.02:
        factor = min(factor, 0.75)
    if report.rms_db < -45.0:
        factor = min(factor, 0.80)

    return max(config.min_quality_factor, min(1.0, factor))


def calibrate_gender_prediction(
    logits: tuple[float, float],
    quality_report: AudioQualityReport,
    config: InferenceConfig = DEFAULT_INFERENCE_CONFIG,
) -> Attribute:
    """Convert raw ``(male_logit, female_logit)`` into a calibrated ``Attribute``."""
    if quality_report.quality == "insufficient":
        return Attribute(prediction="unknown", confidence=0.0)

    p_male, p_female = _softmax_pair(logits[0], logits[1], config.temperature)
    if p_male >= p_female:
        label = GENDER_LABELS[0]
        raw_conf = p_male
    else:
        label = GENDER_LABELS[1]
        raw_conf = p_female

    factor = _quality_confidence_factor(quality_report, config)
    calibrated = 0.5 + factor * (raw_conf - 0.5)
    calibrated = max(0.5, min(0.9999, calibrated))
    return Attribute(prediction=label, confidence=round(calibrated, 4))


class Predictor:
    """Loads ECAPA-TDNN weights once and reuses them across requests."""

    def __init__(
        self,
        backend: GenderClassifierBackend | None = None,
        config: InferenceConfig = DEFAULT_INFERENCE_CONFIG,
    ) -> None:
        self._config = config
        self._backend: GenderClassifierBackend = (
            backend if backend is not None else EcapaGenderBackend(config=config)
        )

    def predict_with_quality(
        self,
        wave: np.ndarray,
        sr: int,
        quality_report: AudioQualityReport,
    ) -> dict[str, Attribute]:
        """Run gender inference on VAD-active speech and calibrate confidence."""
        if quality_report.quality == "insufficient" or not quality_report.speech_segments:
            return {
                "gender": Attribute(),
                "age_bracket": Attribute(),
                "language": Attribute(),
            }

        speech_wave = extract_speech_audio(
            wave,
            quality_report,
            sr=sr,
            max_duration_s=self._config.max_speech_seconds,
        )
        if speech_wave.size < 400:
            return {
                "gender": Attribute(),
                "age_bracket": Attribute(),
                "language": Attribute(),
            }

        logits = self._backend.predict_logits(speech_wave, sr)
        gender_attr = calibrate_gender_prediction(logits, quality_report, self._config)
        return {
            "gender": gender_attr,
            "age_bracket": Attribute(),
            "language": Attribute(),
        }

    def predict(self, wave: np.ndarray, sr: int) -> dict[str, Attribute]:
        """Return gender prediction while keeping age_bracket and language unknown."""
        report = analyze_audio_quality(wave, sr)
        return self.predict_with_quality(wave, sr, report)
