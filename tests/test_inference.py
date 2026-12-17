"""Tests for ECAPA-TDNN gender inference and quality-based confidence calibration."""
from __future__ import annotations

import time

import numpy as np
import pytest
import torch

from app.audio import TARGET_SR, AudioQualityReport, SpeechSegment
from app.inference import (
    DEFAULT_INFERENCE_CONFIG,
    Predictor,
    calibrate_gender_prediction,
    resolve_ecapa_weights,
)


class _StubGenderBackend:
    """Deterministic logit stub for testing inference gating and calibration."""

    def __init__(self, logits: tuple[float, float]) -> None:
        self._logits = logits
        self.calls = 0
        self.last_num_samples = 0

    def predict_logits(self, wave: np.ndarray, sr: int) -> tuple[float, float]:
        self.calls += 1
        self.last_num_samples = int(wave.shape[0])
        return self._logits


def _make_report(
    quality: str = "good",
    *,
    duration_s: float = 3.0,
    speech_duration_s: float = 2.4,
    snr_db: float | None = 20.0,
    rms_db: float = -22.0,
    clipping_ratio: float = 0.0,
    near_clipping_ratio: float = 0.0,
    speech_segments: tuple[SpeechSegment, ...] | None = None,
) -> AudioQualityReport:
    if speech_segments is None:
        speech_segments = (
            (SpeechSegment(0, int(speech_duration_s * TARGET_SR)),)
            if speech_duration_s > 0
            else ()
        )
    return AudioQualityReport(
        quality=quality,
        duration_s=duration_s,
        speech_duration_s=speech_duration_s,
        speech_ratio=speech_duration_s / duration_s if duration_s > 0 else 0.0,
        rms_db=rms_db,
        peak=0.25,
        snr_db=snr_db,
        clipping_ratio=clipping_ratio,
        near_clipping_ratio=near_clipping_ratio,
        speech_segments=speech_segments,
    )


def test_insufficient_quality_short_circuits_backend() -> None:
    backend = _StubGenderBackend((4.0, -4.0))
    predictor = Predictor(backend=backend)
    wave = np.ones(TARGET_SR * 2, dtype=np.float32) * 0.1
    report = _make_report(quality="insufficient", speech_duration_s=0.0, speech_segments=())

    attrs = predictor.predict_with_quality(wave, TARGET_SR, report)
    assert backend.calls == 0
    assert attrs["gender"].prediction == "unknown"
    assert attrs["gender"].confidence == 0.0
    assert attrs["age_bracket"].prediction == "unknown"
    assert attrs["language"].prediction == "unknown"


def test_predict_extracts_bounded_speech_and_calibrates_confidence() -> None:
    backend = _StubGenderBackend((-3.0, 3.0))  # strong female logit
    predictor = Predictor(backend=backend)
    wave = np.ones(TARGET_SR * 10, dtype=np.float32) * 0.2

    good_report = _make_report(
        quality="good",
        duration_s=10.0,
        speech_duration_s=8.0,
        speech_segments=(SpeechSegment(TARGET_SR, 9 * TARGET_SR),),
    )
    good_attrs = predictor.predict_with_quality(wave, TARGET_SR, good_report)

    assert backend.calls == 1
    assert backend.last_num_samples == int(DEFAULT_INFERENCE_CONFIG.max_speech_seconds * TARGET_SR)
    assert good_attrs["gender"].prediction == "female"
    assert 0.90 <= good_attrs["gender"].confidence < 1.0
    assert good_attrs["age_bracket"].prediction == "unknown"
    assert good_attrs["language"].prediction == "unknown"

    degraded_report = _make_report(
        quality="degraded",
        duration_s=3.0,
        speech_duration_s=0.8,
        snr_db=6.0,
        speech_segments=(SpeechSegment(0, int(0.8 * TARGET_SR)),),
    )
    degraded_attrs = predictor.predict_with_quality(wave, TARGET_SR, degraded_report)
    assert degraded_attrs["gender"].prediction == "female"
    assert 0.50 < degraded_attrs["gender"].confidence < good_attrs["gender"].confidence


def test_temperature_scaling_prevents_overconfidence() -> None:
    report = _make_report(quality="good")
    attr = calibrate_gender_prediction((6.0, -6.0), report)
    assert attr.prediction == "male"
    assert attr.confidence < 0.9999


@pytest.fixture(scope="module")
def real_predictor() -> Predictor:
    return Predictor()


def test_real_ecapa_predictor_latency_and_contract(real_predictor: Predictor) -> None:
    sr = TARGET_SR
    t = np.linspace(0.0, 5.0, 5 * sr, endpoint=False, dtype=np.float32)
    # 5 seconds of 130 Hz + harmonics (speech-like voiced spectrum)
    wave = (
        0.15 * np.sin(2 * np.pi * 130 * t)
        + 0.08 * np.sin(2 * np.pi * 260 * t)
        + 0.04 * np.sin(2 * np.pi * 390 * t)
    ).astype(np.float32)
    report = _make_report(
        quality="good",
        duration_s=5.0,
        speech_duration_s=5.0,
        snr_db=None,
        speech_segments=(SpeechSegment(0, 5 * sr),),
    )

    t0 = time.perf_counter()
    attrs = real_predictor.predict_with_quality(wave, sr, report)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert attrs["gender"].prediction in {"male", "female"}
    assert 0.5 <= attrs["gender"].confidence <= 1.0
    assert attrs["age_bracket"].prediction == "unknown"
    assert attrs["language"].prediction == "unknown"
    assert elapsed_ms < 250.0, f"ECAPA inference took {elapsed_ms:.1f} ms on 5s clip"


def test_flush_denormal_identical_logits_and_faster(real_predictor: Predictor) -> None:
    backend = real_predictor._backend
    sr = TARGET_SR
    t = np.linspace(0.0, 3.8, int(3.8 * sr), endpoint=False, dtype=np.float32)
    wave = (
        0.15 * np.sin(2 * np.pi * 130 * t)
        + 0.08 * np.sin(2 * np.pi * 260 * t)
        + 0.04 * np.sin(2 * np.pi * 390 * t)
    ).astype(np.float32)
    tensor = torch.from_numpy(wave).unsqueeze(0)

    # Warm pass
    _ = backend.predict_logits(wave, sr)

    torch.set_flush_denormal(False)
    try:
        t0 = time.perf_counter()
        with torch.inference_mode():
            raw_no_flush = backend._model(tensor)[0]
        no_flush_ms = (time.perf_counter() - t0) * 1000.0
        logits_no_flush = (float(raw_no_flush[0].item()), float(raw_no_flush[1].item()))
    finally:
        torch.set_flush_denormal(True)

    t1 = time.perf_counter()
    logits_flush = backend.predict_logits(wave, sr)
    flush_ms = (time.perf_counter() - t1) * 1000.0

    assert logits_flush == pytest.approx(logits_no_flush, abs=1e-5)
    assert flush_ms < no_flush_ms, (
        f"Expected flushed run ({flush_ms:.1f} ms) to be faster than "
        f"denormal run ({no_flush_ms:.1f} ms)"
    )


def test_resolve_ecapa_weights_missing_env_path_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ECAPA_GENDER_MODEL_PATH", "/nonexistent/path/ecapa_gender.safetensors")
    with pytest.raises(FileNotFoundError, match="ECAPA_GENDER_MODEL_PATH"):
        resolve_ecapa_weights()


def test_ecapa_logits_are_gain_invariant(real_predictor: Predictor) -> None:
    sr = TARGET_SR
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    wave = (
        0.5 * np.sin(2 * np.pi * 140 * t)
        + 0.25 * np.sin(2 * np.pi * 280 * t)
    ).astype(np.float32)

    logits_full = real_predictor._backend.predict_logits(wave, sr)
    logits_half = real_predictor._backend.predict_logits(wave * 0.5, sr)
    logits_quiet = real_predictor._backend.predict_logits(wave * 0.1, sr)

    assert logits_half == pytest.approx(logits_full, abs=0.1)
    assert (logits_full[0] > logits_full[1]) == (logits_quiet[0] > logits_quiet[1])
