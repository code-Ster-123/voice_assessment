"""Unit tests for the evaluation harness (no network required)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from app.audio import TARGET_SR
from app.inference import Predictor
from scripts.eval import (
    EvalPrediction,
    EvalSample,
    apply_additive_noise,
    apply_telephony_filter,
    compute_classification_metrics,
    compute_ece,
    load_manifest_samples,
    normalize_gender_label,
    run_evaluation,
)


class _DeterministicBackend:
    def predict_logits(self, wave: np.ndarray, sr: int) -> tuple[float, float]:
        # Deterministic score independent of external weights
        return (2.5, -2.5)


def test_normalize_gender_label() -> None:
    assert normalize_gender_label("M") == "male"
    assert normalize_gender_label("female") == "female"
    assert normalize_gender_label(0) == "male"
    assert normalize_gender_label(1) == "female"
    assert normalize_gender_label("other") is None


def test_compute_ece_and_classification_metrics() -> None:
    ece_zero, _ = compute_ece([0.8, 0.8, 0.6, 0.6], [True, True, True, False], num_bins=5)
    # Bin [0.8, 0.9): avg=0.8, acc=1.0 -> 0.5*0.2; Bin [0.6, 0.7): avg=0.6, acc=0.5 -> 0.5*0.1 => 0.15
    assert abs(ece_zero - 0.15) < 1e-4

    records = [
        EvalPrediction("1", "male", "male", 0.9, "good", 120.0),
        EvalPrediction("2", "female", "female", 0.85, "good", 140.0),
        EvalPrediction("3", "female", "male", 0.7, "degraded", 150.0),
        EvalPrediction("4", "male", "unknown", 0.0, "insufficient", 35.0),
    ]
    metrics = compute_classification_metrics(records)
    assert metrics["total"] == 4
    assert metrics["accuracy_overall"] == 0.5
    assert metrics["accuracy_answered"] == round(2 / 3, 4)
    assert metrics["abstained"] == 1
    assert metrics["quality_counts"] == {"good": 2, "degraded": 1, "insufficient": 1}


def test_degradation_transforms_preserve_shape_and_target_snr() -> None:
    sr = TARGET_SR
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    wave = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    tele = apply_telephony_filter(wave, sr)
    assert tele.shape == wave.shape
    assert tele.dtype == np.float32
    assert np.all(np.isfinite(tele))

    noisy = apply_additive_noise(wave, snr_db=8.0, seed=7)
    assert noisy.shape == wave.shape
    noise_only = noisy - wave
    measured_snr = 10.0 * np.log10(np.mean(wave**2) / np.mean(noise_only**2))
    assert 7.5 <= measured_snr <= 8.5


def test_load_manifest_and_run_evaluation_offline(tmp_path: Path) -> None:
    sr = TARGET_SR
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    wave = (0.2 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)
    wav_path = tmp_path / "clip.wav"
    sf.write(wav_path, wave, sr, format="WAV", subtype="FLOAT")

    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(
        json.dumps({"id": "s1", "path": "clip.wav", "gender": "M"}),
        encoding="utf-8",
    )

    samples = load_manifest_samples(manifest_path, limit=5)
    assert len(samples) == 1
    assert samples[0].label == "male"

    predictor = Predictor(backend=_DeterministicBackend())
    results = run_evaluation(samples, predictor=predictor, conditions=("clean", "telephony_8k"))
    assert set(results.keys()) == {"clean", "telephony_8k"}
    assert results["clean"]["total"] == 1
