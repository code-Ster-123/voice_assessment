"""Evaluation harness for accuracy, confidence calibration (ECE), degradation, and concurrency.

Usage examples:
  python -m scripts.eval --limit 60
  python -m scripts.eval --limit 60 --concurrency-sweep 1,2,3,4,6,8
  python -m scripts.eval --manifest path/to/manifest.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import httpx
import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

from app.audio import TARGET_SR, analyze_audio_quality, load_audio
from app.inference import Predictor

logger = logging.getLogger(__name__)

DEFAULT_DATASET = "sdialog/voices-libritts"
DEFAULT_CONFIG = "default"
DEFAULT_SPLIT = "train"
DEFAULT_CACHE_DIR = Path("eval_cache")


@dataclass(frozen=True)
class EvalSample:
    sample_id: str
    label: str  # "male" | "female"
    wave: np.ndarray
    sr: int


@dataclass(frozen=True)
class EvalPrediction:
    sample_id: str
    label: str
    prediction: str
    confidence: float
    audio_quality: str
    latency_ms: float


def normalize_gender_label(raw_label: str | int | None) -> str | None:
    if raw_label is None:
        return None
    if isinstance(raw_label, int):
        return {0: "male", 1: "female"}.get(raw_label)
    norm = str(raw_label).strip().lower()
    if norm in {"m", "male", "0"}:
        return "male"
    if norm in {"f", "female", "1"}:
        return "female"
    return None


def apply_telephony_filter(wave: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Simulate narrowband PSTN telephony: 300-3400 Hz bandpass + 8 kHz resample."""
    if wave.size < 32:
        return wave.astype(np.float32, copy=False)
    sos = butter(4, [300.0, min(3400.0, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
    bandpassed = sosfiltfilt(sos, wave.astype(np.float64))
    down = resample_poly(bandpassed, 8000, sr)
    up = resample_poly(down, sr, 8000)
    if up.shape[0] > wave.shape[0]:
        up = up[: wave.shape[0]]
    elif up.shape[0] < wave.shape[0]:
        up = np.pad(up, (0, wave.shape[0] - up.shape[0]))
    return np.clip(up, -1.0, 1.0).astype(np.float32)


def apply_additive_noise(
    wave: np.ndarray,
    snr_db: float = 8.0,
    seed: int = 42,
) -> np.ndarray:
    """Add stationary pink-weighted background noise at a controlled target SNR."""
    if wave.size == 0:
        return wave.astype(np.float32, copy=False)
    rng = np.random.default_rng(seed)
    white = rng.normal(0.0, 1.0, size=wave.shape[0])
    # Simple 1st-order lowpass for street/pink-like spectral tilt
    pink = np.empty_like(white)
    acc = 0.0
    for idx, val in enumerate(white):
        acc = 0.85 * acc + 0.15 * val
        pink[idx] = acc

    sig_power = float(np.mean(wave.astype(np.float64) ** 2))
    noise_power = float(np.mean(pink**2))
    if sig_power <= 1e-12 or noise_power <= 1e-12:
        return wave.astype(np.float32, copy=False)

    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scale = float(np.sqrt(target_noise_power / noise_power))
    noisy = wave.astype(np.float64) + scale * pink
    return np.clip(noisy, -1.0, 1.0).astype(np.float32)


def compute_ece(
    confidences: Iterable[float],
    correctness: Iterable[bool],
    num_bins: int = 5,
) -> tuple[float, list[dict[str, float | int | str]]]:
    """Compute Expected Calibration Error (ECE) over predicted confidences."""
    confs = list(confidences)
    corrs = [1.0 if c else 0.0 for c in correctness]
    total = len(confs)
    if total == 0:
        return 0.0, []

    edges = np.linspace(0.5, 1.0, num_bins + 1)
    ece = 0.0
    bins_report: list[dict[str, float | int | str]] = []

    for idx in range(num_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        in_bin = [
            (c, y)
            for c, y in zip(confs, corrs)
            if (lo <= c <= hi if idx == num_bins - 1 else lo <= c < hi)
        ]
        count = len(in_bin)
        if count == 0:
            bins_report.append(
                {
                    "range": f"[{lo:.2f}, {hi:.2f}]",
                    "count": 0,
                    "avg_conf": 0.0,
                    "acc": 0.0,
                }
            )
            continue
        avg_conf = sum(c for c, _ in in_bin) / count
        acc = sum(y for _, y in in_bin) / count
        ece += (count / total) * abs(acc - avg_conf)
        bins_report.append(
            {
                "range": f"[{lo:.2f}, {hi:.2f}]",
                "count": count,
                "avg_conf": round(avg_conf, 4),
                "acc": round(acc, 4),
            }
        )

    return round(ece, 4), bins_report


def compute_classification_metrics(records: list[EvalPrediction]) -> dict[str, object]:
    """Compute accuracy, macro-F1, quality counts, ECE, and latency quantiles."""
    total = len(records)
    if total == 0:
        return {"total": 0}

    non_abstained = [r for r in records if r.prediction in {"male", "female"}]
    correct_all = sum(1 for r in records if r.prediction == r.label)
    correct_pred = sum(1 for r in non_abstained if r.prediction == r.label)

    f1_scores: list[float] = []
    for cls in ("male", "female"):
        tp = sum(1 for r in non_abstained if r.prediction == cls and r.label == cls)
        fp = sum(1 for r in non_abstained if r.prediction == cls and r.label != cls)
        fn = sum(1 for r in records if r.label == cls and r.prediction != cls)
        denom = 2 * tp + fp + fn
        f1_scores.append((2 * tp / denom) if denom > 0 else 0.0)

    ece, ece_bins = compute_ece(
        (r.confidence for r in non_abstained),
        (r.prediction == r.label for r in non_abstained),
    )

    correct_confs = [r.confidence for r in non_abstained if r.prediction == r.label]
    wrong_confs = [r.confidence for r in non_abstained if r.prediction != r.label]
    latencies = sorted(r.latency_ms for r in records)
    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))

    quality_counts = {
        q: sum(1 for r in records if r.audio_quality == q)
        for q in ("good", "degraded", "insufficient")
    }

    return {
        "total": total,
        "accuracy_overall": round(correct_all / total, 4),
        "accuracy_answered": round(correct_pred / len(non_abstained), 4) if non_abstained else 0.0,
        "abstained": total - len(non_abstained),
        "macro_f1": round(sum(f1_scores) / len(f1_scores), 4),
        "ece": ece,
        "ece_bins": ece_bins,
        "mean_conf_correct": round(sum(correct_confs) / len(correct_confs), 4) if correct_confs else None,
        "mean_conf_wrong": round(sum(wrong_confs) / len(wrong_confs), 4) if wrong_confs else None,
        "quality_counts": quality_counts,
        "latency_p50_ms": round(p50, 1),
        "latency_p95_ms": round(p95, 1),
    }


def load_manifest_samples(manifest_path: Path, limit: int) -> list[EvalSample]:
    """Load local JSONL manifest lines of ``{"path": "...", "gender": "male|female"}``."""
    samples: list[EvalSample] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if len(samples) >= limit:
                break
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            label = normalize_gender_label(item.get("gender"))
            if label is None:
                continue
            raw_path = Path(item["path"])
            if not raw_path.is_absolute():
                raw_path = manifest_path.parent / raw_path
            wave, sr = load_audio(raw_path.read_bytes(), max_duration_s=5.0)
            samples.append(
                EvalSample(
                    sample_id=str(item.get("id", f"local-{idx}")),
                    label=label,
                    wave=wave,
                    sr=sr,
                )
            )
    return samples


def fetch_hf_balanced_samples(
    *,
    dataset: str = DEFAULT_DATASET,
    config: str = DEFAULT_CONFIG,
    split: str = DEFAULT_SPLIT,
    limit: int = 40,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> list[EvalSample]:
    """Fetch a balanced male/female subset via the public HF Datasets Server API."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    per_class = max(1, limit // 2)
    buckets: dict[str, list[EvalSample]] = {"male": [], "female": []}

    offset = 0
    page_size = 50
    with httpx.Client(timeout=30.0) as client:
        while len(buckets["male"]) < per_class or len(buckets["female"]) < per_class:
            resp = client.get(
                "https://datasets-server.huggingface.co/rows",
                params={
                    "dataset": dataset,
                    "config": config,
                    "split": split,
                    "offset": offset,
                    "length": page_size,
                },
            )
            resp.raise_for_status()
            rows = resp.json().get("rows", [])
            if not rows:
                break

            for entry in rows:
                row = entry.get("row", {})
                label = normalize_gender_label(row.get("gender"))
                if label is None or len(buckets[label]) >= per_class:
                    continue
                audio_items = row.get("audio") or []
                if not audio_items or "src" not in audio_items[0]:
                    continue

                sample_id = str(row.get("identifier") or f"row-{entry.get('row_idx', offset)}")
                safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in sample_id)
                cached_wav = cache_dir / f"{safe_name}.wav"

                if cached_wav.is_file():
                    raw_bytes = cached_wav.read_bytes()
                else:
                    audio_resp = client.get(audio_items[0]["src"])
                    audio_resp.raise_for_status()
                    raw_bytes = audio_resp.content
                    cached_wav.write_bytes(raw_bytes)

                wave, sr = load_audio(raw_bytes, max_duration_s=5.0)
                buckets[label].append(
                    EvalSample(sample_id=sample_id, label=label, wave=wave, sr=sr)
                )

            offset += len(rows)
            if offset >= 500:
                break

    combined: list[EvalSample] = []
    for m, f in zip(buckets["male"], buckets["female"]):
        combined.extend([m, f])
    return combined[:limit]


def evaluate_condition(
    samples: list[EvalSample],
    predictor: Predictor,
    condition: str,
) -> dict[str, object]:
    """Run quality + gender inference across all samples for one acoustic condition."""
    records: list[EvalPrediction] = []
    for idx, sample in enumerate(samples):
        wave = sample.wave
        if condition == "telephony_8k":
            wave = apply_telephony_filter(wave, sample.sr)
        elif condition == "noisy_8db":
            wave = apply_additive_noise(wave, snr_db=8.0, seed=100 + idx)
        elif condition != "clean":
            raise ValueError(f"Unknown condition: {condition}")

        t0 = time.perf_counter()
        report = analyze_audio_quality(wave, sample.sr)
        attrs = predictor.predict_with_quality(wave, sample.sr, report)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        gender = attrs["gender"]
        records.append(
            EvalPrediction(
                sample_id=sample.sample_id,
                label=sample.label,
                prediction=gender.prediction,
                confidence=gender.confidence,
                audio_quality=report.quality,
                latency_ms=elapsed_ms,
            )
        )

    return compute_classification_metrics(records)


def run_evaluation(
    samples: list[EvalSample],
    predictor: Predictor | None = None,
    conditions: tuple[str, ...] = ("clean", "telephony_8k", "noisy_8db"),
) -> dict[str, dict[str, object]]:
    """Run evaluation across all specified acoustic conditions."""
    active_predictor = predictor or Predictor()
    return {
        cond: evaluate_condition(samples, active_predictor, cond)
        for cond in conditions
    }


async def _probe_concurrency_level(
    client: httpx.AsyncClient,
    wav_bytes: bytes,
    concurrency: int,
) -> dict[str, float | int]:
    async def one_call() -> tuple[float, int]:
        t0 = time.perf_counter()
        resp = await client.post(
            "/analyze",
            files={"audio": ("eval_5s.wav", wav_bytes, "audio/wav")},
        )
        resp.raise_for_status()
        return (time.perf_counter() - t0) * 1000.0, int(resp.json()["processing_ms"])

    t_batch0 = time.perf_counter()
    results = await asyncio.gather(*(one_call() for _ in range(concurrency)))
    batch_s = max(1e-6, time.perf_counter() - t_batch0)
    walls = sorted(r[0] for r in results)
    return {
        "concurrency": concurrency,
        "p50_ms": round(float(np.percentile(walls, 50)), 1),
        "p95_ms": round(float(np.percentile(walls, 95)), 1),
        "max_ms": round(walls[-1], 1),
        "throughput_rps": round(concurrency / batch_s, 2),
    }


def measure_concurrency_sweep(
    sample: EvalSample,
    levels: tuple[int, ...] = (1, 2, 3, 4, 6, 8),
    port: int = 18050,
) -> dict[str, object]:
    """Start live uvicorn briefly and sweep concurrency to locate the queuing knee."""
    buf = io.BytesIO()
    sf.write(buf, sample.wave, sample.sr, format="WAV", subtype="FLOAT")
    wav_bytes = buf.getvalue()

    workers = max(1, int(os.environ.get("INFERENCE_WORKERS", "2")))
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        async def _run() -> list[dict[str, float | int]]:
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}",
                timeout=30.0,
            ) as client:
                for _ in range(100):
                    try:
                        if (await client.get("/healthz")).status_code == 200:
                            break
                    except Exception:
                        await asyncio.sleep(0.1)
                else:
                    raise RuntimeError("uvicorn did not become healthy in time")

                rows: list[dict[str, float | int]] = []
                for lvl in levels:
                    rows.append(await _probe_concurrency_level(client, wav_bytes, lvl))
                return rows

        sweep = asyncio.run(_run())
    finally:
        proc.terminate()
        proc.communicate(timeout=5)

    return {
        "inference_workers": workers,
        "queuing_starts_above": workers,
        "levels": sweep,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate gender model accuracy, ECE, and throughput.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Hugging Face dataset name.")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="HF dataset config.")
    parser.add_argument("--split", default=DEFAULT_SPLIT, help="HF dataset split.")
    parser.add_argument("--limit", type=int, default=40, help="Number of balanced samples.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional local JSONL manifest.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Audio cache dir.")
    parser.add_argument(
        "--concurrency-sweep",
        default="",
        help="Comma-separated concurrency levels to probe live uvicorn (e.g. 1,2,3,4,6,8).",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()

    if args.manifest is not None:
        samples = load_manifest_samples(args.manifest, args.limit)
    else:
        samples = fetch_hf_balanced_samples(
            dataset=args.dataset,
            config=args.config,
            split=args.split,
            limit=args.limit,
            cache_dir=args.cache_dir,
        )

    if not samples:
        raise SystemExit("No evaluation samples loaded.")

    predictor = Predictor()
    # Warm up Silero VAD + ECAPA before timing eval samples.
    _ = analyze_audio_quality(samples[0].wave, samples[0].sr)
    _ = predictor.predict(samples[0].wave, samples[0].sr)

    results = run_evaluation(samples, predictor=predictor)
    output: dict[str, object] = {"samples": len(samples), "conditions": results}

    if args.concurrency_sweep.strip():
        levels = tuple(int(x.strip()) for x in args.concurrency_sweep.split(",") if x.strip())
        longest_sample = max(samples, key=lambda s: int(s.wave.shape[0]))
        output["concurrency"] = measure_concurrency_sweep(longest_sample, levels=levels)

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
