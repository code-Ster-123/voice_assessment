"""POST /analyze — take caller audio, return estimated attributes.

Privacy: uploaded audio bytes are held strictly in memory for the duration of
the request and are never written to disk or logged.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.audio import (
    MAX_UPLOAD_BYTES,
    TARGET_SR,
    AudioDecodeError,
    SpeechSegment,
    analyze_audio_quality,
    get_default_vad_detector,
    load_audio,
)
from app.inference import Predictor
from app.models import AnalyzeResponse

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

logger = logging.getLogger(__name__)

INFERENCE_WORKERS = max(1, int(os.environ.get("INFERENCE_WORKERS", "2")))


def _init_worker() -> None:
    """Initialize thread-local Torch CPU thread budget and denormal flushing."""
    threads = max(1, (os.cpu_count() or 1) // INFERENCE_WORKERS)
    torch.set_num_threads(threads)
    torch.set_flush_denormal(True)


def _create_executor() -> concurrent.futures.ThreadPoolExecutor:
    return concurrent.futures.ThreadPoolExecutor(
        max_workers=INFERENCE_WORKERS,
        initializer=_init_worker,
        thread_name_prefix="infer-worker",
    )


executor: concurrent.futures.ThreadPoolExecutor = _create_executor()
predictor = Predictor()


def _get_executor() -> concurrent.futures.ThreadPoolExecutor:
    global executor
    if getattr(executor, "_shutdown", False):
        executor = _create_executor()
    return executor


def _warmup_worker(barrier: threading.Barrier) -> None:
    """Warm up Silero VAD and ECAPA-TDNN on each worker thread at startup."""
    vad = get_default_vad_detector()
    noise = np.random.default_rng(0).normal(0.0, 0.02, size=TARGET_SR).astype(np.float32)
    report = analyze_audio_quality(noise, TARGET_SR, vad=vad)
    # Force an ECAPA pass even though noise is insufficient so weights/kernels warm up.
    warmup_report = type(report)(
        quality="good",
        duration_s=1.0,
        speech_duration_s=1.0,
        speech_ratio=1.0,
        rms_db=-25.0,
        peak=0.1,
        snr_db=None,
        clipping_ratio=0.0,
        near_clipping_ratio=0.0,
        speech_segments=(SpeechSegment(0, TARGET_SR),),
    )
    predictor.predict_with_quality(noise, TARGET_SR, warmup_report)
    try:
        barrier.wait()
    except threading.BrokenBarrierError:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    pool = _get_executor()

    get_default_vad_detector()
    barrier = threading.Barrier(INFERENCE_WORKERS, timeout=15.0)
    loop = asyncio.get_running_loop()
    await asyncio.gather(
        *(loop.run_in_executor(pool, _warmup_worker, barrier) for _ in range(INFERENCE_WORKERS))
    )
    logger.info("Startup warm-up complete across %d inference worker(s).", INFERENCE_WORKERS)
    try:
        yield
    finally:
        pool.shutdown(wait=True)


app = FastAPI(title="Caller Attribute Inference", lifespan=lifespan)

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


def _process(raw: bytes, contact_id: str, t0: float) -> AnalyzeResponse:
    """Run decode -> single VAD quality check -> inference on a worker thread."""
    t_worker = time.perf_counter()
    queue_ms = (t_worker - t0) * 1000.0

    t_decode_start = time.perf_counter()
    wave, sr = load_audio(raw)
    decode_ms = (time.perf_counter() - t_decode_start) * 1000.0

    t_quality_start = time.perf_counter()
    report = analyze_audio_quality(wave, sr)
    quality_ms = (time.perf_counter() - t_quality_start) * 1000.0

    t_infer_start = time.perf_counter()
    attrs = predictor.predict_with_quality(wave, sr, report)
    infer_ms = (time.perf_counter() - t_infer_start) * 1000.0

    total_ms = int((time.perf_counter() - t0) * 1000.0)
    logger.info(
        "analyze contact_id=%s quality=%s queue_ms=%.1f decode_ms=%.1f quality_ms=%.1f infer_ms=%.1f total_ms=%d",
        contact_id,
        report.quality,
        queue_ms,
        decode_ms,
        quality_ms,
        infer_ms,
        total_ms,
    )

    return AnalyzeResponse(
        contact_id=contact_id,
        gender=attrs["gender"],
        age_bracket=attrs["age_bracket"],
        language=attrs["language"],
        processing_ms=total_ms,
        audio_quality=report.quality,
    )


@app.get("/healthz")
async def healthz() -> dict[str, bool]:
    return {"ok": True}


async def _read_bounded_upload(
    audio: UploadFile,
    max_bytes: int = MAX_UPLOAD_BYTES,
    chunk_size: int = 256 * 1024,
) -> bytes:
    """Read uploaded bytes in chunks, aborting before buffering oversized payloads."""
    if audio.size is not None and audio.size > max_bytes:
        raise AudioDecodeError(f"Audio payload exceeds max size of {max_bytes} bytes.")

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await audio.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise AudioDecodeError(f"Audio payload exceeds max size of {max_bytes} bytes.")
        chunks.append(chunk)
    return b"".join(chunks)


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(audio: UploadFile = File(...)) -> AnalyzeResponse | JSONResponse:
    t0 = time.perf_counter()
    contact_id = str(uuid.uuid4())
    try:
        raw = await _read_bounded_upload(audio)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_get_executor(), _process, raw, contact_id, t0)
    except AudioDecodeError as exc:
        elapsed_ms = int((time.perf_counter() - t0) * 1000.0)
        logger.warning(
            "analyze contact_id=%s quality=insufficient decode_error=%s total_ms=%d",
            contact_id,
            type(exc).__name__,
            elapsed_ms,
        )
        return AnalyzeResponse(
            contact_id=contact_id,
            processing_ms=elapsed_ms,
            audio_quality="insufficient",
        )
    except Exception:
        logger.exception("Unhandled error processing request contact_id=%s", contact_id)
        return JSONResponse(
            status_code=500,
            content={"detail": "internal error", "contact_id": contact_id},
        )
