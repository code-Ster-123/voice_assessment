"""API tests covering contract, concurrency, single-pass VAD, and error handling."""
from __future__ import annotations

import asyncio
import io
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import app.main as main_module
from app.audio import MAX_UPLOAD_BYTES, TARGET_SR, analyze_audio_quality
from app.main import app


def _make_wav_bytes(wave: np.ndarray, sr: int = TARGET_SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def test_healthz() -> None:
    with TestClient(app) as client:
        res = client.get("/healthz")
        assert res.status_code == 200
        assert res.json()["ok"] is True


def test_ui_index_and_worklet_served() -> None:
    with TestClient(app) as client:
        index_res = client.get("/")
        assert index_res.status_code == 200
        assert "text/html" in index_res.headers["content-type"]
        assert "/static/pcm-worklet.js" in index_res.text
        assert "File size too large (please upload something below 10 MB)." in index_res.text

        worklet_res = client.get("/static/pcm-worklet.js")
        assert worklet_res.status_code == 200
        assert "javascript" in worklet_res.headers["content-type"]
        assert "registerProcessor" in worklet_res.text


def test_analyze_returns_contract() -> None:
    sample_path = Path("samples/sample.wav")
    if sample_path.is_file():
        payload = sample_path.read_bytes()
    else:
        t = np.linspace(0.0, 2.0, 2 * TARGET_SR, endpoint=False, dtype=np.float32)
        wave = (0.15 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)
        payload = _make_wav_bytes(wave)

    with TestClient(app) as client:
        res = client.post("/analyze", files={"audio": ("sample.wav", payload, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert {
        "contact_id",
        "gender",
        "age_bracket",
        "language",
        "processing_ms",
        "audio_quality",
    } <= body.keys()
    assert body["audio_quality"] in {"good", "degraded", "insufficient"}


def test_analyze_garbage_upload_returns_200_insufficient() -> None:
    readme_bytes = Path("README.md").read_bytes()
    with TestClient(app) as client:
        for name, data, ctype in [
            ("README.md", readme_bytes, "text/markdown"),
            ("empty.wav", b"", "audio/wav"),
            ("garbage.bin", b"\x00\xffnot-audio-at-all", "application/octet-stream"),
        ]:
            res = client.post("/analyze", files={"audio": (name, data, ctype)})
            assert res.status_code == 200
            body = res.json()
            assert body["audio_quality"] == "insufficient"
            assert body["gender"] == {"prediction": "unknown", "confidence": 0.0}
            assert body["age_bracket"] == {"prediction": "unknown", "confidence": 0.0}
            assert body["language"] == {"prediction": "unknown", "confidence": 0.0}


def test_analyze_calls_quality_once_per_request(monkeypatch: pytest.MonkeyPatch) -> None:
    call_count = 0

    def counting_quality(wave: np.ndarray, sr: int = TARGET_SR, **kwargs):
        nonlocal call_count
        call_count += 1
        return analyze_audio_quality(wave, sr, **kwargs)

    monkeypatch.setattr(main_module, "analyze_audio_quality", counting_quality)

    t = np.linspace(0.0, 2.0, 2 * TARGET_SR, endpoint=False, dtype=np.float32)
    wave = (0.15 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)
    payload = _make_wav_bytes(wave)

    with TestClient(app) as client:
        call_count = 0  # Reset after lifespan warm-up
        res = client.post("/analyze", files={"audio": ("clip.wav", payload, "audio/wav")})
        assert res.status_code == 200
        assert call_count == 1


@pytest.mark.anyio
async def test_healthz_responsive_during_slow_analyze(monkeypatch: pytest.MonkeyPatch) -> None:
    def slow_process(raw: bytes, contact_id: str, t0: float):
        time.sleep(0.5)
        return main_module.AnalyzeResponse(
            contact_id=contact_id,
            processing_ms=500,
            audio_quality="insufficient",
        )

    monkeypatch.setattr(main_module, "_process", slow_process)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        analyze_task = asyncio.create_task(
            client.post("/analyze", files={"audio": ("clip.wav", b"1234", "audio/wav")})
        )
        await asyncio.sleep(0.05)

        t_h0 = time.perf_counter()
        health_res = await client.get("/healthz")
        health_ms = (time.perf_counter() - t_h0) * 1000.0

        analyze_res = await analyze_task

    assert health_res.status_code == 200
    assert health_res.json() == {"ok": True}
    assert health_ms < 200.0, f"/healthz took {health_ms:.1f} ms while /analyze was in flight"
    assert analyze_res.status_code == 200


def test_unexpected_exception_returns_sanitized_500(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args, **_kwargs):
        raise RuntimeError("secret-stack-detail")

    monkeypatch.setattr(main_module, "_process", boom)

    with TestClient(app) as client:
        res = client.post("/analyze", files={"audio": ("clip.wav", b"1234", "audio/wav")})
    assert res.status_code == 500
    body = res.json()
    assert body["detail"] == "internal error"
    assert "contact_id" in body
    assert "secret-stack-detail" not in res.text


def test_analyze_oversized_upload_stops_before_processing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def fail_if_called(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("_process should not be called for oversized uploads")

    monkeypatch.setattr(main_module, "_process", fail_if_called)

    oversized = b"\x00" * (MAX_UPLOAD_BYTES + 1024)
    with TestClient(app) as client:
        res = client.post("/analyze", files={"audio": ("huge.wav", oversized, "audio/wav")})

    assert res.status_code == 200
    body = res.json()
    assert called is False
    assert body["audio_quality"] == "insufficient"
    assert body["gender"] == {"prediction": "unknown", "confidence": 0.0}
