# Caller Attribute Inference — Project Context

## Goal
Build a production-quality FastAPI service where `POST /analyze` infers the caller's **gender** (`male | female | unknown`) as the primary attribute from uploaded audio. **Language** will be added later as a bonus second attribute. `age_bracket` always stays `"unknown"`.

## Hard Constraints
- **Latency:** Under **500ms end-to-end** on a 5-second audio clip on CPU.
- **Privacy (PII):** Treat all caller audio as PII. Process audio **in memory only** (`bytes` / `io.BytesIO` / in-memory NumPy arrays / `stdin`/`stdout` pipes). Never write uploaded audio to disk (including temp files), and never log raw audio bytes, waveforms, or filenames containing caller info.
- **Portability:** `docker compose up` must work out of the box using only public model weights (no gated Hugging Face models, private registries, or secret tokens).
- **Fault Tolerance:** Bad, empty, corrupt, unsupported, silent, or unusable input must **never** return HTTP 500. Return `audio_quality="insufficient"` with `"unknown"` predictions (`confidence=0.0`) instead.
- **API Contract Stability:** The Pydantic response shape in `app/models.py` (`AnalyzeResponse` and `Attribute`) must not change.

## Conventions
- **Python:** Python 3.12 with full type hints (`from __future__ import annotations`).
- **Code Style:** Small, focused, testable functions with clear responsibilities.
- **Logging:** Use the standard `logging` module (never `print()`). Never log audio content.
- **Testing:** `pytest` for unit and integration tests. Keep tests fast, deterministic, and runnable without external network calls where possible (mock or cache model weights cleanly, plus integration checks).
- **Dependencies:** Every dependency in `requirements.txt` must be strictly pinned (`package==version`).

## Working Rules
- Propose a plan before making large changes.
- Work on **one task at a time**.
- Run `pytest` after each change and ensure all tests pass before moving on.
- Explain **why** a dependency is needed (and confirm version pinning + license/Docker impact) **before** adding it to `requirements.txt`.
