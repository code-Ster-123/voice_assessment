# Caller Attribute Inference — Dialflo Engineering Assessment

A low-latency, privacy-preserving FastAPI service that infers a caller's **gender** (`male | female | unknown`) from audio alone, surfaces an honest `audio_quality` signal (`good | degraded | insufficient`), and provides a minimal WebAudio UI for microphone recording or file upload.

> **Status:** Gender inference (primary attribute), audio ingestion + Silero VAD quality gating, API hardening, WebAudio UI, and offline Docker packaging are implemented. `age_bracket` and `language` currently default to `"unknown"`.

---

## Architecture & Design Choices

### 1. In-Memory Audio Ingestion & Quality Assessment (`app/audio.py`)
- **Decoding:** Fast-path in-memory decoding via `soundfile` (`io.BytesIO`) + `scipy.signal.resample_poly` to 16 kHz mono `float32`. Unsupported/compressed containers (`webm/opus`, `mp3`, `m4a`, telephony codecs) fall back to `ffmpeg` over `stdin`/`stdout` (`pipe:0` -> `pipe:1`), bounded by `MAX_UPLOAD_BYTES` (10 MiB), `MAX_AUDIO_DURATION_S` (15 s), and a 5 s subprocess timeout.
- **Primary Speech Activity Detector:** **Silero VAD v5.1.2** (`silero_vad.onnx`, MIT) executed **purely on `onnxruntime`** without PyTorch, using local per-call state for thread safety and returning `SpeechSegment` timestamps in `AudioQualityReport`.
- **Independent Signal Checks & Clipping Distinction:** Duration, peak amplitude, overall RMS (dBFS), confirmed digital clipping (`|x| >= 0.999` or flat-topped rail runs), and near-clipping hot peaks (`|x| >= 0.95` without flat-topping) are computed independently of VAD.
- **VAD-Guided SNR:** Compares VAD speech frames against non-speech frames while excluding near-silent gaps (`< -65 dBFS`). Returns `None` (no penalty) when insufficient non-speech frames exist so continuous speech is never penalized.
- **Configurable Thresholds:** All cutoffs live in `QualityThresholds` so they can be tuned against production telephony recordings.

### 2. Gender Inference & Confidence Calibration (`app/inference.py`)
- **Model:** **ECAPA-TDNN (`JaesungHuh/voice-gender-classifier`)** — 15.5M parameters (~62 MB `model.safetensors`, MIT license, pinned HF revision `db1222153bd60337e900be22add7af180452adc0`), fine-tuned on noisy, compressed VoxCeleb2 speech.
- **Why ECAPA-TDNN over alternatives:**
  - *Vs. Pitch (F0) heuristics:* Telephone audio is bandpass-filtered (300–3400 Hz), attenuating male fundamental frequency (85–160 Hz); ECAPA-TDNN relies on vocal-tract filterbank resonance and attentive statistics pooling instead of F0 alone.
  - *Vs. Wav2Vec2-Large (~300M params):* Wav2Vec2-Large takes ~250–700+ ms on CPU (tight/over the 500 ms SLA), `audeering` is non-commercial (`CC-BY-NC-SA-4.0`), and LibriSpeech checkpoints are trained on clean read speech rather than noisy audio.
- **Confidence Calibration:**
  - `insufficient` audio (or no detected speech) short-circuits inference and returns `("unknown", 0.0)`.
  - Valid speech runs on up to 5.0 s of VAD-extracted speech segments (`extract_speech_audio`).
  - Logits pass through temperature-scaled softmax (`T = 1.5`), and `degraded` recordings smoothly attenuate confidence toward `0.5` based on speech duration, SNR, clipping, and RMS level.

### 3. Concurrency, Reliability & Measured Latency (`app/main.py`)
- **Non-blocking Event Loop:** CPU work (`load_audio` -> single-pass `analyze_audio_quality` -> `predictor.predict_with_quality`) executes on a bounded `concurrent.futures.ThreadPoolExecutor` (`INFERENCE_WORKERS`, default `2`), keeping `/healthz` and concurrent I/O responsive.
- **Per-Thread Denormal Flushing:** Worker initializers set `torch.set_num_threads(max(1, cpu_count // INFERENCE_WORKERS))` and `torch.set_flush_denormal(True)`; `EcapaGenderBackend` also enforces `torch.set_flush_denormal(True)` per call (MXCSR FTZ/DAZ is thread-local), avoiding a ~7x CPU denormal slowdown on ECAPA convolutions.
- **Startup Warm-Up:** FastAPI `lifespan` loads `silero_vad.onnx` and warms up Silero VAD + ECAPA-TDNN across every worker thread (`threading.Barrier`) so callers pay zero cold-start penalty.
- **Fault Tolerance:** Empty, corrupt, oversized, or non-audio uploads (`AudioDecodeError`) return **HTTP 200** with `audio_quality="insufficient"` and `"unknown"` predictions. Unexpected errors log a stack trace keyed by `contact_id` and return a sanitized HTTP 500 (`{"detail": "internal error", "contact_id": "..."}`).

#### Measured CPU Latency (Live `uvicorn`, 5 s Real Speech Clip)
| Metric | Before Fixes | After Fixes | Target |
| :--- | :--- | :--- | :--- |
| Sequential median (5 s clip) | ~1,200 ms | **147.9 ms** | < 300 ms (< 500 ms SLA) |
| Per-stage warm breakdown | `VAD x2 + ECAPA ~1,165 ms` | `queue 0.2` · `decode 0.6–1.5` · `quality 30.3–38.5` · `infer 101.3–136.9 ms` | < 500 ms |
| 4 concurrent requests | `1,300 / 2,400 / 3,600 / 4,800 ms` | **`165.3 / 172.0 / 303.3 / 315.8 ms`** | 4th < 600 ms |

---

## Privacy (PII) Guarantees
- **Zero Disk Persistence:** Uploaded audio bytes are read into memory (`await audio.read()`), decoded via `io.BytesIO` or `ffmpeg` `pipe:0`/`pipe:1`, processed in NumPy/PyTorch tensors, and garbage-collected when the request returns. No temp files are ever created.
- **PII-Safe Logging:** Application logs emit only `contact_id`, `audio_quality`, error class names, and per-stage millisecond timings—never audio bytes, waveform samples, or uploaded filenames.

---

## Web UI (`GET /`)
Served directly from FastAPI (`app/static/index.html` + `app/static/pcm-worklet.js`):
- **Microphone Recording:** Uses the WebAudio API (`AudioWorklet`) to capture mono PCM frames off the UI thread with a live level meter, downsamples to 16 kHz 16-bit PCM WAV in the browser (hitting the 1 ms `soundfile` decode path without `ffmpeg`), and submits to `POST /analyze`. *(Requires `localhost` or HTTPS secure context.)*
- **File Upload:** Sends uploaded files directly via multipart `POST /analyze` so compressed formats exercise the backend decoder as in production.

---

## Running Locally

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` for the UI, or test via `curl`:

```bash
curl -s -F "audio=@samples/sample.wav" http://127.0.0.1:8000/analyze
```

Example response:

```json
{
  "contact_id": "5ef92aaf-10ff-42e4-8314-43eba94fb0bb",
  "gender": { "prediction": "male", "confidence": 0.6721 },
  "age_bracket": { "prediction": "unknown", "confidence": 0.0 },
  "language": { "prediction": "unknown", "confidence": 0.0 },
  "processing_ms": 148,
  "audio_quality": "good"
}
```

---

## Running with Docker

`Dockerfile` installs CPU-only PyTorch and pre-bakes both public model files (`silero_vad.onnx` and pinned `ecapa_gender.safetensors`) into `/opt/models` at **build time**, setting `HF_HUB_OFFLINE=1` so `docker compose up` runs completely offline at runtime with no private registries or tokens:

```bash
docker compose up --build
```

> **Caveat:** Although Uvicorn inside the container binds to `0.0.0.0:8000` (and logs `http://0.0.0.0:8000`), open the UI/API from your host browser at **`http://localhost:8000/`** (or `http://127.0.0.1:8000/`) rather than `0.0.0.0:8000`. Browsers only expose `navigator.mediaDevices` and WebAudio `AudioWorklet` in a secure context (`localhost` / `127.0.0.1` / `HTTPS`).

---

## Evaluation Harness & Concurrency Capacity (`scripts/eval.py`)

Evaluates accuracy, macro-F1, Expected Calibration Error (ECE), `audio_quality` distribution, and CPU latency across **clean**, **simulated 8 kHz PSTN telephony** (300–3400 Hz bandpass + 8 kHz resample), and **noisy (+8 dB SNR)** splits using 40 balanced held-out speakers (20 male, 20 female) from [`sdialog/voices-libritts`](https://huggingface.co/datasets/sdialog/voices-libritts) (ungated public Parquet dataset on Hugging Face).

### Running the Eval Script

```bash
# Default: fetch 40 balanced speakers from sdialog/voices-libritts (cached in git-ignored eval_cache/)
python -m scripts.eval --limit 40

# Include live uvicorn concurrency & queuing sweep across 1, 2, 3, 4, 6, 8 simultaneous requests
python -m scripts.eval --limit 40 --concurrency-sweep 1,2,3,4,6,8

# Offline evaluation against a local JSONL manifest ({"path": "...", "gender": "male|female"})
python -m scripts.eval --manifest path/to/manifest.jsonl --limit 100
```

### Dataset Accuracy & Confidence Calibration (40 Held-Out Speakers)

| Condition | Answered Acc | Overall Acc | Macro-F1 | ECE | Quality (`good / deg / insuf`) | Latency p50 / p95 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `clean` | **100.0%** (37/37) | 92.5% | 0.9609 | 0.0506 | `36 / 1 / 3` | 90.5 / 109.7 ms |
| `telephony_8k` | **100.0%** (35/35) | 87.5% | 0.9331 | 0.0751 | `32 / 3 / 5` | 97.2 / 124.4 ms |
| `noisy_8db` (+8 dB SNR) | **97.2%** (35/36) | 87.5% | 0.9194 | 0.0996 | `18 / 18 / 4` | 95.7 / 111.0 ms |

- **Answered Acc vs. Overall Acc:** `Answered Acc` is measured **post-`audio_quality` filtering** (excluding clips marked `insufficient`, which abstain with `"unknown"`). In the `clean` split, the 3 `insufficient` abstentions (`rms_db = -29.8` to `-22.9 dBFS`, `0.0` clipping) were **intelligible speech** with `4.48–4.64 s` of active speech out of `5.0 s`, false-rejected because ~0.36–0.52 s of inter-word breaths/unvoiced consonants outside the VAD mask produced `snr_db` between `-2.2` and `+0.8 dB`. Tuning `QualityThresholds.min_noise_frame_ratio` upward (or taking a lower percentile of non-speech frame power instead of the mean) is the immediate next refinement to avoid false-rejecting dense speech.
- On `noisy_8db`, mean confidence was **0.9153** on correct predictions vs. **0.6220** on the single error.

### Concurrent Throughput & Queuing Threshold (`INFERENCE_WORKERS=2`)

| Concurrency | p50 (ms) | p95 (ms) | max (ms) | Throughput (req/s) | Queuing? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `1` | 141.1 | 141.1 | 141.1 | 7.08 | No |
| `2` | 145.2 | 145.7 | 145.7 | 13.69 | No (single-pass max) |
| `3` | 144.3 | 231.1 | 240.7 | 12.46 | **Yes (3rd queues)** |
| `4` | 206.5 | 275.3 | 279.1 | **14.33** | Yes |
| `6` | 288.6 | 421.7 | 427.9 | 14.02 | Yes |
| `8` | 356.1 | 561.7 | 578.7 | 13.82 | Yes (>500 ms tail) |

- **Single-pass capacity:** **2** concurrent requests execute simultaneously (`INFERENCE_WORKERS=2`).
- **Queuing knee:** Queuing starts at **C = 3** (`concurrency > INFERENCE_WORKERS`), plateauing around **~14 req/s**.

---

## Running Tests

```bash
pytest -v
```

Test coverage (`31` tests):
- `tests/test_audio.py`: In-memory WAV resampling, duration caps, `ffmpeg` fallback/timeout/missing-binary handling, confirmed digital clipping vs. near-clipping, VAD-guided SNR (including continuous speech & near-silence exclusion), configurable thresholds, PyTorch-free `app.audio` import, Silero VAD rejection of white noise/traffic rumble/hold music/keyboard clicks/coughs, and VAD CPU latency.
- `tests/test_inference.py`: `insufficient` short-circuiting, speech segment capping, temperature scaling, `degraded` confidence attenuation, flush-denormal parity & speedup, gain invariance, missing `ECAPA_GENDER_MODEL_PATH` error, and real ECAPA CPU latency (<250 ms).
- `tests/test_analyze.py`: `/healthz`, UI `/` + `/static/pcm-worklet.js`, `/analyze` contract, non-audio/empty/corrupt uploads returning `200 insufficient`, single `analyze_audio_quality` call per request, async `/healthz` responsiveness during slow `/analyze`, and sanitized `500` responses.
- `tests/test_eval.py`: ECE calculation, macro-F1/metrics aggregation, telephony/noise degradation transforms, and offline manifest evaluation.
