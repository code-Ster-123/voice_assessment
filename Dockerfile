FROM python:3.12-slim

# ffmpeg is used as an in-memory fallback decoder for compressed browser/telephony formats.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY app ./app

# Bake public model weights into /opt/models at build time so runtime runs offline.
RUN mkdir -p /opt/models && python -c "import shutil; from pathlib import Path; from app.audio import ensure_silero_vad_model; from app.inference import DEFAULT_INFERENCE_CONFIG, resolve_ecapa_weights; ensure_silero_vad_model(Path('/opt/models/silero_vad.onnx')); weights = resolve_ecapa_weights(DEFAULT_INFERENCE_CONFIG.model_id, DEFAULT_INFERENCE_CONFIG.model_filename, DEFAULT_INFERENCE_CONFIG.model_revision); shutil.copy2(weights, '/opt/models/ecapa_gender.safetensors')"

ENV SILERO_VAD_MODEL_PATH=/opt/models/silero_vad.onnx
ENV ECAPA_GENDER_MODEL_PATH=/opt/models/ecapa_gender.safetensors
ENV HF_HUB_OFFLINE=1

COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
