# Backend image.
#   GPU (default): ROCm + PyTorch base, real Whisper + XTTS-v2
#   Demo:          --build-arg BASE_IMAGE=python:3.11-slim --build-arg INSTALL_ML=false
ARG BASE_IMAGE=rocm/pytorch:latest
FROM ${BASE_IMAGE}

ARG INSTALL_ML=true
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    COQUI_TOS_AGREED=1 \
    HF_HOME=/models/hf \
    XDG_CACHE_HOME=/models/cache \
    TTS_HOME=/models/tts

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY backend/requirements.txt backend/requirements-ml.txt ./
RUN pip install -r requirements.txt \
    && if [ "$INSTALL_ML" = "true" ]; then pip install -r requirements-ml.txt; fi

COPY backend/app ./app

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD curl -fs http://localhost:8080/health || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
