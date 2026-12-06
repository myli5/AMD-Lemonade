# ROCm container: PyTorch + OCR + vision + embeddings on the Radeon 8060S (gfx1151).
# Use a ROCm 7.x PyTorch image (gfx1151 / Strix Halo support). Pin a specific tag
# for reproducibility, e.g.  --build-arg BASE_IMAGE=rocm/pytorch:<rocm7 tag>
ARG BASE_IMAGE=rocm/pytorch:latest
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    HF_HOME=/models \
    DATA_DIR=/data

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# Pin the image's ROCm torch build so pip never swaps it for a PyPI wheel.
RUN pip list --format=freeze | grep -iE '^(torch|torchvision|torchaudio|pytorch-triton-rocm)==' > /tmp/constraints.txt \
    && cat /tmp/constraints.txt \
    && pip install -c /tmp/constraints.txt -r requirements.txt

COPY worker ./worker

EXPOSE 8765
CMD ["uvicorn", "worker.main:app", "--host", "0.0.0.0", "--port", "8765"]
