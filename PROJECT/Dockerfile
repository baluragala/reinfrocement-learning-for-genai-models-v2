# Inference image for the AcmeCloud Support Assistant (base model + DPO adapter).
# Build from PROJECT/ after training:  docker build -t acme-support-assistant .
# Run (GPU):  docker run --gpus all -p 8000:8000 -e HF_TOKEN acme-support-assistant
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/models/hf-cache \
    RLGENAI_CONFIG=configs/default.yaml RLGENAI_VARIANT=dpo

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY rlgenai/ rlgenai/
COPY configs/ configs/
# Trained adapters are baked in (or mount them at runtime with -v ./outputs:/app/outputs)
COPY outputs/sft/final outputs/sft/final
COPY outputs/dpo/final outputs/dpo/final

RUN useradd -m appuser && chown -R appuser /app && mkdir -p /models && chown appuser /models
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "rlgenai.serve:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
