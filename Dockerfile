FROM python:3.11-slim AS app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Системные пакеты (wget для healthcheck, gcc для некоторых pip-колёс)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential wget ca-certificates && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip setuptools wheel \
 && pip install --no-cache-dir \
               --default-timeout=100 \
               --retries=5 \
               torch --index-url https://download.pytorch.org/whl/cu128

# Рабочая директория и кэши моделей
WORKDIR /app
ENV HF_HOME=/cache/huggingface \
    TRANSFORMERS_CACHE=/cache/huggingface \
    FASTEMBED_CACHE_PATH=/cache/fastembed \
    PYTHONPATH=/app/src

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

# COPY src /app/src
