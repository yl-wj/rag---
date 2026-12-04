# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.9.5 AS uv
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PROJECT_ROOT=/app \
    UV_HTTP_TIMEOUT=180 \
    UV_LINK_MODE=copy \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app
COPY --from=uv /uv /usr/local/bin/uv

# Bucket initialization only needs the S3 client, not the model runtime.
FROM base AS storage-init
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system minio==7.2.20
COPY deploy/init_storage.py /app/deploy/init_storage.py
CMD ["python", "/app/deploy/init_storage.py"]

FROM base AS runtime
COPY deploy/requirements.txt /tmp/requirements.txt
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system --index-url ${PIP_INDEX_URL} \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match -r /tmp/requirements.txt
RUN uv pip check

COPY app /app/app
COPY prompts /app/prompts
COPY deploy/start_backend.py /app/deploy/start_backend.py
RUN mkdir -p /app/logs /app/output /app/cache

EXPOSE 8000 8008
ENTRYPOINT ["python", "/app/deploy/start_backend.py"]
# Task state and SSE queues are in memory; keep exactly one worker per service.
CMD ["python", "-m", "uvicorn", "app.query_process.api.query_server:app", "--host", "0.0.0.0", "--port", "8008", "--workers", "1"]
