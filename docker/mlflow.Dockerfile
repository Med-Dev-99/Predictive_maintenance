# MLflow tracking server + model registry (Postgres backend, artifacts in the S3 store, proxied).
FROM astral/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 AS uv

FROM python:3.12.15-slim-trixie@sha256:a0f57064cbdcd6285fa45f51237ab0b35ea8ebaed06a1f5973e89e19dfb86704
COPY --from=uv /uv /usr/local/bin/uv
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system --exclude-newer 2026-11-12T00:00:00Z mlflow==3.18.0 "psycopg[binary]" boto3 \
 && useradd --system --uid 10001 mlflow
ENV MLFLOW_DISABLE_AGENT_HINT=1
USER mlflow
EXPOSE 5000
