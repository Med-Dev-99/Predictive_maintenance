# Airflow 3.4 + the project in its own virtualenv (/opt/predmaint), so the project's dependencies
# (MLflow, LightGBM, delta-rs) never conflict with Airflow's own constraints.
FROM astral/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 AS uv

FROM apache/airflow:3.4.0-python3.12@sha256:818f94affc5bd7ce0be0cc04f2ace09aa8382e65190a73a08881229ff32700cb
USER root
COPY --from=uv /uv /usr/local/bin/uv
# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock README.md /opt/predmaint-src/
COPY src /opt/predmaint-src/src
COPY data /opt/predmaint-src/data
RUN --mount=type=cache,target=/root/.cache/uv \
    cd /opt/predmaint-src \
 && UV_PROJECT_ENVIRONMENT=/opt/predmaint uv sync --frozen --no-dev --extra ml --python /usr/python/bin/python3.12 --no-editable \
 && chown -R airflow: /opt/predmaint /opt/predmaint-src
ENV MLFLOW_DISABLE_AGENT_HINT=1
USER airflow
