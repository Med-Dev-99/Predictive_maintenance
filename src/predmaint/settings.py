"""Configuration from environment variables (defaults match compose.yaml)."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    kafka_bootstrap: str = _env("KAFKA_BOOTSTRAP", "localhost:9092")
    postgres_dsn: str = _env("POSTGRES_DSN", "postgresql://predmaint:predmaint@localhost:5432/predmaint")
    mlflow_uri: str = _env("MLFLOW_TRACKING_URI", "http://localhost:5000")
    model_name: str = _env("MODEL_NAME", "predmaint-failure-risk")
    s3_endpoint: str = _env("S3_ENDPOINT", "http://localhost:8333")
    s3_access_key: str = _env("S3_ACCESS_KEY", "lakehouse")
    s3_secret_key: str = _env("S3_SECRET_KEY", "lakehouse-secret")
    lake_root: str = _env("LAKE_ROOT", "s3://lakehouse")

    def storage_options(self) -> dict[str, str]:
        """delta-rs options for the S3-compatible store."""
        return {
            "AWS_ENDPOINT_URL": self.s3_endpoint,
            "AWS_ACCESS_KEY_ID": self.s3_access_key,
            "AWS_SECRET_ACCESS_KEY": self.s3_secret_key,
            "AWS_REGION": "us-east-1",
            "AWS_ALLOW_HTTP": "true",
        }

    def table(self, layer: str, name: str) -> str:
        return f"{self.lake_root}/{layer}/{name}"


settings = Settings()
