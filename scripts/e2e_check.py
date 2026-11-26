"""End-to-end check against a running stack (`make up`, then `make e2e`).

Waits until every layer has proven itself, then prints what the platform measured:
Kafka -> Delta (bronze, silver, quarantine) -> scoring with the MLflow champion -> Postgres ->
API, with alerts raised and graded against real failures.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request

import psycopg
from deltalake import DeltaTable

from predmaint.settings import Settings

TIMEOUT_S = int(os.environ.get("E2E_TIMEOUT", "900"))
cfg = Settings(
    postgres_dsn=os.environ.get("POSTGRES_DSN", "postgresql://predmaint:predmaint@localhost:5432/predmaint"),
    s3_endpoint=os.environ.get("S3_ENDPOINT", "http://localhost:8333"),
)


def api(path: str) -> dict | list:
    with urllib.request.urlopen(f"http://localhost:8000{path}", timeout=5) as r:
        return json.load(r)


def delta_rows(layer: str, name: str) -> int:
    try:  # row counts come from Parquet footers, no data is read
        return DeltaTable(cfg.table(layer, name), storage_options=cfg.storage_options()).to_pyarrow_dataset().count_rows()
    except Exception:  # table not created yet
        return 0


def snapshot() -> dict:
    with psycopg.connect(cfg.postgres_dsn) as con:
        q = lambda sql: con.execute(sql).fetchone()[0]  # noqa: E731
        return {
            "machines": q("SELECT count(*) FROM machine_state"),
            "scored_cycles": q("SELECT count(*) FROM risk_scores WHERE risk IS NOT NULL"),
            "model_version": q("SELECT max(model_version) FROM machine_state"),
            "alerts": q("SELECT count(*) FROM alerts"),
            "failures": q("SELECT count(*) FROM failures"),
            "closed_alerts": q("SELECT count(*) FROM alerts WHERE status <> 'open'"),
            "latency_p95_s": q(
                "SELECT round((percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) / 1000.0)::numeric, 1) "
                "FROM risk_scores WHERE scored_at > now() - interval '2 minutes' AND NOT late"
            ),
            "bronze": delta_rows("bronze", "telemetry"),
            "silver": delta_rows("silver", "telemetry"),
            "quarantine": delta_rows("silver", "quarantine"),
        }


def ready(s: dict) -> bool:
    return (
        s["machines"] >= 20
        and s["scored_cycles"] > 0
        and s["model_version"] is not None
        and s["alerts"] > 0
        and s["failures"] > 0
        and s["closed_alerts"] > 0
        and s["silver"] > 0
        and s["quarantine"] > 0
    )


def main() -> int:
    deadline = time.monotonic() + TIMEOUT_S
    s: dict = {}
    while time.monotonic() < deadline:
        try:
            s = snapshot()
            if ready(s):
                break
        except Exception as error:  # services still starting
            s = {"waiting_for": str(error)[:120]}
        print(json.dumps(s, default=str), flush=True)
        time.sleep(15)
    else:
        print("end-to-end check timed out", file=sys.stderr)
        return 1
    print("\nall layers verified:", json.dumps(s, default=str))
    print("API /summary:", json.dumps(api("/summary"), default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
