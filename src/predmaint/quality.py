"""Data quality checks on the lakehouse and the serving database (run by Airflow every 15 minutes).

Each check returns observed vs expected; results go to `dq_results` (Grafana shows them) and the
Airflow task fails when an `error` check fails, so problems are visible where people already look.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone

import duckdb
import psycopg
import pyarrow.compute as pc
from deltalake import DeltaTable

from predmaint.contract import RANGES
from predmaint.settings import Settings, settings

log = logging.getLogger(__name__)


@dataclass
class Check:
    name: str
    severity: str  # "error" fails the run, "warn" only reports
    passed: bool
    observed: float
    expected: str
    details: str = ""


def _recent(cfg: Settings, layer: str, name: str, since: datetime):
    table = DeltaTable(cfg.table(layer, name), storage_options=cfg.storage_options())
    dates = sorted({since.date().isoformat(), datetime.now(timezone.utc).date().isoformat()})
    return table.to_pyarrow_dataset().to_table(filter=pc.field("event_date").isin(dates))


def run_checks(cfg: Settings = settings, fleet_size: int = 20, window_minutes: int = 60) -> list[Check]:
    now = datetime.now(timezone.utc)
    since = now - timedelta(minutes=window_minutes)
    con = duckdb.connect()
    con.register("silver", _recent(cfg, "silver", "telemetry", since))
    con.register("quarantine", _recent(cfg, "silver", "quarantine", since))
    window = f"event_time >= TIMESTAMPTZ '{since.isoformat()}'"
    checks: list[Check] = []

    lag = con.execute(f"SELECT date_diff('second', max(event_time), TIMESTAMPTZ '{now.isoformat()}') FROM silver").fetchone()[0]
    checks.append(Check("silver_freshness_seconds", "error", lag is not None and lag <= 120, float(lag or -1), "<= 120"))

    recent = (now - timedelta(minutes=5)).isoformat()
    machines = con.execute(
        f"SELECT count(DISTINCT machine_id) FROM silver WHERE event_time >= TIMESTAMPTZ '{recent}'"
    ).fetchone()[0]
    checks.append(Check("machines_reporting_5min", "error", machines >= fleet_size, float(machines), f">= {fleet_size}"))

    dupes = con.execute(f"SELECT count(*) - count(DISTINCT event_id) FROM silver WHERE {window}").fetchone()[0]
    checks.append(Check("duplicate_event_ids", "error", dupes == 0, float(dupes), "= 0"))

    out_of_range = " OR ".join(f"{c} NOT BETWEEN {lo} AND {hi}" for c, (lo, hi) in RANGES.items())
    invalid = con.execute(f"SELECT count(*) FROM silver WHERE {window} AND ({out_of_range})").fetchone()[0]
    checks.append(Check("values_out_of_range", "error", invalid == 0, float(invalid), "= 0"))

    total = con.execute(f"SELECT count(*) FROM silver WHERE {window}").fetchone()[0]
    rejected = con.execute(f"SELECT count(*) FROM quarantine WHERE ingested_at >= TIMESTAMPTZ '{since.isoformat()}'").fetchone()[
        0
    ]
    rate = rejected / max(total + rejected, 1)
    checks.append(Check("quarantine_rate", "warn", rate <= 0.01, round(rate, 5), "<= 1 %", f"{rejected} of {total + rejected}"))

    failures = con.execute(
        f"SELECT count(*) FROM silver WHERE {window} AND status = 'failure' AND failure_mode IS NULL"
    ).fetchone()[0]
    checks.append(Check("failure_without_mode", "error", failures == 0, float(failures), "= 0"))

    with psycopg.connect(cfg.postgres_dsn) as pg:
        p95, coverage = pg.execute(
            """
            SELECT percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) / 1000.0,
                   avg((risk IS NOT NULL)::int)
            FROM risk_scores WHERE scored_at >= now() - interval '10 minutes' AND status = 'running' AND NOT late
            """
        ).fetchone()
    checks.append(Check("scoring_latency_p95_seconds", "warn", p95 is not None and p95 <= 30, float(p95 or -1), "<= 30"))
    checks.append(Check("scoring_coverage", "error", coverage is not None and coverage >= 0.99, float(coverage or 0), ">= 99 %"))
    return checks


def record(checks: list[Check], cfg: Settings = settings) -> str:
    run_id = uuid.uuid4().hex
    with psycopg.connect(cfg.postgres_dsn) as pg:
        pg.cursor().executemany(
            "INSERT INTO dq_results (run_id, check_name, severity, passed, observed, expected, details) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s)",
            [(run_id, c.name, c.severity, c.passed, c.observed, c.expected, c.details) for c in checks],
        )
    return run_id


def main(cfg: Settings = settings) -> int:
    checks = run_checks(cfg)
    record(checks, cfg)
    for c in checks:
        log.info("%s %-28s observed=%s expected %s %s", "PASS" if c.passed else "FAIL", c.name, c.observed, c.expected, c.details)
    failed = [c for c in checks if c.severity == "error" and not c.passed]
    print(json.dumps({"checks": [asdict(c) for c in checks], "failed": [c.name for c in failed]}, default=str))
    return 1 if failed else 0
