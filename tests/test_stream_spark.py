"""Silver/Gold transformations on a local SparkSession (needs Java 17/21; run with `make test-spark`)."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

pyspark = pytest.importorskip("pyspark")
pytestmark = pytest.mark.spark

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spark"))

from stream import minute_aggregates, parse, rejected_rows, valid_rows  # noqa: E402

from predmaint.simulator import build_fleet, simulate_history  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder.master("local[2]")
        .appName("predmaint-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def bronze(spark, payloads: list[str]):
    now = datetime(2026, 11, 26, tzinfo=timezone.utc)
    rows = [("M-01", p, 0, i, now, now) for i, p in enumerate(payloads)]
    return spark.createDataFrame(
        rows, "kafka_key string, payload string, partition int, offset long, kafka_timestamp timestamp, ingested_at timestamp"
    )


def test_contract_violations_are_quarantined_with_reasons(spark):
    good = next(simulate_history(build_fleet(1, 1), 1, datetime(2026, 11, 26, tzinfo=timezone.utc)))
    bad_type = {**good, "machine_type": "X", "event_id": "aaaaaaaaaaaa"}
    celsius = {**good, "air_temperature_k": 27.0, "event_id": "bbbbbbbbbbbb"}
    no_mode = {**good, "status": "failure", "event_id": "cccccccccccc"}
    payloads = [json.dumps(good), json.dumps(bad_type), json.dumps(celsius), json.dumps(no_mode), '{"event_id": "trunc']

    parsed = parse(bronze(spark, payloads))
    valid = valid_rows(parsed).collect()
    rejected = {r.payload: r.reasons for r in rejected_rows(parsed).collect()}

    assert [r.event_id for r in valid] == [good["event_id"]]
    assert valid[0].event_time is not None and str(valid[0].event_date) == valid[0].event_time.date().isoformat()
    assert rejected[json.dumps(bad_type)] == ["bad_machine_type"]
    assert rejected[json.dumps(celsius)] == ["air_temperature_k_out_of_range"]
    assert rejected[json.dumps(no_mode)] == ["failure_mode_mismatch"]
    assert rejected['{"event_id": "trunc'] == ["malformed_json"]


def test_minute_aggregates(spark):
    events = list(simulate_history(build_fleet(2, 4), 120, datetime(2026, 11, 26, tzinfo=timezone.utc)))
    silver = valid_rows(parse(bronze(spark, [json.dumps(e) for e in events])))
    rows = minute_aggregates(silver).collect()
    assert sum(r.readings for r in rows) == len(events)
    assert len({r.machine_id for r in rows}) == 2
    assert all(r.avg_power_w is None or 1000 < r.avg_power_w < 11000 for r in rows)
