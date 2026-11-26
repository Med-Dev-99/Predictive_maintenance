import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from predmaint.contract import RANGES, Telemetry, json_schema

ROOT = Path(__file__).resolve().parents[1]

VALID = {
    "schema_version": 1,
    "event_id": "6f1d0c2a9b8e4f7a",
    "machine_id": "M-07",
    "machine_type": "M",
    "event_time": "2026-11-26T12:00:00.000Z",
    "cycle": 42,
    "air_temperature_k": 300.1,
    "process_temperature_k": 310.4,
    "rotational_speed_rpm": 1503.0,
    "torque_nm": 41.2,
    "tool_wear_min": 108.0,
    "status": "running",
    "failure_mode": None,
}


def test_valid_event_passes():
    assert Telemetry.model_validate(VALID).machine_id == "M-07"


@pytest.mark.parametrize(
    "change",
    [
        {"torque_nm": -3.0},
        {"machine_type": "X"},
        {"air_temperature_k": 26.9},  # Celsius sent as Kelvin
        {"machine_id": "machine-7"},
        {"status": "failure"},  # failure without a mode
        {"failure_mode": "TWF"},  # a mode while running
        {"unexpected": 1},
    ],
)
def test_contract_rejects_bad_events(change):
    with pytest.raises(ValidationError):
        Telemetry.model_validate({**VALID, **change})


def test_missing_event_time_is_rejected():
    event = dict(VALID)
    event.pop("event_time")
    with pytest.raises(ValidationError):
        Telemetry.model_validate(event)


def test_committed_json_schema_is_up_to_date():
    committed = json.loads((ROOT / "contracts" / "telemetry.v1.schema.json").read_text())
    assert committed == json_schema(), "run `predmaint contract` to regenerate the schema"


def test_spark_schema_covers_every_contract_field():
    spark_fields = (ROOT / "spark" / "stream.py").read_text()
    for name in Telemetry.model_fields:
        assert f'"{name}"' in spark_fields, f"{name} missing from the Spark schema"
    for name in RANGES:
        assert name in Telemetry.model_fields
