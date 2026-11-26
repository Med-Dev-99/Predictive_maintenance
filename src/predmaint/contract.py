"""Data contract for machine telemetry (topic `machine.telemetry`, schema version 1).

The pydantic model is the source of truth. `contracts/telemetry.v1.schema.json` is generated from it
(`predmaint contract`), and the Spark job builds its schema and validation rules from the same
constants, so producer, contract file and stream processing can't drift apart (a test checks it).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = 1
TOPIC_TELEMETRY = "machine.telemetry"
TOPIC_ALERTS = "maintenance.alerts"

# Physically plausible ranges. Anything outside is quarantined, not silently clipped.
RANGES: dict[str, tuple[float, float]] = {
    "air_temperature_k": (270.0, 340.0),
    "process_temperature_k": (270.0, 360.0),
    "rotational_speed_rpm": (0.0, 4000.0),
    "torque_nm": (0.0, 150.0),
    "tool_wear_min": (0.0, 400.0),
}
STATUSES = ("running", "failure", "maintenance")


class Telemetry(BaseModel):
    """One production cycle of one machine."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = SCHEMA_VERSION
    event_id: str = Field(min_length=8, max_length=64, description="Unique per event; duplicates are dropped")
    machine_id: str = Field(pattern=r"^M-\d{2,4}$")
    machine_type: Literal["L", "M", "H"] = Field(description="Product quality variant: low, medium, high")
    event_time: datetime = Field(description="When the cycle ended, UTC")
    cycle: int = Field(ge=0)
    air_temperature_k: float = Field(ge=RANGES["air_temperature_k"][0], le=RANGES["air_temperature_k"][1])
    process_temperature_k: float = Field(ge=RANGES["process_temperature_k"][0], le=RANGES["process_temperature_k"][1])
    rotational_speed_rpm: float = Field(ge=RANGES["rotational_speed_rpm"][0], le=RANGES["rotational_speed_rpm"][1])
    torque_nm: float = Field(ge=RANGES["torque_nm"][0], le=RANGES["torque_nm"][1])
    tool_wear_min: float = Field(ge=RANGES["tool_wear_min"][0], le=RANGES["tool_wear_min"][1])
    status: Literal["running", "failure", "maintenance"]
    failure_mode: Literal["TWF", "HDF", "PWF", "OSF", "RNF"] | None = None

    @model_validator(mode="after")
    def _failure_mode_only_on_failure(self) -> Telemetry:
        if (self.status == "failure") != (self.failure_mode is not None):
            raise ValueError("failure_mode is required when status is 'failure' and forbidden otherwise")
        return self


def json_schema() -> dict:
    schema = Telemetry.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "https://github.com/Med-Dev-99/Predictive_maintenance/contracts/telemetry.v1.schema.json"
    schema["title"] = "machine.telemetry v1"
    return schema


def write_json_schema(path: Path) -> None:
    path.write_text(json.dumps(json_schema(), indent=2) + "\n")
