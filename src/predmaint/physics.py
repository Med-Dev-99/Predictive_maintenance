"""Failure physics of the AI4I 2020 milling process.

The AI4I 2020 Predictive Maintenance dataset (UCI, CC BY 4.0) was generated from a small set of
documented rules. They are the single source of truth here: the fleet simulator uses them to decide
when a machine fails, training uses them to label data, and alerts use them to explain *why* a
machine is at risk.

    TWF  tool wear failure        the tool fails at a random wear between 200 and 240 min
    HDF  heat dissipation failure  air/process temperature difference < 8.6 K and speed < 1380 rpm
    PWF  power failure            mechanical power < 3500 W or > 9000 W
    OSF  overstrain failure       tool wear x torque > 11,000 (L) / 12,000 (M) / 13,000 (H) min*Nm
    RNF  random failure           0.1 % chance per process, whatever the conditions
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

MachineType = Literal["L", "M", "H"]
FailureMode = Literal["TWF", "HDF", "PWF", "OSF", "RNF"]

FAILURE_MODES: tuple[FailureMode, ...] = ("TWF", "HDF", "PWF", "OSF", "RNF")
FAILURE_NAMES: dict[str, str] = {
    "TWF": "tool wear failure",
    "HDF": "heat dissipation failure",
    "PWF": "power failure",
    "OSF": "overstrain failure",
    "RNF": "random failure",
}

HDF_MIN_TEMP_DIFF_K = 8.6
HDF_MAX_SPEED_RPM = 1380.0
PWF_MIN_POWER_W = 3500.0
PWF_MAX_POWER_W = 9000.0
OSF_STRAIN_LIMIT: dict[str, float] = {"L": 11_000.0, "M": 12_000.0, "H": 13_000.0}
TOOL_WEAR_PER_CYCLE: dict[str, int] = {"L": 2, "M": 3, "H": 5}
TWF_WEAR_WINDOW_MIN = (200.0, 240.0)
RNF_PROBABILITY = 0.001

# Statistics of the published dataset, used by the simulator (see docs/simulator.md).
AIR_TEMP_MEAN_K, AIR_TEMP_STD_K = 300.0, 2.0
TEMP_DIFF_MEAN_K, TEMP_DIFF_STD_K = 10.0, 1.0
TORQUE_MEAN_NM, TORQUE_STD_NM = 40.0, 10.0
SPEED_INTERCEPT_RPM, SPEED_PER_NM, SPEED_NOISE_RPM = 2168.0, -15.74, 86.8


def power_w(torque_nm: float, speed_rpm: float) -> float:
    """Mechanical power: torque x angular velocity."""
    return torque_nm * speed_rpm * 2.0 * math.pi / 60.0


def strain(tool_wear_min: float, torque_nm: float) -> float:
    """Overstrain indicator used by OSF (min*Nm)."""
    return tool_wear_min * torque_nm


@dataclass(frozen=True)
class Conditions:
    machine_type: MachineType
    air_temperature_k: float
    process_temperature_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float

    @property
    def temp_diff_k(self) -> float:
        return self.process_temperature_k - self.air_temperature_k

    @property
    def power_w(self) -> float:
        return power_w(self.torque_nm, self.rotational_speed_rpm)

    @property
    def strain(self) -> float:
        return strain(self.tool_wear_min, self.torque_nm)


def deterministic_failure(c: Conditions, tool_failure_wear: float) -> FailureMode | None:
    """The first rule-based failure mode these conditions trigger, if any (RNF is drawn separately)."""
    if c.tool_wear_min >= tool_failure_wear:
        return "TWF"
    if c.temp_diff_k < HDF_MIN_TEMP_DIFF_K and c.rotational_speed_rpm < HDF_MAX_SPEED_RPM:
        return "HDF"
    if not PWF_MIN_POWER_W <= c.power_w <= PWF_MAX_POWER_W:
        return "PWF"
    if c.strain > OSF_STRAIN_LIMIT[c.machine_type]:
        return "OSF"
    return None


def margins(c: Conditions) -> dict[str, float]:
    """Distance to each failure rule, normalised to [0, 1+]: 0 means the rule is triggered.

    Used as model features and to explain alerts. Smaller is closer to failure.
    """
    heat = max(
        (c.temp_diff_k - HDF_MIN_TEMP_DIFF_K) / TEMP_DIFF_MEAN_K,
        (c.rotational_speed_rpm - HDF_MAX_SPEED_RPM) / HDF_MAX_SPEED_RPM,
    )
    power_low = (c.power_w - PWF_MIN_POWER_W) / PWF_MIN_POWER_W
    power_high = (PWF_MAX_POWER_W - c.power_w) / PWF_MAX_POWER_W
    overstrain = (OSF_STRAIN_LIMIT[c.machine_type] - c.strain) / OSF_STRAIN_LIMIT[c.machine_type]
    tool_wear = (TWF_WEAR_WINDOW_MIN[0] - c.tool_wear_min) / TWF_WEAR_WINDOW_MIN[0]
    return {
        "HDF": max(heat, 0.0),
        "PWF": max(min(power_low, power_high), 0.0),
        "OSF": max(overstrain, 0.0),
        "TWF": max(tool_wear, 0.0),
    }


def explain(c: Conditions) -> tuple[FailureMode, str]:
    """The failure mode these conditions are closest to, and a one-line reason with the numbers."""
    m = margins(c)
    mode: FailureMode = min(m, key=m.get)  # type: ignore[arg-type]
    if mode == "HDF":
        reason = (
            f"heat dissipation: temperature difference {c.temp_diff_k:.1f} K "
            f"(limit {HDF_MIN_TEMP_DIFF_K} K) at {c.rotational_speed_rpm:.0f} rpm (limit {HDF_MAX_SPEED_RPM:.0f})"
        )
    elif mode == "PWF":
        side = "low" if c.power_w < (PWF_MIN_POWER_W + PWF_MAX_POWER_W) / 2 else "high"
        limit = PWF_MIN_POWER_W if side == "low" else PWF_MAX_POWER_W
        reason = f"power {c.power_w:,.0f} W, {side} limit {limit:,.0f} W"
    elif mode == "OSF":
        limit = OSF_STRAIN_LIMIT[c.machine_type]
        reason = f"overstrain {c.strain:,.0f} of {limit:,.0f} min*Nm ({c.tool_wear_min:.0f} min wear x {c.torque_nm:.1f} Nm)"
    else:
        reason = (
            f"tool wear {c.tool_wear_min:.0f} min, failure window {TWF_WEAR_WINDOW_MIN[0]:.0f}-{TWF_WEAR_WINDOW_MIN[1]:.0f} min"
        )
    return mode, reason
