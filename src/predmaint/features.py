"""Features shared by training (batch, pandas) and live scoring (incremental, per machine).

Training/serving skew is the classic way a model that scores well offline fails in production, so
both paths go through the same functions:

* `instant_features` derives physics features from one reading (power, strain, distance to each
  failure rule), vectorised over a DataFrame;
* trends (slope and mean over the last `WINDOW` running cycles of the same tool run) are computed
  in batch by `add_trend_features` and incrementally by `TrendState`. A test proves they are equal.

A run ends at every failure or maintenance cycle: trends never mix two tools or a repair.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from predmaint import physics

WINDOW = 10
HORIZON_CYCLES = 10  # the model answers: will this machine fail within the next 10 cycles?

BASE_COLUMNS = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
INSTANT_FEATURES = [
    "type_l",
    "type_m",
    "type_h",
    *BASE_COLUMNS,
    "temp_diff_k",
    "power_w",
    "strain_ratio",
    "margin_hdf",
    "margin_pwf",
    "margin_osf",
    "margin_twf",
]
TREND_SOURCES = ["temp_diff_k", "torque_nm", "power_w", "strain_ratio"]
TREND_FEATURES = [f"{c}_slope" for c in TREND_SOURCES] + [f"{c}_mean" for c in TREND_SOURCES]
ALL_FEATURES = INSTANT_FEATURES + TREND_FEATURES


def instant_features(df: pd.DataFrame) -> pd.DataFrame:
    """Physics features for each row. Expects BASE_COLUMNS and `machine_type`."""
    out = pd.DataFrame(index=df.index)
    machine_type = df["machine_type"].astype(str)
    for t in ("L", "M", "H"):
        out[f"type_{t.lower()}"] = (machine_type == t).astype(np.float64)
    for c in BASE_COLUMNS:
        out[c] = df[c].astype(np.float64)
    out["temp_diff_k"] = out["process_temperature_k"] - out["air_temperature_k"]
    out["power_w"] = out["torque_nm"] * out["rotational_speed_rpm"] * 2.0 * np.pi / 60.0
    limit = machine_type.map(physics.OSF_STRAIN_LIMIT).astype(np.float64)
    out["strain_ratio"] = out["tool_wear_min"] * out["torque_nm"] / limit

    heat = np.maximum(
        (out["temp_diff_k"] - physics.HDF_MIN_TEMP_DIFF_K) / physics.TEMP_DIFF_MEAN_K,
        (out["rotational_speed_rpm"] - physics.HDF_MAX_SPEED_RPM) / physics.HDF_MAX_SPEED_RPM,
    )
    power_low = (out["power_w"] - physics.PWF_MIN_POWER_W) / physics.PWF_MIN_POWER_W
    power_high = (physics.PWF_MAX_POWER_W - out["power_w"]) / physics.PWF_MAX_POWER_W
    out["margin_hdf"] = np.maximum(heat, 0.0)
    out["margin_pwf"] = np.maximum(np.minimum(power_low, power_high), 0.0)
    out["margin_osf"] = np.maximum(1.0 - out["strain_ratio"], 0.0)
    out["margin_twf"] = np.maximum((physics.TWF_WEAR_WINDOW_MIN[0] - out["tool_wear_min"]) / physics.TWF_WEAR_WINDOW_MIN[0], 0.0)
    return out[INSTANT_FEATURES]


def _sum_t(n: np.ndarray) -> np.ndarray:
    return n * (n - 1) / 2.0


def _sum_t2(n: np.ndarray) -> np.ndarray:
    return (n - 1) * n * (2 * n - 1) / 6.0


def _slope(n: np.ndarray, sum_y: np.ndarray, sum_ty: np.ndarray) -> np.ndarray:
    """Least-squares slope of y against t = 0..n-1, from running sums."""
    denominator = n * _sum_t2(n) - _sum_t(n) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (n * sum_ty - _sum_t(n) * sum_y) / denominator
    return np.where(n >= 2, slope, 0.0)


def run_ids(df: pd.DataFrame) -> pd.Series:
    """Tool-run number per machine: increases after every non-running cycle. Expects sorted rows."""
    not_running = (df["status"] != "running").astype(int)
    before = not_running.groupby(df["machine_id"]).cumsum() - not_running
    return before


def add_trend_features(df: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Trend features over the last WINDOW running cycles of the same run, for every row.

    `df` must be sorted by machine_id, cycle and contain `status`; `features` comes from
    `instant_features(df)`. Non-running rows get zeros (they are never scored).
    """
    running = df["status"] == "running"
    group = [df["machine_id"], run_ids(df)]
    out = features.copy()
    for c in TREND_SOURCES:
        y = features[c].where(running, 0.0)
        flag = running.astype(np.float64)
        n = flag.groupby(group).transform(lambda s: s.rolling(WINDOW, min_periods=1).sum())
        sum_y = y.groupby(group).transform(lambda s: s.rolling(WINDOW, min_periods=1).sum())
        # t restarts at 0 for each window: use the position inside the group as a global index.
        idx = flag.groupby(group).cumsum() - 1
        sum_iy = (idx * y).groupby(group).transform(lambda s: s.rolling(WINDOW, min_periods=1).sum())
        start = idx - n + 1
        sum_ty = sum_iy - start * sum_y
        out[f"{c}_slope"] = np.where(running, _slope(n.to_numpy(), sum_y.to_numpy(), sum_ty.to_numpy()), 0.0)
        out[f"{c}_mean"] = np.where(running, (sum_y / n.where(n > 0, 1)).to_numpy(), 0.0)
    return out[ALL_FEATURES]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """All features for a batch of readings sorted by machine_id, cycle."""
    return add_trend_features(df, instant_features(df))


class TrendState:
    """Per-machine rolling windows for live scoring; identical to `add_trend_features`."""

    def __init__(self) -> None:
        self._windows: dict[str, dict[str, deque[float]]] = {}

    def reset(self, machine_id: str) -> None:
        self._windows.pop(machine_id, None)

    def update(self, machine_id: str, status: str, instant: dict[str, float]) -> dict[str, float]:
        """Feed one reading (in cycle order) and return its trend features."""
        if status != "running":
            self.reset(machine_id)
            return {name: 0.0 for name in TREND_FEATURES}
        windows = self._windows.setdefault(machine_id, {c: deque(maxlen=WINDOW) for c in TREND_SOURCES})
        out: dict[str, float] = {}
        for c in TREND_SOURCES:
            w = windows[c]
            w.append(float(instant[c]))
            n = np.array([float(len(w))])
            values = np.fromiter(w, dtype=np.float64)
            sum_y = np.array([values.sum()])
            sum_ty = np.array([(np.arange(len(values)) * values).sum()])
            out[f"{c}_slope"] = float(_slope(n, sum_y, sum_ty)[0])
            out[f"{c}_mean"] = float(sum_y[0] / n[0])
        return out
