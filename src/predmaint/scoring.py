"""Live scoring: features -> model -> alerts, and grading of every alert against what happened.

Pure Python on pandas micro-batches, so it is unit-tested without Spark; the streaming job only
moves data in and out (see spark/stream.py).

* `FailureRiskModel` is the MLflow pyfunc wrapper shared by every model version.
* `AlertPolicy` turns risk into alerts: risk above the model's threshold for 2 consecutive cycles,
  then a cool-down so one degradation raises one alert, not twenty.
* `Scorer` keeps per-machine state across micro-batches, and closes the loop: when a failure
  arrives it confirms the open alert (with the warning lead time) or records a missed failure.
  An alert with no failure within `expiry_cycles` is a false alarm. Planned maintenance before
  either outcome "preempts" the alert: whether the part would have failed is unknowable, so it
  counts as neither a hit nor a false alarm.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from predmaint import features as feat
from predmaint import physics

try:  # mlflow is only needed where models are trained or loaded
    import mlflow.pyfunc

    _PythonModel = mlflow.pyfunc.PythonModel
except ImportError:  # pragma: no cover
    _PythonModel = object


class FailureRiskModel(_PythonModel):  # type: ignore[misc,valid-type]
    """LightGBM booster + the feature list and alert threshold it was trained with."""

    def __init__(self, booster_text: str, feature_names: list[str], threshold: float, target: str):
        self.booster_text = booster_text
        self.feature_names = feature_names
        self.threshold = threshold
        self.target = target
        self._booster = None

    def _model(self):
        if self._booster is None:
            import lightgbm

            self._booster = lightgbm.Booster(model_str=self.booster_text)
        return self._booster

    def predict(self, context, model_input: pd.DataFrame, params=None) -> np.ndarray:
        return self._model().predict(model_input[self.feature_names].to_numpy(dtype=np.float64))

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_booster"] = None
        return state


@dataclass
class AlertPolicy:
    threshold: float
    consecutive: int = 2
    cooldown_cycles: int = 20
    expiry_cycles: int = 40


@dataclass
class _MachineState:
    last_cycle: int = -1
    streak: int = 0
    last_alert_cycle: int = -(10**9)
    open_alert: dict | None = None


@dataclass
class ScoreResult:
    predictions: pd.DataFrame
    alerts: list[dict] = field(default_factory=list)
    alert_updates: list[dict] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)


class Scorer:
    def __init__(self, model, model_version: str, policy: AlertPolicy):
        self.model = model
        self.model_version = model_version
        self.policy = policy
        self.trends = feat.TrendState()
        self.machines: dict[str, _MachineState] = {}

    def swap_model(self, model, model_version: str, threshold: float) -> None:
        """Hot-swap the champion without losing per-machine state."""
        self.model, self.model_version = model, model_version
        self.policy = AlertPolicy(threshold, self.policy.consecutive, self.policy.cooldown_cycles, self.policy.expiry_cycles)

    def score(self, batch: pd.DataFrame, now: datetime | None = None) -> ScoreResult:
        """Score one micro-batch. Rows are handled in cycle order per machine, in two passes:
        features first (one vectorised model call for the whole batch), then the alert and
        failure logic in event order, so a failure later in the same batch sees earlier alerts."""
        now = now or datetime.now(timezone.utc)
        if batch.empty:
            return ScoreResult(pd.DataFrame())
        batch = batch.sort_values(["machine_id", "cycle"]).reset_index(drop=True)
        instant = feat.instant_features(batch)

        # Pass 1: lateness and trend features (trend windows reset at every non-running cycle).
        rows = []
        for i, r in enumerate(batch.itertuples(index=False)):
            m = self.machines.setdefault(r.machine_id, _MachineState())
            late = r.cycle <= m.last_cycle
            row = {"r": r, "late": bool(late), "features": None, "risk": None}
            rows.append(row)
            if late:  # stored, but never fed into the trend windows or the alert logic
                continue
            m.last_cycle = int(r.cycle)
            if r.status == "running":
                values = instant.iloc[i].to_dict()
                values.update(self.trends.update(r.machine_id, r.status, values))
                row["features"] = values
            else:
                self.trends.update(r.machine_id, r.status, {})

        scored = [row for row in rows if row["features"] is not None]
        if scored and self.model is not None:
            matrix = pd.DataFrame([row["features"] for row in scored], columns=feat.ALL_FEATURES)
            for row, risk in zip(scored, np.asarray(self.model.predict(matrix), dtype=np.float64), strict=True):
                row["risk"] = float(risk)

        # Pass 2: alerts, failures and maintenance, in event order.
        alerts, updates, failures = [], [], []
        for row in rows:
            r = row["r"]
            if row["late"]:
                continue
            m = self.machines[r.machine_id]
            if r.status == "running":
                if m.open_alert and r.cycle - m.open_alert["cycle"] > self.policy.expiry_cycles:
                    updates.append({**m.open_alert, "status": "false_alarm"})  # nothing happened
                    m.open_alert = None
                if row["risk"] is not None:
                    alert = self._maybe_alert(r, row, now)
                    if alert:
                        alerts.append(alert)
                continue
            if r.status == "failure":
                failures.append(self._close_on_failure(r, m, updates))
            elif m.open_alert:  # planned maintenance came first: outcome unknowable
                updates.append({**m.open_alert, "status": "preempted"})
                m.open_alert = None
            m.streak = 0
            m.last_alert_cycle = -(10**9)

        predictions = pd.DataFrame(
            [
                {
                    "event_id": row["r"].event_id,
                    "machine_id": row["r"].machine_id,
                    "cycle": int(row["r"].cycle),
                    "event_time": row["r"].event_time,
                    "status": row["r"].status,
                    "late": row["late"],
                    "risk": row["risk"],
                    "power_w": (row["features"] or {}).get("power_w"),
                    "strain_ratio": (row["features"] or {}).get("strain_ratio"),
                    "model_version": self.model_version if row["risk"] is not None else None,
                    "scored_at": now,
                }
                for row in rows
            ]
        )
        return ScoreResult(predictions, alerts, updates, failures)

    def _maybe_alert(self, r, row: dict, now: datetime) -> dict | None:
        m = self.machines[r.machine_id]
        m.streak = m.streak + 1 if row["risk"] >= self.policy.threshold else 0
        if m.streak < self.policy.consecutive or r.cycle - m.last_alert_cycle < self.policy.cooldown_cycles:
            return None
        if m.open_alert:  # still the same degradation: one alert per run
            return None
        f = row["features"]
        machine_type = "L" if f["type_l"] else "M" if f["type_m"] else "H"
        conditions = physics.Conditions(
            machine_type,  # type: ignore[arg-type]
            f["air_temperature_k"],
            f["process_temperature_k"],
            f["rotational_speed_rpm"],
            f["torque_nm"],
            f["tool_wear_min"],
        )
        mode, reason = physics.explain(conditions)
        m.last_alert_cycle = int(r.cycle)
        alert = {
            "alert_id": uuid.uuid4().hex,
            "machine_id": r.machine_id,
            "machine_type": machine_type,
            "cycle": int(r.cycle),
            "event_time": r.event_time,
            "raised_at": now,
            "risk": round(row["risk"], 4),
            "predicted_mode": mode,
            "reason": reason,
            "model_version": self.model_version,
            "status": "open",
        }
        m.open_alert = alert
        return alert

    def _close_on_failure(self, r, m: _MachineState, updates: list[dict]) -> dict:
        failure = {
            "machine_id": r.machine_id,
            "cycle": int(r.cycle),
            "event_time": r.event_time,
            "failure_mode": r.failure_mode,
            "alert_id": None,
            "lead_cycles": None,
            "caught": False,
        }
        if m.open_alert:
            lead = int(r.cycle) - m.open_alert["cycle"]
            updates.append({**m.open_alert, "status": "confirmed", "failure_cycle": int(r.cycle), "lead_cycles": lead})
            failure.update(alert_id=m.open_alert["alert_id"], lead_cycles=lead, caught=True)
            m.open_alert = None
        return failure
