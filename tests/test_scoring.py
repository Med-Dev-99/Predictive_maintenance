from datetime import datetime, timezone

import numpy as np
import pandas as pd

from predmaint.scoring import AlertPolicy, Scorer

T0 = pd.Timestamp("2026-11-01", tz="UTC")


class FixedRisk:
    """Stand-in model: risk read from a schedule keyed by cycle."""

    def __init__(self, risk_by_cycle: dict[int, float]):
        self.risk_by_cycle = risk_by_cycle
        self.cycles: list[int] = []

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.array([self.risk_by_cycle.get(c, 0.05) for c in self.cycles[: len(frame)]])


def reading(cycle: int, status: str = "running", mode: str | None = None, machine: str = "M-01") -> dict:
    return {
        "event_id": f"{machine}-{cycle}",
        "machine_id": machine,
        "machine_type": "L",
        "event_time": T0 + pd.Timedelta(seconds=cycle),
        "cycle": cycle,
        "air_temperature_k": 300.0,
        "process_temperature_k": 309.0,
        "rotational_speed_rpm": 1400.0,
        "torque_nm": 55.0,
        "tool_wear_min": 150.0,
        "status": status,
        "failure_mode": mode,
    }


def scorer_for(rows: list[dict], risk: dict[int, float]) -> tuple[Scorer, FixedRisk]:
    model = FixedRisk(risk)
    model.cycles = [r["cycle"] for r in sorted(rows, key=lambda r: r["cycle"]) if r["status"] == "running"]
    return Scorer(model, "7", AlertPolicy(threshold=0.5, consecutive=2, cooldown_cycles=20)), model


def test_alert_then_failure_in_the_same_batch_is_confirmed_with_lead_time():
    rows = [reading(c) for c in range(1, 9)] + [reading(9, "failure", "OSF")]
    scorer, _ = scorer_for(rows, {4: 0.7, 5: 0.8, 6: 0.9, 7: 0.9, 8: 0.95})
    result = scorer.score(pd.DataFrame(rows), now=datetime(2026, 11, 1, tzinfo=timezone.utc))
    assert len(result.alerts) == 1  # one degradation, one alert
    alert = result.alerts[0]
    assert alert["cycle"] == 5 and alert["predicted_mode"] in {"OSF", "HDF", "PWF", "TWF"}
    assert result.failures[0]["caught"] is True and result.failures[0]["lead_cycles"] == 4
    assert result.alert_updates[0]["status"] == "confirmed"


def test_single_spike_does_not_alert():
    rows = [reading(c) for c in range(1, 6)]
    scorer, _ = scorer_for(rows, {3: 0.99})
    assert scorer.score(pd.DataFrame(rows)).alerts == []


def test_failure_without_alert_is_recorded_as_missed():
    rows = [reading(c) for c in range(1, 5)] + [reading(5, "failure", "RNF")]
    scorer, _ = scorer_for(rows, {})
    result = scorer.score(pd.DataFrame(rows))
    assert result.failures == [
        {
            "machine_id": "M-01",
            "cycle": 5,
            "event_time": T0 + pd.Timedelta(seconds=5),
            "failure_mode": "RNF",
            "alert_id": None,
            "lead_cycles": None,
            "caught": False,
        }
    ]


def test_planned_maintenance_after_alert_preempts_it():
    rows = [reading(c) for c in range(1, 6)] + [reading(6, "maintenance")]
    scorer, _ = scorer_for(rows, {2: 0.9, 3: 0.9})
    result = scorer.score(pd.DataFrame(rows))
    assert result.alert_updates[0]["status"] == "preempted"


def test_alert_without_failure_expires_as_false_alarm():
    rows = [reading(c) for c in range(1, 50)]
    scorer, _ = scorer_for(rows, {2: 0.9, 3: 0.9})
    result = scorer.score(pd.DataFrame(rows))
    assert [u["status"] for u in result.alert_updates] == ["false_alarm"]  # alert at cycle 3, nothing by cycle 44


def test_late_events_are_kept_but_not_scored():
    scorer, model = scorer_for([reading(c) for c in range(1, 4)], {})
    scorer.score(pd.DataFrame([reading(c) for c in range(1, 4)]))
    model.cycles = []
    late = scorer.score(pd.DataFrame([reading(2)])).predictions
    assert bool(late.iloc[0]["late"]) is True and late.iloc[0]["risk"] is None
