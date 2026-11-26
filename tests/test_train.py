from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from predmaint import features as feat
from predmaint.scoring import FailureRiskModel
from predmaint.simulator import build_fleet, simulate_history
from predmaint.train import _fit, best_threshold, evaluate, load_ai4i, training_frame

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    telemetry = pd.DataFrame(simulate_history(build_fleet(12, 5), 1500, datetime(2026, 11, 1, tzinfo=timezone.utc)))
    return training_frame(telemetry)


def test_training_frame_has_features_and_rare_positive_labels(frame):
    assert set(feat.ALL_FEATURES) <= set(frame.columns)
    positive_rate = frame["label"].mean()
    assert 0.005 < positive_rate < 0.2
    assert frame["event_time"].is_monotonic_increasing


def test_model_trained_on_fleet_history_beats_chance(frame):
    cut = frame["event_time"].quantile(0.75)
    train, test = frame[frame["event_time"] <= cut], frame[frame["event_time"] > cut]
    booster = _fit(train[feat.ALL_FEATURES], train["label"].to_numpy(), rounds=150)
    model = FailureRiskModel(booster.model_to_string(), feat.ALL_FEATURES, 0.5, "failure_within_10_cycles")
    result = evaluate(test["label"].to_numpy(), model.predict(None, test))
    base_rate = test["label"].mean()
    assert result.pr_auc > 3 * base_rate  # far above the no-skill line


def test_wrapper_survives_pickling(frame):
    import pickle

    booster = _fit(frame[feat.ALL_FEATURES], frame["label"].to_numpy(), rounds=20)
    model = FailureRiskModel(booster.model_to_string(), feat.ALL_FEATURES, 0.4, "t")
    model.predict(None, frame.head(5))  # builds the booster cache
    clone = pickle.loads(pickle.dumps(model))
    np.testing.assert_allclose(clone.predict(None, frame.head(5)), model.predict(None, frame.head(5)))


def test_baseline_dataset_loads_with_expected_columns():
    df = load_ai4i(ROOT / "data" / "ai4i2020.csv")
    assert len(df) == 10_000
    assert df["target"].sum() == 339


def test_best_threshold_maximises_f1():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.6, 0.7, 0.9])
    threshold, precision, recall = best_threshold(y, p)
    assert threshold == pytest.approx(0.7) and precision == 1.0 and recall == 1.0
