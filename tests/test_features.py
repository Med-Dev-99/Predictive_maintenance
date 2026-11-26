from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from predmaint import features as feat
from predmaint.simulator import build_fleet, simulate_history

START = datetime(2026, 11, 1, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def telemetry() -> pd.DataFrame:
    df = pd.DataFrame(simulate_history(build_fleet(4, 9), 400, START))
    return df.sort_values(["machine_id", "cycle"]).reset_index(drop=True)


def test_instant_features_physics(telemetry):
    f = feat.instant_features(telemetry)
    assert list(f.columns) == feat.INSTANT_FEATURES
    row = telemetry.iloc[0]
    expected_power = row.torque_nm * row.rotational_speed_rpm * 2 * np.pi / 60
    assert f.iloc[0].power_w == pytest.approx(expected_power)
    assert f[["type_l", "type_m", "type_h"]].sum(axis=1).eq(1).all()


def test_batch_trends_equal_streaming_trends(telemetry):
    """No training/serving skew: the incremental state reproduces the batch computation."""
    batch = feat.build_features(telemetry)
    instant = feat.instant_features(telemetry)
    state = feat.TrendState()
    for i, r in enumerate(telemetry.itertuples(index=False)):
        values = instant.iloc[i].to_dict()
        streamed = state.update(r.machine_id, r.status, values)
        for name in feat.TREND_FEATURES:
            assert streamed[name] == pytest.approx(batch.iloc[i][name], rel=1e-9, abs=1e-9), (i, name)


def test_trend_detects_a_rising_signal():
    state = feat.TrendState()
    out = {}
    for t in range(feat.WINDOW):
        values = {"temp_diff_k": 10 - 0.2 * t, "torque_nm": 40 + t, "power_w": 6000.0, "strain_ratio": 0.5}
        out = state.update("M-01", "running", values)
    assert out["torque_nm_slope"] == pytest.approx(1.0)
    assert out["temp_diff_k_slope"] == pytest.approx(-0.2)
    assert out["power_w_slope"] == pytest.approx(0.0)


def test_trends_reset_after_maintenance():
    state = feat.TrendState()
    for t in range(5):
        state.update("M-01", "running", {"temp_diff_k": t, "torque_nm": t, "power_w": t, "strain_ratio": t})
    state.update("M-01", "maintenance", {})
    first = state.update("M-01", "running", {"temp_diff_k": 9, "torque_nm": 9, "power_w": 9, "strain_ratio": 9})
    assert first["torque_nm_slope"] == 0.0 and first["torque_nm_mean"] == 9
