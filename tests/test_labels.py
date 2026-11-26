import pandas as pd

from predmaint.labels import label


def series(machine: str, statuses: list[str], modes: dict[int, str] | None = None) -> list[dict]:
    modes = modes or {}
    return [
        {
            "event_id": f"{machine}-{i}",
            "machine_id": machine,
            "cycle": i,
            "status": s,
            "failure_mode": modes.get(i),
            "event_time": pd.Timestamp("2026-11-01", tz="UTC") + pd.Timedelta(seconds=i),
        }
        for i, s in enumerate(statuses, start=1)
    ]


def test_cycles_within_horizon_before_failure_are_positive():
    statuses = ["running"] * 15 + ["failure"] + ["maintenance"] * 3 + ["running"] * 20
    df = pd.DataFrame(series("M-01", statuses, {16: "HDF"}))
    out = label(df, horizon=10).set_index("cycle")
    assert out.loc[6:15, "label"].eq(1).all()  # 1..10 cycles before the failure
    assert out.loc[1:5, "label"].eq(0).all()
    assert out.loc[6, "run_failure_mode"] == "HDF"
    assert 16 not in out.index  # failure and maintenance rows are not training rows


def test_failure_after_repair_never_labels_the_previous_tool():
    statuses = ["running"] * 5 + ["maintenance"] * 2 + ["running"] * 3 + ["failure"] + ["running"] * 12
    out = label(pd.DataFrame(series("M-02", statuses, {11: "TWF"})), horizon=10).set_index("cycle")
    assert out.loc[1:5, "label"].eq(0).all()  # different run: planned tool change in between
    assert out.loc[8:10, "label"].eq(1).all()


def test_open_runs_at_the_end_are_censored():
    out = label(pd.DataFrame(series("M-03", ["running"] * 30)), horizon=10)
    assert out["cycle"].max() == 20  # the last 10 cycles have no known future yet
    assert out["label"].eq(0).all()
