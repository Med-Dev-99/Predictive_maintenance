import json
import random
from collections import Counter
from datetime import datetime, timezone
from itertools import pairwise
from statistics import correlation, mean

from predmaint.contract import Telemetry
from predmaint.simulator import FaultInjector, build_fleet, simulate_history

START = datetime(2026, 11, 1, tzinfo=timezone.utc)


def history(machines=20, cycles=1500, seed=3):
    return list(simulate_history(build_fleet(machines, seed), cycles, START))


def test_every_event_satisfies_the_contract():
    for event in history(machines=5, cycles=600):
        Telemetry.model_validate(event)


def test_fleet_is_deterministic_for_a_seed():
    a = history(machines=3, cycles=200, seed=11)
    b = history(machines=3, cycles=200, seed=11)
    assert a == b


def test_running_statistics_follow_the_ai4i_dataset():
    running = [e for e in history() if e["status"] == "running"]
    air = [e["air_temperature_k"] for e in running]
    diff = [e["process_temperature_k"] - e["air_temperature_k"] for e in running]
    torque = [e["torque_nm"] for e in running]
    speed = [e["rotational_speed_rpm"] for e in running]
    assert abs(mean(air) - 300) < 1.0
    assert abs(mean(diff) - 10) < 0.6
    assert 36 < mean(torque) < 46
    assert correlation(torque, speed) < -0.8  # speed follows torque as in the dataset


def test_all_failure_modes_occur_and_machines_get_repaired():
    events = history()
    modes = Counter(e["failure_mode"] for e in events if e["status"] == "failure")
    assert {"TWF", "HDF", "PWF", "OSF"} <= set(modes)
    by_machine = {}
    for e in events:
        by_machine.setdefault(e["machine_id"], []).append(e)
    for series in by_machine.values():
        for before, after in pairwise(series):
            assert after["cycle"] == before["cycle"] + 1
            if before["status"] == "failure":
                assert after["status"] == "maintenance"  # every failure is followed by a repair


def test_tool_wear_resets_after_repair():
    for e_prev, e in pairwise(history(machines=1, cycles=800)):
        if e_prev["status"] == "maintenance" and e["status"] == "running":
            assert e["tool_wear_min"] <= 5


def test_fault_injector_produces_duplicates_late_and_malformed_events():
    faults = FaultInjector(random.Random(1), duplicate_rate=0.2, late_rate=0.2, malformed_rate=0.1)
    planned = [faults.plan(e, now=0.0) for e in history(machines=2, cycles=200)]
    assert faults.stats["duplicate"] > 0 and faults.stats["late"] > 0 and faults.stats["malformed"] > 0
    assert any(len(p) == 2 for p in planned)
    assert any(at > 0 for p in planned for at, _ in p)
    broken = 0
    for p in planned:
        for _, payload in p:
            try:
                Telemetry.model_validate(json.loads(payload))
            except Exception:
                broken += 1
    assert broken == faults.stats["malformed"]
