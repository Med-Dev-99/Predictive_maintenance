import pytest

from predmaint import physics
from predmaint.physics import Conditions


def healthy(**overrides) -> Conditions:
    values = dict(
        machine_type="L",
        air_temperature_k=300.0,
        process_temperature_k=310.0,
        rotational_speed_rpm=1500.0,
        torque_nm=40.0,
        tool_wear_min=50.0,
    )
    values.update(overrides)
    return Conditions(**values)


def test_power_matches_definition():
    assert physics.power_w(40.0, 1500.0) == pytest.approx(6283.2, abs=0.1)


def test_healthy_conditions_do_not_fail():
    assert physics.deterministic_failure(healthy(), tool_failure_wear=220) is None


@pytest.mark.parametrize(
    ("overrides", "mode"),
    [
        ({"tool_wear_min": 221}, "TWF"),
        ({"process_temperature_k": 308.5, "rotational_speed_rpm": 1370}, "HDF"),
        ({"torque_nm": 10.0, "rotational_speed_rpm": 2000}, "PWF"),  # 2094 W: below 3500 W
        ({"torque_nm": 70.0, "rotational_speed_rpm": 1400}, "PWF"),  # 10262 W: above 9000 W
        ({"torque_nm": 60.0, "rotational_speed_rpm": 1381, "tool_wear_min": 190}, "OSF"),  # 11400 > 11000 (L)
    ],
)
def test_each_rule_triggers_its_failure_mode(overrides, mode):
    assert physics.deterministic_failure(healthy(**overrides), tool_failure_wear=220) == mode


def test_hdf_needs_both_low_difference_and_low_speed():
    assert physics.deterministic_failure(healthy(process_temperature_k=308.5, rotational_speed_rpm=1400), 220) is None


def test_overstrain_limit_depends_on_quality_variant():
    strained = dict(torque_nm=60.0, rotational_speed_rpm=1381, tool_wear_min=190)  # 11,400 min*Nm
    assert physics.deterministic_failure(healthy(machine_type="L", **strained), 220) == "OSF"
    assert physics.deterministic_failure(healthy(machine_type="M", **strained), 220) is None
    assert physics.deterministic_failure(healthy(machine_type="H", **strained), 220) is None


def test_margins_reach_zero_when_rule_triggers():
    m = physics.margins(healthy(torque_nm=60.0, rotational_speed_rpm=1381, tool_wear_min=190))
    assert m["OSF"] == 0.0
    assert all(v > 0 for k, v in m.items() if k != "OSF")


def test_explain_names_the_closest_rule_with_numbers():
    mode, reason = physics.explain(healthy(torque_nm=58.0, rotational_speed_rpm=1250, tool_wear_min=180))  # 10,440 of 11,000
    assert mode == "OSF"
    assert "10,440" in reason and "11,000" in reason
