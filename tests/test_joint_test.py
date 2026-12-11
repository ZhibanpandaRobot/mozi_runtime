"""Joint direction test (web panel 05): neutral-only single-joint offset, verdict recording, safety aborts."""
import pytest

from mozi.constants import (
    JOINT_TEST, JOINT_TEST_HOLD_S, JOINT_TEST_RAMP_S, MOTOR_SIGN, MOTOR_TO_ID, NEUTRAL_POSE, NEUTRAL_RAMP_S,
)
from test_runtime import ready_runtime, finish_ramp


def fresh(runtime, clock, dt):
    """Advance time with fresh synthetic feedback / IMU (no hardware is driven)."""
    clock.now += dt
    runtime.received_at = runtime.imu_received_at = clock.now


def neutral_runtime():
    runtime, clock = ready_runtime((0, -1, 0))
    finish_ramp(runtime, clock)
    runtime.tick()
    assert runtime.mode == "neutral"
    return runtime, clock


def test_every_motor_has_a_bounded_test_motion():
    assert set(JOINT_TEST) == set(MOTOR_TO_ID)
    assert all(0 < abs(offset) <= 0.45 and text for offset, text in JOINT_TEST.values())


def test_start_requires_finished_neutral_ramp():
    runtime, clock = ready_runtime()
    with pytest.raises(ValueError):
        runtime.joint_test("start", "left_knee")          # disarmed
    runtime.set_mode("neutral")
    with pytest.raises(ValueError):
        runtime.joint_test("start", "left_knee")          # still ramping
    with pytest.raises(ValueError):
        runtime.joint_test("start", "not_a_joint")


def test_offset_ramps_in_holds_and_returns_on_one_joint_only():
    runtime, clock = neutral_runtime()
    name = "right_knee"; offset = JOINT_TEST[name][0]
    runtime.joint_test("start", name)
    with pytest.raises(ValueError):
        runtime.joint_test("start", "left_knee")          # one joint at a time
    fresh(runtime, clock, JOINT_TEST_RAMP_S / 2); runtime.tick()
    assert runtime.targets[name] == pytest.approx(NEUTRAL_POSE[name] + offset / 2, abs=1e-6)
    fresh(runtime, clock, JOINT_TEST_RAMP_S); runtime.tick()
    assert runtime.targets[name] == pytest.approx(NEUTRAL_POSE[name] + offset)
    others = {n: v for n, v in runtime.targets.items() if n != name and n != "head"}
    assert others == pytest.approx({n: NEUTRAL_POSE[n] for n in others})
    fresh(runtime, clock, JOINT_TEST_HOLD_S + JOINT_TEST_RAMP_S + 0.01); runtime.tick()
    assert runtime.joint_test_active is None
    fresh(runtime, clock, 0.02); runtime.tick()
    assert runtime.targets[name] == pytest.approx(NEUTRAL_POSE[name])
    assert "measured_delta_rad" in runtime.joint_test_results[name]


def test_mode_change_and_disarm_abort_the_test():
    runtime, clock = neutral_runtime()
    runtime.joint_test("start", "left_hip_roll")
    runtime.set_mode("hold")
    assert runtime.joint_test_active is None
    runtime.set_mode("disarmed")
    finish_ramp(runtime, clock); runtime.tick()
    runtime.joint_test("start", "left_hip_roll")
    runtime.set_mode("disarmed")
    assert runtime.joint_test_active is None


def test_verdict_suggests_the_flipped_sign_for_reversed_joints():
    runtime, _ = neutral_runtime()
    status = runtime.joint_test("result", "left_knee", matches=False)
    status = runtime.joint_test("result", "right_knee", matches=True)
    assert status["suggested_signs"]["left_knee"] == -MOTOR_SIGN["left_knee"]
    assert status["suggested_signs"]["right_knee"] == MOTOR_SIGN["right_knee"]
    assert status["motor_signs_python"] == MOTOR_SIGN
    assert [row["id"] for row in status["joints"]] == list(MOTOR_TO_ID.values())
    with pytest.raises(ValueError):
        runtime.joint_test("result", "left_knee", matches="yes")
    assert runtime.joint_test("clear")["suggested_signs"] == MOTOR_SIGN
    assert runtime.status()["joint_test"] is None
