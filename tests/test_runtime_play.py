"""Bundle playback inside the runtime safety state machine (no hardware)."""

from dataclasses import replace

import numpy as np
import pytest

from mozi import runtime as runtime_module, wire
from mozi.constants import MOTOR_TO_ID, NEUTRAL_POSE, PLAY_FALL_ABORT_S
from mozi.imu import sensor_to_body
from mozi.policy import load_bundle
from policy_fixtures import JOINTS, make_mimic_export, training_reference, training_targets
from test_runtime import finish_ramp, force_body_gravity, ready_runtime
from test_wire import state_packet

NAME = "dance"


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    directory = tmp_path_factory.mktemp("bundle") / NAME
    make_mimic_export(directory, frames=4)
    return load_bundle(directory)


def playing_runtime(bundle):
    runtime, clock = ready_runtime((0, -1, 0))
    runtime.policies = {bundle.name: bundle}
    finish_ramp(runtime, clock)
    return runtime, clock


def sent_mode(runtime):
    return wire.COMMAND.unpack(runtime.bridge.sent[-1][1])[3]


def sent_kp(runtime):
    return wire.COMMAND.unpack(runtime.bridge.sent[-1][1])[5]


def to_running(runtime, clock, bundle):
    runtime.set_mode("play", bundle.name)
    clock.now += bundle.spec.ramp_s + bundle.spec.settle_s
    runtime.received_at = runtime.imu_received_at = clock.now


def test_playback_requires_neutral_known_policy_and_explicit_name(bundle):
    runtime, clock = ready_runtime((0, -1, 0))
    runtime.policies = {bundle.name: bundle}
    with pytest.raises(ValueError, match="Enter neutral first"):
        runtime.set_mode("play", bundle.name)
    finish_ramp(runtime, clock)
    with pytest.raises(ValueError, match="Unknown policy"):
        runtime.set_mode("play", "missing")
    with pytest.raises(ValueError, match="required for play"):
        runtime.set_mode("play")
    with pytest.raises(ValueError, match="only for play"):
        runtime.set_mode("hold", bundle.name)
    runtime.set_mode("walk")
    with pytest.raises(ValueError, match="enter_neutral"):
        runtime.set_mode("play", bundle.name)


def test_playback_reports_policy_attitude_limit(bundle):
    runtime, clock = playing_runtime(bundle)
    # Upright enough for walking (-0.5) but beyond the dance's trained -0.65 limit.
    force_body_gravity(runtime, [0.0, 0.7, -0.6])
    with pytest.raises(ValueError, match="attitude_limit"):
        runtime.set_mode("play", bundle.name)


def test_playback_approach_starts_from_measured_pose(bundle):
    runtime, clock = playing_runtime(bundle)
    measured = list(runtime.feedback.positions)
    ankle = "right_ankle_pitch"
    measured[list(MOTOR_TO_ID).index(ankle)] -= 0.05
    runtime.feedback = replace(runtime.feedback, positions=tuple(measured))
    runtime.set_mode("play", bundle.name)
    runtime.tick()
    assert runtime.targets[ankle] == pytest.approx(measured[list(MOTOR_TO_ID).index(ankle)])


def test_full_playback_lifecycle(bundle):
    runtime, clock = playing_runtime(bundle)
    status = runtime.status()
    assert status["play_ready"] and status["policies"][0]["name"] == NAME
    runtime.set_mode("play", bundle.name)
    assert runtime.mode == "play"
    # Approach: linear ramp from measured neutral positions to the first reference frame.
    clock.now += bundle.spec.ramp_s / 2
    runtime.received_at = runtime.imu_received_at = clock.now
    runtime.tick()
    first = bundle.reference.positions[0]
    for index, name in enumerate(JOINTS):
        assert runtime.targets[name] == pytest.approx((NEUTRAL_POSE[name] + first[index]) / 2, abs=1e-6)
    assert sent_mode(runtime) == wire.ARM and runtime.status()["policy_state"] == "starting"
    # Running: each tick infers once and commits reference + residual targets.
    clock.now += bundle.spec.ramp_s / 2 + bundle.spec.settle_s
    reference = training_reference(bundle.spec.root)
    for step in range(3):
        runtime.received_at = runtime.imu_received_at = clock.now
        observation, _, _ = runtime.player.prepare({
            "gyro_body": sensor_to_body(runtime.fusion.raw_gyro), "gyro_sensor": runtime.fusion.raw_gyro,
            "gravity_body": runtime.fusion.gravity,
            "joint_pos": dict(zip(MOTOR_TO_ID, runtime.feedback.positions)),
            "joint_vel": dict(zip(MOTOR_TO_ID, runtime.feedback.velocities))})
        action = bundle.infer(observation)[0]
        runtime.tick()
        assert runtime.player.step == step + 1
        np.testing.assert_allclose([runtime.targets[name] for name in JOINTS],
                                   training_targets(reference, step, action), atol=1e-5)
        assert sent_mode(runtime) == wire.POLICY and sent_kp(runtime) == 125
    status = runtime.status()
    assert status["policy_steps"] == 3 and status["playback"]["frame"] == 3
    assert status["policy_state"] == "running"
    # Finish: after the final frame plus the trained hold, keep the last targets in hold mode.
    runtime.player.step = bundle.end_steps
    final = dict(runtime.targets)
    runtime.tick()
    assert runtime.mode == "hold" and runtime.player is None
    assert runtime.targets == final and sent_mode(runtime) == wire.HOLD
    assert runtime.status()["last_playback"]["reason"] == "completed"


def test_attitude_violation_keeps_targets_and_reference_clock(bundle):
    runtime, clock = playing_runtime(bundle)
    to_running(runtime, clock, bundle)
    runtime.tick()
    targets, step = dict(runtime.targets), runtime.player.step
    force_body_gravity(runtime, [0.0, 0.7, -0.6])
    runtime.tick()
    assert runtime.targets == targets and runtime.player.step == step and runtime.mode == "play"


def test_disarm_and_mode_changes_discard_inflight_results(bundle):
    runtime, clock = playing_runtime(bundle)
    to_running(runtime, clock, bundle)
    player = runtime.player
    original = bundle.infer

    def interrupted(inputs):
        runtime.set_mode("hold")  # Arrives while ONNX runs outside the lock.
        return original(inputs)

    bundle.infer = interrupted
    try:
        runtime.tick()
    finally:
        bundle.infer = original
    assert runtime.mode == "hold" and player.step == 0 and runtime.player is None
    runtime.set_mode("disarmed")
    assert runtime.last_playback["reason"] == "mode_hold"


def test_unhealthy_feedback_disarms_playback(bundle):
    runtime, clock = playing_runtime(bundle)
    to_running(runtime, clock, bundle)
    runtime.feedback = replace(runtime.feedback, mask=0)
    runtime.tick()
    assert runtime.mode == "disarmed" and runtime.player is None
    assert sent_mode(runtime) == wire.DISARM


def test_leaving_playback_for_neutral_ramps_from_measured_pose(bundle):
    runtime, clock = playing_runtime(bundle)
    to_running(runtime, clock, bundle)
    runtime.tick()
    bent = tuple(value + 0.3 for value in NEUTRAL_POSE.values())
    runtime.feedback = replace(runtime.feedback, positions=bent)
    runtime.set_mode("neutral")
    runtime.tick()
    assert runtime.targets["left_knee"] == pytest.approx(NEUTRAL_POSE["left_knee"] + 0.3)
    with pytest.raises(ValueError, match="neutral"):
        runtime.set_mode("walk")


def test_sustained_attitude_violation_aborts_playback_to_measured_hold_and_never_resumes(bundle):
    runtime, clock = playing_runtime(bundle)
    to_running(runtime, clock, bundle)
    runtime.tick()
    step_before = runtime.player.step

    # Brief violation (< PLAY_FALL_ABORT_S) pauses without aborting, and clears once upright.
    force_body_gravity(runtime, [0.0, 0.7, -0.6])
    clock.now += 0.02
    runtime.received_at = runtime.imu_received_at = clock.now
    runtime.tick()
    assert runtime.mode == "play" and runtime.player.step == step_before

    force_body_gravity(runtime, [0.0, 0.0, -1.0])
    clock.now += 0.02
    runtime.received_at = runtime.imu_received_at = clock.now
    runtime.tick()
    assert runtime.mode == "play" and runtime.player.step == step_before + 1

    # Sustained fall (>= PLAY_FALL_ABORT_S) ends playback permanently and holds measured pose.
    fallen = tuple(value + 0.25 for value in NEUTRAL_POSE.values())
    runtime.feedback = replace(runtime.feedback, positions=fallen)
    force_body_gravity(runtime, [0.95, 0.0, 0.2])
    clock.now += 0.02
    runtime.received_at = runtime.imu_received_at = clock.now
    runtime.tick()
    assert runtime.mode == "play"

    clock.now += PLAY_FALL_ABORT_S + 0.02
    runtime.received_at = runtime.imu_received_at = clock.now
    runtime.tick()
    assert runtime.mode == "hold" and runtime.player is None
    assert sent_mode(runtime) == wire.HOLD
    assert runtime.status()["last_playback"]["reason"] == "attitude_limit"
    assert runtime.targets["left_knee"] == pytest.approx(NEUTRAL_POSE["left_knee"] + 0.25)

    # Picking the robot back up must stay in hold and never resume the aborted motion.
    force_body_gravity(runtime, [0.0, 0.0, -1.0])
    clock.now += 0.02
    runtime.received_at = runtime.imu_received_at = clock.now
    runtime.tick()
    assert runtime.mode == "hold" and runtime.player is None


def _state_with_imu_us(sequence, sample_us, imu_us, flags=37, acc=(0.0, -1.0, 0.0)):
    return wire.STATE.pack(
        b"MZS3", 3, flags, 0, sequence, sample_us, imu_us,
        0, wire.ALL_MASK, 0, 0, 0, 0, *acc, 0.0, 0.0, 0.0, *([0.0] * (2 * wire.COUNT)),
    )


@pytest.mark.imu_from_state
def test_imu_timestamp_ahead_of_sample_us_does_not_underflow_into_imu_stale():
    runtime, clock = ready_runtime((0, -1, 0))

    # Simulate MCU fetching a fresh 400 Hz imuSnapshot 50 us after stamping sample_us.
    clock.now += 0.01
    runtime.receive(_state_with_imu_us(sequence=10, sample_us=500_000, imu_us=500_050))
    st = runtime.status()
    assert st["imu_sample_fresh"] is True
    assert st["healthy"] is True
    assert runtime.imu_received_at == pytest.approx(clock.now)

    # Same small positive lead across uint32 wraparound.
    runtime_wrap, clock_wrap = ready_runtime((0, -1, 0))
    runtime_wrap.fusion.previous_us = 0xFFFFFF00
    clock_wrap.now += 0.01
    runtime_wrap.receive(_state_with_imu_us(sequence=11, sample_us=0xFFFFFFF0, imu_us=20))
    assert runtime_wrap.status()["imu_sample_fresh"] is True
    assert runtime_wrap.imu_received_at == pytest.approx(clock_wrap.now)

    # An implausible pair (600 ms behind) is skipped and counted, but one packet must not fault:
    # freshness keeps its last accepted time and ages out on the host clock.
    clock.now += 0.01
    good = runtime.imu_received_at
    runtime.receive(_state_with_imu_us(sequence=12, sample_us=2_000_000, imu_us=1_400_000))
    assert runtime.imu_received_at == good
    assert runtime.imu_timestamp_anomalies == 1
    assert "imu_stale" not in runtime._health_blockers()

    # Wildly ahead timestamp (> IMU_FUTURE_TOLERANCE_S) is skipped too, never fused.
    clock.now += 0.01
    runtime.receive(_state_with_imu_us(sequence=13, sample_us=2_010_000, imu_us=2_010_000))
    assert runtime.imu_received_at == pytest.approx(clock.now)
    previous_us = runtime.fusion.previous_us
    clock.now += 0.01
    runtime.receive(_state_with_imu_us(sequence=14, sample_us=2_020_000, imu_us=3_020_000))
    assert runtime.fusion.previous_us == previous_us
    assert runtime.imu_timestamp_anomalies == 2

    # Without another accepted sample, the host clock still turns it into imu_stale.
    clock.now = runtime.imu_received_at + runtime_module.IMU_TIMEOUT_S + 0.01
    runtime.received_at = clock.now
    assert "imu_stale" in runtime._health_blockers()
    assert runtime.status()["imu_sample_fresh"] is False


@pytest.mark.imu_from_state
def test_mcu_imu_not_ok_flag_blocks_motion_immediately():
    runtime, clock = ready_runtime((0, -1, 0))
    clock.now += 0.01
    runtime.receive(_state_with_imu_us(sequence=10, sample_us=500_000, imu_us=500_000,
                                       flags=37 & ~wire.IMU_OK))
    assert runtime.imu_received_at == 0.0
    assert "imu_stale" in runtime._health_blockers()
    assert runtime._evidence()["imu_age_ms"] is None


def test_imu_state_lag_is_signed_and_wrap_safe():
    lag = runtime_module.imu_state_lag_s
    assert lag(1_000_000, 999_000) == pytest.approx(0.001)
    assert lag(1_000_000, 1_000_088) == 0.0                     # 88 us lead seen on a real board
    assert lag(0xFFFFFFF0, 20) == 0.0                           # lead across wraparound
    assert lag(10, 0xFFFFFFF0) == pytest.approx(26e-6)          # lag across wraparound
    assert lag(1_000_000, 2_000_000) == pytest.approx(-1.0)     # implausible lead stays negative
