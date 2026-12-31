import numpy as np
import pytest
from dataclasses import replace

from mozi import wire
from mozi.constants import (
    CALIBRATION_HEARTBEAT_TIMEOUT_S, CALIBRATION_RELEASED_TIMEOUT_S,
    MOTOR_TO_ID, NEUTRAL_POSE, NEUTRAL_RAMP_S, COMMAND_TIMEOUT_S,
    OBSERVATION_DOF_ORDER, SPATIAL_AXES, SERVICE_REPLY_TIMEOUT_S, VERIFIED_WRITE_REPLY_TIMEOUT_S,
)
from mozi.imu import sensor_to_body
from mozi.runtime import Runtime
from test_wire import state_packet

BODY_FROM_SENSOR = np.array([sensor_to_body(axis) for axis in np.eye(3)]).T


def force_body_gravity(runtime, gravity):
    """Force a fused attitude stated in the body axes the attitude limit is checked in."""
    runtime.fusion._sensor_gravity = BODY_FROM_SENSOR.T @ np.asarray(gravity, dtype=float)


class Clock:
    def __init__(self):
        self.now = 1.0

    def __call__(self):
        return self.now


class Bridge:
    def __init__(self):
        self.sent = []

    def notify(self, name, payload):
        self.sent.append((name, payload))


def ready_runtime(acceleration=(-1, 0, 0)):
    clock = Clock()
    runtime = Runtime(Bridge(), clock)
    runtime.receive(state_packet())
    for index in range(50):
        runtime.receive_imu(wire.IMU.pack(b"MZI1", (index + 1) * 5000, *acceleration, 0, 0, 0))
    return runtime, clock


def test_imu_diagnostics_distinguish_missing_stale_and_measured_samples():
    runtime = Runtime(Bridge(), Clock())
    status = runtime.status()
    assert not status["imu_sample_received"]
    assert not status["imu_sample_fresh"]
    assert status["acceleration_norm_g"] is None
    assert status["acceleration_norm_ms2"] is None
    assert status["imu_age_ms"] is None
    runtime, clock = ready_runtime((0, -1, 0))
    status = runtime.status()
    assert status["imu_sample_received"] and status["imu_sample_fresh"]
    assert status["acceleration_g"] == [0, -1, 0]
    assert status["acceleration_norm_g"] == pytest.approx(1)
    assert status["acceleration_ms2"] == pytest.approx([0, -9.80665, 0])
    assert status["acceleration_norm_ms2"] == pytest.approx(9.80665)
    assert runtime.fusion.acceleration == [0, -1, 0]
    assert status["imu_age_ms"] == pytest.approx(0)
    clock.now += 1
    status = runtime.status()
    assert not status["imu_sample_fresh"]
    assert status["imu_age_ms"] == pytest.approx(1000)
    assert status["acceleration_g"] == [0, -1, 0]


def test_start_disarmed_and_ramp_required():
    runtime, clock = ready_runtime()
    assert runtime.status()["imu_model"] == "QMI8658"
    with pytest.raises(ValueError):
        runtime.set_mode("walk")
    runtime.set_mode("neutral")
    runtime.tick()
    with pytest.raises(ValueError):
        runtime.set_mode("walk")
    assert runtime.mode == "neutral"


def test_zero_feedback_ramps_to_configured_neutral_without_redefining_zero(monkeypatch):
    """A zeroed encoder does not turn a nonzero neutral pose into all zeros."""
    import mozi.moves.move as move_mod
    import mozi.runtime as runtime_mod
    synthetic_neutral = {name: (0.15 if index % 3 == 0 else 0.0) for index, name in enumerate(MOTOR_TO_ID)}
    monkeypatch.setattr(runtime_mod, "NEUTRAL_POSE", synthetic_neutral)
    monkeypatch.setattr(move_mod, "NEUTRAL_POSE", synthetic_neutral)
    runtime, clock = ready_runtime((0, -1, 0))
    initial_time = clock.now
    runtime.set_mode("neutral")
    expected_neutral = [synthetic_neutral[name] for name in MOTOR_TO_ID]
    assert any(expected_neutral)

    for progress in (0.0, 0.5, 1.0):
        clock.now = initial_time + progress * NEUTRAL_RAMP_S
        # Keep the synthetic samples fresh, but deliberately do not simulate
        # servo tracking: actual position and MCU target echoes remain zero.
        runtime.received_at = runtime.imu_received_at = clock.now
        runtime.tick()
        packet = wire.COMMAND.unpack(runtime.bridge.sent[-1][1])
        assert packet[:1] == (wire.COMMAND_MAGIC,)
        np.testing.assert_allclose(packet[wire.COMMAND_HEADER_FIELDS:],
                                   np.asarray(expected_neutral) * progress, atol=1e-7)
        status = runtime.status()
        assert status["mode"] == "neutral" and not status["fault"]
        np.testing.assert_allclose(status["targets"], np.asarray(expected_neutral) * progress)
        assert status["positions"] == [0.0] * len(MOTOR_TO_ID)
        assert status["mcu_targets"] == [0.0] * len(MOTOR_TO_ID)
        assert status["neutral_remaining_s"] == pytest.approx((1 - progress) * NEUTRAL_RAMP_S)

    # Entering neutral sends motion commands, never ZERO/CENTER service requests.
    assert all(wire.COMMAND.unpack(payload)[3] == wire.ARM
               for _, payload in runtime.bridge.sent)


def test_web_positions_and_policy_positions_share_decoded_servo_feedback():
    """Actual UI angles and policy q come from feedback, never a target echo."""
    runtime, _ = ready_runtime((0, -1, 0))
    runtime.set_mode("neutral")
    expected = [NEUTRAL_POSE[name] for name in MOTOR_TO_ID]
    packet = list(wire.STATE.unpack(state_packet(sequence=2)))
    position_start = wire.STATE_FLOAT_OFFSET + 2 * SPATIAL_AXES
    packet[position_start:position_start + wire.COUNT] = expected
    # Leave the MCU target echo zero and make the Linux request zero too.
    # Nonzero actual positions must still survive decoding, status and observation.
    runtime.targets = dict.fromkeys(MOTOR_TO_ID, 0.0)
    runtime.receive(wire.STATE.pack(*packet))

    status = runtime.status()
    np.testing.assert_allclose(status["positions"], expected, atol=1e-7)
    assert status["targets"] == status["mcu_targets"] == [0.0] * wire.COUNT
    observation = runtime._observation()
    assert observation.robot_state.motor_positions == dict(zip(status["joints"], status["positions"]))
    policy = runtime.moves["walk"]
    tensor = policy.build_observation(observation)
    policy_position_start = 2 * SPATIAL_AXES
    policy_position_stop = policy_position_start + len(OBSERVATION_DOF_ORDER)
    expected_errors = [observation.robot_state.motor_positions[name] - policy._default_pose[name]
                       for name in OBSERVATION_DOF_ORDER]
    np.testing.assert_allclose(tensor[policy_position_start:policy_position_stop], expected_errors)
    assert policy.inference_count == 0  # Building the observation does not run inference.


def test_feedback_timeout_and_no_automatic_rearm():
    runtime, clock = ready_runtime()
    runtime.set_mode("neutral")
    clock.now += 0.151
    runtime.tick()
    assert runtime.mode == "disarmed"
    runtime.receive(state_packet(sequence=2))
    runtime.tick()
    assert wire.COMMAND.unpack(runtime.bridge.sent[-1][1])[3] == wire.DISARM


def test_degraded_motion_uses_retained_values_then_expires_or_recovers():
    runtime, clock = ready_runtime()
    runtime.set_mode("neutral")
    packet = list(wire.STATE.unpack(state_packet(sequence=2, flags=37 | wire.ENABLED,
                                                 mask=wire.ALL_MASK ^ 1)))
    packet[2] |= wire.FEEDBACK_DEGRADED
    packet[3] = 12
    position_start = wire.STATE_FLOAT_OFFSET + 2 * SPATIAL_AXES
    packet[position_start] = 0.25
    runtime.receive(wire.STATE.pack(*packet))
    assert runtime._observation().robot_state.motor_positions[next(iter(MOTOR_TO_ID))] == pytest.approx(0.25)
    runtime.tick()
    assert runtime.mode == "neutral"
    assert runtime.status()["feedback_degraded"]
    assert "joints_offline" not in runtime.status()["health_blockers"]
    runtime.set_mode("hold")
    runtime.receive(state_packet(sequence=3, flags=37 | wire.ENABLED))
    runtime.tick()
    assert runtime.mode == "hold" and not runtime.status()["feedback_degraded"]
    packet[4] = 4
    runtime.receive(wire.STATE.pack(*packet))
    clock.now += 0.034
    runtime.tick()
    assert runtime.mode == "disarmed" and "joints_offline" in runtime.fault


def test_unmarked_missing_feedback_still_disarms_running_motion():
    runtime, _ = ready_runtime()
    runtime.set_mode("neutral")
    runtime.receive(state_packet(sequence=2, flags=37 | wire.ENABLED, mask=wire.ALL_MASK ^ 1))
    runtime.tick()
    assert runtime.mode == "disarmed" and "joints_offline" in runtime.fault


def test_degraded_four_joint_gaps_remain_running():
    runtime, _ = ready_runtime()
    runtime.set_mode("neutral")
    packet = list(wire.STATE.unpack(state_packet(sequence=2, flags=37 | wire.ENABLED,
                                                 mask=wire.ALL_MASK ^ 0x0f)))
    packet[2] |= wire.FEEDBACK_DEGRADED
    packet[3] = 12
    runtime.receive(wire.STATE.pack(*packet))
    runtime.tick()
    assert runtime.mode == "neutral"
    assert runtime.status()["feedback_degraded"]
    assert "joints_offline" not in runtime.status()["health_blockers"]
    runtime.receive(state_packet(sequence=3, flags=37 | wire.FAULT, mask=wire.ALL_MASK ^ 0x1f))
    runtime.tick()
    assert runtime.mode == "disarmed" and "mcu_fault" in runtime.fault


def test_calibration_timeout_and_reply_matching():
    runtime, clock = ready_runtime()
    runtime.set_mode("calibrate")
    runtime.receive(state_packet(sequence=2, flags=45))
    pending = runtime.service("zero", 0, True)
    with pytest.raises(ValueError):
        runtime.service("center", 1)
    runtime.receive_reply(wire.REPLY.pack(b"MZA2", pending["sequence"] + 1, 0, 0, 0, 0))
    assert runtime.service_pending
    runtime.receive_reply(wire.REPLY.pack(b"MZA2", pending["sequence"], 0, 0, 0, 2048))
    assert runtime.service_pending is None
    assert runtime.service_reply["value"] == 2048
    clock.now += CALIBRATION_HEARTBEAT_TIMEOUT_S - 0.01
    runtime.tick()
    assert runtime.mode == "calibrate"
    clock.now += 0.02
    runtime.tick()
    assert runtime.mode == "disarmed"


def test_calibration_heartbeat_cannot_revive_expired_lease():
    runtime, clock = ready_runtime()
    runtime.set_mode("calibrate")
    clock.now += CALIBRATION_HEARTBEAT_TIMEOUT_S * 0.6
    runtime.heartbeat()
    events = runtime.diagnostics.snapshot()["events"]
    assert any(event["event"] == "calibration_heartbeat_delayed"
               and event["gap_ms"] >= CALIBRATION_HEARTBEAT_TIMEOUT_S * 600 - 1 for event in events)
    clock.now += CALIBRATION_HEARTBEAT_TIMEOUT_S + 0.001
    with pytest.raises(ValueError, match="expired"):
        runtime.heartbeat()
    assert runtime.mode == "disarmed"
    assert runtime.fault_details["calibration_heartbeat_age_ms"] >= CALIBRATION_HEARTBEAT_TIMEOUT_S * 1000


def test_released_calibration_allows_id_write_but_not_torque_on_an_old_heartbeat():
    runtime, clock = ready_runtime()
    runtime.set_mode("calibrate")
    clock.now += 6  # An operator pause longer than the holding lease.
    runtime.receive(state_packet(sequence=2, flags=wire.BRIDGE_OK | wire.CALIBRATING, mask=wire.ALL_MASK & ~1))
    runtime.tick()
    assert runtime.mode == "calibrate"
    with pytest.raises(ValueError, match="heartbeat required"):
        runtime.service("zero", 0, True)
    pending = runtime.service("set_id", 0, confirm=True, source_id=2)
    runtime.heartbeat()  # An ID write never enables torque.
    _reply(runtime, pending, wire.SET_SERVO_ID, 0, 12)
    runtime.service("zero", 0, True)
    clock.now += CALIBRATION_HEARTBEAT_TIMEOUT_S + 0.01
    runtime.receive(state_packet(sequence=3, flags=wire.BRIDGE_OK | wire.CALIBRATING))
    with pytest.raises(ValueError, match="expired"):
        runtime.heartbeat()  # A pending zero must not use the long timeout before its torque-on reply.


@pytest.mark.parametrize("enabled,timeout", [(False, CALIBRATION_RELEASED_TIMEOUT_S),
                                             (True, CALIBRATION_HEARTBEAT_TIMEOUT_S)])
def test_calibration_lease_boundary_with_live_mcu_feedback(enabled, timeout):
    runtime, clock = ready_runtime()
    runtime.set_mode("calibrate")
    flags = wire.BRIDGE_OK | wire.CALIBRATING | (wire.ENABLED if enabled else 0)
    clock.now += timeout
    runtime.receive(state_packet(sequence=2, flags=flags))
    runtime.tick()
    assert runtime.mode == "calibrate"
    clock.now += 0.01
    runtime.tick()
    assert runtime.mode == "disarmed" and runtime.fault == "Calibration heartbeat expired"
    assert runtime.fault_details["calibration_heartbeat_timeout_ms"] == timeout * 1000


def test_calibration_reply_diagnostics_preserve_pending_context():
    runtime, clock = ready_runtime()
    runtime.set_mode("calibrate")
    runtime.receive(state_packet(sequence=2, flags=45))
    pending = runtime.service("read", 0)
    clock.now += 0.1
    runtime.receive_reply(wire.REPLY.pack(b"MZA2", pending["sequence"] + 1, 2, 0, 0, 0))
    runtime.receive_reply(wire.REPLY.pack(b"MZA2", pending["sequence"], 2, 0, 0, 2048))
    events = runtime.diagnostics.snapshot()["events"]
    unmatched = next(event for event in events if event["event"] == "service_reply_unmatched")
    reply = next(event for event in events if event["event"] == "service_reply")
    assert unmatched["pending"]["sequence"] == pending["sequence"]
    assert reply["duration_ms"] == pytest.approx(100)


def calibration_state(sequence, command_sequence, flags):
    """State packet echoing an MCU command sequence (state_packet always echoes 0)."""
    return wire.STATE.pack(b"MZS3", 3, flags, 0, sequence, 10000, 10000, command_sequence, wire.ALL_MASK,
                           0, 0, 0, 0, 0, 0, 1, 0, 0, 0, *([0.0] * (2 * wire.COUNT)))


def test_calibration_mcu_fault_reports_its_cause_after_the_error_reply():
    """A held joint lost mid-ZERO: the MCU replies SERVICE_ABORTED_FAULT, then calibration ends with the cause."""
    runtime, clock = ready_runtime()
    runtime.set_mode("calibrate")
    calibrating = wire.IMU_OK | wire.BRIDGE_OK | wire.CALIBRATING | wire.HARDWARE_READY
    runtime.tick()
    runtime.receive(calibration_state(2, runtime.sequence, calibrating))
    pending = runtime.service("zero", 0, True)
    # Fault latched on bus feedback missing IDs 12 and 11 (bridge indices 0 and 1).
    runtime.receive_diagnostic(wire.DIAGNOSTIC.pack(wire.DIAGNOSTIC_MAGIC, 1, 100, runtime.sequence,
                                                    wire.ALL_MASK & ~3, 32, 0, 0, 0, 0, 0, 19, 1))
    runtime.receive(calibration_state(3, runtime.sequence, wire.IMU_OK | wire.BRIDGE_OK | wire.FAULT |
                                      wire.HARDWARE_READY))
    clock.now += 0.02
    runtime.heartbeat()
    runtime.tick()
    assert runtime.mode == "calibrate"  # The pending request gets its reply first.
    runtime.receive_reply(wire.REPLY.pack(wire.REPLY_MAGIC, pending["sequence"], wire.ZERO, 0, 26, 0))
    assert runtime.service_pending is None and runtime.service_reply["error"] == 26
    runtime.tick()
    assert runtime.mode == "disarmed"
    assert runtime.fault == ("MCU fault during calibration: joints_missing (offline IDs 12, 11); "
                             "inspect hardware before retrying")
    assert wire.COMMAND.unpack(runtime.bridge.sent[-1][1])[3] == wire.DISARM


def test_calibration_ignores_a_fault_flag_from_before_entry():
    """A FAULT echo of a command sent before calibration (the previous disarm) is not a calibration fault."""
    runtime, clock = ready_runtime()
    runtime.set_mode("calibrate")
    runtime.receive(calibration_state(2, runtime.calibrate_sequence,
                                      wire.IMU_OK | wire.BRIDGE_OK | wire.FAULT | wire.HARDWARE_READY))
    runtime.tick()
    assert runtime.mode == "calibrate"
    # Old firmware never replies to a request the fault stopped: the reply timeout still ends calibration.
    runtime.receive(calibration_state(3, runtime.sequence, wire.IMU_OK | wire.BRIDGE_OK | wire.CALIBRATING |
                                      wire.HARDWARE_READY))
    runtime.service("read", 0)
    runtime.receive(calibration_state(4, runtime.sequence, wire.IMU_OK | wire.BRIDGE_OK | wire.FAULT |
                                      wire.HARDWARE_READY))
    clock.now += SERVICE_REPLY_TIMEOUT_S / 2
    runtime.heartbeat()
    runtime.tick()
    assert runtime.mode == "calibrate"
    clock.now += SERVICE_REPLY_TIMEOUT_S
    runtime.heartbeat()
    runtime.tick()
    assert runtime.mode == "disarmed" and runtime.fault.startswith("Calibration reply timed out")


@pytest.mark.parametrize("action,params", [("zero", {}), ("gains_write", {"kp": 5, "kd": 12})])
def test_verified_write_reply_timeout_with_live_heartbeats(action, params):
    runtime, clock = ready_runtime()
    runtime.set_mode("calibrate")
    _calibrating(runtime, clock)
    runtime.service(action, 0, True, **params)
    for _ in range(int(VERIFIED_WRITE_REPLY_TIMEOUT_S)):
        clock.now += 1
        runtime.heartbeat()
        runtime.tick()
        assert runtime.mode == "calibrate"
    clock.now += 0.01
    runtime.tick()
    assert runtime.mode == "disarmed" and runtime.fault.startswith("Calibration reply timed out")


def test_calibration_session_accepts_sequential_joints_without_reentering():
    """Hardware replies complete operations, not the visible calibration session."""
    runtime, clock = ready_runtime()
    runtime.set_mode("calibrate")
    feedback_sequence = 1
    for action, operation, joint in (("center", wire.CENTER, 0),
                                     ("zero", wire.ZERO, 1),
                                     ("center", wire.CENTER, 2)):
        feedback_sequence += 1
        runtime.receive(state_packet(sequence=feedback_sequence,
                                     flags=wire.BRIDGE_OK | wire.CALIBRATING))
        pending = runtime.service(action, joint, confirm=action == "zero")
        for _ in range(5):
            clock.now += 0.08
            runtime.heartbeat()
            runtime.tick()
            assert runtime.mode == "calibrate"
            assert wire.COMMAND.unpack(runtime.bridge.sent[-1][1])[3] == wire.CALIBRATE
        runtime.receive_reply(wire.REPLY.pack(wire.REPLY_MAGIC, pending["sequence"],
                                             operation, joint, 0, 2048))
        assert runtime.service_pending is None
        assert runtime.mode == "calibrate"
    assert sum(name == "mozi_service" for name, _ in runtime.bridge.sent) == 3
    runtime.set_mode("disarmed")
    assert wire.COMMAND.unpack(runtime.bridge.sent[-1][1])[3] == wire.DISARM


def test_incomplete_feedback_blocks_enable():
    runtime, clock = ready_runtime()
    runtime.receive(state_packet(sequence=2, mask=1))
    with pytest.raises(ValueError):
        runtime.set_mode("neutral")


def test_duplicate_imu_does_not_refresh_watchdog():
    runtime, clock = ready_runtime()
    previous = runtime.imu_received_at
    clock.now += 0.1
    runtime.receive_imu(wire.IMU.pack(b"MZI1", 250000, -1, 0, 0, 0, 0, 0))
    assert runtime.imu_received_at == previous


def test_invalid_input():
    runtime, clock = ready_runtime()
    runtime.set_mode("neutral")
    for value in [True, float("nan"), 2, "1"]:
        with pytest.raises(ValueError):
            runtime.command(vx=value)


def test_status_serializes_numpy_policy_values():
    import json
    import numpy as np
    runtime, clock = ready_runtime()
    runtime.targets["head"] = np.float32(0.1)
    assert '"name": "mozi"' in json.dumps(runtime.status(), allow_nan=False)


def test_feetech_tracking_error_is_not_interpreted_as_xl330_current():
    """Synthetic tracking error must not trip an unrelated actuator's current model.

    No physical motion is performed. Fresh feedback and valid MCU flags isolate
    the former false-current disarm from the independent communication safeguards.
    """
    runtime, clock = ready_runtime((0, -1, 0))
    runtime.set_mode("neutral")
    for _ in range(6):
        clock.now += NEUTRAL_RAMP_S
        runtime.received_at = runtime.imu_received_at = clock.now
        runtime.feedback = replace(runtime.feedback,
                                   positions=tuple(value + 2.0 for value in NEUTRAL_POSE.values()),
                                   flags=runtime.feedback.flags | wire.ENABLED)
        runtime.tick()
        assert runtime.mode == "neutral" and not runtime.fault
        assert wire.COMMAND.unpack(runtime.bridge.sent[-1][1])[3] == wire.ARM


def test_hold_does_not_continue_neutral_ramp():
    runtime, clock = ready_runtime()
    runtime.set_mode("neutral")
    clock.now += 0.1
    runtime.set_mode("hold")
    targets = dict(runtime.targets)
    runtime.tick()
    assert runtime.targets == targets


def test_feetech_capabilities_do_not_claim_gain_or_current_equivalence():
    runtime, clock = ready_runtime()
    status = runtime.status()
    assert status["servo_model"] == "Feetech 1910"
    assert status["servo_gain_mode"] == "eeprom"
    assert status["current_feedback_available"] is False
    assert status["software_current_protection_available"] is False


def finish_ramp(runtime, clock, enabled=True):
    """Simulate fresh hardware feedback after the neutral ramp, without driving hardware."""
    runtime.set_mode("neutral")
    clock.now += NEUTRAL_RAMP_S
    runtime.received_at = runtime.imu_received_at = clock.now
    runtime.feedback = replace(runtime.feedback, positions=tuple(NEUTRAL_POSE.values()),
                               flags=runtime.feedback.flags | (wire.ENABLED if enabled else 0))


def test_walk_requires_mcu_enable_acknowledgement():
    runtime, clock = ready_runtime((0, -1, 0))
    finish_ramp(runtime, clock, enabled=False)
    assert runtime.status()["walk_blockers"] == ["mcu_not_enabled"]
    with pytest.raises(ValueError, match="mcu_not_enabled"):
        runtime.set_mode("walk")
    assert runtime.mode == "neutral"


def test_walk_attitude_block_is_visible_without_changing_mount_or_limit():
    runtime, clock = ready_runtime()
    finish_ramp(runtime, clock)
    assert "attitude_limit" in runtime.status()["walk_blockers"]
    with pytest.raises(ValueError, match="attitude_limit"):
        runtime.set_mode("walk")


def test_real_onnx_command_reaches_policy_packet_and_input_expires():
    import numpy as np
    runtime, clock = ready_runtime((0, -1, 0))
    finish_ramp(runtime, clock)
    assert runtime.status()["walk_ready"]
    np.testing.assert_allclose(runtime.status()["projected_gravity"], [0, 0, -1], atol=1e-6)
    runtime.set_mode("walk")
    runtime.command(vx=0.5)
    runtime.tick()  # Start the move; inference begins on its next scheduler tick.
    runtime.tick()
    packet = wire.COMMAND.unpack(runtime.bridge.sent[-1][1])
    assert packet[3] == wire.POLICY
    np.testing.assert_allclose(packet[6:], list(runtime.targets.values()), atol=1e-6)
    assert not np.allclose(packet[6:], list(NEUTRAL_POSE.values()))
    status = runtime.status()
    assert status["policy_steps"] == 1
    assert status["policy_state"] == "running"
    assert status["sent_command_sequence"] == packet[1]
    assert status["effective_velocity"]["vx"] > 0
    clock.now += COMMAND_TIMEOUT_S + 0.01
    assert runtime.status()["effective_velocity"] == dict(vx=0, vy=0, vtheta=0)
    assert runtime._observation().user_input.velocity == dict(vx=0, vy=0, vtheta=0)


def test_falling_during_walk_holds_targets_and_recovers_without_neutral():
    runtime, clock = ready_runtime((0, -1, 0))
    finish_ramp(runtime, clock)
    runtime.set_mode("walk")
    runtime.tick()
    runtime.tick()
    previous = runtime.moves["walk"].inference_count
    targets = dict(runtime.targets)
    upright = runtime.fusion.gravity.copy()
    force_body_gravity(runtime, [0, 0, 1])
    runtime.tick()
    assert runtime.moves["walk"].inference_count == previous
    assert runtime.targets == targets
    assert runtime.mode == "walk"
    assert runtime.status()["policy_state"] == "blocked"
    assert "attitude_limit" in runtime.status()["walk_blockers"]
    force_body_gravity(runtime, upright)
    runtime.tick()
    assert runtime.mode == "walk"
    assert runtime.moves["walk"].inference_count == previous + 1


def test_small_imu_changes_and_threshold_crossings_do_not_reset_body_targets():
    from mozi.constants import FALL_GRAVITY_Z_THRESHOLD

    runtime, clock = ready_runtime((0, -1, 0))
    finish_ramp(runtime, clock)
    runtime.set_mode("walk")
    runtime.tick()
    for gravity_z in (-1.0, -0.999, -0.998, FALL_GRAVITY_Z_THRESHOLD - 0.001,
                      FALL_GRAVITY_Z_THRESHOLD + 0.001, FALL_GRAVITY_Z_THRESHOLD - 0.001):
        force_body_gravity(runtime, [np.sqrt(1 - gravity_z ** 2), 0, gravity_z])
        previous = dict(runtime.targets)
        count = runtime.moves["walk"].inference_count
        runtime.tick()
        assert runtime.mode == "walk" and not runtime.fault
        if gravity_z > FALL_GRAVITY_Z_THRESHOLD:
            assert runtime.targets == previous
            assert runtime.moves["walk"].inference_count == count
        else:
            assert runtime.moves["walk"].inference_count == count + 1
        assert wire.COMMAND.unpack(runtime.bridge.sent[-1][1])[3] == wire.POLICY


def test_starting_walk_from_hold_does_not_emit_a_neutral_pose():
    runtime, clock = ready_runtime((0, -1, 0))
    finish_ramp(runtime, clock)
    runtime.set_mode("hold")
    runtime.targets["left_knee"] += 0.1
    previous = dict(runtime.targets)
    runtime.set_mode("walk")
    runtime.tick()
    assert runtime.targets == previous


def test_neutral_after_walk_ramps_from_measured_pose():
    """Leaving walk must not step the policy pose straight to neutral."""
    runtime, clock = ready_runtime((0, -1, 0))
    finish_ramp(runtime, clock)
    runtime.set_mode("walk")
    runtime.tick()
    runtime.tick()
    measured = tuple(value + 0.2 for value in NEUTRAL_POSE.values())
    runtime.feedback = replace(runtime.feedback, positions=measured)
    runtime.set_mode("neutral")
    runtime.tick()
    sent = wire.COMMAND.unpack(runtime.bridge.sent[-1][1])
    assert sent[3] == wire.ARM
    np.testing.assert_allclose(sent[6:], measured, atol=1e-6)
    with pytest.raises(ValueError, match="neutral ramp"):
        runtime.set_mode("walk")
    clock.now += NEUTRAL_RAMP_S
    runtime.received_at = runtime.imu_received_at = clock.now
    runtime.tick()
    sent = wire.COMMAND.unpack(runtime.bridge.sent[-1][1])
    np.testing.assert_allclose(sent[6:], list(NEUTRAL_POSE.values()), atol=1e-6)


def test_attitude_changes_during_inference_discard_action_without_neutral():
    runtime, clock = ready_runtime((0, -1, 0))
    finish_ramp(runtime, clock)
    runtime.set_mode("walk")
    runtime.tick()
    runtime.tick()
    targets = dict(runtime.targets)
    move = runtime.moves["walk"]
    count = move.inference_count
    original_infer = move.infer

    def tilt_during_inference(inputs):
        force_body_gravity(runtime, [0, 0, 1])
        return original_infer(inputs)

    move.infer = tilt_during_inference
    runtime.tick()
    assert runtime.mode == "walk" and runtime.targets == targets
    assert move.inference_count == count


def test_direction_input_changes_real_policy_targets():
    outputs = []
    for velocity in (0.0, 0.5):
        runtime, clock = ready_runtime((0, -1, 0))
        finish_ramp(runtime, clock)
        runtime.set_mode("walk")
        runtime.command(vx=velocity)
        runtime.tick()
        runtime.tick()
        outputs.append(list(runtime.targets.values()))
    assert not np.allclose(outputs[0], outputs[1])


def test_recent_servo_mask_keeps_missed_frames_for_two_seconds_only():
    clock = Clock()
    runtime = Runtime(Bridge(), clock)
    assert runtime.status()["recent_servo_mask"] == 0
    runtime.receive(state_packet(sequence=1, mask=1))
    clock.now += 0.5
    runtime.receive(state_packet(sequence=2, mask=2))
    clock.now += 1.5
    status = runtime.status()
    assert status["recent_servo_mask"] == 3 and status["mask"] == 2
    clock.now += 0.001
    assert runtime.status()["recent_servo_mask"] == 2
    clock.now += 0.5
    assert runtime.status()["recent_servo_mask"] == 0


def test_status_exposes_missing_joints_and_mcu_diagnostics():
    runtime, clock = ready_runtime()
    runtime.feedback = replace(runtime.feedback, mask=1, invalid=7)
    runtime.mcu_targets = list(NEUTRAL_POSE.values())  # Telemetry echo of the applied goal.
    status = runtime.status()
    assert "joints_offline" in status["health_blockers"]
    assert status["mcu_invalid_commands"] == 7
    assert status["mcu_targets"] == list(NEUTRAL_POSE.values())


@pytest.mark.parametrize("cancel", [False, True])
def test_inference_allows_feedback_and_disarm_without_publishing_cancelled_action(cancel):
    """Hold native inference at a barrier, not with timing-dependent sleeps."""
    import threading

    runtime, clock = ready_runtime((0, -1, 0))
    finish_ramp(runtime, clock)
    runtime.set_mode("walk")
    runtime.tick()
    move = runtime.moves["walk"]
    original_infer = move.infer
    entered, release, received = threading.Event(), threading.Event(), threading.Event()
    failures = []

    def blocked_infer(inputs):
        entered.set()
        assert release.wait(2), "test must release native inference"
        return original_infer(inputs)

    def tick():
        try:
            runtime.tick()
        except Exception as exc:
            failures.append(exc)

    def receive_and_cancel():
        try:
            runtime.receive(state_packet(sequence=2, sample_us=255000, flags=39))
            runtime.receive_imu(wire.IMU.pack(b"MZI1", 255000, 0, -1, 0, 0, 0, 0))
            if cancel:
                runtime.set_mode("disarmed")
                runtime.set_mode("neutral")  # Even a new arming session cannot accept the old result.
            received.set()
        except Exception as exc:
            failures.append(exc)

    move.infer = blocked_infer
    worker = threading.Thread(target=tick)
    callback = threading.Thread(target=receive_and_cancel)
    worker.start()
    try:
        assert entered.wait(1)
        callback.start()
        assert received.wait(1), "ONNX must not hold the feedback/emergency-stop lock"
    finally:
        release.set()
        worker.join(timeout=2)
        if callback.ident is not None:
            callback.join(timeout=2)
    assert not failures
    assert not worker.is_alive() and not callback.is_alive()
    assert runtime.feedback.sequence == 2
    assert runtime.fusion.previous_us == 255000
    last_mode = wire.COMMAND.unpack(runtime.bridge.sent[-1][1])[3]
    assert last_mode == (wire.DISARM if cancel else wire.POLICY)
    assert move.inference_count == (0 if cancel else 1)
    assert runtime.mode == ("neutral" if cancel else "walk")


@pytest.mark.parametrize("cancel", [False, True])
def test_inference_error_disarms_only_its_own_motion_session(cancel):
    runtime, clock = ready_runtime((0, -1, 0))
    finish_ramp(runtime, clock)
    runtime.set_mode("walk")
    runtime.tick()
    sent = len(runtime.bridge.sent)

    def failed_infer(inputs):
        if cancel:
            runtime.set_mode("disarmed")
            runtime.set_mode("neutral")
        raise ValueError("invalid inference result")

    runtime.moves["walk"].infer = failed_infer
    runtime.tick()
    assert runtime.mode == ("neutral" if cancel else "disarmed")
    assert runtime.fault == ("" if cancel else "Control error: invalid inference result")
    errors = [event for event in runtime.diagnostics.snapshot()["events"]
              if event["event"] == "policy_inference_error"]
    assert len(errors) == 1
    assert "ValueError: invalid inference result" in errors[0]["traceback"]
    assert len(runtime.bridge.sent) == sent + 1
    assert wire.COMMAND.unpack(runtime.bridge.sent[-1][1])[3] == wire.DISARM


@pytest.mark.parametrize("fresh_feedback", [False, True])
def test_late_inference_is_not_sent_even_if_feedback_recovers(fresh_feedback):
    runtime, clock = ready_runtime((0, -1, 0))
    finish_ramp(runtime, clock)
    runtime.set_mode("walk")
    runtime.tick()
    move = runtime.moves["walk"]
    original_infer = move.infer

    def slow_infer(inputs):
        clock.now += 0.2
        if fresh_feedback:
            runtime.received_at = runtime.imu_received_at = clock.now
        return original_infer(inputs)

    move.infer = slow_infer
    runtime.tick()
    assert runtime.mode == "disarmed"
    assert "policy_inference_timeout" in runtime.fault_details["blockers"]
    assert runtime.fault_details["policy_inference_ms"] == pytest.approx(200)
    assert runtime.diagnostic_report()["fault_events"][-1]["event"] == "safety_fault"
    assert ("feedback_stale" in runtime.fault_details["blockers"]) != fresh_feedback
    assert move.inference_count == 0
    assert wire.COMMAND.unpack(runtime.bridge.sent[-1][1])[3] == wire.DISARM


def test_fault_evidence_survives_recovered_feedback():
    runtime, clock = ready_runtime((0, -1, 0))
    finish_ramp(runtime, clock)
    runtime.feedback = replace(runtime.feedback, mask=wire.ALL_MASK ^ 1,
                               flags=runtime.feedback.flags | wire.FAULT)
    runtime.tick()
    assert runtime.mode == "disarmed"
    assert "joints_offline" in runtime.fault and "mcu_fault" in runtime.fault
    evidence = runtime.status()["fault_details"]
    assert evidence["offline_ids"] == [12]
    runtime.receive(state_packet(sequence=2, sample_us=255000))
    assert runtime.status()["healthy"]
    assert runtime.status()["fault_details"] == evidence


def test_source_policy_uses_unfiltered_sensor_gyro_not_body_fusion_output():
    """Catch a mounting rotation/EMA silently inserted ahead of source inference."""
    runtime, _ = ready_runtime((0, -1, 0))
    sensor_gyro = [0.12, -0.21, 0.33]
    runtime.receive_imu(wire.IMU.pack(wire.IMU_MAGIC, 260000, 0, -1, 0, *sensor_gyro))
    admitted = runtime.fusion.raw_gyro
    assert not np.allclose(runtime.fusion.gyro, admitted)
    observation = runtime._observation()
    assert observation.robot_state.gyro == admitted
    np.testing.assert_allclose(runtime.moves["walk"].build_observation(observation)[:3], admitted)
    status = runtime.status()
    assert status["policy_gyro_rad_s"] == admitted
    np.testing.assert_allclose(status["body_gyro_rad_s"], runtime.fusion.gyro)
    np.testing.assert_allclose(observation.robot_state.projected_gravity, runtime.fusion.gravity)


def test_policy_gyro_scale_changes_only_live_policy_gyro(monkeypatch):
    """Ablation scale must leave real gravity and all runtime safety inputs untouched."""
    import mozi.moves.walk as walk_module
    runtime, _ = ready_runtime((0, -1, 0))
    sensor_gyro = [0.12, -0.21, 0.33]
    runtime.receive_imu(wire.IMU.pack(wire.IMU_MAGIC, 260000, 0, -1, 0, *sensor_gyro))
    observation = runtime._observation()
    monkeypatch.setattr(walk_module, "POLICY_IMU_OVERRIDE", None)
    for scale in (1.0, 0.5, 0.0):
        monkeypatch.setattr(walk_module, "POLICY_GYRO_SCALE", scale)
        policy_observation = np.asarray(runtime.moves["walk"].build_observation(observation))
        np.testing.assert_allclose(policy_observation[:3], scale * np.asarray(sensor_gyro))
        np.testing.assert_allclose(policy_observation[3:6], observation.robot_state.projected_gravity)
        np.testing.assert_allclose(runtime.fusion.raw_gyro, sensor_gyro)


def test_new_walk_session_starts_with_zero_action_history():
    """A faulted session's large actions must not seed the next session's first step."""
    runtime, clock = ready_runtime((0, -1, 0))
    finish_ramp(runtime, clock)
    runtime.set_mode("walk")
    runtime.tick()
    runtime.tick()
    move = runtime.moves["walk"]
    move._last_action = [3.0] * len(OBSERVATION_DOF_ORDER)  # As left behind by a violent session.
    runtime.set_mode("disarmed")
    finish_ramp(runtime, clock)
    runtime.set_mode("walk")
    runtime.tick()  # STARTING -> on_start
    assert move._last_action == [0.0] * len(OBSERVATION_DOF_ORDER)
    seen = []
    original = move.infer
    move.infer = lambda inputs: seen.append(inputs.copy()) or original(inputs)
    try:
        runtime.tick()
    finally:
        move.infer = original
    history = slice(6 + 2 * len(OBSERVATION_DOF_ORDER), 6 + 3 * len(OBSERVATION_DOF_ORDER))
    assert seen and not seen[0][0, history].any()


@pytest.mark.imu_from_state
def test_state_packet_imu_drives_fusion_without_a_separate_stream():
    """Current firmware: the 100 Hz state packet carries the latest IMU sample; no mozi_imu messages."""
    from test_wire import state_packet
    clock = Clock()
    runtime = Runtime(Bridge(), clock)
    for index in range(20):
        payload = bytearray(state_packet(sequence=index + 1, sample_us=10000 * (index + 1)))
        values = list(wire.STATE.unpack(bytes(payload)))
        values[wire.STATE_FLOAT_OFFSET:wire.STATE_FLOAT_OFFSET + 3] = [0.0, -1.0, 0.0]   # acceleration (g)
        runtime.receive(wire.STATE.pack(*values))
    assert runtime.fusion.ready and runtime.invalid_feedback == 0
    assert runtime.fusion.previous_us == 200000
    import numpy as np
    np.testing.assert_allclose(runtime.status()["projected_gravity"], [0, 0, -1], atol=1e-6)
    # A repeated sample (control cycle faster than a new IMU reading) is admitted once.
    runtime.receive(wire.STATE.pack(*values[:wire.STATE_HEADER_FIELDS], 21, 210000, 200000, *values[wire.STATE_HEADER_FIELDS + 3:]))
    assert runtime.fusion.previous_us == 200000 and runtime.imu_gaps == 0


@pytest.mark.imu_from_state
def test_state_packet_imu_is_ignored_when_the_mcu_reports_it_invalid():
    from test_wire import state_packet
    runtime = Runtime(Bridge(), Clock())
    runtime.receive(state_packet(flags=37 & ~wire.IMU_OK))
    assert runtime.fusion.previous_us is None


def test_state_packets_trigger_one_tick_per_policy_period_of_mcu_time():
    """run() is woken by every 2nd 10 ms state packet (MCU clock), not by a free-running host timer."""
    from test_wire import state_packet

    class Counter:
        def __init__(self): self.count = 0
        def set(self): self.count += 1

    runtime = Runtime(Bridge(), Clock())
    runtime.tick_event = Counter()
    for index in range(10):                                   # 10 packets, 10 ms apart -> 5 periods
        runtime.receive(state_packet(sequence=index + 1, sample_us=10000 * (index + 1)))
    assert runtime.tick_event.count == 5
    # One late packet (23 ms after the last trigger) still triggers; the next on-time one does not double up.
    runtime.receive(state_packet(sequence=11, sample_us=113000))
    runtime.receive(state_packet(sequence=12, sample_us=120000))
    assert runtime.tick_event.count == 6


def test_run_ticks_on_feedback_and_falls_back_to_a_timer(monkeypatch):
    import threading, time
    runtime = Runtime(Bridge(), time.monotonic)
    ticks = []
    monkeypatch.setattr(runtime, "tick", lambda: ticks.append(time.monotonic()))
    worker = threading.Thread(target=runtime.run, daemon=True)
    worker.start()
    time.sleep(0.2)                                           # no feedback: fallback timer only (30 ms)
    without = len(ticks)
    runtime.stop_event.set(); runtime.tick_event.set(); worker.join(timeout=1.0)
    assert not worker.is_alive()
    assert 4 <= without <= 9


def test_policy_command_carries_the_sample_time_of_its_observation():
    """Fixed-latency pipeline: the MCU applies a fresh POLICY command at its source sample time + delay."""
    runtime = Runtime(Bridge(), Clock())
    runtime.receive(state_packet(sequence=1, sample_us=10000))
    runtime.receive(state_packet(sequence=2, sample_us=20000))
    runtime.command_sample_us = 10000           # as set at commit from the inference snapshot
    runtime._send(wire.POLICY)
    assert wire.COMMAND.unpack(runtime.bridge.sent[-1][1])[2] == 10000
    runtime._send(wire.POLICY)                   # no fresh output: latest sample keeps the lease alive
    assert wire.COMMAND.unpack(runtime.bridge.sent[-1][1])[2] == 20000


def test_skipped_command_sequences_count_as_late_drops():
    from dataclasses import replace as dc_replace
    runtime = Runtime(Bridge(), Clock())
    runtime.mode = "walk"
    base = wire.decode_state(state_packet(sequence=1, sample_us=10000, flags=37 | wire.ENABLED))
    runtime.feedback = dc_replace(base, command_sequence=5)
    payload = list(wire.STATE.unpack(state_packet(sequence=2, sample_us=20000, flags=37 | wire.ENABLED)))
    payload[wire.STATE_HEADER_FIELDS + 3] = 7    # command 6 never applied
    runtime.receive(wire.STATE.pack(*payload))
    assert runtime.late_drops == 1


def _calibrating(runtime, clock, sequence=[100]):
    sequence[0] += 1
    clock.now += 0.05
    runtime.heartbeat()
    runtime.receive(state_packet(sequence=sequence[0], flags=wire.BRIDGE_OK | wire.CALIBRATING))


def _reply(runtime, pending, operation, index, value, error=0):
    runtime.receive_reply(wire.REPLY.pack(wire.REPLY_MAGIC, pending["sequence"], operation, index, error, value))


def _advance_with_calibration_heartbeats(runtime, clock, duration):
    end = clock.now + duration
    while clock.now < end:
        clock.now = min(clock.now + 0.1, end)
        runtime.heartbeat()


def test_gain_read_reports_eeprom_and_ram_pairs():
    runtime, clock = ready_runtime()
    runtime.set_mode("calibrate")
    _calibrating(runtime, clock)
    assert runtime.status()["servo_gains"][3] == {"known": False, "eeprom_writes": 0}
    pending = runtime.service("gains_read", 3)
    sent = wire.SERVICE.unpack(runtime.bridge.sent[-1][1])
    assert sent[2:] == (wire.GAINS_READ, 3, 0, 0)
    _reply(runtime, pending, wire.GAINS_READ, 3, 32 | 30 << 8 | 5 << 16 | 30 << 24)
    gains = runtime.status()["servo_gains"][3]
    assert gains == {"eeprom_p": 32, "eeprom_d": 30, "live_p": 5, "live_d": 30, "age_s": 0.0,
                     "known": True, "eeprom_writes": 0}
    assert runtime.service_reply["gains"]["live_p"] == 5
    with pytest.raises(ValueError):
        runtime.service("gains_read", 3, kp=5)


def test_gain_write_encodes_pair_requires_confirm_and_validates_range():
    runtime, clock = ready_runtime()
    runtime.set_mode("calibrate")
    _calibrating(runtime, clock)
    with pytest.raises(ValueError, match="confirmed"):
        runtime.service("gains_write", 0, kp=5, kd=20)
    for kp, kd in ((0, 20), (256, 20), (5, -1), (5, 256), (5.0, 20), (True, 20), (5, None)):
        with pytest.raises(ValueError):
            runtime.service("gains_write", 0, confirm=True, kp=kp, kd=kd)
    assert not any(name == "mozi_service" for name, _ in runtime.bridge.sent)
    pending = runtime.service("gains_write", 0, confirm=True, kp=5, kd=20)
    assert wire.SERVICE.unpack(runtime.bridge.sent[-1][1])[2:] == (wire.GAINS_WRITE, 0, 0, 5 | 20 << 8)
    _reply(runtime, pending, wire.GAINS_WRITE, 0, 5 | 20 << 8 | 5 << 16 | 20 << 24)
    gains = runtime.status()["servo_gains"][0]
    assert (gains["eeprom_p"], gains["eeprom_d"], gains["live_p"], gains["live_d"]) == (5, 20, 5, 20)
    assert gains["eeprom_writes"] == 1
    # A failed gain operation makes the cached values unknown.
    _advance_with_calibration_heartbeats(runtime, clock, 2.0)
    _calibrating(runtime, clock)
    pending = runtime.service("gains_write", 0, confirm=True, kp=6, kd=20)
    _reply(runtime, pending, wire.GAINS_WRITE, 0, 0, error=14)
    assert runtime.status()["servo_gains"][0]["known"] is False


def test_gain_writes_are_spaced_and_capped_per_joint():
    """EEPROM endurance: no rapid rewrites and a bounded number of EEPROM-changing writes per start."""
    from mozi.constants import SERVO_GAIN_WRITE_LIMIT_PER_JOINT, SERVO_GAIN_WRITE_MIN_INTERVAL_S
    runtime, clock = ready_runtime()
    runtime.set_mode("calibrate")
    for count in range(SERVO_GAIN_WRITE_LIMIT_PER_JOINT):
        _calibrating(runtime, clock)
        kp = 5 + count
        pending = runtime.service("gains_write", 1, confirm=True, kp=kp, kd=20)
        _reply(runtime, pending, wire.GAINS_WRITE, 1, kp | 20 << 8 | kp << 16 | 20 << 24)
        _calibrating(runtime, clock)
        with pytest.raises(ValueError, match="apart"):
            runtime.service("gains_write", 1, confirm=True, kp=kp + 1, kd=20)
        _advance_with_calibration_heartbeats(runtime, clock, SERVO_GAIN_WRITE_MIN_INTERVAL_S)
    _calibrating(runtime, clock)
    with pytest.raises(ValueError, match="limit"):
        runtime.service("gains_write", 1, confirm=True, kp=40, kd=20)
    # Rewriting the values EEPROM already holds does not reach EEPROM, so it stays allowed.
    last = 5 + SERVO_GAIN_WRITE_LIMIT_PER_JOINT - 1
    pending = runtime.service("gains_write", 1, confirm=True, kp=last, kd=20)
    _reply(runtime, pending, wire.GAINS_WRITE, 1, last | 20 << 8 | last << 16 | 20 << 24)
    assert runtime.status()["servo_gains"][1]["eeprom_writes"] == SERVO_GAIN_WRITE_LIMIT_PER_JOINT
    # Other joints have their own budget; reads are never limited.
    _calibrating(runtime, clock)
    runtime.service("gains_read", 1)


def test_runaway_guard_holds_the_measured_pose_and_logs_the_trip():
    import numpy as np
    from mozi.constants import RUNAWAY_RAW_STEPS
    runtime, clock = ready_runtime((0, -1, 0))
    finish_ramp(runtime, clock)
    runtime.set_mode("walk")
    runtime.tick()
    runtime.tick()
    walk = runtime.moves["walk"]
    walk.infer = lambda inputs: np.full(18, 50.0, dtype=np.float32)       # a runaway policy
    for _ in range(RUNAWAY_RAW_STEPS + 2):
        runtime.tick()
        if runtime.mode != "walk":
            break
    assert runtime.mode == "hold"
    assert runtime.status()["policy_runaway_trips"] == 1
    assert "runaway guard" in runtime.status()["fault"]
    np.testing.assert_allclose(list(runtime.targets.values()), list(runtime.feedback.positions), atol=1e-9)   # measured pose
    packet = wire.COMMAND.unpack(runtime.bridge.sent[-1][1])
    assert packet[3] == wire.HOLD
    np.testing.assert_allclose(packet[6:], list(runtime.targets.values()), atol=1e-6)
    events = [e for e in runtime.diagnostics.events if e.get("event") == "policy_runaway_guard"]
    assert events and events[-1]["reason"] == "raw_action_over_limit"
    # Walking straight from hold is refused; the operator must go through neutral (ramp from the measured pose).
    assert runtime.status()["runaway_needs_neutral"] is True
    with pytest.raises(ValueError, match="enter neutral"):
        runtime.set_mode("walk")
    assert runtime.mode == "hold"
    runtime.set_mode("neutral")
    assert runtime.mode == "neutral" and runtime.status()["fault"] == ""
    assert runtime.status()["runaway_needs_neutral"] is False
    with pytest.raises(ValueError, match="neutral ramp"):
        runtime.set_mode("walk")                     # the 2 s ramp from the held pose still applies
    finish_ramp(runtime, clock)
    runtime.set_mode("walk")
    assert runtime.mode == "walk"


def test_single_joint_enable_and_release_track_held_joints():
    """Web single-joint enable: torque one joint at its present position; release one; errors release all."""
    runtime, clock = ready_runtime()
    with pytest.raises(ValueError, match="heartbeat"):
        runtime.service("enable", 2)
    runtime.set_mode("calibrate")
    _calibrating(runtime, clock)
    pending = runtime.service("enable", 2)
    assert wire.SERVICE.unpack(runtime.bridge.sent[-1][1])[2:] == (wire.JOINT_ENABLE, 2, 0, 0)
    _reply(runtime, pending, wire.JOINT_ENABLE, 2, 1844)
    assert runtime.status()["held_joints"] == [2]
    held_flags = wire.BRIDGE_OK | wire.CALIBRATING | wire.ENABLED
    clock.now += 0.05
    runtime.heartbeat()
    runtime.receive(state_packet(sequence=500, flags=held_flags))
    pending = runtime.service("enable", 5)
    _reply(runtime, pending, wire.JOINT_ENABLE, 5, 2047)
    pending = runtime.service("release", 2)
    assert wire.SERVICE.unpack(runtime.bridge.sent[-1][1])[2:] == (wire.JOINT_RELEASE, 2, 0, 0)
    _reply(runtime, pending, wire.JOINT_RELEASE, 2, 0)
    assert runtime.status()["held_joints"] == [5]
    # The MCU releases every joint on a failed operation.
    pending = runtime.service("enable", 7)
    _reply(runtime, pending, wire.JOINT_ENABLE, 7, 0, error=9)
    assert runtime.status()["held_joints"] == []
    # Feedback without the ENABLED flag (MCU released everything) also clears the mirror.
    pending = runtime.service("center", 1)
    _reply(runtime, pending, wire.CENTER, 1, 2047)
    assert runtime.status()["held_joints"] == [1]
    clock.now += 0.05
    runtime.receive(state_packet(sequence=501, flags=wire.BRIDGE_OK | wire.CALIBRATING))
    assert runtime.status()["held_joints"] == []
    runtime.set_mode("disarmed")
    assert runtime.status()["held_joints"] == []


def _scan_value(servo_id, *flags, position=None, status=None):
    value = servo_id
    for flag in flags:
        value |= flag
    if position is not None:
        raw = (-position | wire.SCAN_POSITION_SIGN) if position < 0 else position
        value |= wire.SCAN_POSITION | raw << wire.SCAN_POSITION_SHIFT
    if status is not None:
        value |= wire.SCAN_STATUS | status << wire.SCAN_POSITION_SHIFT
    return value - (1 << 32) if value >= 1 << 31 else value


def test_servo_scan_walks_the_bus_and_blocks_shared_ids():
    """Web "scan bus": chained SCAN_IDS requests list every answering ID; a shared ID cannot be rewritten."""
    from mozi.constants import SERVO_MAX_DEVICE_ID
    from mozi.runtime import _MOTOR_IDS, _MOTOR_NAMES
    runtime, clock = ready_runtime()
    with pytest.raises(ValueError, match="heartbeat"):
        runtime.scan_servos()
    runtime.set_mode("calibrate")
    clock.now += 0.05
    runtime.heartbeat()
    all_online = (1 << len(_MOTOR_IDS)) - 1
    runtime.receive(state_packet(sequence=800, flags=wire.BRIDGE_OK | wire.CALIBRATING, mask=all_online & ~1))
    pending = runtime.scan_servos()
    assert wire.SERVICE.unpack(runtime.bridge.sent[-1][1])[2:] == (wire.SCAN_IDS, 0, 0, 0)
    with pytest.raises(ValueError, match="pending"):
        runtime.scan_servos()
    # MCU answers: ID 1 shared by two servos, ID 2 a single new servo, then empty blocks up to joint 1's ID.
    replies = [_scan_value(1, wire.SCAN_FOUND, wire.SCAN_SHARED, position=2048),
               _scan_value(2, wire.SCAN_FOUND, position=-5),
               _scan_value(_MOTOR_IDS[1], wire.SCAN_FOUND, position=1000)]
    for value in replies:
        _reply(runtime, runtime.service_pending, wire.SCAN_IDS, 0, value)
        sent = wire.SERVICE.unpack(runtime.bridge.sent[-1][1])
        assert sent[2] == wire.SCAN_IDS and sent[5] == wire.decode_scan(value)["id"] + 1
    scan = runtime.status()["servo_scan"]
    assert scan["state"] == "running" and scan["next_id"] == _MOTOR_IDS[1] + 1
    assert scan["found"][0] == {"id": 1, "position": 2048, "status": None, "shared": True, "unstable": False,
                                "device_error": False, "joint": None, "joint_index": None}
    assert scan["found"][1]["position"] == -5 and not scan["found"][1]["shared"]
    assert scan["found"][2]["joint"] == _MOTOR_NAMES[1] and scan["found"][2]["joint_index"] == 1
    # Empty blocks to the end finish the scan.
    while runtime.service_pending:
        last = min(runtime.servo_scan["next_id"] + 15, SERVO_MAX_DEVICE_ID)
        _reply(runtime, runtime.service_pending, wire.SCAN_IDS, 0, _scan_value(last))
    scan = runtime.status()["servo_scan"]
    assert scan["state"] == "done" and len(scan["found"]) == 3 and runtime.status()["service_reply"] is None
    # Several servos at ID 1: the write is refused before anything is sent.
    sent = len(runtime.bridge.sent)
    with pytest.raises(ValueError, match="Several servos answer at ID 1"):
        runtime.service("set_id", 0, confirm=True, source_id=1)
    assert len(runtime.bridge.sent) == sent
    # A confirmed write moves the scanned servo to the joint's ID.
    pending = runtime.service("set_id", 0, confirm=True, source_id=2)
    _reply(runtime, pending, wire.SET_SERVO_ID, 0, _MOTOR_IDS[0])
    found = runtime.status()["servo_scan"]["found"]
    assert [entry["id"] for entry in found] == sorted([1, _MOTOR_IDS[0], _MOTOR_IDS[1]])
    assert next(entry for entry in found if entry["id"] == _MOTOR_IDS[0])["joint"] == _MOTOR_NAMES[0]
    # A wrong write can be undone: the servo now at joint 0's (online) ID moves on to joint 2's free ID.
    runtime.receive(state_packet(sequence=801, flags=wire.BRIDGE_OK | wire.CALIBRATING, mask=all_online & ~(1 << 2)))
    _reply(runtime, runtime.service("enable", 0), wire.JOINT_ENABLE, 0, 2048)
    _reply(runtime, runtime.service("enable", 4), wire.JOINT_ENABLE, 4, 2048)
    pending = runtime.service("set_id", 2, confirm=True, source_id=_MOTOR_IDS[0])
    _reply(runtime, pending, wire.SET_SERVO_ID, 2, _MOTOR_IDS[2])
    assert runtime.status()["held_joints"] == [4]
    assert next(entry for entry in runtime.status()["servo_scan"]["found"] if entry["id"] == _MOTOR_IDS[2])["joint"] \
        == _MOTOR_NAMES[2]
    # An online joint's ID absent from the scan (never checked for a second servo) is still refused.
    with pytest.raises(ValueError, match="scan the bus in this calibration session"):
        runtime.service("set_id", 2, confirm=True, source_id=_MOTOR_IDS[3])
    # A failed scan request (the MCU released everything) and a disarm mid-scan both end the scan.
    runtime.scan_servos()
    _reply(runtime, runtime.service_pending, wire.SCAN_IDS, 0, 0, error=2)
    status = runtime.status()
    assert status["servo_scan"]["state"] == "failed" and status["service_reply"]["error"] == 2
    runtime.scan_servos()
    runtime.set_mode("disarmed")
    assert runtime.status()["servo_scan"]["state"] == "cancelled"
    # A completed scan from an earlier calibration session does not unlock an online joint's ID.
    runtime.set_mode("calibrate")
    clock.now += 0.05
    runtime.heartbeat()
    runtime.receive(state_packet(sequence=802, flags=wire.BRIDGE_OK | wire.CALIBRATING, mask=all_online & ~(1 << 2)))
    runtime.scan_servos()
    while runtime.service_pending:
        last = min(runtime.servo_scan["next_id"] + 15, SERVO_MAX_DEVICE_ID)
        found = _MOTOR_IDS[1] if runtime.servo_scan["next_id"] <= _MOTOR_IDS[1] <= last else last
        _reply(runtime, runtime.service_pending, wire.SCAN_IDS, 0,
               _scan_value(found, wire.SCAN_FOUND) if found == _MOTOR_IDS[1] else _scan_value(found))
    assert [entry["id"] for entry in runtime.status()["servo_scan"]["found"]] == [_MOTOR_IDS[1]]
    runtime.set_mode("disarmed")
    runtime.set_mode("calibrate")
    clock.now += 0.05
    runtime.heartbeat()
    runtime.receive(state_packet(sequence=803, flags=wire.BRIDGE_OK | wire.CALIBRATING, mask=all_online & ~(1 << 2)))
    with pytest.raises(ValueError, match="scan the bus in this calibration session"):
        runtime.service("set_id", 2, confirm=True, source_id=_MOTOR_IDS[1])


def test_servo_reset_carries_status_detail_and_requires_a_fresh_scan():
    """Factory reset: only a freshly scanned single servo, never while a joint is held, then force a rescan."""
    from mozi.constants import SERVO_MAX_DEVICE_ID
    runtime, clock = ready_runtime()
    runtime.set_mode("calibrate")
    clock.now += 0.05
    runtime.heartbeat()
    runtime.receive(state_packet(sequence=810, flags=wire.BRIDGE_OK | wire.CALIBRATING, mask=0))
    with pytest.raises(ValueError, match="Scan the bus"):
        runtime.service("reset", 0, confirm=True, source_id=1)
    runtime.scan_servos()
    _reply(runtime, runtime.service_pending, wire.SCAN_IDS, 0,
           _scan_value(1, wire.SCAN_FOUND, wire.SCAN_DEVICE_ERROR, status=0x22))
    while runtime.service_pending:
        last = min(runtime.servo_scan["next_id"] + 15, SERVO_MAX_DEVICE_ID)
        _reply(runtime, runtime.service_pending, wire.SCAN_IDS, 0, _scan_value(last))
    entry = runtime.status()["servo_scan"]["found"][0]
    assert entry["status"] == 0x22 and entry["device_error"] and entry["position"] is None
    with pytest.raises(ValueError, match="confirmed"):
        runtime.service("reset", 0, source_id=1)
    with pytest.raises(ValueError, match="source_id"):
        runtime.service("reset", 0, confirm=True)
    with pytest.raises(ValueError, match="No scanned servo at ID 2"):
        runtime.service("reset", 0, confirm=True, source_id=2)
    sent = len(runtime.bridge.sent)
    pending = runtime.service("reset", 0, confirm=True, source_id=1)
    assert wire.SERVICE.unpack(runtime.bridge.sent[sent][1])[2:] == (wire.RESET_SERVO, 0, 0, 1)
    _reply(runtime, pending, wire.RESET_SERVO, 0, 1)
    status = runtime.status()
    assert status["service_reply"]["error"] == 0 and status["service_reply"]["source_id"] == 1
    assert status["service_reply"]["operation"] == wire.RESET_SERVO and status["servo_scan"] is None
    runtime.held_joints.add(0)
    with pytest.raises(ValueError, match="Release all held joints"):
        runtime.service("reset", 0, confirm=True, source_id=1)
    runtime.held_joints.discard(0)
    with pytest.raises(ValueError, match="Scan the bus in this calibration session"):
        runtime.service("reset", 0, confirm=True, source_id=1)


def test_set_servo_id_requires_confirm_and_refuses_bus_conflicts():
    """Web servo ID write: rewrite a (new) servo at source_id to the joint's configured ID."""
    from mozi.runtime import _MOTOR_IDS
    runtime, clock = ready_runtime()
    runtime.set_mode("calibrate")
    clock.now += 0.05
    runtime.heartbeat()
    # Joint 0 offline (its servo was replaced); every other joint online.
    all_online = (1 << len(_MOTOR_IDS)) - 1
    runtime.receive(state_packet(sequence=700, flags=wire.BRIDGE_OK | wire.CALIBRATING, mask=all_online & ~1))
    with pytest.raises(ValueError, match="confirmed"):
        runtime.service("set_id", 0, source_id=1)
    with pytest.raises(ValueError, match="source_id"):
        runtime.service("set_id", 0, confirm=True)
    with pytest.raises(ValueError, match="source_id"):
        runtime.service("read", 0, source_id=1)
    with pytest.raises(ValueError, match="already has"):
        runtime.service("set_id", 0, confirm=True, source_id=_MOTOR_IDS[0])
    with pytest.raises(ValueError, match="scan the bus in this calibration session"):
        runtime.service("set_id", 0, confirm=True, source_id=_MOTOR_IDS[1])
    with pytest.raises(ValueError, match="already answers"):
        runtime.service("set_id", 1, confirm=True, source_id=1)
    with pytest.raises(ValueError):
        runtime.service("set_id", 0, confirm=True, source_id=254)
    pending = runtime.service("set_id", 0, confirm=True, source_id=1)
    assert wire.SERVICE.unpack(runtime.bridge.sent[-1][1])[2:] == (wire.SET_SERVO_ID, 0, 0, 1)
    _reply(runtime, pending, wire.SET_SERVO_ID, 0, _MOTOR_IDS[0])
    status = runtime.status()
    assert status["service_reply"]["error"] == 0 and status["held_joints"] == []
