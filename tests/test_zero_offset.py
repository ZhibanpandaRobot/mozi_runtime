"""Joint zero compensation: mechanical = encoder + offset, applied once at the wire boundary."""

import math

import pytest

from mozi import constants, wire
from mozi.constants import MOTOR_TO_ID
from test_runtime import Bridge, Clock
from test_wire import state_packet

NAMES = list(MOTOR_TO_ID)
OFFSET = math.radians(-1.5)           # wire-contract tests use a fixed value
DEPLOYED = math.radians(-3.0)         # constants.JOINT_ZERO_OFFSET_VALUES_RAD


@pytest.fixture
def ankle_offsets(monkeypatch):
    offsets = tuple(OFFSET if name in ("right_ankle_roll", "left_ankle_roll") else 0.0 for name in NAMES)
    monkeypatch.setattr(wire, "ZERO_OFFSET", offsets)
    return offsets


def test_deployed_configuration_matches_the_documented_calibration():
    """The switch selects the documented values or nothing."""
    expected = {"right_ankle_roll": DEPLOYED, "left_ankle_roll": DEPLOYED} if constants.JOINT_ZERO_OFFSET_ENABLED else {}
    assert constants.JOINT_ZERO_OFFSET_VALUES_RAD == pytest.approx({"right_ankle_roll": DEPLOYED, "left_ankle_roll": DEPLOYED})
    assert constants.JOINT_ZERO_OFFSET_RAD == pytest.approx(expected)


def test_decode_adds_the_offset_to_positions_and_target_echo(ankle_offsets):
    from test_board_upgrades import _telemetry_packet
    feedback = wire.decode_state(state_packet())
    targets = wire.decode_telemetry(_telemetry_packet())["targets_rad"]
    for index, offset in enumerate(ankle_offsets):
        assert feedback.positions[index] == pytest.approx(offset)       # encoder 0 -> mechanical offset
        assert targets[index] == pytest.approx(offset)                  # telemetry echo of the applied goal
    assert feedback.velocities == (0.0,) * len(NAMES)                    # rates are not shifted


def test_encode_subtracts_the_offset_and_round_trips(ankle_offsets):
    targets = [0.1 * (index + 1) for index in range(len(NAMES))]
    packet = wire.COMMAND.unpack(wire.encode_command(7, 1000, wire.ARM, targets, constants.GAIN_PROFILE_DEFAULT))
    sent = packet[wire.COMMAND_HEADER_FIELDS:]
    for index, offset in enumerate(ankle_offsets):
        assert sent[index] == pytest.approx(targets[index] - offset, abs=1e-6)
        assert sent[index] + offset == pytest.approx(targets[index], abs=1e-6)


def test_runtime_records_commands_in_the_mechanical_frame(ankle_offsets):
    from mozi.runtime import Runtime
    runtime = Runtime(Bridge(), Clock())
    runtime.receive(state_packet())
    runtime.targets = {name: 0.05 for name in NAMES}
    runtime._send(wire.ARM)
    record = runtime.command_history[-1]
    assert record["targets_rad"] == pytest.approx([0.05] * len(NAMES), abs=1e-6)
    sent = wire.COMMAND.unpack(runtime.bridge.sent[-1][1])[wire.COMMAND_HEADER_FIELDS:]
    index = NAMES.index("left_ankle_roll")
    assert sent[index] == pytest.approx(0.05 - OFFSET, abs=1e-6)


def test_offsets_are_bounded_and_only_for_known_joints():
    assert set(constants.JOINT_ZERO_OFFSET_VALUES_RAD) <= set(MOTOR_TO_ID)
    assert all(abs(value) < math.radians(10.0) for value in constants.JOINT_ZERO_OFFSET_VALUES_RAD.values())


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_left_elbow_direction_is_consistent_across_command_feedback_and_telemetry(monkeypatch, sign):
    from mozi.runtime import Runtime
    from test_board_upgrades import _telemetry_packet

    assert constants.HOST_MOTOR_SIGN_OVERRIDE_ENABLED is False
    if sign < 0:
        monkeypatch.setattr(wire, "HOST_SIGN", tuple(sign if name == "left_elbow" else 1.0 for name in NAMES))
    idx = NAMES.index("left_elbow")

    raw_vals = list(wire.STATE.unpack(state_packet()))
    pos_start = wire._STATE_SENSORS_END
    vel_start = wire._STATE_POS_END
    raw_vals[pos_start + idx] = 0.42
    raw_vals[vel_start + idx] = -1.25
    fb = wire.decode_state(wire.STATE.pack(*raw_vals))
    assert fb.positions[idx] == pytest.approx(sign * 0.42, abs=1e-6)
    assert fb.velocities[idx] == pytest.approx(sign * -1.25, abs=1e-6)
    raw_targets = [0.0] * len(NAMES)
    raw_targets[idx] = 0.42
    telemetry = wire.decode_telemetry(_telemetry_packet(targets_rad=raw_targets))
    assert telemetry["targets_rad"][idx] == pytest.approx(fb.positions[idx], abs=1e-6)

    runtime = Runtime(Bridge(), Clock())
    runtime.receive(wire.STATE.pack(*raw_vals))
    runtime.targets = {name: (0.35 if name == "left_elbow" else 0.05) for name in NAMES}
    runtime._send(wire.ARM)
    record = runtime.command_history[-1]
    assert record["targets_rad"][idx] == pytest.approx(0.35, abs=1e-6)
    sent = wire.COMMAND.unpack(runtime.bridge.sent[-1][1])[wire.COMMAND_HEADER_FIELDS:]
    assert sent[idx] == pytest.approx(sign * 0.35, abs=1e-6)
