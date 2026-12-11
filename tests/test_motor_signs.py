"""Per-robot joint directions: logs/motor-signs.json -> MCU table, confirmed through telemetry."""
import json

import pytest

from mozi import motor_signs, wire
from mozi.constants import MOTOR_SIGN, MOTOR_SIGN_LOCKED, MOTOR_TO_ID
from mozi.runtime import Runtime
from test_board_upgrades import _telemetry_packet
from test_runtime import Bridge, Clock, ready_runtime

NAMES = list(MOTOR_TO_ID)
JOINT = "right_shoulder_roll"


def _mask(signs):
    return wire.negative_sign_mask([int(signs[name]) for name in NAMES])


def _flipped(name=JOINT):
    return {**{n: MOTOR_SIGN[n] for n in NAMES}, name: -MOTOR_SIGN[name]}


def _sent_tables(bridge):
    return [wire.MOTOR_SIGNS.unpack(payload) for name, payload in bridge.sent if name == "mozi_motor_signs"]


def test_wire_encodes_the_negative_sign_mask():
    payload = wire.encode_motor_signs(7, [int(MOTOR_SIGN[name]) for name in NAMES])
    magic, sequence, mask = wire.MOTOR_SIGNS.unpack(payload)
    assert magic == b"MZD1" and sequence == 7 and len(payload) == 12
    assert mask == sum(1 << i for i, name in enumerate(NAMES) if MOTOR_SIGN[name] < 0)
    with pytest.raises(ValueError):
        wire.negative_sign_mask([1] * (len(NAMES) - 1))
    with pytest.raises(ValueError):
        wire.negative_sign_mask([0] + [1] * (len(NAMES) - 1))
    tel = wire.decode_telemetry(_telemetry_packet(signs_set=False, negative_signs=5))
    assert tel["signs_set"] is False and tel["negative_signs"] == 5
    with pytest.raises(ValueError):
        wire.decode_telemetry(_telemetry_packet(negative_signs=1 << len(NAMES)))


def test_file_round_trip_keeps_only_differences(tmp_path):
    path = tmp_path / "motor-signs.json"
    assert motor_signs.load(path) == ({}, None)
    overrides = motor_signs.normalize({JOINT: -MOTOR_SIGN[JOINT], "head": MOTOR_SIGN["head"]})
    assert overrides == {JOINT: int(-MOTOR_SIGN[JOINT])}
    motor_signs.save(path, overrides)
    assert json.loads(path.read_text())["signs"] == {JOINT: int(-MOTOR_SIGN[JOINT])}
    assert motor_signs.load(path) == (overrides, None)
    assert motor_signs.effective(overrides)[JOINT] == -MOTOR_SIGN[JOINT]
    for bad in ({"nope": 1}, {JOINT: 0}, {JOINT: True}, {MOTOR_SIGN_LOCKED[0]: -MOTOR_SIGN[MOTOR_SIGN_LOCKED[0]]}):
        with pytest.raises(ValueError):
            motor_signs.normalize(bad)
    path.write_text("{broken")
    overrides, error = motor_signs.load(path)
    assert overrides == {} and error


def test_web_change_is_saved_sent_and_blocks_until_the_mcu_echoes_it(tmp_path):
    path = tmp_path / "motor-signs.json"
    bridge, clock = Bridge(), Clock()
    runtime = Runtime(bridge, clock, motor_signs_path=path)
    runtime.joint_test_results[JOINT] = {"matches": False, "suggested_sign": -MOTOR_SIGN[JOINT]}
    status = runtime.set_motor_sign(name=JOINT, sign=int(-MOTOR_SIGN[JOINT]))
    assert status["signs"][JOINT] == -MOTOR_SIGN[JOINT] and status["confirmed"] is False
    assert motor_signs.load(path)[0] == {JOINT: int(-MOTOR_SIGN[JOINT])}
    assert JOINT not in runtime.joint_test_results  # The old verdict was for the old direction.
    assert _sent_tables(bridge)[-1][2] == _mask(_flipped())
    assert "motor_signs_unconfirmed" in runtime._health_blockers()
    # The MCU still reports the old table: the runtime resends and keeps blocking.
    bridge.sent.clear()
    runtime.receive_telemetry(_telemetry_packet())
    assert "motor_signs_unconfirmed" in runtime._health_blockers()
    assert _sent_tables(bridge)[-1][2] == _mask(_flipped())
    # Echoed: confirmed, nothing more is sent.
    bridge.sent.clear()
    runtime.receive_telemetry(_telemetry_packet(negative_signs=_mask(_flipped())))
    assert "motor_signs_unconfirmed" not in runtime._health_blockers()
    assert runtime.motor_signs_status()["confirmed"] is True and not _sent_tables(bridge)
    # A restarted runtime loads the file; reset returns to the build default and empties the file.
    restarted = Runtime(Bridge(), Clock(), motor_signs_path=path)
    assert restarted.motor_signs[JOINT] == -MOTOR_SIGN[JOINT]
    assert restarted.motor_signs_status()["overrides"] == {JOINT: int(-MOTOR_SIGN[JOINT])}
    assert restarted.set_motor_sign(reset=True)["overrides"] == {}
    assert motor_signs.load(path) == ({}, None)


def test_rebooted_mcu_gets_the_table_again():
    bridge = Bridge()
    runtime = Runtime(bridge, Clock())
    runtime.receive_telemetry(_telemetry_packet(signs_set=False))
    assert _sent_tables(bridge)[-1][2] == _mask(MOTOR_SIGN)
    runtime.receive_telemetry(_telemetry_packet())
    assert runtime.motor_signs_status()["confirmed"] is True


def test_changes_are_refused_unless_disarmed_and_for_locked_joints():
    runtime, _ = ready_runtime((0, -1, 0))
    with pytest.raises(ValueError, match="fixed"):
        runtime.set_motor_sign(name=MOTOR_SIGN_LOCKED[0], sign=int(-MOTOR_SIGN[MOTOR_SIGN_LOCKED[0]]))
    for name, sign in (("nope", 1), (JOINT, 0), (JOINT, True)):
        with pytest.raises(ValueError):
            runtime.set_motor_sign(name=name, sign=sign)
    runtime.set_mode("neutral")
    assert runtime.mode == "neutral"
    with pytest.raises(ValueError, match="Disarm"):
        runtime.set_motor_sign(name=JOINT, sign=int(-MOTOR_SIGN[JOINT]))
    assert runtime.motor_signs[JOINT] == MOTOR_SIGN[JOINT]


def test_unreadable_file_blocks_arming_until_fixed(tmp_path):
    path = tmp_path / "motor-signs.json"
    path.write_text(json.dumps({"version": 1, "signs": {"nope": -1}}))
    runtime = Runtime(Bridge(), Clock(), motor_signs_path=path)
    assert runtime.motor_signs == motor_signs.effective({})
    assert "motor_signs_file_invalid" in runtime._health_blockers()
    runtime.set_motor_sign(reset=True)
    assert "motor_signs_file_invalid" not in runtime._health_blockers()


def test_joint_test_reports_the_active_direction():
    runtime = Runtime(Bridge(), Clock())
    runtime.set_motor_sign(name=JOINT, sign=int(-MOTOR_SIGN[JOINT]))
    runtime.joint_test("result", name=JOINT, matches=False)
    status = runtime.joint_test_status()
    row = next(row for row in status["joints"] if row["name"] == JOINT)
    assert row["motor_sign"] == -MOTOR_SIGN[JOINT] and row["result"]["suggested_sign"] == MOTOR_SIGN[JOINT]
    assert status["motor_signs"]["overrides"] == {JOINT: int(-MOTOR_SIGN[JOINT])}
    assert next(row for row in status["joints"] if row["name"] == MOTOR_SIGN_LOCKED[0])["sign_locked"]
