"""Policy output to Feetech register contract, checked against the real firmware bus."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from mozi.constants import (
    MOTOR_TO_ID, NEUTRAL_POSE, MOTOR_SIGN, SERVO_CENTERS,
    SERVO_POSITION_STEPS, OBSERVATION_DOF_ORDER, GAIN_PROFILE_WALK,
)
from mozi import wire
from mozi.moves.move import MotorCommand
from mozi.moves.walk import WalkMove


@pytest.mark.skipif(not shutil.which("g++"), reason="g++ not installed")
def test_policy_to_wire_to_servo_register_contract(tmp_path):
    """Use distinct actions to detect joint swaps, duplicate signs and unit conversion."""
    root = Path(__file__).resolve().parents[1]
    binary = tmp_path / "motion_contract"
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Itests/native", "-Isketch",
                    "tests/native/motion_contract.cpp", "-o", str(binary)], cwd=root, check=True)
    move = WalkMove()
    metadata_names = move._ort_session.get_modelmeta().custom_metadata_map["joint_names"].split(",")
    assert [name for name in metadata_names if name != "head"] == OBSERVATION_DOF_ORDER
    actions = np.linspace(-0.2, 0.2, len(OBSERVATION_DOF_ORDER), dtype=np.float32)
    command = MotorCommand()
    move.apply_action(actions, command)
    for index, name in enumerate(OBSERVATION_DOF_ORDER):
        expected = move._default_pose[name] + actions[index] * move.action_scale
        assert command.target_angles[name] == pytest.approx(expected)
    targets = [command.target_angles[name] for name in MOTOR_TO_ID]
    payload = wire.encode_command(1, 1, wire.POLICY, targets, GAIN_PROFILE_WALK)
    packet = subprocess.check_output([str(binary)], input=payload)
    header_size, entry_size, checksum_size = 7, 7, 1
    assert packet[:2] == bytes((255, 255))
    assert packet[2] == 254 and packet[4:7] == bytes((0x83, 0x2A, 6))
    assert len(packet) == header_size + len(MOTOR_TO_ID) * entry_size + checksum_size
    assert sum(packet[2:]) & 255 == 255
    step_rad = 2 * np.pi / SERVO_POSITION_STEPS
    for index, (name, servo_id) in enumerate(MOTOR_TO_ID.items()):
        entry = packet[header_size + index * entry_size:header_size + (index + 1) * entry_size]
        assert entry[0] == servo_id
        assert entry[3:] == bytes(4)
        raw = int.from_bytes(entry[1:3], "little")
        decoded_rad = (raw - SERVO_CENTERS[name]) * step_rad * MOTOR_SIGN[name]
        assert abs(decoded_rad - targets[index]) <= step_rad
    assert command.target_angles["head"] == NEUTRAL_POSE["head"]
