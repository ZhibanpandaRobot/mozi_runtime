from pathlib import Path
from types import SimpleNamespace
import shutil
import subprocess

import pytest
import numpy as np

from mozi import constants, wire
from mozi.imu import Fusion


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not shutil.which("g++"), reason="g++ not installed")
@pytest.mark.parametrize("source", ["bus_test", "sketch_callbacks", "imu_test", "latency_test"])
def test_native_protocol_and_sketch_syntax(tmp_path, source):
    base = ["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Itests/native", "-Isketch"]
    subprocess.run(base + [f"tests/native/{source}.cpp", "-o", str(tmp_path / source)], cwd=ROOT, check=True)
    output = subprocess.check_output([str(tmp_path / source)], text=True)
    if source == "bus_test":
        # Native Feetech bytes -> MZS3 decoder -> runtime -> named/reordered ONNX
        # input. Never apply XL330 rpm scaling, encoder center or a second sign.
        from mozi.runtime import Runtime
        runtime = Runtime(SimpleNamespace(notify=lambda *args: None), clock=lambda: 1.0)
        runtime.receive(bytes(map(int, output.split())))
        assert runtime.invalid_feedback == 0
        count = len(constants.MOTOR_TO_ID)
        signs = np.asarray(list(constants.MOTOR_SIGN.values()))
        q = np.arange(1, count + 1) * 20 * (2 * np.pi / 4095) * signs
        dq = (np.arange(1, count + 1) * 50 * (2 * np.pi / 4096) * signs
              * np.where(np.arange(count) % 2, -1, 1))
        np.testing.assert_allclose(runtime.feedback.positions, q, atol=1e-7)
        np.testing.assert_allclose(runtime.feedback.velocities, dq, atol=1e-7)
        sensor_gyro = [-np.pi / 180, 2 * np.pi / 180, 3 * np.pi / 180]
        runtime.receive_imu(wire.IMU.pack(b"MZI1", 10000, 0, -1, 0, *sensor_gyro))
        obs = runtime._observation()
        move = runtime.moves["walk"]
        inputs = move.build_observation(obs)
        order = [list(constants.MOTOR_TO_ID).index(name) for name in constants.OBSERVATION_DOF_ORDER]
        np.testing.assert_allclose(inputs[:3], sensor_gyro, atol=1e-8)
        np.testing.assert_allclose(inputs[3:6], [0, 0, -1], atol=1e-8)
        defaults = [move._default_pose[name] for name in constants.OBSERVATION_DOF_ORDER]
        np.testing.assert_allclose(inputs[6:24], q[order] - defaults, atol=1e-7)
        np.testing.assert_allclose(inputs[24:42], dq[order], atol=1e-7)
        assert inputs[42:60] == [0] * 18
        assert inputs[60:63] == [0] * 3
    if source == "imu_test":
        # Six chip faces.  The chip -> policy-axis signs (QMI_TO_POLICY_SIGN) are checked in imu_test.cpp; here each
        # +1 g along a policy-sensor axis must give the body gravity of the mount transform (opposite specific force).
        gravity_for_policy_axis = [(0, -1, 0), (0, 0, 1), (1, 0, 0)]
        samples = output.splitlines()
        assert len(samples) == 6
        for sample in samples:
            fusion = Fusion()
            acceleration = list(map(float, sample.split()))
            axis = int(np.argmax(np.abs(acceleration)))
            assert sorted(np.abs(acceleration)) == [0, 0, 1]
            expected = [acceleration[axis] * value for value in gravity_for_policy_axis[axis]]
            for index in range(1):
                payload = wire.IMU.pack(b"MZI1", (index + 1) * 5000, *acceleration, 0, 0, 0)
                assert fusion.update(*wire.decode_imu(payload))
            assert fusion.ready
            np.testing.assert_allclose(fusion.gravity, expected, atol=1e-7)
    subprocess.run(base + ["-x", "c++", "-fsyntax-only", "sketch/sketch.ino"], cwd=ROOT, check=True)


@pytest.mark.skipif(not shutil.which("g++"), reason="g++ not installed")
def test_linux_mcu_configuration_contract(tmp_path):
    """Catch cross-language drift after moving numeric literals into constants."""
    binary = tmp_path / "config_contract"
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Isketch",
                    "tests/native/config_contract.cpp", "-o", str(binary)], cwd=ROOT, check=True)
    lines = subprocess.check_output([str(binary)], text=True).splitlines()
    assert list(map(int, lines[0].split())) == list(constants.MOTOR_TO_ID.values())
    assert list(map(float, lines[1].split())) == list(constants.MOTOR_SIGN.values())
    assert list(map(int, lines[2].split())) == [
        int(seconds * constants.MICROSECONDS_PER_SECOND) for seconds in (
            constants.FEEDBACK_TIMEOUT_S, constants.IMU_TIMEOUT_S, constants.MCU_SERVICE_STALE_S,
        )
    ]
    assert list(map(int, lines[3].split())) == [constants.GAIN_PROFILE_DEFAULT, constants.GAIN_PROFILE_WALK]
    assert list(map(int, lines[4].split())) == [wire.COMMAND.size, wire.STATE.size, wire.SERVICE.size,
                                              wire.REPLY.size, wire.IMU.size]
    diagnostic = wire.decode_diagnostic(bytes(map(int, lines[5].split())))
    assert [diagnostic[name] for name in wire.DIAGNOSTIC_FIELDS] == [
        1, 123, 456, wire.ALL_MASK, sum(wire.MCU_FAULT_REASONS), 789, 987,
        9, 654, sum(wire.MCU_REJECTION_REASONS), len(constants.MOTOR_TO_ID), 2,
    ]
    assert diagnostic["fault_names"] == list(wire.MCU_FAULT_REASONS.values())
    assert diagnostic["rejection_names"] == list(wire.MCU_REJECTION_REASONS.values())
    assert list(map(float, lines[6].split())) == [constants.SERVO_CENTER_POS,
                                                constants.SERVO_POSITION_MAX,
                                                constants.SERVO_POSITION_STEPS]
    assert int(lines[7]) == constants.SERVO_LIVE_KP
    assert list(map(int, lines[8].split())) == [constants.SERVO_CENTERS[name] for name in constants.MOTOR_TO_ID]
    assert int(lines[9]) == constants.IMU_CHIP_LPF_CTRL5
    assert int(lines[10]) == round(constants.POLICY_APPLY_DELAY_S * constants.MICROSECONDS_PER_SECOND)
    from mozi.capture import CAPTURE_MAX_SECONDS
    names = list(constants.MOTOR_TO_ID)
    assert list(map(int, lines[11].split())) == [
        wire.negative_sign_mask([int(constants.MOTOR_SIGN[name]) for name in names]),
        sum(1 << names.index(name) for name in constants.MOTOR_SIGN_LOCKED), wire.TELEMETRY.size, wire.MOTOR_SIGNS.size]
    assert list(map(int, lines[12].split())) == [wire.LATENCY_CONFIG.size, wire.LATENCY_HEADER.size,
        wire.LATENCY_EVENT.size, wire.LATENCY_BATCH_MAX, CAPTURE_MAX_SECONDS * 1000]
