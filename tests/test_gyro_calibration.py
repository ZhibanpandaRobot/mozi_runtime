import numpy as np
import pytest

from mozi.gyro_calibration import GyroCalibration
from mozi import wire
from test_runtime import ready_runtime


def collect(calibration, moving=False):
    calibration.start(0)
    for index in range(2001):
        gyro = [.142 + (.08 * np.sin(index / 10) if moving else 0), .081, .003]
        calibration.add(index * .01, [0, -1, 0], gyro)


def test_calibration_persists_and_rejects_moving_window(tmp_path):
    path = tmp_path / "bias.json"
    calibration = GyroCalibration(path)
    collect(calibration)
    assert calibration.state == "complete"
    np.testing.assert_allclose(GyroCalibration(path).bias, [.142, .081, .003])
    previous = path.read_bytes()
    collect(calibration, moving=True)
    assert calibration.state == "failed"
    assert path.read_bytes() == previous


def test_insufficient_samples_and_corrupt_file_rejected(tmp_path):
    calibration = GyroCalibration()
    calibration.start(0)
    calibration.add(21, [0, -1, 0], [.1, .08, 0])
    assert calibration.state == "failed"
    path = tmp_path / "bad.json"
    path.write_text('{"version": 1, "frame": "body", "bias_rad_s": [0,0,0]}')
    with pytest.raises(ValueError):
        GyroCalibration(path)


def test_calibration_rejects_non_upright_pose():
    calibration = GyroCalibration()
    calibration.start(0)
    for index in range(151):
        calibration.add(index * .01, [0, 0, 1], [.14, .08, 0])
    assert calibration.state == "failed"
    assert "upright_cos" in calibration.measurement
    np.testing.assert_array_equal(calibration.bias, 0)


def test_runtime_corrects_policy_and_gravity_preserves_raw_and_real_motion():
    runtime, clock = ready_runtime((0, -1, 0))
    runtime.calibrate_gyro()
    with pytest.raises(ValueError, match="Finish or cancel"):
        runtime.set_mode("neutral")
    for index in range(2002):
        clock.now += .01
        runtime.received_at = clock.now  # Fresh, disarmed MCU acknowledgement.
        runtime.receive_imu(wire.IMU.pack(b"MZI1", 260000 + index * 10000,
                                        0, -1, 0, .142, .081, .003))
    assert runtime.gyro_calibration.state == "complete"
    np.testing.assert_allclose(runtime.fusion.raw_gyro, 0, atol=1e-7)
    np.testing.assert_allclose(runtime.fusion.gravity, [0, 0, -1], atol=1e-7)
    np.testing.assert_allclose(runtime.status()["uncorrected_gyro_rad_s"], [.142, .081, .003], atol=1e-7)
    runtime.receive_imu(wire.IMU.pack(b"MZI1", 20300000, 0, -1, 0, .342, .081, .003))
    np.testing.assert_allclose(runtime.fusion.raw_gyro, [.2, 0, 0], atol=1e-7)


def test_runtime_deduplicates_and_aborts_on_sample_gap():
    runtime, clock = ready_runtime((0, -1, 0))
    runtime.calibrate_gyro()
    packet = wire.IMU.pack(b"MZI1", 260000, 0, -1, 0, .14, .08, 0)
    runtime.receive_imu(packet)
    runtime.receive_imu(packet)
    assert len(runtime.gyro_calibration.samples) == 1
    runtime.receive_imu(wire.IMU.pack(b"MZI1", 300000, 0, -1, 0, .14, .08, 0))
    assert runtime.gyro_calibration.state == "failed"
    np.testing.assert_array_equal(runtime.gyro_calibration.bias, 0)


def test_runtime_rejects_armed_calibration_and_times_out():
    runtime, clock = ready_runtime()
    runtime.mode = "neutral"
    with pytest.raises(ValueError, match="Disarm"):
        runtime.calibrate_gyro()
    runtime.mode = "disarmed"
    runtime.calibrate_gyro()
    clock.now += 1
    assert runtime.status()["gyro_calibration"]["state"] == "failed"


def test_save_failure_does_not_apply_new_bias(tmp_path, monkeypatch):
    import mozi.gyro_calibration as module
    calibration = GyroCalibration(tmp_path / "bias.json")
    def fail_replace(*args):
        raise OSError("disk unavailable")
    monkeypatch.setattr(module.os, "replace", fail_replace)
    with pytest.raises(OSError):
        collect(calibration)
    np.testing.assert_array_equal(calibration.bias, 0)
    assert not list(tmp_path.iterdir())


def test_restart_applies_saved_bias_to_first_sample(tmp_path):
    from test_runtime import Bridge, Clock
    from mozi.runtime import Runtime
    path = tmp_path / "bias.json"
    collect(GyroCalibration(path))
    runtime = Runtime(Bridge(), Clock(), gyro_calibration_path=path)
    runtime.receive_imu(wire.IMU.pack(b"MZI1", 10000, 0, -1, 0, .142, .081, .003))
    np.testing.assert_allclose(runtime.fusion.raw_gyro, 0, atol=1e-7)
    np.testing.assert_allclose(runtime.status()["gyro_rad_s"], [.142, .081, .003], atol=1e-7)


def test_static_accel_calibration_feeds_fusion_and_keeps_raw_in_capture():
    """a_corrected = (a_raw - offset) / scale enters the gravity fusion; the capture keeps both values."""
    runtime, clock = ready_runtime()
    runtime.accel_calibration.scale = np.array([1.0, 1.0, 0.890])
    runtime.accel_calibration._cache()
    seen = []
    original = runtime.fusion.update
    def spy(sample_us, acceleration, gyro):
        seen.append(list(acceleration)); return original(sample_us, acceleration, gyro)
    runtime.fusion.update = spy
    submitted = []
    runtime.capture.wants = lambda stream: stream == "imu"
    runtime.capture.submit = lambda stream, record: submitted.append(record)
    runtime.receive_imu(wire.IMU.pack(b"MZI1", 9_000_000, 0.0, 0.0, -0.89, 0, 0, 0))
    assert seen and np.allclose(seen[-1], [0.0, 0.0, -1.0], atol=1e-6)
    assert np.allclose(submitted[-1]["acceleration_g"], [0.0, 0.0, -0.89], atol=1e-6)
    assert np.allclose(submitted[-1]["acceleration_corrected_g"], [0.0, 0.0, -1.0], atol=1e-6)
