"""Multi-orientation accelerometer calibration: fit, session gates, persistence and runtime integration."""
import json

import numpy as np
import pytest

from mozi import wire
from mozi.accel_calibration import (
    AccelCalibration, fit_offset_scale, STATE_COMPLETE, STATE_LOADED, STATE_UNCALIBRATED,
)
from mozi.constants import ACCEL_CAL_MIN_POSES, ACCEL_CAL_SECONDS, ACCEL_CAL_MIN_SAMPLES
from test_runtime import Bridge, Clock, ready_runtime

TRUE_OFFSET = np.array([0.0332, 0.0656, -0.0994])
TRUE_SCALE = np.array([0.9997, 1.0018, 0.9911])
SAMPLE_PERIOD_S = ACCEL_CAL_SECONDS / (ACCEL_CAL_MIN_SAMPLES + 10)
# Six faces plus two diagonals: every axis seen at +-1 g, and every pair more than 20 deg apart.
DIRECTIONS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), (1, 1, 1), (-1, 1, -1)]


def raw_reading(direction):
    """Raw sensor mean for a unit gravity direction under the TRUE_OFFSET / TRUE_SCALE model."""
    unit = np.asarray(direction, dtype=float)
    unit /= np.linalg.norm(unit)
    return unit * TRUE_SCALE + TRUE_OFFSET


def capture_pose(cal, now, acceleration, jitter=0.0, gyro_jitter=0.0):
    """Feed one full static window; returns (accepted, time after the window)."""
    cal.capture(now)
    rng = np.random.default_rng(0)
    accepted = False
    while cal.collecting:
        sample = np.asarray(acceleration) + jitter * rng.standard_normal(3)
        gyro = gyro_jitter * rng.standard_normal(3)
        accepted = cal.add(now, sample, gyro)
        now += SAMPLE_PERIOD_S
    return accepted, now


def full_session(cal, directions=DIRECTIONS):
    cal.start()
    now = 0.0
    for direction in directions:
        accepted, now = capture_pose(cal, now, raw_reading(direction))
        assert accepted, cal.error
    return now


def test_fit_recovers_offset_and_scale():
    offset, scale, residual = fit_offset_scale([raw_reading(d) for d in DIRECTIONS])
    np.testing.assert_allclose(offset, TRUE_OFFSET, atol=1e-6)
    np.testing.assert_allclose(scale, TRUE_SCALE, atol=1e-6)
    assert np.max(np.abs(residual)) < 1e-6


def test_uncalibrated_is_identity():
    cal = AccelCalibration()
    assert cal.state == STATE_UNCALIBRATED
    assert cal.correct((0.1, -0.2, 0.9)) == pytest.approx((0.1, -0.2, 0.9))


def test_session_solve_persists_backs_up_and_reloads(tmp_path):
    path = tmp_path / "accel.json"
    cal = AccelCalibration(path)
    full_session(cal)
    assert cal.ready()
    assert cal.solve()
    assert cal.state == STATE_COMPLETE and not cal.session
    np.testing.assert_allclose(cal.correct(raw_reading((0, 0, -1))), (0, 0, -1), atol=1e-6)
    record = json.loads(path.read_text())
    assert record["version"] == 1 and record["frame"] == "policy_sensor"
    assert len(record["orientations"]) == len(DIRECTIONS)

    full_session(cal)
    assert cal.solve()
    assert path.with_suffix(".previous.json").exists()

    loaded = AccelCalibration(path)
    assert loaded.state == STATE_LOADED
    np.testing.assert_allclose(loaded.offset, TRUE_OFFSET, atol=1e-6)


def test_moving_duplicate_and_insufficient_coverage_are_rejected():
    cal = AccelCalibration()
    cal.start()
    accepted, now = capture_pose(cal, 0.0, raw_reading((0, 0, -1)), jitter=0.2)
    assert not accepted and "not static" in cal.error
    accepted, now = capture_pose(cal, now, raw_reading((0, 0, -1)), gyro_jitter=0.5)
    assert not accepted and "not static" in cal.error
    accepted, now = capture_pose(cal, now, raw_reading((0, 0, -1)))
    assert accepted
    accepted, now = capture_pose(cal, now, raw_reading((0.1, 0, -1)))
    assert not accepted and "within" in cal.error
    assert not cal.ready()
    with pytest.raises(ValueError, match="missing"):
        cal.solve()
    cal.undo()
    assert cal.poses == []


def test_out_of_range_fit_is_rejected_and_keeps_session(tmp_path):
    path = tmp_path / "accel.json"
    cal = AccelCalibration(path)
    cal.start()
    now = 0.0
    for direction in DIRECTIONS:
        accepted, now = capture_pose(cal, now, np.asarray(direction, float) / np.linalg.norm(direction) * 1.3)
        assert accepted
    assert not cal.solve()
    assert cal.result["rejected"] and "rejected" in cal.error
    assert cal.session and cal.state == STATE_UNCALIBRATED and not path.exists()


def test_corrupt_file_refuses_to_load(tmp_path):
    path = tmp_path / "accel.json"
    path.write_text(json.dumps(dict(version=1, frame="policy_sensor", offset_g=[0.5, 0, 0], scale=[1, 1, 1])))
    with pytest.raises(ValueError, match="Invalid accelerometer calibration file"):
        AccelCalibration(path)


def test_runtime_api_collects_raw_samples_and_applies_solution(tmp_path):
    runtime, clock = ready_runtime((0, -1, 0))
    runtime.accel_calibration = AccelCalibration(tmp_path / "accel.json")
    assert runtime.calibrate_accel("start")["session"]["active"]
    sample_us = runtime.fusion.previous_us  # continue the stream: a jump would void the orientation as a gap
    for direction in DIRECTIONS:
        runtime.calibrate_accel("capture")
        reading = raw_reading(direction)
        while runtime.accel_calibration.collecting:
            sample_us += 5000
            clock.now += SAMPLE_PERIOD_S
            runtime.receive_imu(wire.IMU.pack(b"MZI1", sample_us, *reading, 0, 0, 0))
    status = runtime.calibrate_accel("solve")
    assert status["state"] == STATE_COMPLETE, status["error"]
    full = runtime.status()
    np.testing.assert_allclose(full["imu_accel_offset_g"], TRUE_OFFSET, atol=1e-4)
    assert full["accel_calibration"]["state"] == STATE_COMPLETE


def test_runtime_refuses_calibration_while_policy_runs():
    runtime = ready_runtime((0, -1, 0))[0]
    runtime.mode = "walk"
    with pytest.raises(ValueError, match="Stop the walk"):
        runtime.calibrate_accel("start")
    assert runtime.calibrate_accel("cancel")["session"]["active"] is False
