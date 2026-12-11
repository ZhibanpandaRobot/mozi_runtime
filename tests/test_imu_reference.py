"""Compare the deployed QMI axis contract and filter with a body-frame oracle."""

import math

import numpy as np

from mozi.imu import Fusion, sensor_to_body


def test_qmi_mount_matches_reference_body_axes():
    # Chip -> MCU sensor frame -> body frame, vs the independent reference
    # QMI mapping. Acceleration is specific force, so gravity has the opposite sign.
    for raw in np.eye(3):
        sensor = [raw[0], -raw[1], -raw[2]]
        np.testing.assert_allclose(sensor_to_body(sensor), [raw[2], raw[0], raw[1]], atol=1e-12)
        np.testing.assert_allclose(-sensor_to_body(sensor), [-raw[2], -raw[0], -raw[1]], atol=1e-12)


def test_dynamic_fusion_matches_body_frame_reference_from_first_sample_and_gap():
    fusion = Fusion()
    gravity = filtered_gyro = None
    timestamp_us = 0
    for index in range(800):
        # Include variable intervals and a long interruption to exercise reset.
        interval_us = 150_000 if index == 400 else (5_000 if index % 2 else 10_000)
        timestamp_us += interval_us
        t = timestamp_us / 1_000_000
        accel = np.array([.12 * math.sin(t), .98, .14 * math.cos(t)])
        gyro = np.array([.3 * math.sin(t), -.2 * math.cos(t), .17])
        assert fusion.update(timestamp_us,
                             [accel[0], -accel[1], -accel[2]],
                             [gyro[0], -gyro[1], -gyro[2]])
        body_accel = np.array([-accel[2], -accel[0], -accel[1]])  # Gravity convention.
        body_gyro = np.array([gyro[2], gyro[0], gyro[1]])
        norm = np.linalg.norm(body_accel)
        if gravity is None or interval_us > 100_000:
            gravity = body_accel / norm
            filtered_gyro = body_gyro
        else:
            dt = max(.001, min(interval_us / 1_000_000, .1))
            predicted = gravity - dt * np.cross(body_gyro, gravity)
            predicted /= np.linalg.norm(predicted)
            trust = max(0., 1. - abs(norm - 1.) / .2)
            gain = (1. - math.exp(-dt / .3)) * trust
            gravity = (1. - gain) * predicted + gain * body_accel / norm
            gravity /= np.linalg.norm(gravity)
            retain = .5 ** (dt / .01)
            filtered_gyro = retain * filtered_gyro + (1. - retain) * body_gyro
        np.testing.assert_allclose(fusion.gravity, gravity, atol=1e-12)
        np.testing.assert_allclose(fusion.gyro, filtered_gyro, atol=1e-12)


def test_invalid_acceleration_cannot_make_fusion_ready_on_reset():
    fusion = Fusion()
    assert not fusion.update(10000, [0, 0, 0], [0, 0, 0])
    assert not fusion.ready
    assert fusion.update(20000, [0, -1, 0], [0, 0, 0])
    assert fusion.ready
    assert not fusion.update(200000, [0, 0, 0], [0, 0, 0])
    assert not fusion.ready
