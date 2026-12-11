import numpy as np

from mozi.imu import Fusion, imu_quat_to_body, quat_apply_inverse, sensor_to_body
from mozi import wire
from mozi.constants import IMU_MOUNT_QUAT


def test_installed_axes_match_body_convention():
    """Compose the chip-to-policy rotation with the retained mounting transform."""
    inverse_mount = (IMU_MOUNT_QUAT[0], *(-value for value in IMU_MOUNT_QUAT[1:]))
    for chip_vector in np.eye(3):
        policy_vector = chip_vector * [1, -1, -1]
        expected_body = [chip_vector[2], chip_vector[0], chip_vector[1]]
        np.testing.assert_allclose(quat_apply_inverse(inverse_mount, policy_vector), expected_body)


def test_installed_tilt_gravity():
    """An off-axis static sample must preserve tilt, not merely pass the upright gate."""
    chip_acceleration = np.array([0.3, 0.8, -0.4])
    fusion = Fusion()
    for index in range(1):
        fusion.update((index + 1) * 5000, chip_acceleration * [1, -1, -1], [0, 0, 0])
    expected_gravity = np.array([0.4, -0.3, -0.8]) / np.linalg.norm(chip_acceleration)
    np.testing.assert_allclose(fusion.gravity, expected_gravity, atol=1e-7)


def test_mounting():
    quaternion = (0.5, -0.5, -0.5, 0.5)
    np.testing.assert_allclose(imu_quat_to_body(quaternion), [1, 0, 0, 0])
    np.testing.assert_allclose(quat_apply_inverse([1, 0, 0, 0], [0, 0, -1]), [0, 0, -1])


def test_forward_and_backward_lean_preserve_physical_pitch_direction():
    # X forward, Y left, Z up: forward lean has positive gravity X.
    # Construct chip specific force directly from the installed physical axes.
    for pitch in np.deg2rad([-15, 15]):
        chip_acceleration = [0, np.cos(pitch), -np.sin(pitch)]
        fusion = Fusion()
        assert fusion.update(10000, np.asarray(chip_acceleration) * [1, -1, -1], [0, 0, 0])
        expected = [np.sin(pitch), 0, -np.cos(pitch)]
        np.testing.assert_allclose(fusion.gravity, expected, atol=1e-12)
        np.testing.assert_allclose(np.arctan2(fusion.gravity[0], -fusion.gravity[2]), pitch)


def test_wrapping_timestamps_are_ordered_and_admitted_once():
    fusion = Fusion()
    stamp = 0xFFFF0000
    for _ in range(2):
        stamp = (stamp + 5000) & 0xFFFFFFFF
        assert fusion.update(stamp, [-1, 0, 0], [0, 0, 0])
    assert fusion.ready
    assert not fusion.update(stamp, [-1, 0, 0], [0, 0, 0])
    assert not fusion.update((stamp - 5000) & 0xFFFFFFFF, [-1, 0, 0], [0, 0, 0])


def test_constant_gyro_bias_leaves_a_bounded_tilt_error():
    """Accelerometer correction bounds the drift that weakly gained fusion let run.

    The bias magnitude is the stationary rate seen in a recorded export, used
    here as a synthetic input. It is not a calibration constant for any board.
    """
    fusion = Fusion()
    upright = [0.0, -1.0, 0.0]
    stamp = 0
    for _ in range(1):
        stamp += 5000
        fusion.update(stamp, upright, [0, 0, 0])
    for _ in range(4000):  # 20 s at the 200 Hz MCU sample rate.
        stamp += 5000
        assert fusion.update(stamp, upright, [-0.14, 0.096, 0.0])
    tilt = np.degrees(np.arccos(np.clip(np.dot(fusion.gravity, [0, 0, -1]), -1.0, 1.0)))
    assert tilt < 5.0


def test_fusion_body_output_is_distinct_from_source_policy_sensor_input():
    """Body fusion is for attitude/display; the source policy uses raw sensor gyro."""
    fusion = Fusion()
    upright = [0.0, -1.0, 0.0]
    stamp = 0
    for _ in range(1):
        stamp += 5000
        assert fusion.update(*wire.decode_imu(wire.IMU.pack(b"MZI1", stamp, *upright, 0, 0, 0)))
    assert fusion.ready
    np.testing.assert_allclose(fusion.gravity, [0, 0, -1], atol=1e-7)
    sensor_gyro = [np.pi, -np.pi / 2, 0.25]
    for _ in range(60):  # Let the gyro EMA settle on the constant sample.
        stamp += 5000
        assert fusion.update(*wire.decode_imu(wire.IMU.pack(b"MZI1", stamp, *upright, *sensor_gyro)))
    # A valid fusion rotation must not imply that source policy inputs rotate too.
    np.testing.assert_allclose(fusion.gyro, sensor_to_body(sensor_gyro), atol=1e-4)
    np.testing.assert_allclose(fusion.raw_gyro, sensor_gyro, atol=1e-6)
    assert not np.allclose(fusion.gyro, sensor_gyro, atol=1e-3)


def test_gravity_projection_matches_source_quaternion_composition():
    """Yaw-free tilt reconstruction preserves the source projected-gravity formula."""
    for acceleration in ([0, -1, 0], [-.2, -.8, .3], [.3, .4, .8]):
        fusion = Fusion()
        for index in range(20):
            assert fusion.update((index + 1) * 10000, acceleration, [.1, -.2, .3])
            from_quaternion = quat_apply_inverse(imu_quat_to_body(fusion.quaternion), [0, 0, -1])
            np.testing.assert_allclose(from_quaternion, fusion.gravity, atol=1e-12)
