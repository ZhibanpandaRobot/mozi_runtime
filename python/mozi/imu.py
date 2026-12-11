"""Timestamped gravity complementary fusion in the configured body frame."""

import math

import numpy as np
from ahrs.common.orientation import acc2q

from mozi.constants import (
    IMU_MOUNT_QUAT, IMU_PERIOD_S, UINT32_MASK, MICROSECONDS_PER_SECOND,
    IMU_MIN_ACCEL_NORM, IMU_MIN_DT_S,
    WORLD_GRAVITY, IMU_RESET_GAP_S, IMU_MAX_DT_S, IMU_GRAVITY_TAU_S,
    IMU_ACCEL_TRUST_BAND_G, IMU_GYRO_ALPHA, IMU_FILTER_REFERENCE_S,
)
from mozi.wire import newer


def _quat_to_rot_flat(quaternion):
    """Precompute the 3x3 rotation matrix rows for R(quaternion) as 9 scalars."""
    w, x, y, z = float(quaternion[0]), float(quaternion[1]), float(quaternion[2]), float(quaternion[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (
        1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy),
        2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
        2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy),
    )


_CACHED_MOUNT_QUAT = IMU_MOUNT_QUAT
_MOUNT_ROT = _quat_to_rot_flat(IMU_MOUNT_QUAT)


def _mount_rot():
    """Return cached 3x3 scalars for IMU_MOUNT_QUAT, invalidating if monkeypatched."""
    global _CACHED_MOUNT_QUAT, _MOUNT_ROT
    if IMU_MOUNT_QUAT is not _CACHED_MOUNT_QUAT and IMU_MOUNT_QUAT != _CACHED_MOUNT_QUAT:
        _CACHED_MOUNT_QUAT = IMU_MOUNT_QUAT
        _MOUNT_ROT = _quat_to_rot_flat(IMU_MOUNT_QUAT)
    return _MOUNT_ROT


def imu_quat_to_body(quaternion):
    """Compose sensor orientation with the inverse mounting quaternion (w,x,y,z)."""
    scalar, first, second, third = quaternion
    mount_scalar, mount_first, mount_second, mount_third = IMU_MOUNT_QUAT
    mount_first, mount_second, mount_third = -mount_first, -mount_second, -mount_third
    return (
        scalar * mount_scalar - first * mount_first - second * mount_second - third * mount_third,
        scalar * mount_first + first * mount_scalar + second * mount_third - third * mount_second,
        scalar * mount_second - first * mount_third + second * mount_scalar + third * mount_first,
        scalar * mount_third + first * mount_second - second * mount_first + third * mount_scalar,
    )


def quat_apply_inverse(quaternion, vector):
    """Rotate a world vector into the quaternion frame without changing its norm."""
    qw, qx, qy, qz = float(quaternion[0]), float(quaternion[1]), float(quaternion[2]), float(quaternion[3])
    vx, vy, vz = float(vector[0]), float(vector[1]), float(vector[2])
    # cross = 2 * (q_vec x v)
    cx = 2.0 * (qy * vz - qz * vy)
    cy = 2.0 * (qz * vx - qx * vz)
    cz = 2.0 * (qx * vy - qy * vx)
    # v - qw * cross + (q_vec x cross)
    return np.array((
        vx - qw * cx + (qy * cz - qz * cy),
        vy - qw * cy + (qz * cx - qx * cz),
        vz - qw * cz + (qx * cy - qy * cx),
    ), dtype=float)


def sensor_to_body_tuple(vector):
    """Apply the configured mounting rotation in pure scalars, returning a 3-tuple."""
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = _mount_rot()
    vx, vy, vz = float(vector[0]), float(vector[1]), float(vector[2])
    return (
        r00 * vx + r01 * vy + r02 * vz,
        r10 * vx + r11 * vy + r12 * vz,
        r20 * vx + r21 * vy + r22 * vz,
    )


def sensor_to_body(vector):
    """Apply the configured mounting rotation to express a vector in body axes."""
    return np.array(sensor_to_body_tuple(vector), dtype=float)


class Fusion:
    """Predict gravity with angular rate and correct it with trusted specific force.

    The source reader also fuses orientation, inside its BMI088 Madgwick driver.
    This implementation follows the hardware reference complementary filter;
    it is not an extra filter applied to an already fused quaternion.
    Fusion integrates in virtual source-sensor axes, already mapped by the MCU. Its gravity
    and filtered gyro properties use body axes, matching the hardware reference.
    Projected gravity enters the policy. The source policy consumes raw_gyro
    without the body gyro rotation/filter;
    fusion outputs must not silently replace that deployment input contract.
    Runtime subtracts an explicitly calibrated sensor bias before this class;
    raw_gyro means unfiltered fusion input, not uncorrected hardware data.
    No online zero-bias estimate or joint filtering happens here; yaw is unobserved.
    """

    def __init__(self):
        """Initialize fusion without claiming a valid sensor orientation."""
        self.previous_us = None
        self.ready = False
        self.acceleration = [0.0, 0.0, 0.0]
        self.raw_gyro = [0.0, 0.0, 0.0]
        self._sensor_gyro = [0.0, 0.0, 0.0]
        self._sensor_gravity = np.asarray(WORLD_GRAVITY, dtype=float)
        self._sgx, self._sgy, self._sgz = float(WORLD_GRAVITY[0]), float(WORLD_GRAVITY[1]), float(WORLD_GRAVITY[2])
        self._wgx = self._wgy = self._wgz = 0.0
        self._cached_mount = None
        self._cached_gravity_src = None
        self._cached_gyro_src = None
        self._gravity_tuple = (0.0, 0.0, 0.0)
        self._gravity_array = np.zeros(3, dtype=float)
        self._gyro_tuple = (0.0, 0.0, 0.0)
        self._gyro_array = np.zeros(3, dtype=float)
        self._refresh_body_cache()

    def _refresh_body_cache(self):
        rot = _mount_rot()
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = rot
        gx, gy, gz = self._sgx, self._sgy, self._sgz
        gt = (r00 * gx + r01 * gy + r02 * gz,
              r10 * gx + r11 * gy + r12 * gz,
              r20 * gx + r21 * gy + r22 * gz)
        wx, wy, wz = self._wgx, self._wgy, self._wgz
        wt = (r00 * wx + r01 * wy + r02 * wz,
              r10 * wx + r11 * wy + r12 * wz,
              r20 * wx + r21 * wy + r22 * wz)
        self._cached_mount = rot
        self._cached_gravity_src = self._sensor_gravity
        self._cached_gyro_src = self._sensor_gyro
        self._gravity_tuple = gt
        self._gravity_array = None
        self._gyro_tuple = wt
        self._gyro_array = None

    def update(self, sample_us, acceleration, gyro):
        """Admit each ordered MCU sample once; reset after a >100 ms sample gap."""
        prev = self.previous_us
        if prev is not None and not newer(sample_us, prev):
            return False
        ax, ay, az = float(acceleration[0]), float(acceleration[1]), float(acceleration[2])
        wx, wy, wz = float(gyro[0]), float(gyro[1]), float(gyro[2])
        if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az) and
                math.isfinite(wx) and math.isfinite(wy) and math.isfinite(wz)):
            raise ValueError("Non-finite IMU sample")
        delta = (IMU_PERIOD_S if prev is None else
                 ((sample_us - prev) & UINT32_MASK) / MICROSECONDS_PER_SECOND)
        self.previous_us = sample_us
        acc = self.acceleration
        acc[0], acc[1], acc[2] = ax, ay, az
        rg = self.raw_gyro
        rg[0], rg[1], rg[2] = wx, wy, wz
        norm = math.sqrt(ax * ax + ay * ay + az * az)
        # Match the reference: initialize (and recover after a long gap) from
        # the first valid sample, rather than averaging a startup window.
        if not self.ready or delta > IMU_RESET_GAP_S:
            self._wgx, self._wgy, self._wgz = wx, wy, wz
            if self._sensor_gyro is self._cached_gyro_src:
                sg_gyro = self._sensor_gyro
                sg_gyro[0], sg_gyro[1], sg_gyro[2] = wx, wy, wz
            else:
                self._sensor_gyro = [wx, wy, wz]
            if norm < IMU_MIN_ACCEL_NORM:
                self.ready = False
                self._refresh_body_cache()
                return False
            inv_norm = -1.0 / norm
            self._sgx, self._sgy, self._sgz = ax * inv_norm, ay * inv_norm, az * inv_norm
            if self._sensor_gravity is self._cached_gravity_src and isinstance(self._sensor_gravity, np.ndarray):
                self._sensor_gravity[0] = self._sgx
                self._sensor_gravity[1] = self._sgy
                self._sensor_gravity[2] = self._sgz
            else:
                self._sensor_gravity = np.array((self._sgx, self._sgy, self._sgz), dtype=float)
            self.ready = True
            self._refresh_body_cache()
            return True

        dt = IMU_MAX_DT_S if delta > IMU_MAX_DT_S else (IMU_MIN_DT_S if delta < IMU_MIN_DT_S else delta)
        # Honor any direct external assignment to _sensor_gravity (e.g. test helpers).
        if self._sensor_gravity is not self._cached_gravity_src:
            self._sgx, self._sgy, self._sgz = (
                float(self._sensor_gravity[0]), float(self._sensor_gravity[1]), float(self._sensor_gravity[2])
            )
            self._sensor_gravity = np.array((self._sgx, self._sgy, self._sgz), dtype=float)
        gx, gy, gz = self._sgx, self._sgy, self._sgz
        # A world-fixed gravity vector obeys dg/dt = -omega cross g.
        px = gx + dt * (wz * gy - wy * gz)
        py = gy + dt * (wx * gz - wz * gx)
        pz = gz + dt * (wy * gx - wx * gy)
        pnorm = math.sqrt(px * px + py * py + pz * pz)
        px /= pnorm
        py /= pnorm
        pz /= pnorm
        if norm >= IMU_MIN_ACCEL_NORM:
            trust = 1.0 - abs(norm - 1.0) / IMU_ACCEL_TRUST_BAND_G
            if trust > 0.0:
                gain = -math.expm1(-dt / IMU_GRAVITY_TAU_S) * trust
                one_minus = 1.0 - gain
                gn = gain / norm
                # Specific force points opposite to gravity for a stationary sensor.
                px = one_minus * px - gn * ax
                py = one_minus * py - gn * ay
                pz = one_minus * pz - gn * az
        pnorm2 = math.sqrt(px * px + py * py + pz * pz)
        self._sgx, self._sgy, self._sgz = px / pnorm2, py / pnorm2, pz / pnorm2
        sg = self._sensor_gravity
        sg[0], sg[1], sg[2] = self._sgx, self._sgy, self._sgz
        retain = IMU_GYRO_ALPHA ** (dt / IMU_FILTER_REFERENCE_S)
        inv_retain = 1.0 - retain
        self._wgx = retain * self._wgx + inv_retain * wx
        self._wgy = retain * self._wgy + inv_retain * wy
        self._wgz = retain * self._wgz + inv_retain * wz
        if self._sensor_gyro is self._cached_gyro_src:
            sgy = self._sensor_gyro
            sgy[0], sgy[1], sgy[2] = self._wgx, self._wgy, self._wgz
        else:
            self._sensor_gyro = [self._wgx, self._wgy, self._wgz]
        self._refresh_body_cache()
        return True

    def _sync_gravity_cache(self):
        rot = _mount_rot()
        if self._sensor_gravity is not self._cached_gravity_src or rot is not self._cached_mount:
            self._sgx, self._sgy, self._sgz = (
                float(self._sensor_gravity[0]), float(self._sensor_gravity[1]), float(self._sensor_gravity[2])
            )
            self._refresh_body_cache()

    def _sync_gyro_cache(self):
        rot = _mount_rot()
        if self._sensor_gyro is not self._cached_gyro_src or rot is not self._cached_mount:
            self._wgx, self._wgy, self._wgz = (
                float(self._sensor_gyro[0]), float(self._sensor_gyro[1]), float(self._sensor_gyro[2])
            )
            self._refresh_body_cache()

    @property
    def quaternion(self):
        """Gravity-derived sensor tilt (w,x,y,z), yaw zero; not full heading fusion."""
        return acc2q(-np.asarray(self._sensor_gravity, dtype=float))

    @property
    def gyro_tuple(self):
        """Fast immutable tuple view of smoothed body-frame angular velocity."""
        self._sync_gyro_cache()
        return self._gyro_tuple

    @property
    def gravity_tuple(self):
        """Fast immutable tuple view of projected gravity in body axes."""
        self._sync_gravity_cache()
        return self._gravity_tuple

    @property
    def gyro(self):
        """Smoothed base angular velocity in the configured body axes."""
        self._sync_gyro_cache()
        arr = self._gyro_array
        if arr is None:
            arr = np.array(self._gyro_tuple, dtype=float)
            self._gyro_array = arr
        return arr

    @property
    def gravity(self):
        """Projected gravity in the same configured body axes as gyro."""
        self._sync_gravity_cache()
        arr = self._gravity_array
        if arr is None:
            arr = np.array(self._gravity_tuple, dtype=float)
            self._gravity_array = arr
        return arr
