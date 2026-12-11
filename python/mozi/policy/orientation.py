"""Pure-NumPy SO(3) / quaternion orientation utilities for policy observations.

Follows the MuJoCo / mjlab wxyz quaternion convention and right-handed body axes
(X forward, Y left, Z up) used by ``mozi.imu`` and ``mozi_rl``.
"""

from __future__ import annotations

import math

import numpy as np


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert wxyz quaternion(s) ``(..., 4)`` to 3x3 rotation matrix(es) ``(..., 3, 3)``."""
    arr = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    arr = arr / np.clip(norm, 1e-12, None)
    w, x, y, z = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    mat = np.empty(arr.shape[:-1] + (3, 3), dtype=np.float64)
    mat[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    mat[..., 0, 1] = 2.0 * (xy - wz)
    mat[..., 0, 2] = 2.0 * (xz + wy)
    mat[..., 1, 0] = 2.0 * (xy + wz)
    mat[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    mat[..., 1, 2] = 2.0 * (yz - wx)
    mat[..., 2, 0] = 2.0 * (xz - wy)
    mat[..., 2, 1] = 2.0 * (yz + wx)
    mat[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return mat


def yaw_from_quat(q: np.ndarray) -> float:
    """Extract ZYX world-Z yaw angle (rad) from a wxyz quaternion."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_to_pi(angle: float) -> float:
    """Wrap an angle in radians into ``[-pi, pi)``."""
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def rot_z_mats(yaws: np.ndarray) -> np.ndarray:
    """Convert yaw angles ``(N,)`` to Z-axis rotation matrices ``(N, 3, 3)``."""
    arr = np.asarray(yaws, dtype=np.float64)
    c = np.cos(arr)
    s = np.sin(arr)
    mats = np.zeros((len(arr), 3, 3), dtype=np.float64)
    mats[:, 0, 0] = c
    mats[:, 0, 1] = -s
    mats[:, 1, 0] = s
    mats[:, 1, 1] = c
    mats[:, 2, 2] = 1.0
    return mats


def relative_ori_rot6d_from_mats(
    root_mat: np.ndarray,
    target_mats_2col: np.ndarray,
    yaw_shifts: np.ndarray | float | None = None,
) -> np.ndarray:
    """Fast path using precomputed ``(N, 3, 2)`` target rotation matrix columns."""
    rt = np.asarray(root_mat, dtype=np.float64).T
    if yaw_shifts is None:
        rel = rt @ target_mats_2col
        return rel.reshape(-1).astype(np.float32)
    if isinstance(yaw_shifts, (int, float)):
        # Associative collapse: R_root.T @ (R_z(dy) @ T_i) == (R_root.T @ R_z(dy)) @ T_i
        c = math.cos(yaw_shifts)
        s = math.sin(yaw_shifts)
        m = np.empty((3, 3), dtype=np.float64)
        c0 = rt[:, 0]
        c1 = rt[:, 1]
        m[:, 0] = c * c0 + s * c1
        m[:, 1] = -s * c0 + c * c1
        m[:, 2] = rt[:, 2]
        rel = m @ target_mats_2col
        return rel.reshape(-1).astype(np.float32)
    tgt = rot_z_mats(yaw_shifts) @ target_mats_2col
    rel = rt @ tgt
    return rel.reshape(-1).astype(np.float32)


def relative_ori_rot6d(
    root_mat: np.ndarray,
    target_quats: np.ndarray,
    yaw_shifts: np.ndarray | None = None,
) -> np.ndarray:
    """Compute relative 6D orientations ``(N * 6,)`` of targets in the robot root frame."""
    tgt_mats = quat_to_mat(target_quats)[:, :, :2]
    return relative_ori_rot6d_from_mats(root_mat, tgt_mats, yaw_shifts)


def trunk_mat_scalars(gravity_body, yaw: float) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Compute the 9 row-major scalars of ``R_trunk = R_z(yaw) @ R_y(pitch) @ R_x(roll)`` without ndarray alloc."""
    if len(gravity_body) != 3:
        raise ValueError("gravity_body must be a finite 3-vector")
    gx, gy, gz = float(gravity_body[0]), float(gravity_body[1]), float(gravity_body[2])
    if not (math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gz)):
        raise ValueError("gravity_body must be a finite 3-vector")
    norm = math.sqrt(gx * gx + gy * gy + gz * gz)
    if norm < 1e-6:
        raise ValueError("gravity_body norm is too small")
    inv_n = 1.0 / norm
    gx *= inv_n
    gy *= inv_n
    gz *= inv_n
    # Algebraic trig elimination: pitch = atan2(gx, hypot(gy, gz)), roll = atan2(-gy, -gz).
    h = math.hypot(gy, gz)
    inv_rp = 1.0 / math.hypot(gx, h)
    cp = h * inv_rp
    sp = gx * inv_rp
    if h > 1e-12:
        inv_h = 1.0 / h
        sr = -gy * inv_h
        cr = -gz * inv_h
    else:
        roll = math.atan2(-gy, -gz)
        cr, sr = math.cos(roll), math.sin(roll)
    if yaw == 0.0:
        return (
            cp,   sp * sr,  sp * cr,
            0.0,  cr,      -sr,
            -sp,  cp * sr,  cp * cr,
        )
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
        sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
        -sp,     cp * sr,                cp * cr,
    )


def trunk_mat_from_gravity_and_yaw(gravity_body, yaw: float) -> np.ndarray:
    """Reconstruct ``R_trunk = R_z(yaw) @ R_y(pitch) @ R_x(roll)`` from body gravity and yaw.

    Satisfies ``R_trunk.T @ [0, 0, -1] == gravity_body / norm(gravity_body)`` and
    ``atan2(R_trunk[1, 0], R_trunk[0, 0]) == wrap_to_pi(yaw)`` for ``|pitch| < pi/2``.
    """
    r = trunk_mat_scalars(gravity_body, yaw)
    return np.array([r[0:3], r[3:6], r[6:9]], dtype=np.float64)


def propagate_yaw_so3_scalars(rm: tuple[float, ...], gyro_body, dt: float) -> float:
    """Scalar fast-path for ``propagate_yaw_so3`` avoiding 2D ndarray indexing."""
    if len(gyro_body) != 3:
        raise ValueError("gyro_body must be a finite 3-vector")
    ox, oy, oz = float(gyro_body[0]), float(gyro_body[1]), float(gyro_body[2])
    if not (math.isfinite(ox) and math.isfinite(oy) and math.isfinite(oz)):
        raise ValueError("gyro_body must be a finite 3-vector")
    if not math.isfinite(dt) or dt < 0.0:
        raise ValueError("dt must be finite and nonnegative")
    wx, wy, wz = ox * dt, oy * dt, oz * dt
    theta = math.sqrt(wx * wx + wy * wy + wz * wz)
    if theta < 1e-8:
        c1, c2 = 1.0, 0.5
    else:
        c1 = math.sin(theta) / theta
        c2 = (1.0 - math.cos(theta)) / (theta * theta)
    d00 = 1.0 - c2 * (wy * wy + wz * wz)
    d10 = c1 * wz + c2 * (wx * wy)
    d20 = -c1 * wy + c2 * (wx * wz)
    rn00 = rm[0] * d00 + rm[1] * d10 + rm[2] * d20
    rn10 = rm[3] * d00 + rm[4] * d10 + rm[5] * d20
    return math.atan2(rn10, rn00)


def propagate_yaw_so3(root_mat: np.ndarray, gyro_body, dt: float) -> float:
    """Advance yaw over ``dt`` by exact SO(3) body-rate integration ``R_next = R @ exp([w]_x dt)``."""
    if len(gyro_body) != 3:
        raise ValueError("gyro_body must be a finite 3-vector")
    ox, oy, oz = float(gyro_body[0]), float(gyro_body[1]), float(gyro_body[2])
    if not (math.isfinite(ox) and math.isfinite(oy) and math.isfinite(oz)):
        raise ValueError("gyro_body must be a finite 3-vector")
    if not math.isfinite(dt) or dt < 0.0:
        raise ValueError("dt must be finite and nonnegative")
    wx, wy, wz = ox * dt, oy * dt, oz * dt
    theta = math.sqrt(wx * wx + wy * wy + wz * wz)
    if theta < 1e-8:
        c1, c2 = 1.0, 0.5
    else:
        c1 = math.sin(theta) / theta
        c2 = (1.0 - math.cos(theta)) / (theta * theta)
    # Only the first column of dR = I + c1 * K + c2 * K^2 contributes to R_next[:, 0].
    d00 = 1.0 - c2 * (wy * wy + wz * wz)
    d10 = c1 * wz + c2 * (wx * wy)
    d20 = -c1 * wy + c2 * (wx * wz)
    rm = root_mat
    rn00 = float(rm[0, 0]) * d00 + float(rm[0, 1]) * d10 + float(rm[0, 2]) * d20
    rn10 = float(rm[1, 0]) * d00 + float(rm[1, 1]) * d10 + float(rm[1, 2]) * d20
    return math.atan2(rn10, rn00)
