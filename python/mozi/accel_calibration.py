"""Multi-orientation static accelerometer calibration in policy-sensor axes (web-driven, persisted like the gyro bias).

Model (per axis, in g):

    a_corrected = (a_raw - offset) / scale

At rest |a_corrected| must be 1 g in every orientation, so holding the robot still in several orientations (each
sensor axis seen from both sides) determines the 3 offsets and 3 scales.  The orientations need not be axis-aligned.

Only measured values are applied: without a calibration file the runtime uses offset 0 / scale 1 ("uncalibrated"),
never another unit's numbers.

Workflow (driven by POST /api/imu/accel-calibrate):
    start   -> begin a session; the applied calibration stays in force until a successful solve
    capture -> average ACCEL_CAL_SECONDS of raw samples for the current orientation (must be static and new)
    undo    -> drop the most recently accepted orientation
    solve   -> fit offset / scale, validate, persist atomically, apply
    cancel  -> drop the session; the applied calibration is unchanged
"""
import datetime
import json
from pathlib import Path

import numpy as np

from mozi.constants import (
    ACCEL_CAL_SECONDS, ACCEL_CAL_MIN_SAMPLES, ACCEL_CAL_ACC_STD_MAX, ACCEL_CAL_ACC_PEAK_MAX,
    ACCEL_CAL_GYRO_STD_MAX, ACCEL_CAL_MIN_POSES, ACCEL_CAL_POSE_SEPARATION_DEG, ACCEL_CAL_AXIS_COVERAGE_G,
    ACCEL_CAL_OFFSET_MAX_G, ACCEL_CAL_SCALE_RANGE, ACCEL_CAL_RESIDUAL_MAX_G, ACCEL_CAL_FILE_VERSION,
    ACCEL_CAL_LM_MAX_ITERATIONS, ACCEL_CAL_LM_LAMBDA_INITIAL, ACCEL_CAL_LM_LAMBDA_DECREASE,
    ACCEL_CAL_LM_LAMBDA_INCREASE, ACCEL_CAL_LM_DIAGONAL_FLOOR, ACCEL_CAL_LM_STEP_TOLERANCE,
)
from mozi.gyro_calibration import _write_atomic

AXES = ("x", "y", "z")
AXIS_COUNT = len(AXES)
# Sample row layout inside a capture window: [ax, ay, az, gx, gy, gz].
ACC_COLUMNS = slice(0, AXIS_COUNT)
GYRO_COLUMNS = slice(AXIS_COUNT, 2 * AXIS_COUNT)

# Persisted file identity.
CALIBRATION_FRAME = "policy_sensor"
CALIBRATION_METHOD = "multi_orientation_offset_scale"
CALIBRATION_MODEL = "a_corrected = (a_raw - offset_g) / scale"
PREVIOUS_FILE_SUFFIX = ".previous.json"

# Applied-calibration states reported to the web page.
STATE_UNCALIBRATED = "uncalibrated"   # offset 0 / scale 1, no file
STATE_LOADED = "loaded"               # read from the file at startup
STATE_COMPLETE = "complete"           # solved and written in this process


def _within_limits(offset, scale):
    """True when a fitted or loaded offset / scale is finite and inside the sanity bounds."""
    scale_min, scale_max = ACCEL_CAL_SCALE_RANGE
    return (offset.shape == (AXIS_COUNT,) and scale.shape == (AXIS_COUNT,)
            and np.isfinite(offset).all() and np.isfinite(scale).all()
            and np.max(np.abs(offset)) <= ACCEL_CAL_OFFSET_MAX_G
            and np.min(scale) >= scale_min and np.max(scale) <= scale_max)


def norm_residual(vectors, offset, scale):
    """|(a - offset) / scale| - 1 for each orientation mean (g); zero for a perfect calibration."""
    return np.linalg.norm((vectors - offset) / scale, axis=1) - 1.0


def fit_offset_scale(vectors):
    """Least-squares fit of offset / scale so every corrected orientation mean has norm 1 g.

    1. Initial guess: the linear ellipsoid fit  p . a^2 + q . a = 1  gives offset = -q / (2 p) and
       scale = sqrt(g / p) with g = 1 + sum(p * offset^2).  Falls back to offset 0 / scale 1 if degenerate.
    2. Refinement: Levenberg-Marquardt on the residual |(a - o) / s| - 1.

    Returns (offset, scale, residual) as numpy arrays.
    """
    V = np.asarray(vectors, dtype=float)
    offset, scale = np.zeros(AXIS_COUNT), np.ones(AXIS_COUNT)
    design = np.hstack([V * V, V])
    try:
        solution = np.linalg.lstsq(design, np.ones(len(V)), rcond=None)[0]
        quadratic, linear = solution[:AXIS_COUNT], solution[AXIS_COUNT:]
        if np.all(quadratic > 0):
            offset_guess = -linear / (2.0 * quadratic)
            gain = 1.0 + float(np.sum(quadratic * offset_guess * offset_guess))
            if gain > 0:
                offset, scale = offset_guess, np.sqrt(gain / quadratic)
    except np.linalg.LinAlgError:
        pass

    residual = norm_residual(V, offset, scale)
    damping = ACCEL_CAL_LM_LAMBDA_INITIAL
    for _ in range(ACCEL_CAL_LM_MAX_ITERATIONS):
        corrected = (V - offset) / scale
        direction = corrected / np.linalg.norm(corrected, axis=1)[:, None]
        # d residual / d offset = -direction / scale;  d residual / d scale = -direction * corrected / scale.
        jacobian = np.hstack([-direction / scale, -direction * corrected / scale])
        hessian = jacobian.T @ jacobian
        damped = hessian + damping * np.diag(np.diag(hessian) + ACCEL_CAL_LM_DIAGONAL_FLOOR)
        step = np.linalg.solve(damped, -jacobian.T @ residual)
        offset_new, scale_new = offset + step[:AXIS_COUNT], scale + step[AXIS_COUNT:]
        accepted = False
        if np.all(scale_new > 0):
            residual_new = norm_residual(V, offset_new, scale_new)
            if float(residual_new @ residual_new) < float(residual @ residual):
                offset, scale, residual = offset_new, scale_new, residual_new
                damping /= ACCEL_CAL_LM_LAMBDA_DECREASE
                accepted = True
        if not accepted:
            damping *= ACCEL_CAL_LM_LAMBDA_INCREASE
        if np.max(np.abs(step)) < ACCEL_CAL_LM_STEP_TOLERANCE:
            break
    return offset, scale, residual


class AccelCalibration:
    """Applied offset / scale plus an optional capture session (list of static orientation means).

    Key attributes:
        offset, scale   applied calibration (numpy, policy-sensor axes); identity when uncalibrated
        state           STATE_UNCALIBRATED / STATE_LOADED / STATE_COMPLETE
        session         True between start and solve / cancel
        collecting      True while one orientation window is being averaged
        poses           accepted orientations of the current session (dicts with acc_g, norm_g, ...)
        result          fit summary of the last solve (or of the loaded file)
    """

    def __init__(self, path=None):
        """Load a valid persisted calibration or begin uncalibrated (offset 0, scale 1).

        A corrupt or out-of-range file raises ValueError so the service refuses to start instead of silently
        applying a wrong calibration.
        """
        self.path = Path(path) if path else None
        self.offset = np.zeros(AXIS_COUNT)
        self.scale = np.ones(AXIS_COUNT)
        self.state = STATE_UNCALIBRATED
        self.calibrated_at = None
        self.result = None
        self.error = ""
        self.session = False
        self.collecting = False
        self.started = None
        self.samples = []
        self.last_samples = 0
        self.poses = []
        if self.path and self.path.exists():
            record = json.loads(self.path.read_text())
            offset = np.asarray(record.get("offset_g"), dtype=float)
            scale = np.asarray(record.get("scale"), dtype=float)
            if (record.get("version") != ACCEL_CAL_FILE_VERSION or record.get("frame") != CALIBRATION_FRAME
                    or not _within_limits(offset, scale)):
                raise ValueError("Invalid accelerometer calibration file")
            self.offset, self.scale = offset, scale
            self.state = STATE_LOADED
            self.calibrated_at = record.get("calibrated_at")
            self.result = record.get("fit")
        self._cache()

    def _cache(self):
        """Precompute (ox, oy, oz, 1/sx, 1/sy, 1/sz) as Python floats for the per-sample hot path."""
        self.terms = (*(float(value) for value in self.offset), *(1.0 / float(value) for value in self.scale))
        self._offset_list = self.offset.tolist()
        self._scale_list = self.scale.tolist()

    def correct(self, acceleration):
        """Apply the current calibration to one raw sample (policy-sensor axes, g); returns a 3-tuple."""
        ox, oy, oz, inv_sx, inv_sy, inv_sz = self.terms
        return ((float(acceleration[0]) - ox) * inv_sx, (float(acceleration[1]) - oy) * inv_sy,
                (float(acceleration[2]) - oz) * inv_sz)

    # ---- session -----------------------------------------------------------------------------------------------
    def start(self):
        """Begin a new orientation session; the applied calibration stays until a successful solve."""
        self.session = True
        self.collecting = False
        self.poses = []
        self.samples = []
        self.last_samples = 0
        self.error = ""

    def cancel(self):
        """Drop the session and any pose being captured; the applied calibration is unchanged."""
        self.session = False
        self.collecting = False
        self.poses = []
        self.samples = []
        self.error = "Cancelled"

    def capture(self, now):
        """Start averaging the current orientation (the robot must be held still)."""
        if not self.session:
            raise ValueError("Start an accelerometer calibration session first")
        if self.collecting:
            raise ValueError("Already capturing an orientation")
        self.collecting = True
        self.started = now
        self.samples = []
        self.error = ""

    def undo(self):
        """Remove the most recently accepted orientation."""
        if not self.session or self.collecting:
            raise ValueError("No session, or an orientation is being captured")
        if not self.poses:
            raise ValueError("No orientation to remove")
        self.poses.pop()
        self.error = ""

    def fail_capture(self, reason):
        """End the current orientation capture without keeping it."""
        self.collecting = False
        self.last_samples = len(self.samples)
        self.samples = []
        self.error = reason

    def add(self, now, acceleration, gyro):
        """Collect one raw sample; at the end of the window keep the orientation if it was static and new.

        Returns True only when an orientation was accepted on this call.
        """
        if not self.collecting:
            return False
        self.samples.append([*acceleration, *gyro])
        if now - self.started < ACCEL_CAL_SECONDS:
            return False
        values = np.asarray(self.samples, dtype=float)
        acc, rates = values[:, ACC_COLUMNS], values[:, GYRO_COLUMNS]
        mean = acc.mean(axis=0)
        acc_std = float(np.linalg.norm(acc.std(axis=0)))
        acc_peak = float(np.linalg.norm(acc - mean, axis=1).max())
        gyro_std = float(np.linalg.norm(rates.std(axis=0)))
        pose = dict(acc_g=mean.tolist(), norm_g=float(np.linalg.norm(mean)), samples=len(acc),
                    acc_std_g=acc_std, acc_peak_g=acc_peak, gyro_std_rad_s=gyro_std)
        if (len(acc) < ACCEL_CAL_MIN_SAMPLES or not np.isfinite(values).all() or acc_std > ACCEL_CAL_ACC_STD_MAX
                or acc_peak > ACCEL_CAL_ACC_PEAK_MAX or gyro_std > ACCEL_CAL_GYRO_STD_MAX):
            self.fail_capture(f"Orientation not static ({len(acc)} samples, acc std {acc_std:.4f} g, "
                              f"peak {acc_peak:.4f} g, gyro std {gyro_std:.4f} rad/s); hold still and capture again")
            return False
        unit = mean / np.linalg.norm(mean)
        min_cos = np.cos(np.deg2rad(ACCEL_CAL_POSE_SEPARATION_DEG))
        for index, other in enumerate(self.poses):
            other_acc = np.asarray(other["acc_g"])
            if float(unit @ (other_acc / np.linalg.norm(other_acc))) > min_cos:
                self.fail_capture(f"Orientation within {ACCEL_CAL_POSE_SEPARATION_DEG:.0f} deg of #{index + 1}; "
                                  "turn the robot to a different orientation")
                return False
        self.poses.append(pose)
        self.collecting = False
        self.last_samples = len(acc)
        self.samples = []
        self.error = ""
        return True

    def coverage(self):
        """Per axis: most negative and most positive mean reading over the accepted orientations (g)."""
        if not self.poses:
            return {axis: [None, None] for axis in AXES}
        V = np.asarray([pose["acc_g"] for pose in self.poses])
        return {axis: [float(V[:, i].min()), float(V[:, i].max())] for i, axis in enumerate(AXES)}

    def missing(self):
        """Axis directions (e.g. "-z") not yet seen with at least ACCEL_CAL_AXIS_COVERAGE_G."""
        coverage = self.coverage()
        out = []
        for axis in AXES:
            low, high = coverage[axis]
            if low is None or low > -ACCEL_CAL_AXIS_COVERAGE_G:
                out.append("-" + axis)
            if high is None or high < ACCEL_CAL_AXIS_COVERAGE_G:
                out.append("+" + axis)
        return out

    def ready(self):
        """True when the session has enough orientations covering every axis direction to solve."""
        return self.session and not self.collecting and len(self.poses) >= ACCEL_CAL_MIN_POSES and not self.missing()

    def solve(self):
        """Fit offset / scale from the session, validate, persist, apply.

        Returns True when applied.  A rejected fit returns False, keeps the session (so the operator can add or
        undo orientations) and leaves the applied calibration unchanged.  Raises ValueError when the session is
        not ready and OSError when the file cannot be written.
        """
        if not self.session or self.collecting:
            raise ValueError("No finished session to solve")
        missing = self.missing()
        if len(self.poses) < ACCEL_CAL_MIN_POSES or missing:
            raise ValueError(f"Need >= {ACCEL_CAL_MIN_POSES} orientations covering every axis in both directions "
                             f"(have {len(self.poses)}, missing {' '.join(missing) or 'none'})")
        V = np.asarray([pose["acc_g"] for pose in self.poses])
        offset, scale, residual = fit_offset_scale(V)
        before = norm_residual(V, self.offset, self.scale)
        raw = norm_residual(V, np.zeros(AXIS_COUNT), np.ones(AXIS_COUNT))
        rms = float(np.sqrt(np.mean(residual ** 2)))
        fit = dict(poses=len(V), residual_rms_g=rms, residual_max_g=float(np.max(np.abs(residual))),
                   residual_per_pose_g=residual.tolist(),
                   previous_offset_g=self.offset.tolist(), previous_scale=self.scale.tolist(),
                   residual_rms_previous_g=float(np.sqrt(np.mean(before ** 2))),
                   residual_rms_raw_g=float(np.sqrt(np.mean(raw ** 2))))
        if not _within_limits(offset, scale) or rms > ACCEL_CAL_RESIDUAL_MAX_G:
            self.result = dict(fit, offset_g=offset.tolist(), scale=scale.tolist(), rejected=True)
            self.error = (f"Fit rejected (offset {np.round(offset, 4).tolist()} g, scale {np.round(scale, 4).tolist()}, "
                          f"residual rms {rms:.4f} g); recapture the orientations")
            return False
        calibrated_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        record = dict(version=ACCEL_CAL_FILE_VERSION, frame=CALIBRATION_FRAME, method=CALIBRATION_METHOD,
                      model=CALIBRATION_MODEL, offset_g=offset.tolist(), scale=scale.tolist(),
                      calibrated_at=calibrated_at, fit=fit, orientations=self.poses)
        if self.path:
            encoded = (json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n").encode()
            if self.path.exists():
                _write_atomic(self.path.with_suffix(PREVIOUS_FILE_SUFFIX), self.path.read_bytes())
            _write_atomic(self.path, encoded)
        self.offset, self.scale = offset, scale
        self._cache()
        self.state = STATE_COMPLETE
        self.calibrated_at = calibrated_at
        self.result = fit
        self.session = False
        self.poses = []
        self.error = ""
        return True

    def brief(self):
        """Applied calibration only, for evidence / capture metadata (no session details)."""
        return dict(state=self.state, offset_g=list(self._offset_list), scale=list(self._scale_list),
                    calibrated_at=self.calibrated_at)

    def status(self):
        """Applied calibration, session progress and the last fit (JSON-safe) for GET /api/status."""
        return dict(self.brief(), error=self.error, result=self.result,
                    session=dict(active=self.session, collecting=self.collecting,
                                 samples=len(self.samples) if self.collecting else self.last_samples,
                                 duration_s=ACCEL_CAL_SECONDS, poses=list(self.poses), coverage=self.coverage(),
                                 missing=self.missing(), min_poses=ACCEL_CAL_MIN_POSES, ready=self.ready()))
