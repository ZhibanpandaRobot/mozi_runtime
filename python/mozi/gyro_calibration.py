"""Explicit stationary calibration in policy-sensor axes; never learn during motion."""
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from mozi.constants import (
    GYRO_CAL_SECONDS, GYRO_CAL_MIN_SAMPLES, GYRO_CAL_GYRO_STD_MAX,
    GYRO_CAL_GYRO_PEAK_MAX, GYRO_CAL_BIAS_MAX, GYRO_CAL_ACCEL_STD_MAX,
    GYRO_CAL_ACCEL_PEAK_MAX, GYRO_CAL_ACCEL_NORM_RANGE, GYRO_CAL_UPRIGHT_COS, SPATIAL_AXES,
)

GYRO_CAL_FILE_VERSION = 1  # gyro-calibration.json schema version.


def _write_atomic(path, content):
    """Replace a calibration file only after its temporary contents are flushed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as stream:
            name = stream.name
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


class GyroCalibration:
    """Collect and validate a stationary sensor-frame gyro bias."""

    def __init__(self, path=None):
        """Load a valid persisted bias or begin uncalibrated."""
        self.path = Path(path) if path else None
        self.bias = np.zeros(SPATIAL_AXES)
        self.state = "uncalibrated"
        self.error = ""
        self.samples = []
        self.last_samples = 0
        self.started = None
        self.measurement = None
        self.calibrated_at = None
        if self.path and self.path.exists():
            record = json.loads(self.path.read_text())
            bias = np.asarray(record["bias_rad_s"], dtype=float)
            if (record.get("version") != GYRO_CAL_FILE_VERSION or record.get("frame") != "policy_sensor"
                    or bias.shape != (SPATIAL_AXES,) or not np.isfinite(bias).all()
                    or np.max(np.abs(bias)) > GYRO_CAL_BIAS_MAX):
                raise ValueError("Invalid gyro calibration file")
            self.bias = bias
            self.state = "loaded"
            self.measurement = record.get("measurement")
            self.calibrated_at = record.get("calibrated_at")
        self._bias_list = self.bias.tolist()

    def start(self, now):
        """Begin a new stationary sample collection."""
        self.samples = []
        self.last_samples = 0
        self.started = now
        self.state = "collecting"
        self.error = ""

    def fail(self, reason):
        """End collection without replacing the previously accepted bias."""
        self.state = "failed"
        self.error = reason
        self.last_samples = len(self.samples)
        self.samples = []

    def status(self):
        """Return calibration progress and the currently applied bias."""
        count = len(self.samples) if self.state == "collecting" else self.last_samples
        return dict(state=self.state, error=self.error, samples=count,
                    duration_s=GYRO_CAL_SECONDS, bias_rad_s=list(self._bias_list),
                    measurement=self.measurement, calibrated_at=self.calibrated_at)

    def add(self, now, acceleration, gyro):
        """Collect samples and persist a bias only after stationarity checks pass."""
        if self.state != "collecting":
            return False
        self.samples.append([*acceleration, *gyro])
        if now - self.started < GYRO_CAL_SECONDS:
            return False
        values = np.asarray(self.samples)
        acc, rates = values[:, :SPATIAL_AXES], values[:, SPATIAL_AXES:]
        mean_acc = acc.mean(axis=0)
        bias = rates.mean(axis=0)
        acc_std = np.linalg.norm(acc.std(axis=0))
        gyro_std = np.linalg.norm(rates.std(axis=0))
        acc_peak = np.linalg.norm(acc - mean_acc, axis=1).max()
        gyro_peak = np.linalg.norm(rates - bias, axis=1).max()
        acc_norm = np.linalg.norm(mean_acc)
        upright_cos = -mean_acc[1] / acc_norm if acc_norm > 0 else -1.
        limits = dict(samples=len(rates), duration_s=float(now - self.started),
                      mean_acc_g=mean_acc.tolist(), mean_gyro_rad_s=bias.tolist(),
                      acc_std_g=float(acc_std), gyro_std_rad_s=float(gyro_std),
                      acc_peak_g=float(acc_peak), gyro_peak_rad_s=float(gyro_peak),
                      upright_cos=float(upright_cos))
        if (len(rates) < GYRO_CAL_MIN_SAMPLES or not np.isfinite(values).all()
                or np.max(np.abs(bias)) > GYRO_CAL_BIAS_MAX
                or gyro_std > GYRO_CAL_GYRO_STD_MAX
                or acc_std > GYRO_CAL_ACCEL_STD_MAX
                or acc_peak > GYRO_CAL_ACCEL_PEAK_MAX
                or gyro_peak > GYRO_CAL_GYRO_PEAK_MAX
                or not GYRO_CAL_ACCEL_NORM_RANGE[0] <= acc_norm <= GYRO_CAL_ACCEL_NORM_RANGE[1]
                or upright_cos < GYRO_CAL_UPRIGHT_COS):
            self.measurement = limits
            self.fail("Samples unstable or insufficient; secure robot and retry")
            return False
        import datetime
        calibrated_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        record = dict(version=GYRO_CAL_FILE_VERSION, frame="policy_sensor", method="stationary_gyro_offset",
                      bias_rad_s=bias.tolist(), calibrated_at=calibrated_at,
                      measurement=limits)
        if self.path:
            encoded = (json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n").encode()
            if self.path.exists():
                _write_atomic(self.path.with_suffix(".previous.json"), self.path.read_bytes())
            _write_atomic(self.path, encoded)
        self.bias = bias
        self._bias_list = bias.tolist()
        self.measurement = limits
        self.calibrated_at = calibrated_at
        self.last_samples = len(rates)
        self.state = "complete"
        return True
