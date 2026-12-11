"""Per-robot joint directions (logs/motor-signs.json) layered over the build default constants.MOTOR_SIGN.

The file holds only the joints whose direction differs on this robot, as absolute signs:
    {"version": 1, "saved_at": "...", "signs": {"right_shoulder_roll": -1, "right_elbow": 1}}
It is written from the web joint direction test and read at startup; the runtime sends the resulting table to the
MCU, which converts every goal and feedback sample with it.  Shoulder pitch (MOTOR_SIGN_LOCKED) cannot be changed here.
"""
import json
import time
from pathlib import Path

from mozi.constants import MOTOR_SIGN, MOTOR_SIGN_LOCKED, MOTOR_SIGNS_FILE_VERSION, MOTOR_TO_ID
from mozi.gyro_calibration import _write_atomic


def normalize(signs):
    """Validate {joint: +1/-1} and drop entries equal to the build default; raise ValueError on anything else."""
    if not isinstance(signs, dict):
        raise ValueError("signs must be an object")
    out = {}
    for name, sign in signs.items():
        if name not in MOTOR_TO_ID:
            raise ValueError(f"Unknown joint: {name}")
        if type(sign) not in (int, float) or sign not in (1, -1):
            raise ValueError(f"Sign of {name} must be 1 or -1")
        if sign == MOTOR_SIGN[name]:
            continue
        if name in MOTOR_SIGN_LOCKED:
            raise ValueError(f"The direction of {name} is fixed in the firmware (shifted servo mid)")
        out[name] = int(sign)
    return out


def effective(overrides):
    """Bridge-order table {joint: +1.0/-1.0}: the build default with this robot's overrides applied."""
    return {name: float(overrides.get(name, MOTOR_SIGN[name])) for name in MOTOR_TO_ID}


def load(path):
    """Return (overrides, error).  A missing file is the build default; an unreadable one returns its error."""
    if path is None:
        return {}, None
    path = Path(path)
    if not path.exists():
        return {}, None
    try:
        record = json.loads(path.read_text())
        if not isinstance(record, dict) or record.get("version") != MOTOR_SIGNS_FILE_VERSION:
            raise ValueError("unsupported file version")
        return normalize(record.get("signs")), None
    except (OSError, ValueError) as exc:
        return {}, f"{path}: {exc}"


def save(path, overrides):
    """Atomically write the overrides (already normalized)."""
    record = {"version": MOTOR_SIGNS_FILE_VERSION,
              "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "signs": dict(sorted(overrides.items()))}
    _write_atomic(Path(path), (json.dumps(record, indent=2) + "\n").encode())
