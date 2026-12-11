"""Parse and strictly validate policy descriptions; never guess a missing semantic.

Every observation term states its frame/filter/origin explicitly. A description
that names an unknown term, omits a semantic parameter or produces a different
width than the ONNX actor is rejected before any motion can start.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from mozi.constants import MOTOR_TO_ID

SCHEMA = "mozi.policy/v1"
PUBLIC_SCHEMA = "mozi.policy/v2"
SPEC_FILE = "policy.json"
CONTRACT_FILE = "policy_contract.json"
HASH_BLOCK_BYTES = 1 << 20  # Read size for incremental SHA-256 of bundle assets (1 MiB).
POLICY_DT_MAX_S = 0.1  # Largest accepted policy / sensor step, s (10 Hz).
VECTOR_TERM_WIDTH = 3  # gyro / gravity: one 3-vector.
PHASE_TERM_WIDTH = 2  # clip_phase: (sin, cos) pair.
ROT6D_WIDTH = 6  # One 6D orientation (first two rotation-matrix columns) per ref_anchor_ori_b frame.

# Term -> (width, required semantic parameters and their accepted values).
# "joints" means one value per policy joint, in the spec's joint order.
# "positive_int" validates any integer >= 1 (rejecting booleans).
TERMS = {
    "gyro": (VECTOR_TERM_WIDTH, {"frame": ("body", "sensor"), "filter": ("none",)}),
    "gravity": (VECTOR_TERM_WIDTH, {"frame": ("body",)}),
    "joint_pos": ("obs_joints", {"relative_to": ("home",)}),
    "joint_vel": ("obs_joints", {}),
    "last_action": ("joints", {}),
    "velocity_command": (VECTOR_TERM_WIDTH, {}),
    "gait_phase": (PHASE_TERM_WIDTH, {"order": ("sin_cos", "cos_sin"), "period_s": "positive_float"}),
    "ref_joint_pos": ("joints", {"relative_to": ("home",)}),
    "ref_joint_vel": ("joints", {}),
    "clip_phase": (PHASE_TERM_WIDTH, {"order": ("sin_cos", "cos_sin")}),
    "ref_joint_window": ("ref_joint_window", {"frames": "positive_int", "stride": "positive_int"}),
    "ref_anchor_ori_b": ("ref_anchor_ori_b", {"frames": "positive_int", "stride": "positive_int"}),
}
# Optional backward-compatible semantic parameters -> (accepted_values, default_value).
OPTIONAL_TERM_SEMANTICS = {
    "joint_vel": {"source": (("servo", "encoder_fd"), "servo")},
    "ref_anchor_ori_b": {"yaw_align": (("none", "current"), "none")},
    "gait_phase": {"active_threshold": ("nonnegative_float", 0.0)},
}
REFERENCE_TERMS = {
    "ref_joint_pos", "ref_joint_vel", "clip_phase", "ref_joint_window", "ref_anchor_ori_b",
}
ACTION_TYPES = ("reference_residual", "default_offset")
LAST_ACTION = ("clipped", "raw")
# "current" (get-up): hold the measured pose, allowed straight from disarmed; the policy starts right away.
START_POSES = ("reference_first_frame", "home", "current")
# safety.min_gravity_z default: -1 (body gravity z never below it) disables the lower attitude window.
MIN_GRAVITY_Z_OFF = -1.0
END_BEHAVIORS = ("hold_after", "run_until_stopped")
ROLES = ("playback", "velocity", "recovery")
TOP_LEVEL = {"schema", "role", "name", "task", "source", "deployment_status", "onnx", "dt",
             "joints", "home", "obs_joints", "obs_home", "command_limits",
             "observation", "action", "reference", "lifecycle", "safety", "golden", "actuator"}


class PolicyError(ValueError):
    """A bundle that cannot be executed exactly as it was trained."""


def sha256_file(path: Path) -> str:
    """Hash a bundle asset incrementally for integrity checks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(HASH_BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _finite(value, name):
    """Convert a numeric field and reject booleans and non-finite values."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise PolicyError(f"{name} must be a number") from exc
    if isinstance(value, bool) or not math.isfinite(number):
        raise PolicyError(f"{name} must be finite")
    return number


def _positive_int(value, name, minimum=1):
    """Validate an integer field >= minimum, rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise PolicyError(f"{name} must be an integer >= {minimum}")
    return value


def _nonempty_str(value, name):
    """Validate a non-empty string field."""
    if not isinstance(value, str) or not value:
        raise PolicyError(f"{name} must be a non-empty string")
    return value


def _unique_strings(value, name):
    """Validate a non-empty list of unique non-empty strings."""
    if (not isinstance(value, list) or not value
            or not all(isinstance(item, str) and item for item in value)
            or len(set(value)) != len(value)):
        raise PolicyError(f"{name} must be unique non-empty names")
    return tuple(value)


def _vector(value, size, name, scalar=False):
    """Validate a fixed-width policy vector, optionally expanding a scalar."""
    if scalar and isinstance(value, (int, float)) and not isinstance(value, bool):
        value = [value] * size
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise PolicyError(f"{name} must contain {size} values")
    return np.array([_finite(item, name) for item in value], dtype=np.float32)


REFERENCE_CLOCKS = {"step", "time"}


def _keys(mapping, allowed, required, name):
    """Reject unknown or missing keys in a policy contract object."""
    if not isinstance(mapping, dict):
        raise PolicyError(f"{name} must be an object")
    unknown = set(mapping) - set(allowed)
    missing = set(required) - set(mapping)
    if unknown:
        raise PolicyError(f"{name} has unknown keys: {sorted(unknown)}")
    if missing:
        raise PolicyError(f"{name} is missing keys: {sorted(missing)}")


def _file(root: Path, relative, name) -> Path:
    """Resolve an existing bundle asset without allowing path traversal."""
    if not isinstance(relative, str) or not relative:
        raise PolicyError(f"{name} file must be a relative path")
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or ".." in Path(relative).parts or root.resolve() not in path.parents:
        raise PolicyError(f"{name} file escapes the bundle directory")
    if not path.is_file():
        raise PolicyError(f"{name} file is missing: {relative}")
    return path


@dataclass(frozen=True)
class Term:
    name: str
    width: int
    params: dict
    scale: np.ndarray
    history: int


@dataclass(frozen=True)
class PolicySpec:
    root: Path
    name: str
    task: str
    source: str
    deployment_status: str
    onnx_path: Path
    onnx_metadata: dict
    dt: float
    joints: tuple
    home: np.ndarray
    terms: tuple
    observation_dim: int
    action_type: str
    action_clip: float | None
    action_scale: np.ndarray
    action_low: np.ndarray | None
    action_high: np.ndarray | None
    last_action: str
    reference_path: Path | None
    reference_sha256: str | None
    start_pose: str
    ramp_s: float
    settle_s: float
    end: str
    end_policy_s: float
    fall_gravity_z: float
    golden_path: Path | None
    golden_tolerance: float
    actuator: dict
    document: dict = field(repr=False)
    # "step": one reference frame per committed inference (default).  "time": the frame follows the wall clock since
    # the run started (frame = elapsed / dt), so the played frequency does not depend on the inference rate
    # (open-loop frequency-response bundles).
    reference_clock: str = "step"
    onnx_input_name: str | None = None
    onnx_output_name: str | None = None
    onnx_time_step_input: str | None = None
    onnx_extra_outputs: bool = False
    reference_source: str = "file"
    reference_anchor_body: str | None = None
    reference_tree_joints: tuple = ()
    reference_bodies: tuple = ()
    reference_length: int | None = None
    cyclic: bool = False
    # Lower attitude window (handstand): inference is skipped, holding the last targets, while body gravity z is
    # below min_gravity_z; MIN_GRAVITY_Z_OFF disables it.  unwrap_idx lists joints whose measured position above
    # +pi/2 is unwrapped by one turn (encoder end at +-180 deg).
    min_gravity_z: float = MIN_GRAVITY_Z_OFF
    unwrap_idx: tuple = ()
    role: str = "playback"
    obs_joints: tuple = ()
    obs_home: np.ndarray | None = None
    command_limits: dict | None = None

    def summary(self):
        """JSON-safe identity for status pages and capture metadata."""
        obs_joints = self.obs_joints or self.joints
        out = {"name": self.name, "task": self.task, "source": self.source,
               "deployment_status": self.deployment_status, "dt": self.dt,
               "joints": list(self.joints), "observation_dim": self.observation_dim,
               "observation": [term.name for term in self.terms], "action_type": self.action_type,
               "start_pose": self.start_pose, "end": self.end, "fall_gravity_z": self.fall_gravity_z,
               "min_gravity_z": self.min_gravity_z, "unwrap_joints": [obs_joints[i] for i in self.unwrap_idx],
               "reference_clock": self.reference_clock, "cyclic": self.cyclic,
               "actuator": dict(self.actuator)}
        if self.obs_joints and self.obs_joints != self.joints:
            out["obs_joints"] = list(self.obs_joints)
        if self.command_limits is not None:
            out["command_limits"] = {k: list(v) for k, v in self.command_limits.items()}
        return out


def _validate_command_limits(limits) -> dict | None:
    if limits is None:
        return None
    axes = ("vx", "vy", "vtheta")
    if not isinstance(limits, dict) or set(limits) != set(axes):
        raise PolicyError("command_limits must give [min, max] for vx, vy and vtheta")
    result = {}
    for axis in axes:
        pair = limits[axis]
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise PolicyError(f"Invalid command_limits for {axis}")
        lo = _finite(pair[0], f"command_limits.{axis}[0]")
        hi = _finite(pair[1], f"command_limits.{axis}[1]")
        if not lo <= 0.0 <= hi:
            raise PolicyError(f"Invalid command_limits for {axis}")
        result[axis] = (lo, hi)
    return result


def parse_spec(root: Path, document: dict, verify_files=True) -> PolicySpec:
    """Validate a ``mozi.policy/v1`` document rooted in one bundle directory."""
    root = Path(root).resolve()
    _keys(document, TOP_LEVEL,
          TOP_LEVEL - {"role", "golden", "actuator", "reference", "deployment_status", "source",
                       "obs_joints", "obs_home", "command_limits"},
          "policy")
    if document["schema"] != SCHEMA:
        raise PolicyError(f"Expected schema {SCHEMA}")
    role = document.get("role", "playback")
    if role not in ROLES:
        raise PolicyError(f"Unknown policy role: {role!r}")
    for key in ("name", "task"):
        if not isinstance(document[key], str) or not document[key]:
            raise PolicyError(f"{key} must be a non-empty string")

    joints = document["joints"]
    if (not isinstance(joints, list) or not joints or len(set(joints)) != len(joints)
            or not all(isinstance(name, str) for name in joints)):
        raise PolicyError("joints must be unique names")
    unknown = [name for name in joints if name not in MOTOR_TO_ID]
    if unknown:
        raise PolicyError(f"Joints not present on this robot: {unknown}")
    count = len(joints)
    home = _vector(document["home"], count, "home")
    if "obs_joints" in document:
        obs_joints = document["obs_joints"]
        if (not isinstance(obs_joints, list) or not obs_joints or len(set(obs_joints)) != len(obs_joints)
                or not all(isinstance(name, str) for name in obs_joints)):
            raise PolicyError("obs_joints must be unique names")
        unknown_obs = [name for name in obs_joints if name not in MOTOR_TO_ID]
        if unknown_obs:
            raise PolicyError(f"Observed joints not present on this robot: {unknown_obs}")
        obs_count = len(obs_joints)
        if "obs_home" in document:
            obs_home = _vector(document["obs_home"], obs_count, "obs_home")
        elif set(obs_joints).issubset(joints):
            home_map = dict(zip(joints, home.tolist()))
            obs_home = np.array([home_map[name] for name in obs_joints], dtype=np.float32)
        else:
            raise PolicyError("obs_home is required when obs_joints includes joints outside action joints")
    else:
        if "obs_home" in document:
            raise PolicyError("obs_home requires obs_joints")
        obs_joints = list(joints)
        obs_count = count
        obs_home = home
    command_limits = _validate_command_limits(document.get("command_limits"))
    dt = _finite(document["dt"], "dt")
    if not 0 < dt <= POLICY_DT_MAX_S:
        raise PolicyError(f"dt must be in (0, {POLICY_DT_MAX_S}] seconds")

    onnx = document["onnx"]
    _keys(onnx, {"file", "sha256", "metadata", "input", "output", "time_step_input", "extra_outputs"},
          {"file"}, "onnx")
    onnx_path = _file(root, onnx["file"], "onnx") if verify_files else root / onnx["file"]
    if verify_files and "sha256" in onnx and sha256_file(onnx_path) != onnx["sha256"]:
        raise PolicyError("ONNX SHA-256 mismatch")
    metadata = onnx.get("metadata", {})
    if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
        raise PolicyError("onnx.metadata must map names to strings")
    onnx_input_name = _nonempty_str(onnx["input"], "onnx.input") if "input" in onnx else None
    onnx_output_name = _nonempty_str(onnx["output"], "onnx.output") if "output" in onnx else None
    onnx_time_step_input = (_nonempty_str(onnx["time_step_input"], "onnx.time_step_input")
                            if "time_step_input" in onnx else None)
    onnx_extra_outputs = onnx.get("extra_outputs", False)
    if not isinstance(onnx_extra_outputs, bool):
        raise PolicyError("onnx.extra_outputs must be a boolean")

    reference = document.get("reference")
    reference_path = reference_sha = reference_anchor_body = reference_length = None
    reference_source = "file"
    reference_tree_joints: tuple = ()
    reference_bodies: tuple = ()
    if reference is not None:
        if isinstance(reference, dict) and "source" in reference:
            _keys(reference, {"source", "anchor_body", "tree_joints", "bodies", "motion_length"},
                  {"source", "tree_joints", "bodies"}, "reference")
            if reference["source"] != "onnx_buffers":
                raise PolicyError(f"Unsupported reference.source: {reference['source']!r}")
            if onnx_time_step_input is None or not onnx_extra_outputs:
                raise PolicyError("reference.source 'onnx_buffers' requires onnx.time_step_input and onnx.extra_outputs")
            reference_source = "onnx_buffers"
            reference_tree_joints = _unique_strings(reference["tree_joints"], "reference.tree_joints")
            reference_bodies = _unique_strings(reference["bodies"], "reference.bodies")
            if "anchor_body" in reference:
                reference_anchor_body = _nonempty_str(reference["anchor_body"], "reference.anchor_body")
                if reference_anchor_body not in reference_bodies:
                    raise PolicyError(f"reference.anchor_body {reference_anchor_body!r} not in reference.bodies")
            if "motion_length" in reference:
                reference_length = _positive_int(reference["motion_length"], "reference.motion_length", minimum=2)
        else:
            _keys(reference, {"file", "sha256", "anchor_body"}, {"file", "sha256"}, "reference")
            reference_path = _file(root, reference["file"], "reference") if verify_files else root / reference["file"]
            reference_sha = reference["sha256"]
            if verify_files and sha256_file(reference_path) != reference_sha:
                raise PolicyError("Reference motion SHA-256 mismatch")
            if "anchor_body" in reference:
                reference_anchor_body = _nonempty_str(reference["anchor_body"], "reference.anchor_body")

    terms, width = [], 0
    if not isinstance(document["observation"], list) or not document["observation"]:
        raise PolicyError("observation must be a non-empty list")
    for index, item in enumerate(document["observation"]):
        if not isinstance(item, dict) or item.get("term") not in TERMS:
            raise PolicyError(f"Unsupported observation term at {index}: {item!r}")
        name = item["term"]
        size_kind, semantics = TERMS[name]
        opt_semantics = OPTIONAL_TERM_SEMANTICS.get(name, {})
        _keys(
            item,
            {"term", "scale", "history", *semantics, *opt_semantics},
            {"term", *semantics},
            f"observation[{index}]",
        )
        params = {}
        for key, accepted in semantics.items():
            if accepted == "positive_int":
                params[key] = _positive_int(item[key], f"observation[{index}].{key}")
            elif accepted == "positive_float":
                val = _finite(item[key], f"observation[{index}].{key}")
                if val <= 0.0:
                    raise PolicyError(f"observation[{index}].{key} must be positive")
                params[key] = val
            else:
                if item[key] not in accepted:
                    raise PolicyError(f"observation[{index}].{key} must be one of {accepted}")
                params[key] = item[key]
        for key, (accepted, default) in opt_semantics.items():
            value = item.get(key, default)
            if accepted == "nonnegative_float":
                val = _finite(value, f"observation[{index}].{key}")
                if val < 0.0:
                    raise PolicyError(f"observation[{index}].{key} must be nonnegative")
                params[key] = val
            else:
                if value not in accepted:
                    raise PolicyError(f"observation[{index}].{key} must be one of {accepted}")
                params[key] = value
        if name in REFERENCE_TERMS and reference is None:
            raise PolicyError(f"{name} requires a reference motion")
        if name == "ref_anchor_ori_b" and reference_anchor_body is None:
            raise PolicyError("ref_anchor_ori_b requires reference.anchor_body")
        if size_kind == "joints":
            size = count
        elif size_kind == "obs_joints":
            size = obs_count
        elif size_kind == "ref_joint_window":
            size = params["frames"] * 2 * count
        elif size_kind == "ref_anchor_ori_b":
            size = params["frames"] * ROT6D_WIDTH
        else:
            size = size_kind
        history = item.get("history", 1)
        if isinstance(history, bool) or not isinstance(history, int) or history < 1:
            raise PolicyError("history must be a positive integer")
        scale = _vector(item.get("scale", 1.0), size, f"observation[{index}].scale", scalar=True)
        terms.append(Term(name, size, params, scale, history))
        width += size * history

    action = document["action"]
    _keys(action, {"type", "clip", "scale", "limits", "last_action"},
          {"type", "clip", "scale", "limits", "last_action"}, "action")
    if action["type"] not in ACTION_TYPES:
        raise PolicyError(f"action.type must be one of {ACTION_TYPES}")
    if action["type"] == "reference_residual" and reference is None:
        raise PolicyError("reference_residual requires a reference motion")
    clip = None if action["clip"] is None else _finite(action["clip"], "action.clip")
    if clip is not None and clip <= 0:
        raise PolicyError("action.clip must be positive")
    if action["last_action"] not in LAST_ACTION:
        raise PolicyError(f"action.last_action must be one of {LAST_ACTION}")
    scale = _vector(action["scale"], count, "action.scale", scalar=True)
    low = high = None
    if action["limits"] is not None:
        limits = action["limits"]
        if not isinstance(limits, dict) or set(limits) != set(joints):
            raise PolicyError("action.limits must list every policy joint exactly once")
        bounds = np.array([_vector(limits[name], 2, f"limit {name}") for name in joints])
        if np.any(bounds[:, 0] > bounds[:, 1]):
            raise PolicyError("action.limits lower bound exceeds upper bound")
        low, high = bounds[:, 0].astype(np.float32), bounds[:, 1].astype(np.float32)
    elif action["type"] == "reference_residual":
        raise PolicyError("reference_residual requires explicit joint limits")

    lifecycle = document["lifecycle"]
    _keys(lifecycle, {"start_pose", "ramp_s", "settle_s", "end", "end_policy_s", "reference_clock", "cyclic"},
          {"start_pose", "ramp_s", "settle_s", "end", "end_policy_s"}, "lifecycle")
    reference_clock = lifecycle.get("reference_clock", "step")
    if reference_clock not in REFERENCE_CLOCKS:
        raise PolicyError(f"lifecycle.reference_clock must be one of {sorted(REFERENCE_CLOCKS)}")
    if reference_clock == "time" and reference is None:
        raise PolicyError("lifecycle.reference_clock 'time' needs a reference motion")
    cyclic = lifecycle.get("cyclic", False)
    if not isinstance(cyclic, bool):
        raise PolicyError("lifecycle.cyclic must be a boolean")
    if cyclic and reference is None:
        raise PolicyError("lifecycle.cyclic requires a reference motion")
    if cyclic and lifecycle["end"] != "run_until_stopped":
        raise PolicyError("lifecycle.cyclic requires lifecycle.end to be 'run_until_stopped'")
    if lifecycle["start_pose"] not in START_POSES or lifecycle["end"] not in END_BEHAVIORS:
        raise PolicyError("Unsupported lifecycle start_pose/end")
    if reference is None and (lifecycle["start_pose"] not in ("home", "current") or lifecycle["end"] != "run_until_stopped"):
        raise PolicyError("Policies without a reference start at home or the current pose and run until stopped")
    ramp_s = _finite(lifecycle["ramp_s"], "ramp_s")
    settle_s = _finite(lifecycle["settle_s"], "settle_s")
    end_policy_s = _finite(lifecycle["end_policy_s"], "end_policy_s")
    if ramp_s <= 0 or settle_s < 0 or end_policy_s < 0:
        raise PolicyError("ramp_s must be positive; settle_s and end_policy_s nonnegative")

    safety = document["safety"]
    _keys(safety, {"fall_gravity_z", "min_gravity_z", "unwrap_joints"}, {"fall_gravity_z"}, "safety")
    fall = _finite(safety["fall_gravity_z"], "fall_gravity_z")
    # Positive values allow postures whose trunk starts beyond horizontal (stand-up from four-point support, start
    # gravity z = +0.12); 1 disables the upper limit (handstand).  The playback skips inference while gravity z
    # exceeds this value.
    if not -1 < fall <= 1:
        raise PolicyError("fall_gravity_z must be in (-1, 1]")
    min_gz = (MIN_GRAVITY_Z_OFF if safety.get("min_gravity_z") is None
              else _finite(safety["min_gravity_z"], "min_gravity_z"))
    if not MIN_GRAVITY_Z_OFF <= min_gz < fall:
        raise PolicyError("min_gravity_z must be in [-1, fall_gravity_z)")
    unwrap = safety.get("unwrap_joints", [])
    if not isinstance(unwrap, list) or len(set(unwrap)) != len(unwrap) or any(j not in obs_joints for j in unwrap):
        raise PolicyError("unwrap_joints must list distinct policy joints")
    unwrap_idx = tuple(obs_joints.index(j) for j in unwrap)

    golden = document.get("golden")
    golden_path, tolerance = None, 0.0
    if golden is not None:
        _keys(golden, {"file", "tolerance"}, {"file", "tolerance"}, "golden")
        golden_path = _file(root, golden["file"], "golden") if verify_files else root / golden["file"]
        tolerance = _finite(golden["tolerance"], "golden.tolerance")
        if tolerance <= 0:
            raise PolicyError("golden.tolerance must be positive")
    actuator = document.get("actuator", {})
    if not isinstance(actuator, dict):
        raise PolicyError("actuator must be an object")
    actuator = dict(actuator)
    # Enrich already-imported SuperMimic bundles from sibling motor.json when split gains were omitted.
    if verify_files and "kp_fw_legs" not in actuator:
        motor_file = root / "motor.json"
        if motor_file.is_file():
            try:
                motor_data = json.loads(motor_file.read_text(encoding="utf-8"))
                if isinstance(motor_data, dict):
                    for key in ("kp_fw_legs", "kp_fw_others", "kp_fw_per_joint",
                                "delay_min_ms", "delay_max_ms", "delay_nominal_ms"):
                        if key in motor_data and motor_data[key] is not None and key not in actuator:
                            actuator[key] = motor_data[key]
            except (OSError, ValueError):
                pass

    return PolicySpec(
        root=root, name=document["name"], task=document["task"], source=document.get("source", SCHEMA),
        deployment_status=document.get("deployment_status", "unspecified"),
        onnx_path=onnx_path, onnx_metadata=dict(metadata), dt=dt, joints=tuple(joints), home=home,
        terms=tuple(terms), observation_dim=width, action_type=action["type"], action_clip=clip,
        action_scale=scale, action_low=low, action_high=high, last_action=action["last_action"],
        reference_path=reference_path, reference_sha256=reference_sha,
        start_pose=lifecycle["start_pose"], ramp_s=ramp_s, settle_s=settle_s, end=lifecycle["end"],
        end_policy_s=end_policy_s, fall_gravity_z=fall, golden_path=golden_path,
        golden_tolerance=tolerance, actuator=dict(actuator), document=document, reference_clock=reference_clock,
        onnx_input_name=onnx_input_name, onnx_output_name=onnx_output_name,
        onnx_time_step_input=onnx_time_step_input, onnx_extra_outputs=onnx_extra_outputs,
        reference_source=reference_source, reference_anchor_body=reference_anchor_body,
        reference_tree_joints=reference_tree_joints, reference_bodies=reference_bodies,
        reference_length=reference_length, cyclic=cyclic, min_gravity_z=min_gz, unwrap_idx=unwrap_idx,
        role=role, obs_joints=tuple(obs_joints), obs_home=obs_home, command_limits=command_limits,
    )


# --- mozi-mimic-v1 -------------------------------------------------------------
# Semantics below are not stated in the contract file itself; they come from the
# exporting training code (mimic/core/motion.py, native.py, mdp.py):
#   * gyro: body-axis angular velocity, unfiltered (stage B adds bias/mount only);
#   * last action: the actor output after clip(-3, 3);
#   * phase: (sin, cos) of 2*pi*i/(frames-1) with i clamped to the last frame;
#   * end: the native replay keeps the policy running for 2 s on the final frame.
MOZI_MIMIC = "mozi-mimic-v1"
MOZI_MIMIC_OBSERVATION = ["gyro_body[3]", "gravity_body[3]", "joint_pos_minus_home[18]",
                        "joint_vel[18]", "last_residual_action[18]", "ref_joint_minus_home[18]",
                        "ref_joint_vel[18]", "phase_sin_cos[2]"]
MOZI_MIMIC_ACTION = "clip(reference_q + scale * clip(action,-3,3), limits)"
MOZI_MIMIC_END = "hold_final_pose; explicit external stop; never rewind"
MOZI_MIMIC_ACTION_CLIP = 3.0
MOZI_MIMIC_JOINT_TERMS = 5  # joint_pos, joint_vel, last_action, ref_joint_pos, ref_joint_vel.
MOZI_MIMIC_FALL_GRAVITY_Z = -0.65  # Training termination threshold (mimic/core/mdp.py failed()).
MOZI_MIMIC_END_POLICY_S = 2.0  # Native replay hold_seconds.
# Deployment choices, not training facts: approach the first frame slowly, then settle.
IMPORT_RAMP_S = 3.0
IMPORT_SETTLE_S = 1.0
# ONNX properties that must equal the contract, so a swapped actor cannot load.
MOZI_MIMIC_METADATA_KEYS = ("contract_version", "task", "joint_names", "policy_dt", "motion_sha256",
                          "observation_names", "residual_scale", "default_joint_pos", "joint_limits",
                          "action_semantics", "end_behavior")


def _json_field(contract, key):
    """Decode a contract field that may be stored as JSON text."""
    value = contract[key]
    try:
        return json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError as exc:
        raise PolicyError(f"Contract field {key} is not valid JSON") from exc


def _csv_floats(value, name):
    """Parse a comma-separated numeric contract field."""
    if not isinstance(value, str) or not value:
        raise PolicyError(f"Contract field {name} must be a non-empty comma-separated list")
    return [_finite(item.strip(), name) for item in value.split(",")]


def _csv_names(value, name):
    """Parse a comma-separated string list from a contract field."""
    if not isinstance(value, str) or not value:
        raise PolicyError(f"Contract field {name} must be a non-empty comma-separated list")
    names = [item.strip() for item in value.split(",")]
    if not all(names) or len(set(names)) != len(names):
        raise PolicyError(f"Contract field {name} must contain unique non-empty names")
    return names


def _bool_str(value, name):
    """Parse an explicit 'true'/'false' boolean flag from a contract field."""
    if isinstance(value, bool):
        return value
    if value == "true":
        return True
    if value == "false":
        return False
    raise PolicyError(f"Contract field {name} must be 'true' or 'false'")


def import_mozi_mimic(root: Path, contract: dict) -> dict:
    """Translate a mozi-mimic export into a ``mozi.policy/v1`` document."""
    root = Path(root)
    missing = [key for key in MOZI_MIMIC_METADATA_KEYS + ("input_shape", "output_shape") if key not in contract]
    if missing:
        raise PolicyError(f"Contract is missing fields: {missing}")
    if _json_field(contract, "observation_names") != MOZI_MIMIC_OBSERVATION:
        raise PolicyError("Unknown mozi-mimic observation layout")
    if contract["action_semantics"] != MOZI_MIMIC_ACTION or contract["end_behavior"] != MOZI_MIMIC_END:
        raise PolicyError("Unknown mozi-mimic action or end semantics")
    joints = contract["joint_names"].split(",")
    count = len(joints)
    width = 2 * VECTOR_TERM_WIDTH + MOZI_MIMIC_JOINT_TERMS * count + PHASE_TERM_WIDTH
    if contract["input_shape"] != [1, width] or contract["output_shape"] != [1, count]:
        raise PolicyError("Contract shapes disagree with its observation layout")
    limits = _json_field(contract, "joint_limits")
    onnx_files = sorted(path.name for path in root.glob("*.onnx"))
    if len(onnx_files) != 1:
        raise PolicyError(f"Expected exactly one .onnx file in {root}, found {onnx_files}")
    motion = "motion.npz"
    actuator = {}
    motor = root / "motor.json"
    if motor.is_file():
        data = json.loads(motor.read_text(encoding="utf-8"))
        actuator = {key: data[key] for key in ("motor", "kp_fw", "vin_range") if key in data}
    observation = [
        {"term": "gyro", "frame": "body", "filter": "none"},
        {"term": "gravity", "frame": "body"},
        {"term": "joint_pos", "relative_to": "home"},
        {"term": "joint_vel"},
        {"term": "last_action"},
        {"term": "ref_joint_pos", "relative_to": "home"},
        {"term": "ref_joint_vel"},
        {"term": "clip_phase", "order": "sin_cos"},
    ]
    return {
        "schema": SCHEMA, "name": root.name, "task": contract["task"], "source": MOZI_MIMIC,
        "deployment_status": contract.get("deployment_status", "unspecified"),
        "onnx": {"file": onnx_files[0],
                 "metadata": {key: str(contract[key]) for key in MOZI_MIMIC_METADATA_KEYS}},
        "dt": float(contract["policy_dt"]), "joints": joints,
        "home": _json_field(contract, "default_joint_pos"),
        "observation": observation,
        "action": {"type": "reference_residual", "clip": MOZI_MIMIC_ACTION_CLIP,
                   "scale": _json_field(contract, "residual_scale"), "limits": limits,
                   "last_action": "clipped"},
        "reference": {"file": motion, "sha256": contract["motion_sha256"]},
        "lifecycle": {"start_pose": "reference_first_frame", "ramp_s": IMPORT_RAMP_S,
                      "settle_s": IMPORT_SETTLE_S, "end": "hold_after", "end_policy_s": MOZI_MIMIC_END_POLICY_S},
        "safety": {"fall_gravity_z": MOZI_MIMIC_FALL_GRAVITY_Z},
        "actuator": actuator,
    }


# --- mozi-supermimic-v1 ------------------------------------------------------------
# Semantics below match mozi_rl/rl/tasks/supermimic/{representations.py, runners/exporter.py}
# and mozi_rl/tools/sim2sim.py:
#   * proprio history: term-major, oldest-first, width = H * (3 + 3 + 3 * A);
#   * goal window: strided future frames spaced GOAL_FRAME_STRIDE = 5 steps apart;
#   * last action: raw unclipped actor output;
#   * action: clip(default_joint_pos + action_scale * action, joint_limits).
MOZI_SUPERMIMIC = "mozi-supermimic-v1"
SUPERMIMIC_OBSERVATION = [
    "projected_gravity", "base_ang_vel", "joint_pos", "joint_vel",
    "actions", "command", "motion_anchor_ori_b",
]
SUPERMIMIC_ACTION = "clip(default_joint_pos + action_scale * action, joint_limits)"
SUPERMIMIC_ACTION_CLIPPED = "clip(default_joint_pos + action_scale * clip(action, -action_clip, action_clip), joint_limits)"
SUPERMIMIC_ACTIONS = (SUPERMIMIC_ACTION, SUPERMIMIC_ACTION_CLIPPED)
SUPERMIMIC_GOAL_STRIDE = 5  # rl/tasks/supermimic/representations.py GOAL_FRAME_STRIDE.
SUPERMIMIC_FALL_GRAVITY_Z = -0.65
SUPERMIMIC_END_POLICY_S = 2.0
SUPERMIMIC_METADATA_KEYS = (
    "contract_version", "task", "task_slot", "joint_names", "action_joint_names",
    "tree_joint_names", "body_names", "anchor_body_name", "default_joint_pos",
    "action_scale", "joint_limits", "policy_dt", "history_length", "proprio_obs_dim",
    "term_widths", "observation_names", "observation_history_lengths", "input_dim",
    "action_dim", "has_motion_buffers", "motion_length", "cyclic_motion",
    "motion_sha256", "gyro_frame", "action_semantics",
)


def import_supermimic(root: Path, contract: dict) -> dict:
    """Translate a ``mozi-supermimic-v1`` export into a ``mozi.policy/v1`` document."""
    root = Path(root)
    missing = [key for key in SUPERMIMIC_METADATA_KEYS + ("input_shape", "output_shape") if key not in contract]
    if missing:
        raise PolicyError(f"Contract is missing fields: {missing}")
    if contract["task_slot"] != "motion":
        raise PolicyError(f"Unsupported supermimic task_slot: {contract['task_slot']!r}")
    if _json_field(contract, "observation_names") != SUPERMIMIC_OBSERVATION:
        raise PolicyError("Unknown supermimic observation layout")
    action_semantics = contract["action_semantics"]
    if action_semantics not in SUPERMIMIC_ACTIONS:
        raise PolicyError("Unknown supermimic action semantics")
    if action_semantics == SUPERMIMIC_ACTION_CLIPPED:
        if "action_clip" not in contract:
            raise PolicyError("Clipped supermimic contract is missing action_clip")
        action_clip = _finite(contract["action_clip"], "action_clip")
        if action_clip <= 0:
            raise PolicyError("Contract field action_clip must be positive")
        last_action_mode = contract.get("last_action_semantics", "clipped")
        if last_action_mode not in LAST_ACTION:
            raise PolicyError(f"Contract field last_action_semantics must be one of {LAST_ACTION}")
    else:
        action_clip = None
        last_action_mode = contract.get("last_action_semantics", "raw")
        if last_action_mode not in LAST_ACTION:
            raise PolicyError(f"Contract field last_action_semantics must be one of {LAST_ACTION}")
    if contract["gyro_frame"] != "trunk":
        raise PolicyError(f"Unsupported supermimic gyro_frame: {contract['gyro_frame']!r}")

    joint_names = _csv_names(contract["joint_names"], "joint_names")
    action_joints = _csv_names(contract["action_joint_names"], "action_joint_names")
    tree_joints = _csv_names(contract["tree_joint_names"], "tree_joint_names")
    body_names = _csv_names(contract["body_names"], "body_names")
    anchor_body = _nonempty_str(contract["anchor_body_name"], "anchor_body_name")
    if anchor_body not in body_names:
        raise PolicyError(f"anchor_body_name {anchor_body!r} not in body_names")
    if not set(action_joints).issubset(joint_names) or not set(action_joints).issubset(tree_joints):
        raise PolicyError("action_joint_names must be present in both joint_names and tree_joint_names")

    count = len(action_joints)
    history = _positive_int(int(contract["history_length"]), "history_length")
    if _json_field(contract, "observation_history_lengths") != [history, history, history, history, history, 1, 1]:
        raise PolicyError("Unknown supermimic observation history lengths")
    term_widths = _json_field(contract, "term_widths")
    proprio_dim = _positive_int(int(contract["proprio_obs_dim"]), "proprio_obs_dim")
    input_dim = _positive_int(int(contract["input_dim"]), "input_dim")
    action_dim = _positive_int(int(contract["action_dim"]), "action_dim")
    if term_widths != [VECTOR_TERM_WIDTH, VECTOR_TERM_WIDTH, count, count, count] or proprio_dim != sum(term_widths) or action_dim != count:
        raise PolicyError("Contract term_widths or action_dim disagree with action_joint_names")

    goal_dim = input_dim - history * proprio_dim
    per_goal_frame = 2 * count + ROT6D_WIDTH
    if goal_dim <= 0 or goal_dim % per_goal_frame != 0:
        raise PolicyError("Contract input_dim disagrees with supermimic goal window layout")
    goal_frames = goal_dim // per_goal_frame
    if contract["input_shape"] != [1, input_dim] or contract["output_shape"] != [1, count]:
        raise PolicyError("Contract shapes disagree with its observation layout")

    default_values = _csv_floats(contract["default_joint_pos"], "default_joint_pos")
    if len(default_values) != len(joint_names):
        raise PolicyError("default_joint_pos length disagrees with joint_names")
    default_map = dict(zip(joint_names, default_values))
    home = [default_map[name] for name in action_joints]
    action_scale = _csv_floats(contract["action_scale"], "action_scale")
    if len(action_scale) != count:
        raise PolicyError("action_scale length disagrees with action_joint_names")
    limits = _json_field(contract, "joint_limits")

    has_buffers = _bool_str(contract["has_motion_buffers"], "has_motion_buffers")
    cyclic = _bool_str(contract["cyclic_motion"], "cyclic_motion")
    motion_length = _positive_int(int(contract["motion_length"]), "motion_length", minimum=2)

    anchor_ori_yaw_align = contract.get("anchor_ori_yaw_align", "none")
    if anchor_ori_yaw_align not in ("none", "current"):
        raise PolicyError(f"Unsupported supermimic anchor_ori_yaw_align: {anchor_ori_yaw_align!r}")
    joint_vel_source = contract.get("joint_vel_source", "servo")
    if joint_vel_source not in ("servo", "encoder_fd"):
        raise PolicyError(f"Unsupported supermimic joint_vel_source: {joint_vel_source!r}")

    onnx_file = _nonempty_str(contract.get("file", "policy.onnx"), "file")
    _file(root, onnx_file, "onnx")
    metadata = {key: str(contract[key]) for key in SUPERMIMIC_METADATA_KEYS}
    for opt_key in ("action_clip", "last_action_semantics", "anchor_ori_yaw_align", "joint_vel_source",
                    "kp_fw_legs", "kp_fw_others", "kp_fw_per_joint"):
        if opt_key in contract:
            metadata[opt_key] = str(contract[opt_key])
    if has_buffers:
        onnx_doc = {
            "file": onnx_file, "input": "obs", "output": "actions",
            "time_step_input": "time_step", "extra_outputs": True, "metadata": metadata,
        }
        reference_doc = {
            "source": "onnx_buffers", "anchor_body": anchor_body,
            "tree_joints": tree_joints, "bodies": body_names, "motion_length": motion_length,
        }
    else:
        onnx_doc = {"file": onnx_file, "input": "obs", "output": "actions", "metadata": metadata}
        reference_doc = {"file": "motion.npz", "sha256": contract["motion_sha256"], "anchor_body": anchor_body}

    actuator = {}
    if "bam_motor" in contract:
        actuator["motor"] = str(contract["bam_motor"])
    if "firmware_kp" in contract:
        actuator["kp_fw"] = _finite(contract["firmware_kp"], "firmware_kp")
    for opt_num in ("kp_fw_legs", "kp_fw_others", "delay_min_ms", "delay_max_ms", "delay_nominal_ms"):
        if opt_num in contract and contract[opt_num] not in (None, ""):
            actuator[opt_num] = _finite(contract[opt_num], opt_num)
    if "kp_fw_per_joint" in contract and contract["kp_fw_per_joint"]:
        raw_kpj = contract["kp_fw_per_joint"]
        kpj = None
        if isinstance(raw_kpj, dict):
            kpj = raw_kpj
        elif isinstance(raw_kpj, str):
            stripped = raw_kpj.strip()
            if stripped.startswith("{"):
                kpj = json.loads(stripped)
            elif stripped:
                vals = [v.strip() for v in stripped.split(",") if v.strip()]
                if len(vals) == len(action_joints):
                    kpj = dict(zip(action_joints, vals))
        if isinstance(kpj, dict):
            actuator["kp_fw_per_joint"] = {str(k): _finite(v, f"kp_fw_per_joint[{k}]") for k, v in kpj.items()}
    motor = root / "motor.json"
    if motor.is_file():
        data = json.loads(motor.read_text(encoding="utf-8"))
        params = data.get("params") if isinstance(data, dict) else None
        if isinstance(params, dict) and "actuator" in params:
            actuator["motor"] = str(params["actuator"])
        for key in ("motor", "kp_fw", "kp_fw_legs", "kp_fw_others", "kp_fw_per_joint",
                    "vin_range", "delay_min_ms", "delay_max_ms", "delay_nominal_ms"):
            if key in data and data[key] is not None:
                actuator[key] = data[key]

    jvel_term = {"term": "joint_vel", "history": history}
    if joint_vel_source != "servo":
        jvel_term["source"] = joint_vel_source
    anchor_ori_term = {"term": "ref_anchor_ori_b", "frames": goal_frames, "stride": SUPERMIMIC_GOAL_STRIDE}
    if anchor_ori_yaw_align != "none":
        anchor_ori_term["yaw_align"] = anchor_ori_yaw_align

    observation = [
        {"term": "gravity", "frame": "body", "history": history},
        {"term": "gyro", "frame": "body", "filter": "none", "history": history},
        {"term": "joint_pos", "relative_to": "home", "history": history},
        jvel_term,
        {"term": "last_action", "history": history},
        {"term": "ref_joint_window", "frames": goal_frames, "stride": SUPERMIMIC_GOAL_STRIDE},
        anchor_ori_term,
    ]
    return {
        "schema": SCHEMA, "name": root.name, "task": contract["task"], "source": MOZI_SUPERMIMIC,
        "deployment_status": contract.get("deployment_status", "unspecified"),
        "onnx": onnx_doc,
        "dt": _finite(contract["policy_dt"], "policy_dt"), "joints": action_joints,
        "home": home,
        "observation": observation,
        "action": {"type": "default_offset", "clip": action_clip, "scale": action_scale,
                   "limits": limits, "last_action": last_action_mode},
        "reference": reference_doc,
        # Default to one safe finite cycle + 2 s active hold before open-loop HOLD.
        # Cyclic contracts can opt into continuous looping via ``import_policy.py --loop``
        # (``end='run_until_stopped', end_policy_s=0.0, cyclic=True``).
        "lifecycle": {
            "start_pose": "reference_first_frame", "ramp_s": IMPORT_RAMP_S,
            "settle_s": IMPORT_SETTLE_S, "end": "hold_after",
            "end_policy_s": SUPERMIMIC_END_POLICY_S,
            "cyclic": False,
        },
        "safety": {"fall_gravity_z": SUPERMIMIC_FALL_GRAVITY_Z},
        "actuator": actuator,
    }


IMPORTERS = {
    MOZI_MIMIC: import_mozi_mimic,
    MOZI_SUPERMIMIC: import_supermimic,
}


def public_model(root: Path, document: dict) -> Path:
    """Check a portable description against the exact model next to it."""
    if document.get("role") not in {"playback", "velocity", "recovery"}:
        raise PolicyError(f"Unknown policy role: {document.get('role')!r}")
    model = document.get("onnx")
    if not isinstance(model, dict) or not isinstance(model.get("sha256"), str):
        raise PolicyError("policy.json requires onnx.file and onnx.sha256")
    filename = model.get("file")
    if not isinstance(filename, str) or Path(filename).name != filename:
        raise PolicyError("ONNX file must be adjacent to policy.json")
    path = _file(root, filename, "onnx")
    if path.suffix.lower() != ".onnx" or sha256_file(path) != model["sha256"]:
        raise PolicyError("policy.json ONNX SHA-256 mismatch")
    contract = document.get("training_contract")
    if contract is not None:
        if not isinstance(contract, dict):
            raise PolicyError("training_contract must be an object")
        if "file" in contract and _file(root, contract["file"], "training_contract.file") != path:
            raise PolicyError("The training contract and policy.json name different ONNX files")
    return path


def load_document(root, document=None) -> dict:
    """Translate a training export or a published playback package to player settings."""
    root = Path(root)
    if document is None:
        path = root / SPEC_FILE
        if not path.is_file():
            path = root / CONTRACT_FILE
        if not path.is_file():
            raise PolicyError(f"No {SPEC_FILE} or {CONTRACT_FILE} in {root}")
        document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise PolicyError("Policy description must be a JSON object")
    if document.get("schema") == PUBLIC_SCHEMA:
        path = public_model(root, document)
        role = document["role"]
        if role != "playback" and "observation" not in document:
            raise PolicyError(f"Expected playback, got {role!r}")
        if "training_contract" in document:
            contract = document["training_contract"]
            converted = load_document(root, contract)
            if _file(root, converted["onnx"]["file"], "onnx") != path:
                raise PolicyError("Playback settings refer to a different ONNX file")
            return converted
        document = dict(document, schema=SCHEMA)
        if role == "playback":
            document.pop("role")
    if "schema" in document:
        if document["schema"] != SCHEMA:
            raise PolicyError(f"Unsupported policy schema: {document['schema']!r}")
        return document
    version = document.get("contract_version")
    if version not in IMPORTERS:
        raise PolicyError(f"Unsupported training contract: {version!r}")
    return IMPORTERS[version](root, document)


def load_spec(root) -> PolicySpec:
    """Load and validate the policy description in a bundle directory."""
    root = Path(root)
    return parse_spec(root, load_document(root))
