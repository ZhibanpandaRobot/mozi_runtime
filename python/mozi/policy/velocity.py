"""Deployment contracts for command-driven 18-joint velocity policies (63-D mjlab layout only)."""

import math
import os
from pathlib import Path

import numpy as np

from mozi.constants import (FALL_GRAVITY_Z_THRESHOLD, OBSERVATION_DOF_ORDER, POLICY_PERIOD_S,
                            POLICY_ACTION_SCALE, POLICY_OBSERVATION_SIZE, VELOCITY_AXES)
from mozi.policy.actor import OnnxActor
from mozi.policy.spec import PUBLIC_SCHEMA, PolicyError, sha256_file
from mozi.policy.walk_numpy import NumpyWalk

MJLAB_LAYOUT = "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command"
# Training-contract keys that must equal the ONNX metadata when present.
CONTRACT_KEYS = ("observation_names", "command_names", "joint_names", "default_joint_pos", "action_scale", "policy_dt")
WALK_BACKEND_ENV = "MOZI_WALK_BACKEND"
NUMPY_WALK_ATOL = 2e-5


def _numbers(text, field):
    try:
        values = np.array([float(v) for v in text.split(",")], dtype=np.float64)
    except (AttributeError, ValueError) as exc:
        raise PolicyError(f"Invalid velocity metadata {field}") from exc
    if not np.isfinite(values).all():
        raise PolicyError(f"Nonfinite velocity metadata {field}")
    return values


def _command_limits(limits):
    if limits is None:
        return None
    if not isinstance(limits, dict) or set(limits) != set(VELOCITY_AXES):
        raise PolicyError("command_limits must give [min, max] for vx, vy and vtheta")
    result = {}
    for axis in VELOCITY_AXES:
        pair = limits[axis]
        if (not isinstance(pair, list) or len(pair) != 2
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in pair)
                or not pair[0] <= 0 <= pair[1]):
            raise PolicyError(f"Invalid command_limits for {axis}")
        result[axis] = tuple(pair)
    return result


class VelocityBundle(OnnxActor):
    """Validated model resources. WalkMove owns the command and action history."""

    role = "velocity"

    def __init__(self, path, contract=None, *, name=None, builtin=False):
        self.path = Path(path)
        self.name = name or self.path.stem
        self.model_sha256 = sha256_file(self.path)
        self.inference_backend = "ort"
        self.inference_backend_error = None
        self._numpy_walk = None
        contract = {} if contract is None else contract
        if "onnx_sha256" in contract and self.model_sha256 != contract["onnx_sha256"]:
            raise PolicyError("Velocity ONNX SHA-256 mismatch")
        super().__init__(self.path, action_dim=len(OBSERVATION_DOF_ORDER))
        meta = self.session.get_modelmeta().custom_metadata_map
        for key in CONTRACT_KEYS:
            if key in contract and (key not in meta or str(contract[key]) != meta[key]):
                raise PolicyError(f"Velocity contract differs from ONNX metadata: {key}")
        if "contract_version" in meta or "contract_version" in contract:
            raise PolicyError("Only the 63-D mjlab velocity layout is supported (no contract_version)")
        self.recipe = contract.get("recipe")
        self.fall_gravity_z = FALL_GRAVITY_Z_THRESHOLD
        self.command_limits = _command_limits(contract.get("command_limits"))
        self.joints = tuple(OBSERVATION_DOF_ORDER)
        names = tuple(meta.get("joint_names", "").split(","))
        if builtin:   # the installed walk entry may list extra joints (e.g. head) in its metadata
            valid_layout = len(set(names)) == len(names) and set(self.joints).issubset(names)
        else:
            valid_layout = (meta.get("observation_names") == MJLAB_LAYOUT and meta.get("command_names") == "twist"
                            and names in (self.joints, ("head",) + self.joints))
        if not valid_layout or self.observation_dim != POLICY_OBSERVATION_SIZE:
            raise PolicyError(f"Velocity policies must use the {POLICY_OBSERVATION_SIZE}-D mjlab layout; "
                              "motion playback requires a policy description")
        if not math.isclose(float(meta.get("policy_dt", POLICY_PERIOD_S)), POLICY_PERIOD_S, abs_tol=1e-8):
            raise PolicyError(f"Velocity policy_dt must match the {POLICY_PERIOD_S} s control period")
        for key, width in (("input_shape", self.observation_dim), ("output_shape", self.action_dim)):
            if key in contract and contract[key] != [1, width]:
                raise PolicyError(f"Velocity contract differs from the ONNX {key}")
        home = _numbers(meta.get("default_joint_pos"), "default_joint_pos")
        if len(home) != len(names):
            raise PolicyError("Invalid velocity default_joint_pos")
        self.default_pose = dict(zip(names, home.tolist()))
        scale_text = str(POLICY_ACTION_SCALE) if builtin else meta.get("action_scale")
        scales = _numbers(scale_text, "action_scale")
        if len(scales) not in (1, self.action_dim) or np.any(scales <= 0):
            raise PolicyError("Invalid velocity action_scale")
        self.scales = np.broadcast_to(scales, (self.action_dim,))
        if self.name in ("walk", "walkgetup") and os.environ.get(WALK_BACKEND_ENV) == "numpy":
            try:
                candidate = NumpyWalk(self.path)
                samples = np.random.default_rng(0).normal(size=(32, self.observation_dim)).astype(np.float32)
                samples[0] = 0
                reference = super().infer(samples)
                actual = np.concatenate([candidate(row[None, :]) for row in samples])
                if not np.allclose(actual, reference, rtol=0, atol=NUMPY_WALK_ATOL):
                    raise ValueError("NumPy walk action differs from ORT")
            except (ArithmeticError, KeyError, OSError, StopIteration, TypeError, ValueError) as exc:
                self.inference_backend_error = f"{type(exc).__name__}: {exc}"
            else:
                self._numpy_walk = candidate
                self.inference_backend = "numpy"
        self._summary = {
            "name": self.name, "role": self.role, "task": "velocity", "source": "mjlab-velocity",
            "dt": POLICY_PERIOD_S, "observation_dim": self.observation_dim, "joints": list(self.joints),
            "gyro_frame": "sensor",
            "command_limits": self.command_limits, "fall_gravity_z": self.fall_gravity_z,
            "inference_backend": self.inference_backend, "inference_backend_error": self.inference_backend_error,
        }

    def infer(self, observation):
        if (self._numpy_walk is None or type(observation) is not np.ndarray
                or observation.dtype != np.float32 or observation.shape != (1, self.observation_dim)):
            return super().infer(observation)
        if not np.isfinite(observation).all():
            raise ValueError(f"Expected finite [N,{self.observation_dim}] observations")
        action = self._numpy_walk(observation)
        if action.shape != (1, self.action_dim) or not np.isfinite(action).all():
            raise ValueError("Policy returned invalid action shape or values")
        return action

    def summary(self):
        return dict(self._summary)


def load_velocity(root, contract=None):
    root = Path(root)
    if root.is_file():
        if root.suffix.lower() != ".onnx":
            raise PolicyError("Expected a velocity ONNX file or a policy folder")
        return VelocityBundle(root, contract)
    model = root / "policy.onnx"
    if not model.is_file():
        candidates = sorted(root.glob("*.onnx"))
        if len(candidates) != 1:
            raise PolicyError(f"Expected policy.onnx or one velocity ONNX in {root}")
        model = candidates[0]
    return VelocityBundle(model, contract, name=root.name)


def velocity_document(bundle, model: Path, name: str) -> dict:
    """Describe the actor actually loaded."""
    metadata = bundle.session.get_modelmeta().custom_metadata_map
    contract = {key: metadata[key] for key in CONTRACT_KEYS if key in metadata}
    contract["task"] = "velocity"
    if bundle.command_limits is not None:
        contract["command_limits"] = bundle.command_limits
    if bundle.recipe is not None:
        contract["recipe"] = bundle.recipe
    return {"schema": PUBLIC_SCHEMA, "role": "velocity", "name": name,
            "onnx": {"file": model.name, "sha256": sha256_file(model)}, "training_contract": contract}
