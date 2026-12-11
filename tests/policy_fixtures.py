"""Synthetic mozi-mimic-v1 exports: small, deterministic and independent of real data."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from mozi.constants import OBSERVATION_DOF_ORDER
from mozi.policy.spec import MOZI_MIMIC_ACTION, MOZI_MIMIC_END, MOZI_MIMIC_OBSERVATION

JOINTS = list(OBSERVATION_DOF_ORDER)
COUNT = len(JOINTS)
WIDTH = 6 + 5 * COUNT + 2
HOME = np.linspace(-0.2, 0.2, COUNT)
SCALE = np.linspace(0.1, 0.35, COUNT)
LIMITS = {name: [-1.0, 1.0] for name in JOINTS}
WEIGHT_STD = 0.5


def write_motion(path: Path, frames=6, seed=1):
    """Reference with a head column and shuffled joint order, as real exports have."""
    rng = np.random.default_rng(seed)
    names = ["head", *JOINTS[::-1]]
    positions = rng.uniform(-0.5, 0.5, (frames, len(names)))
    positions[:, 0] = 0.0
    velocities = rng.normal(0, 1, (frames, len(names)))
    np.savez(path, fps=np.float64(50.0), joint_names=np.array(names), joint_pos=positions, joint_vel=velocities)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_onnx(path: Path, metadata: dict, seed=2, batch=1, width=WIDTH):
    """Linear actor ``obs @ W + b`` with a fixed batch, like rsl_rl exports."""
    rng = np.random.default_rng(seed)
    weight = rng.normal(0, WEIGHT_STD, (width, COUNT)).astype(np.float32)
    bias = rng.normal(0, 1, COUNT).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["obs", "W"], ["mm"]), helper.make_node("Add", ["mm", "b"], ["actions"])],
        "actor", [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [batch, width])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [batch, COUNT])],
        [numpy_helper.from_array(weight, "W"), numpy_helper.from_array(bias, "b")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    helper.set_model_props(model, metadata)
    onnx.save(model, str(path))
    return weight, bias


def make_mimic_export(directory: Path, frames=6, contract_overrides=None, onnx_overrides=None):
    """Write policy.onnx, motion.npz, motor.json and policy_contract.json; return the contract."""
    directory.mkdir(parents=True, exist_ok=True)
    digest = write_motion(directory / "motion.npz", frames)
    contract = {
        "contract_version": "mozi-mimic-v1", "task": "synthetic_dance", "joint_names": ",".join(JOINTS),
        "policy_dt": "0.02", "motion_sha256": digest, "observation_names": json.dumps(MOZI_MIMIC_OBSERVATION),
        "residual_scale": json.dumps(SCALE.tolist()), "default_joint_pos": json.dumps(HOME.tolist()),
        "joint_limits": json.dumps(LIMITS), "action_semantics": MOZI_MIMIC_ACTION, "end_behavior": MOZI_MIMIC_END,
        "deployment_status": "candidate_not_hardware_validated",
    }
    contract.update(contract_overrides or {})
    metadata = {key: value for key, value in contract.items()}
    metadata.update(onnx_overrides or {})
    write_onnx(directory / "policy.onnx", metadata)
    contract.update(input_shape=[1, WIDTH], output_shape=[1, COUNT], onnx_max_abs_error=0.0)
    (directory / "policy_contract.json").write_text(json.dumps(contract), encoding="utf-8")
    (directory / "motor.json").write_text(json.dumps({"motor": "hls1910", "kp_fw": 5.0}), encoding="utf-8")
    return contract


def training_reference(directory: Path):
    """Policy-ordered reference arrays, read independently of mozi.policy."""
    with np.load(directory / "motion.npz") as data:
        names = list(data["joint_names"])
        order = [names.index(name) for name in JOINTS]
        return data["joint_pos"][:, order], data["joint_vel"][:, order]


def training_observation(reference, step, gyro, gravity, q, qd, previous):
    """Verbatim mimic/core/motion.py Motion.observation formula."""
    positions, velocities = reference
    frames = len(positions)
    index = int(np.clip(step, 0, frames - 1))
    phase = 2 * np.pi * index / (frames - 1)
    return np.concatenate([gyro, gravity, np.asarray(q) - HOME, qd, previous, positions[index] - HOME,
                           velocities[index], [np.sin(phase), np.cos(phase)]]).astype(np.float32)


def training_targets(reference, step, action):
    """Verbatim mimic Motion.targets formula."""
    positions = reference[0]
    index = int(np.clip(step, 0, len(positions) - 1))
    bounds = np.array([LIMITS[name] for name in JOINTS])
    return np.clip(positions[index] + SCALE * np.clip(action, -3, 3), bounds[:, 0], bounds[:, 1])
