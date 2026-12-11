"""Tests for mozi-supermimic-v1 bundles, SO(3) local yaw tracking and import_policy."""

import importlib.util
import json
import math
from pathlib import Path
import sys
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest

from mozi.constants import MOTOR_TO_ID, NEUTRAL_POSE
from mozi.policy import PolicyError, PolicyPlayer, load_bundle, load_policies
from mozi.policy.orientation import (
    propagate_yaw_so3,
    quat_to_mat,
    relative_ori_rot6d,
    rot_z_mats,
    trunk_mat_from_gravity_and_yaw,
    wrap_to_pi,
    yaw_from_quat,
)
from mozi.policy.player import FINISHED
from mozi.policy.spec import (
    MOZI_SUPERMIMIC,
    SPEC_FILE,
    SUPERMIMIC_ACTION,
    SUPERMIMIC_OBSERVATION,
    load_document,
)
from test_runtime import finish_ramp, force_body_gravity, ready_runtime

ROOT = Path(__file__).resolve().parents[1]

ACTION_JOINTS = [
    "head",
    "right_shoulder_pitch", "right_shoulder_roll", "right_elbow",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch",
    "right_knee", "right_ankle_pitch", "right_ankle_roll",
    "left_shoulder_pitch", "left_shoulder_roll", "left_elbow",
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch",
    "left_knee", "left_ankle_pitch", "left_ankle_roll",
]
# Swap hip_pitch and hip_yaw as in MOZI V1.0 MJCF tree order vs Policy A order.
TREE_JOINTS = [
    "head",
    "right_shoulder_pitch", "right_shoulder_roll", "right_elbow",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw",
    "right_knee", "right_ankle_pitch", "right_ankle_roll",
    "left_shoulder_pitch", "left_shoulder_roll", "left_elbow",
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw",
    "left_knee", "left_ankle_pitch", "left_ankle_roll",
]
BODIES = ["trunk", "head", "foot", "foot_2"]
COUNT = len(ACTION_JOINTS)
HISTORY = 4
GOAL_FRAMES = 10
GOAL_STRIDE = 5
PROPRIO_DIM = 3 + 3 + 3 * COUNT
INPUT_DIM = HISTORY * PROPRIO_DIM + GOAL_FRAMES * (2 * COUNT + 6)
HOME = [0.0] * COUNT
ACTION_SCALE = [0.25] * COUNT
LIMITS = {name: [-1.0, 1.0] for name in ACTION_JOINTS}


def load_import_tool():
    from mozi.policy import pack
    return pack


def _random_quats(rng, shape):
    q = rng.normal(0.0, 1.0, shape + (4,))
    q[..., 0] = np.abs(q[..., 0]) + 1.0
    return (q / np.linalg.norm(q, axis=-1, keepdims=True)).astype(np.float32)


def make_supermimic_export(
    directory: Path,
    frames: int = 12,
    *,
    cyclic: bool = True,
    contract_overrides: dict | None = None,
    onnx_overrides: dict | None = None,
    seed: int = 11,
):
    """Build a synthetic mozi-supermimic-v1 run directory with baked motion buffers."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    joint_pos = rng.uniform(-0.4, 0.4, (frames, COUNT)).astype(np.float32)
    joint_vel = rng.normal(0.0, 0.5, (frames, COUNT)).astype(np.float32)
    body_pos_w = rng.normal(0.0, 0.1, (frames, len(BODIES), 3)).astype(np.float32)
    body_quat_w = _random_quats(rng, (frames, len(BODIES)))
    body_lin_vel_w = rng.normal(0.0, 0.1, (frames, len(BODIES), 3)).astype(np.float32)
    body_ang_vel_w = rng.normal(0.0, 0.1, (frames, len(BODIES), 3)).astype(np.float32)

    contract = {
        "file": "policy.onnx",
        "onnx_max_abs_error": 0.0,
        "input_shape": [1, INPUT_DIM],
        "output_shape": [1, COUNT],
        "contract_version": MOZI_SUPERMIMIC,
        "task": "supermimic",
        "task_slot": "motion",
        "run_name": "synthetic_popping",
        "robot": "moziv1.0-1119-zero",
        "joint_names": ",".join(ACTION_JOINTS),
        "action_joint_names": ",".join(ACTION_JOINTS),
        "tree_joint_names": ",".join(TREE_JOINTS),
        "body_names": ",".join(BODIES),
        "anchor_body_name": "trunk",
        "default_joint_pos": ",".join(str(v) for v in HOME),
        "action_scale": ",".join(str(v) for v in ACTION_SCALE),
        "joint_limits": json.dumps(LIMITS),
        "policy_dt": "0.02",
        "history_length": str(HISTORY),
        "proprio_obs_dim": str(PROPRIO_DIM),
        "term_widths": json.dumps([3, 3, COUNT, COUNT, COUNT]),
        "observation_names": json.dumps(SUPERMIMIC_OBSERVATION),
        "observation_history_lengths": json.dumps([HISTORY, HISTORY, HISTORY, HISTORY, HISTORY, 1, 1]),
        "input_dim": str(INPUT_DIM),
        "action_dim": str(COUNT),
        "has_motion_buffers": "true",
        "motion_length": str(frames),
        "cyclic_motion": "true" if cyclic else "false",
        "motion_sha256": "0" * 64,
        "bam_motor": "hd1910M",
        "firmware_kp": "5.0",
        "gyro_frame": "trunk",
        "action_semantics": SUPERMIMIC_ACTION,
        "deployment_status": "candidate_not_hardware_validated",
    }
    contract.update(contract_overrides or {})

    meta = {k: str(v) for k, v in contract.items() if k not in ("file", "onnx_max_abs_error", "input_shape", "output_shape")}
    meta.update(onnx_overrides or {})

    weight = rng.normal(0.0, 0.2, (INPUT_DIM, COUNT)).astype(np.float32)
    bias = rng.normal(0.0, 0.1, (COUNT,)).astype(np.float32)
    nodes = [
        helper.make_node("MatMul", ["obs", "W"], ["mm"]),
        helper.make_node("Add", ["mm", "b"], ["actions"]),
        helper.make_node("Cast", ["time_step"], ["ts_i64"], to=TensorProto.INT64),
        helper.make_node("Clip", ["ts_i64", "c_zero", "c_max"], ["ts_clamped"]),
        helper.make_node("Squeeze", ["ts_clamped", "sq_axis"], ["ts_idx"]),
        helper.make_node("Gather", ["_joint_pos", "ts_idx"], ["joint_pos"], axis=0),
        helper.make_node("Gather", ["_joint_vel", "ts_idx"], ["joint_vel"], axis=0),
        helper.make_node("Gather", ["_body_pos_w", "ts_idx"], ["body_pos_w"], axis=0),
        helper.make_node("Gather", ["_body_quat_w", "ts_idx"], ["body_quat_w"], axis=0),
        helper.make_node("Gather", ["_body_lin_vel_w", "ts_idx"], ["body_lin_vel_w"], axis=0),
        helper.make_node("Gather", ["_body_ang_vel_w", "ts_idx"], ["body_ang_vel_w"], axis=0),
    ]
    inits = [
        numpy_helper.from_array(weight, "W"),
        numpy_helper.from_array(bias, "b"),
        numpy_helper.from_array(np.array(0, dtype=np.int64), "c_zero"),
        numpy_helper.from_array(np.array(frames - 1, dtype=np.int64), "c_max"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "sq_axis"),
        numpy_helper.from_array(joint_pos, "_joint_pos"),
        numpy_helper.from_array(joint_vel, "_joint_vel"),
        numpy_helper.from_array(body_pos_w, "_body_pos_w"),
        numpy_helper.from_array(body_quat_w, "_body_quat_w"),
        numpy_helper.from_array(body_lin_vel_w, "_body_lin_vel_w"),
        numpy_helper.from_array(body_ang_vel_w, "_body_ang_vel_w"),
    ]
    graph = helper.make_graph(
        nodes,
        "supermimic_actor",
        [
            helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, INPUT_DIM]),
            helper.make_tensor_value_info("time_step", TensorProto.FLOAT, [1, 1]),
        ],
        [
            helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, COUNT]),
            helper.make_tensor_value_info("joint_pos", TensorProto.FLOAT, [1, COUNT]),
            helper.make_tensor_value_info("joint_vel", TensorProto.FLOAT, [1, COUNT]),
            helper.make_tensor_value_info("body_pos_w", TensorProto.FLOAT, [1, len(BODIES), 3]),
            helper.make_tensor_value_info("body_quat_w", TensorProto.FLOAT, [1, len(BODIES), 4]),
            helper.make_tensor_value_info("body_lin_vel_w", TensorProto.FLOAT, [1, len(BODIES), 3]),
            helper.make_tensor_value_info("body_ang_vel_w", TensorProto.FLOAT, [1, len(BODIES), 3]),
        ],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    helper.set_model_props(model, meta)
    onnx.save(model, str(directory / "policy.onnx"))
    # Include typical SuperMimic training run files that import_policy must NOT copy.
    (directory / "policy_motion.onnx").write_bytes((directory / "policy.onnx").read_bytes())
    (directory / "actor.pt").write_bytes(b"checkpoint")
    (directory / "metrics.jsonl").write_text("{}\n", encoding="utf-8")
    (directory / "policy_contract.json").write_text(json.dumps(contract), encoding="utf-8")
    (directory / "motor.json").write_text(
        json.dumps({"params": {"actuator": "hd1910M"}, "kp_fw": 5.0}), encoding="utf-8",
    )
    return {
        "contract": contract,
        "joint_pos_tree": joint_pos,
        "joint_vel_tree": joint_vel,
        "body_quat_w": body_quat_w,
    }


def make_sensors(rng):
    g = np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), -1.0])
    g /= np.linalg.norm(g)
    return {
        "gravity_body": g,
        "gyro_body": rng.normal(0.0, 0.5, 3),
        "gyro_sensor": rng.normal(0.0, 0.5, 3),
        "joint_pos": dict(zip(ACTION_JOINTS, rng.uniform(-0.4, 0.4, COUNT))),
        "joint_vel": dict(zip(ACTION_JOINTS, rng.normal(0.0, 1.0, COUNT))),
    }


def test_orientation_math_exact_inversion_and_so3_yaw_integration():
    rng = np.random.default_rng(1)
    for _ in range(30):
        yaw = float(rng.uniform(-math.pi, math.pi))
        pitch = float(rng.uniform(-0.9, 0.9))
        roll = float(rng.uniform(-0.9, 0.9))
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)
        R_true = (
            np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        )
        g_body = R_true.T @ np.array([0.0, 0.0, -1.0])
        R_rec = trunk_mat_from_gravity_and_yaw(g_body, yaw)
        np.testing.assert_allclose(R_rec, R_true, atol=1e-12)
        np.testing.assert_allclose(R_rec.T @ np.array([0.0, 0.0, -1.0]), g_body, atol=1e-12)

        # Pure world-Z angular rate under arbitrary 3D tilt must advance yaw exactly by wz * dt.
        wz = float(rng.uniform(-3.0, 3.0))
        dt = 0.02
        omega_body = R_true.T @ np.array([0.0, 0.0, wz])
        next_yaw = propagate_yaw_so3(R_true, omega_body, dt)
        assert wrap_to_pi(next_yaw - (yaw + wz * dt)) == pytest.approx(0.0, abs=1e-12)


def test_supermimic_direct_load_reorders_tree_to_action_joints_and_matches_formula(tmp_path):
    data = make_supermimic_export(tmp_path, frames=12, cyclic=True)
    bundle = load_bundle(tmp_path)
    assert bundle.spec.observation_dim == INPUT_DIM
    assert bundle.spec.joints == tuple(ACTION_JOINTS)
    assert bundle.reference.frames == 12
    assert bundle.spec.end == "hold_after" and not bundle.spec.cyclic
    assert bundle.end_steps == 11 + 100

    # Tree-to-policy reordering check (hip_yaw and hip_pitch are swapped).
    order = [TREE_JOINTS.index(n) for n in ACTION_JOINTS]
    np.testing.assert_allclose(bundle.reference.positions, data["joint_pos_tree"][:, order], atol=1e-6)
    np.testing.assert_allclose(bundle.reference.velocities, data["joint_vel_tree"][:, order], atol=1e-6)

    player = PolicyPlayer(bundle, dict(NEUTRAL_POSE), dict(NEUTRAL_POSE), 0.0)
    rng = np.random.default_rng(7)
    s0 = make_sensors(rng)
    obs0, pending0, step0 = player.prepare(s0)
    obs0_repeat, _, _ = player.prepare(s0)
    # Prepare is strictly side-effect-free (including est_yaw).
    np.testing.assert_array_equal(obs0, obs0_repeat)
    assert player.est_yaw is None and player.step == 0 and player.history == {}

    # Check exact 692-D layout on step 0 (repeated 4x proprio + 10-frame clamped goal window).
    anchor_quats = data["body_quat_w"][:, 0].astype(np.float64)
    init_yaw = yaw_from_quat(anchor_quats[0])
    R0 = trunk_mat_from_gravity_and_yaw(s0["gravity_body"], init_yaw)
    idx0 = np.minimum(np.arange(GOAL_FRAMES) * GOAL_STRIDE, 11)
    expected_cmd = np.concatenate(
        [bundle.reference.positions[idx0], bundle.reference.velocities[idx0]], axis=-1,
    ).reshape(-1)
    expected_ori = relative_ori_rot6d(R0, anchor_quats[idx0], None)
    q_rel0 = np.array([s0["joint_pos"][n] for n in ACTION_JOINTS], dtype=np.float32)
    dq0 = np.array([s0["joint_vel"][n] for n in ACTION_JOINTS], dtype=np.float32)
    expected_obs0 = np.concatenate([
        np.tile(s0["gravity_body"].astype(np.float32), HISTORY),
        np.tile(s0["gyro_body"].astype(np.float32), HISTORY),
        np.tile(q_rel0, HISTORY),
        np.tile(dq0, HISTORY),
        np.zeros(HISTORY * COUNT, dtype=np.float32),
        expected_cmd.astype(np.float32),
        expected_ori,
    ])
    np.testing.assert_allclose(obs0[0], expected_obs0, atol=1e-6)

    # Commit advances est_yaw, stores raw (unclipped!) last_action, and drives head too.
    raw_action = rng.normal(0.0, 5.0, COUNT).astype(np.float32)
    targets = player.commit(raw_action, pending0, step0)
    expected_yaw1 = propagate_yaw_so3(R0, s0["gyro_body"], 0.02)
    assert player.est_yaw == pytest.approx(expected_yaw1, abs=1e-12)
    np.testing.assert_allclose(player.last_action, raw_action, atol=1e-6)
    expected_tgt = np.clip(np.asarray(ACTION_SCALE) * raw_action, -1.0, 1.0)
    np.testing.assert_allclose([targets[n] for n in ACTION_JOINTS], expected_tgt, atol=1e-6)
    assert targets["head"] == pytest.approx(float(expected_tgt[0]), abs=1e-6)


def test_pure_onnxruntime_buffer_extraction_matches_onnx_path(tmp_path):
    make_supermimic_export(tmp_path, frames=8, cyclic=True)
    bundle_fast = load_bundle(tmp_path)
    # Simulate UNO Q (no `onnx` package installed) by blocking `import onnx`.
    with mock.patch.dict(sys.modules, {"onnx": None}):
        bundle_ort = load_bundle(tmp_path)
    np.testing.assert_allclose(bundle_ort.reference.positions, bundle_fast.reference.positions, atol=1e-7)
    np.testing.assert_allclose(bundle_ort.reference.velocities, bundle_fast.reference.velocities, atol=1e-7)
    np.testing.assert_allclose(bundle_ort.reference.anchor_quats, bundle_fast.reference.anchor_quats, atol=1e-7)


def test_import_policy_supermimic_extracts_motion_skips_training_artifacts_and_supports_loop(tmp_path):
    source = tmp_path / "supermimic_popping_run"
    make_supermimic_export(source, frames=10, cyclic=True)
    tool = load_import_tool()

    # Default import: one cycle followed by a two-second active hold; actuator metadata folds into policy.json.
    target = tool.import_policy(source, tmp_path / "policies", name="popping_safe")
    files = {p.name for p in target.iterdir()}
    assert files == {"policy.onnx", "motion.npz", "golden.npz", "policy.json", "policy_contract.json"}
    assert "motor.json" not in files
    assert "actor.pt" not in files and "metrics.jsonl" not in files and "policy_motion.onnx" not in files
    bundle = load_bundle(target)
    assert bundle.spec.actuator["motor"] == "hd1910M" and bundle.spec.actuator["kp_fw"] == 5.0
    assert bundle.golden_error == 0.0 and bundle.spec.reference_source == "file"
    assert bundle.spec.end == "hold_after" and not bundle.spec.cyclic and bundle.end_steps == 9 + 100

    # Imported bundles control the time spent at their final reference.
    document = json.loads((target / SPEC_FILE).read_text(encoding="utf-8"))
    document["lifecycle"]["end_policy_s"] = 0.8
    (target / SPEC_FILE).write_text(json.dumps(document), encoding="utf-8")
    assert load_bundle(target).end_steps == 9 + 40

    # World-yaw policies continue sensing their heading during the final hold.
    player = PolicyPlayer(bundle, dict(NEUTRAL_POSE), dict(NEUTRAL_POSE), 0.0)
    player.step = bundle.reference.frames - 1
    player.est_yaw = 0.7
    sensors = make_sensors(np.random.default_rng(23))
    sensors.update(gyro_body=(0.0, 0.0, 0.0), gravity_body=(0.0, 0.0, -1.0))
    _, pending, _ = player.prepare(sensors)
    assert pending.est_yaw == pytest.approx(0.7, abs=1e-12)

    # Tampering motion.npz is caught by SHA-256 check.
    (target / "motion.npz").write_bytes(b"x" + (target / "motion.npz").read_bytes()[1:])
    bundles, errors = load_policies(tmp_path / "policies")
    assert not bundles and "SHA-256" in errors["popping_safe"]

    # --loop import: continuous cyclic playback with seamless wrap + loop_yaw_offset.
    loop_target = tool.import_policy(source, tmp_path / "policies_loop", name="popping_loop", loop=True)
    loop_bundle = load_bundle(loop_target)
    assert loop_bundle.spec.end == "run_until_stopped" and loop_bundle.spec.cyclic and loop_bundle.end_steps is None

    player = PolicyPlayer(loop_bundle, dict(NEUTRAL_POSE), dict(NEUTRAL_POSE), 0.0)
    rng = np.random.default_rng(19)
    for k in range(25):  # 2.5 cycles across 10-frame clip
        assert player.step == k % 10
        assert player.loop_yaw_offset == pytest.approx((k // 10) * loop_bundle.reference.clip_yaw_delta, abs=1e-12)
        obs, pending, step = player.prepare(make_sensors(rng))
        action = loop_bundle.infer(obs)[0]
        player.commit(action, pending, step)
    assert player.inference_count == 25


def test_supermimic_strict_validation_and_noncyclic_loop_rejection(tmp_path):
    # Non-cyclic contract rejects --loop.
    nc_dir = tmp_path / "noncyclic"
    make_supermimic_export(nc_dir, frames=8, cyclic=False)
    with pytest.raises(SystemExit, match="cyclic_motion"):
        load_import_tool().import_policy(nc_dir, tmp_path / "dest", loop=True)

    # cyclic=True with end='hold_after' is rejected by parse_spec (prevents unsafe mid-cycle freeze).
    bad_lc = tmp_path / "bad_lc"
    make_supermimic_export(bad_lc, frames=8, cyclic=True)
    doc = load_document(bad_lc)
    doc["lifecycle"]["cyclic"] = True
    (bad_lc / SPEC_FILE).write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(PolicyError, match="run_until_stopped"):
        load_bundle(bad_lc)

    # Unsupported gyro_frame or task_slot or tampered ONNX metadata rejected.
    bad_gyro = tmp_path / "bad_gyro"
    make_supermimic_export(bad_gyro, contract_overrides={"gyro_frame": "imu"})
    with pytest.raises(PolicyError, match="gyro_frame"):
        load_bundle(bad_gyro)

    bad_meta = tmp_path / "bad_meta"
    make_supermimic_export(bad_meta, onnx_overrides={"motion_sha256": "f" * 64})
    with pytest.raises(PolicyError, match="metadata"):
        load_bundle(bad_meta)


def test_supermimic_runs_inside_runtime_state_machine_and_preserves_yaw_on_attitude_guard(tmp_path):
    source = tmp_path / "src"
    make_supermimic_export(source, frames=4, cyclic=True)
    target = load_import_tool().import_policy(source, tmp_path / "policies", name="popping")
    bundle = load_bundle(target)

    runtime, clock = ready_runtime((0, -1, 0))
    runtime.policies = {bundle.name: bundle}
    finish_ramp(runtime, clock)

    runtime.set_mode("play", bundle.name)
    clock.now += bundle.spec.ramp_s + bundle.spec.settle_s
    runtime.received_at = runtime.imu_received_at = clock.now
    runtime.tick()
    assert runtime.player.step == 1 and runtime.player.est_yaw is not None
    yaw_after_step1 = runtime.player.est_yaw

    # Attitude violation freezes targets, step AND local yaw estimate.
    force_body_gravity(runtime, [0.0, 0.7, -0.6])
    runtime.tick()
    assert runtime.player.step == 1 and runtime.player.est_yaw == yaw_after_step1

    # Complete lifecycle transitions cleanly into hold.
    runtime.player.step = bundle.end_steps
    runtime.tick()
    assert runtime.mode == "hold" and runtime.player is None


def test_supermimic_clipped_action_contract_pins_clip_and_stores_clipped_last_action(tmp_path):
    from mozi.policy.spec import SUPERMIMIC_ACTION_CLIPPED

    make_supermimic_export(
        tmp_path,
        frames=8,
        cyclic=True,
        contract_overrides={
            "action_clip": "3.0",
            "last_action_semantics": "clipped",
            "action_semantics": SUPERMIMIC_ACTION_CLIPPED,
        },
    )
    bundle = load_bundle(tmp_path)
    assert bundle.spec.action_clip == pytest.approx(3.0)
    assert bundle.spec.last_action == "clipped"
    assert bundle.spec.onnx_metadata["action_clip"] == "3.0"
    assert bundle.spec.onnx_metadata["last_action_semantics"] == "clipped"

    player = PolicyPlayer(bundle, dict(NEUTRAL_POSE), dict(NEUTRAL_POSE), 0.0)
    obs, pending, step = player.prepare(make_sensors(np.random.default_rng(31)))
    raw = np.full(COUNT, 8.5, dtype=np.float32)
    targets = player.commit(raw, pending, step)
    np.testing.assert_allclose(player.last_action, np.full(COUNT, 3.0, dtype=np.float32), atol=1e-6)
    expected_tgt = np.clip(np.asarray(ACTION_SCALE) * 3.0, -1.0, 1.0)
    np.testing.assert_allclose([targets[n] for n in ACTION_JOINTS], expected_tgt, atol=1e-6)


def test_import_policy_timestamp_dir_uses_motion_name(tmp_path):
    source = tmp_path / "runs" / "popping_c01" / "20261121_161500"
    make_supermimic_export(source, frames=6, cyclic=True)

    dest = tmp_path / "policies"
    installed = load_import_tool().import_policy(source, dest)
    assert installed.name == "popping_c01"
    bundle = load_bundle(installed)
    assert bundle.name == "popping_c01"


def test_supermimic_heading_free_and_encoder_fd_runtime_contract(tmp_path):
    """Heading-free `yaw_align='current'` is strictly yaw-invariant and `encoder_fd` uses 100 Hz finite diff."""
    source = tmp_path / "hf_export"
    data = make_supermimic_export(
        source,
        frames=12,
        cyclic=True,
        contract_overrides={
            "anchor_ori_yaw_align": "current",
            "joint_vel_source": "encoder_fd",
        },
    )
    target = load_import_tool().import_policy(source, tmp_path / "policies", name="hf_fd_test")
    bundle = load_bundle(target)
    assert bundle.spec.onnx_metadata["anchor_ori_yaw_align"] == "current"
    assert bundle.spec.onnx_metadata["joint_vel_source"] == "encoder_fd"
    jvel_term = next(t for t in bundle.spec.terms if t.name == "joint_vel")
    ori_term = next(t for t in bundle.spec.terms if t.name == "ref_anchor_ori_b")
    assert jvel_term.params["source"] == "encoder_fd"
    assert ori_term.params["yaw_align"] == "current"

    # Heading-free player produces identical ref_anchor_ori_b regardless of arbitrary world yaw (+-120 deg).
    player = PolicyPlayer(bundle, dict(NEUTRAL_POSE), dict(NEUTRAL_POSE), 0.0)
    rng = np.random.default_rng(77)
    s_base = make_sensors(rng)
    g_body = s_base["gravity_body"]
    R_yaw0 = trunk_mat_from_gravity_and_yaw(g_body, 0.0)
    R_yaw1 = trunk_mat_from_gravity_and_yaw(g_body, 1.95)
    R_yaw2 = trunk_mat_from_gravity_and_yaw(g_body, -2.20)
    obs0, pending0, _ = player.prepare({**s_base, "root_mat": R_yaw0})
    obs1, _, _ = player.prepare({**s_base, "root_mat": R_yaw1})
    obs2, _, _ = player.prepare({**s_base, "root_mat": R_yaw2})
    obs_no_mat, _, _ = player.prepare(s_base)
    np.testing.assert_allclose(obs0, obs1, atol=1e-6)
    np.testing.assert_allclose(obs0, obs2, atol=1e-6)
    np.testing.assert_allclose(obs0, obs_no_mat, atol=1e-6)
    assert pending0.est_yaw is None

    # Verify encoder_fd reads encoder_velocities_tuple instead of noisy/lagged servo 0x3A velocities_tuple.
    bridge_pos = tuple(float(i) * 0.01 for i in range(len(MOTOR_TO_ID)))
    bridge_servo_vel = tuple(-9.0 for _ in range(len(MOTOR_TO_ID)))
    bridge_enc_vel = tuple(0.25 * (i + 1) for i in range(len(MOTOR_TO_ID)))
    obs_fd, _, _ = player.prepare({
        "gravity_body": g_body,
        "gyro_body": s_base["gyro_body"],
        "positions_tuple": bridge_pos,
        "velocities_tuple": bridge_servo_vel,
        "encoder_velocities_tuple": bridge_enc_vel,
    })
    # Joint_vel slice sits at offset HISTORY * (3 + 3 + COUNT), width HISTORY * COUNT (newest frame at end).
    jvel_off = HISTORY * (3 + 3 + COUNT)
    jvel_latest = obs_fd[0, jvel_off + (HISTORY - 1) * COUNT : jvel_off + HISTORY * COUNT]
    motor_names = list(MOTOR_TO_ID)
    expected_enc_policy = np.array([bridge_enc_vel[motor_names.index(n)] for n in ACTION_JOINTS], dtype=np.float32)
    np.testing.assert_allclose(jvel_latest, expected_enc_policy, atol=1e-6)

    # Verify Runtime computes 20 ms finite-difference encoder_velocities from 100 Hz MCU feedback stream.
    from mozi import wire

    runtime, clock = ready_runtime((0, -1, 0))
    seq0 = runtime.feedback.sequence
    us0 = runtime.feedback.sample_us
    p0 = [0.0] * len(MOTOR_TO_ID)
    p1 = [0.02] * len(MOTOR_TO_ID)   # +0.02 rad over 10 ms -> +2.0 rad/s
    p2 = [0.04] * len(MOTOR_TO_ID)   # +0.04 rad over 20 ms -> +2.0 rad/s
    for k, pos in enumerate((p0, p1, p2), start=1):
        clock.now += 0.01
        t_us = us0 + k * 10_000
        vel_bogus = [-5.0] * len(MOTOR_TO_ID)
        pkt = wire.STATE.pack(
            b"MZS3", 3, wire.HARDWARE_READY | wire.IMU_OK, 0,
            seq0 + k, t_us, t_us, 0, wire.ALL_MASK, 0, 0, 0, 0,
            0.0, -1.0, 0.0, 0.0, 0.0, 0.0,
            *pos, *vel_bogus,
        )
        runtime.receive(pkt)
    np.testing.assert_allclose(runtime.encoder_velocities, [2.0] * len(MOTOR_TO_ID), atol=1e-4)
