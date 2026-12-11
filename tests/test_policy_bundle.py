"""Configuration-driven bundles reproduce the training contract and refuse ambiguity."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from mozi.constants import NEUTRAL_POSE
from mozi.policy import PolicyError, PolicyPlayer, load_bundle, load_policies
from mozi.policy.player import APPROACH, FINISHED, RUNNING, SETTLE
from mozi.policy.spec import SPEC_FILE, load_document
from policy_fixtures import (COUNT, JOINTS, LIMITS, WIDTH, make_mimic_export, training_observation,
                             training_reference, training_targets)

ROOT = Path(__file__).resolve().parents[1]


def sensors(rng):
    return {"gyro_body": rng.normal(0, .3, 3), "gyro_sensor": rng.normal(0, .3, 3),
            "gravity_body": rng.normal(0, .3, 3),
            "joint_pos": dict(zip(JOINTS, rng.normal(0, .5, COUNT))),
            "joint_vel": dict(zip(JOINTS, rng.normal(0, 2, COUNT)))}


def test_mimic_import_matches_training_formulas_through_the_final_hold(tmp_path):
    make_mimic_export(tmp_path, frames=6)
    bundle = load_bundle(tmp_path)
    assert bundle.spec.observation_dim == WIDTH and bundle.reference.frames == 6
    assert bundle.end_steps == 5 + 100  # Final frame plus the native 2 s hold at 50 Hz.
    reference = training_reference(tmp_path)
    player = PolicyPlayer(bundle, dict(NEUTRAL_POSE), dict(NEUTRAL_POSE), 0.0)
    rng = np.random.default_rng(3)
    previous = np.zeros(COUNT)
    for step in range(12):  # Past the last frame: the reference stays on it, never rewinds.
        state = sensors(rng)
        observation, pending, prepared = player.prepare(state)
        q = [state["joint_pos"][name] for name in JOINTS]
        qd = [state["joint_vel"][name] for name in JOINTS]
        expected = training_observation(reference, step, state["gyro_body"], state["gravity_body"], q, qd, previous)
        np.testing.assert_allclose(observation[0], expected, atol=1e-6)
        action = rng.normal(0, 3, COUNT)  # Exercise both the ±3 clip and the joint limits.
        targets = player.commit(action, pending, prepared)
        np.testing.assert_allclose([targets[name] for name in JOINTS], training_targets(reference, step, action),
                                   atol=1e-6)
        assert targets["head"] == NEUTRAL_POSE["head"]
        previous = np.clip(action, -3, 3)
    np.testing.assert_allclose(player.last_action, previous, atol=1e-7)


def test_prepare_is_side_effect_free_and_commit_checks_the_step(tmp_path):
    make_mimic_export(tmp_path)
    player = PolicyPlayer(load_bundle(tmp_path), dict(NEUTRAL_POSE), dict(NEUTRAL_POSE), 0.0)
    state = sensors(np.random.default_rng(4))
    first, pending, step = player.prepare(state)
    again, _, _ = player.prepare(state)
    np.testing.assert_array_equal(first, again)
    assert player.step == 0 and player.history == {}
    player.commit(np.zeros(COUNT), pending, step)
    with pytest.raises(ValueError):
        player.commit(np.zeros(COUNT), pending, step)


def test_timeline_approaches_first_frame_then_finishes(tmp_path):
    make_mimic_export(tmp_path, frames=3)
    bundle = load_bundle(tmp_path)
    initial = dict.fromkeys(NEUTRAL_POSE, 0.0)
    player = PolicyPlayer(bundle, initial, dict(NEUTRAL_POSE), 10.0)
    spec = bundle.spec
    assert player.stage(10.0) == APPROACH
    halfway = player.ramp_targets(10.0 + spec.ramp_s / 2)
    first = bundle.reference.positions[0]
    np.testing.assert_allclose([halfway[name] for name in JOINTS], first / 2, atol=1e-6)
    assert player.stage(10.0 + spec.ramp_s) == SETTLE
    assert player.stage(10.0 + spec.ramp_s + spec.settle_s) == RUNNING
    player.step = bundle.end_steps
    assert player.stage(10.0 + spec.ramp_s + spec.settle_s) == FINISHED


@pytest.mark.parametrize("change, message", [
    (lambda d: (d / "motion.npz").write_bytes(b"x" + (d / "motion.npz").read_bytes()[1:]), "SHA-256"),
    (lambda d: (d / "extra.onnx").write_bytes(b""), "exactly one .onnx"),
])
def test_tampered_exports_are_rejected(tmp_path, change, message):
    make_mimic_export(tmp_path)
    change(tmp_path)
    with pytest.raises(PolicyError, match=message):
        load_bundle(tmp_path)


def test_swapped_actor_is_rejected_by_metadata(tmp_path):
    make_mimic_export(tmp_path, onnx_overrides={"residual_scale": json.dumps([0.5] * COUNT)})
    with pytest.raises(PolicyError, match="metadata"):
        load_bundle(tmp_path)


def test_unknown_contract_and_layout_are_rejected(tmp_path):
    make_mimic_export(tmp_path / "a", contract_overrides={"contract_version": "mozi-mimic-v9"})
    with pytest.raises(PolicyError, match="Unsupported training contract"):
        load_bundle(tmp_path / "a")
    make_mimic_export(tmp_path / "b", contract_overrides={"observation_names": json.dumps(["gyro[3]"])})
    with pytest.raises(PolicyError, match="observation layout"):
        load_bundle(tmp_path / "b")


def test_reference_outside_joint_limits_is_rejected(tmp_path):
    tight = {name: [-0.01, 0.01] for name in LIMITS}
    make_mimic_export(tmp_path, contract_overrides={"joint_limits": json.dumps(tight)})
    with pytest.raises(PolicyError, match="exceeds the policy joint limits"):
        load_bundle(tmp_path)


def write_spec(directory, mutate):
    document = load_document(directory)
    mutate(document)
    (directory / SPEC_FILE).write_text(json.dumps(document), encoding="utf-8")


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d["observation"].append({"term": "foot_contact"}), "Unsupported observation term"),
    (lambda d: d["observation"][0].pop("frame"), "missing keys"),
    (lambda d: d["observation"][0].update(frame="world"), "frame must be one of"),
    (lambda d: d["observation"].pop(), "disagrees with the description width"),
    (lambda d: d["action"].update(limits=None), "explicit joint limits"),
    (lambda d: d.update(joints=d["joints"][:-1] + ["tail"]), "not present on this robot"),
    (lambda d: d["onnx"].update(file="../policy.onnx"), "escapes"),
    (lambda d: d.update(unexpected=1), "unknown keys"),
])
def test_native_description_is_strict(tmp_path, mutate, message):
    make_mimic_export(tmp_path)
    write_spec(tmp_path, mutate)
    with pytest.raises(PolicyError, match=message):
        load_bundle(tmp_path)


def test_history_and_scale_are_applied_term_major(tmp_path):
    make_mimic_export(tmp_path)
    document = load_document(tmp_path)
    document["observation"][0].update(history=3, scale=2.0)
    # A three-frame gyro widens the input; use an actor exported for that width.
    from policy_fixtures import write_onnx
    write_onnx(tmp_path / "policy.onnx", document["onnx"]["metadata"], width=WIDTH + 6)
    (tmp_path / SPEC_FILE).write_text(json.dumps(document), encoding="utf-8")
    bundle = load_bundle(tmp_path)
    player = PolicyPlayer(bundle, dict(NEUTRAL_POSE), dict(NEUTRAL_POSE), 0.0)
    rng = np.random.default_rng(5)
    first = sensors(rng)
    observation, pending, step = player.prepare(first)
    np.testing.assert_allclose(observation[0, :9], np.tile(2 * first["gyro_body"], 3), atol=1e-6)
    player.commit(np.zeros(COUNT), pending, step)
    second = sensors(rng)
    observation, _, _ = player.prepare(second)
    np.testing.assert_allclose(observation[0, :9], np.r_[2 * first["gyro_body"], 2 * first["gyro_body"],
                                                         2 * second["gyro_body"]], atol=1e-6)


def load_tool():
    from mozi.policy import pack
    return pack


def test_import_tool_pins_hash_and_golden_vectors(tmp_path):
    source = tmp_path / "Export_第1500轮_ONNX"
    make_mimic_export(source)
    target = load_tool().import_policy(source, tmp_path / "policies")
    assert target.name == "Export_1500_ONNX"
    document = json.loads((target / SPEC_FILE).read_text(encoding="utf-8"))
    assert document["source"] == "mozi-mimic-v1" and len(document["onnx"]["sha256"]) == 64
    bundle = load_bundle(target)
    assert bundle.golden_error == 0.0
    bundles, errors = load_policies(tmp_path / "policies")
    assert list(bundles) == ["Export_1500_ONNX"] and not errors
    # A modified actor no longer matches its pinned hash.
    (target / "policy.onnx").write_bytes((target / "policy.onnx").read_bytes() + b"\0")
    bundles, errors = load_policies(tmp_path / "policies")
    assert not bundles and "SHA-256" in errors["Export_1500_ONNX"]


def test_import_tool_writes_nothing_for_an_invalid_export(tmp_path):
    source = tmp_path / "broken"
    make_mimic_export(source, onnx_overrides={"task": "other"})
    with pytest.raises(PolicyError):
        load_tool().import_policy(source, tmp_path / "policies")
    assert not any((tmp_path / "policies").iterdir()) if (tmp_path / "policies").exists() else True


def test_golden_mismatch_blocks_loading(tmp_path):
    source = tmp_path / "export"
    make_mimic_export(source)
    target = load_tool().import_policy(source, tmp_path / "policies")
    with np.load(target / "golden.npz") as data:
        np.savez(target / "golden.npz", input=data["input"], output=data["output"] + 1.0)
    with pytest.raises(PolicyError, match="Golden equivalence failed"):
        load_bundle(target)


def test_reference_clock_defaults_to_step_and_rejects_unknown_values(tmp_path):
    make_mimic_export(tmp_path)
    assert load_bundle(tmp_path).spec.reference_clock == "step"
    write_spec(tmp_path, lambda d: d["lifecycle"].update(reference_clock="wall"))
    with pytest.raises(PolicyError, match="reference_clock must be one of"):
        load_bundle(tmp_path)


def test_time_clock_follows_elapsed_time_not_the_inference_count(tmp_path):
    make_mimic_export(tmp_path, frames=40)
    write_spec(tmp_path, lambda d: d["lifecycle"].update(reference_clock="time"))
    bundle = load_bundle(tmp_path)
    spec = bundle.spec
    assert spec.reference_clock == "time" and spec.summary()["reference_clock"] == "time"
    player = PolicyPlayer(bundle, dict(NEUTRAL_POSE), dict(NEUTRAL_POSE), 0.0)
    start = spec.ramp_s + spec.settle_s
    player.sync_clock(start - 0.5)                 # approach / settle: the reference does not move
    assert player.step == 0
    state = sensors(np.random.default_rng(7))
    # A slow actor: only one inference every 2.5 frames; the frame still tracks the clock.
    for k, now in enumerate(start + spec.dt * np.array([0.2, 2.7, 5.2, 7.7])):
        player.sync_clock(now)
        assert player.reference_index() == int((now - start) / spec.dt)
        observation, pending, step = player.prepare(state)
        targets = player.commit(np.zeros(COUNT), pending, step)
        np.testing.assert_allclose([targets[name] for name in JOINTS],
                                   bundle.reference.positions[player.reference_index()], atol=1e-6)
        assert player.inference_count == k + 1
    # The clock may move on while the actor runs: the stale result commits on the current frame.
    observation, pending, step = player.prepare(state)
    player.sync_clock(start + spec.dt * 12.1)
    targets = player.commit(np.zeros(COUNT), pending, step)
    assert player.step == 12
    np.testing.assert_allclose([targets[name] for name in JOINTS], bundle.reference.positions[12], atol=1e-6)
    player.sync_clock(start + spec.dt * 3)          # never backwards
    assert player.step == 12
    player.sync_clock(start + spec.dt * (bundle.end_steps + 1))
    assert player.stage(start + spec.dt * (bundle.end_steps + 1)) == FINISHED


def test_step_clock_ignores_sync_and_still_checks_the_step(tmp_path):
    make_mimic_export(tmp_path)
    player = PolicyPlayer(load_bundle(tmp_path), dict(NEUTRAL_POSE), dict(NEUTRAL_POSE), 0.0)
    player.sync_clock(100.0)
    assert player.step == 0
    _, pending, step = player.prepare(sensors(np.random.default_rng(8)))
    player.commit(np.zeros(COUNT), pending, step)
    assert player.step == 1
    with pytest.raises(ValueError):
        player.commit(np.zeros(COUNT), pending, step)


def test_declarative_velocity_policy_with_obs_joints_and_velocity_command(tmp_path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from mozi.policy.spec import PUBLIC_SCHEMA, sha256_file

    action_joints = JOINTS[:12]
    obs_joints = list(JOINTS) + ["head"]
    history = 2
    per_frame = 3 + 3 + len(obs_joints) + len(obs_joints) + len(action_joints) + 3 + 2
    obs_dim = per_frame * history
    onnx_path = tmp_path / "policy.onnx"
    rng_w = np.random.default_rng(10)
    weight = rng_w.normal(0, 0.1, (obs_dim, len(action_joints))).astype(np.float32)
    bias = np.zeros(len(action_joints), dtype=np.float32)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["obs", "W"], ["mm"]), helper.make_node("Add", ["mm", "b"], ["actions"])],
        "actor",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_dim])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, len(action_joints)])],
        [numpy_helper.from_array(weight, "W"), numpy_helper.from_array(bias, "b")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(onnx_path))
    doc = {
        "schema": PUBLIC_SCHEMA,
        "role": "velocity",
        "name": "decl_vel",
        "task": "teleop_loco",
        "onnx": {"file": "policy.onnx", "sha256": sha256_file(onnx_path)},
        "dt": 0.02,
        "joints": list(action_joints),
        "home": [0.0] * len(action_joints),
        "obs_joints": obs_joints,
        "obs_home": [0.0] * len(obs_joints),
        "command_limits": {"vx": [-0.3, 0.5], "vy": [-0.2, 0.2], "vtheta": [-1.0, 1.0]},
        "observation": [
            {"term": "gyro", "frame": "body", "filter": "none", "history": history},
            {"term": "gravity", "frame": "body", "history": history},
            {"term": "joint_pos", "relative_to": "home", "history": history},
            {"term": "joint_vel", "history": history},
            {"term": "last_action", "history": history},
            {"term": "velocity_command", "history": history},
            {"term": "gait_phase", "order": "cos_sin", "period_s": 0.5, "history": history},
        ],
        "action": {"type": "default_offset", "clip": 4.0, "scale": 0.5, "limits": None, "last_action": "clipped"},
        "lifecycle": {"start_pose": "home", "ramp_s": 1.0, "settle_s": 0.0, "end": "run_until_stopped", "end_policy_s": 0.0},
        "safety": {"fall_gravity_z": -0.5},
    }
    (tmp_path / SPEC_FILE).write_text(json.dumps(doc), encoding="utf-8")
    bundle = load_bundle(tmp_path)
    assert bundle.role == "velocity"
    assert bundle.observation_dim == obs_dim and bundle.action_dim == len(action_joints)
    player = PolicyPlayer(bundle, dict(NEUTRAL_POSE), dict(NEUTRAL_POSE), 0.0)
    rng = np.random.default_rng(11)
    state = {
        "gyro_body": rng.normal(0, 0.1, 3),
        "gyro_sensor": rng.normal(0, 0.1, 3),
        "gravity_body": np.array([0.0, 0.0, -1.0]),
        "joint_pos": {j: float(rng.normal(0, 0.1)) for j in obs_joints},
        "joint_vel": {j: float(rng.normal(0, 0.2)) for j in obs_joints},
        "velocity_command": (0.25, -0.05, 0.3),
    }
    obs0, pending0, step0 = player.prepare(state)
    assert obs0.shape == (1, obs_dim)
    np.testing.assert_allclose(obs0[0, -4:], [1.0, 0.0, 1.0, 0.0], atol=1e-6)
    targets = player.commit(np.full(len(action_joints), 5.0, dtype=np.float32), pending0, step0)
    # Clipped to 4.0, scaled by 0.5 -> 2.0 on action joints; uncontrolled joints stay at home.
    for j in action_joints:
        assert targets[j] == pytest.approx(2.0)
    assert targets["head"] == pytest.approx(NEUTRAL_POSE["head"])
    obs1, _, _ = player.prepare(state)
    phi = 2 * np.pi * 0.02 / 0.5
    np.testing.assert_allclose(obs1[0, -2:], [np.cos(phi), np.sin(phi)], atol=1e-6)
