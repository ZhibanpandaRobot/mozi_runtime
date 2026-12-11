"""Named gaits use the same registry, control tick and CPU actor as playback."""

import json
from pathlib import Path

import numpy as np
import pytest

from mozi.constants import COMMAND_TIMEOUT_S, NEUTRAL_POSE, POLICY_PERIOD_S
from mozi.moves.move import MotorCommand
from mozi.moves.walk import WalkMove
from mozi.policy import PolicyError, load_bundle, load_policies
from mozi.policy.velocity import MJLAB_LAYOUT, VelocityBundle
from policy_fixtures import JOINTS, write_onnx
from test_policy import observation
from test_policy_bundle import load_tool
from test_runtime import finish_ramp, ready_runtime
from test_supermimic_policy import make_supermimic_export

WALK_FILE = Path(__file__).resolve().parents[1] / "python/mozi/models/walk/walk.onnx"


def gait_metadata(*, dt=POLICY_PERIOD_S):
    scales = np.linspace(0.04, 0.13, len(JOINTS))
    return {"observation_names": MJLAB_LAYOUT, "command_names": "twist", "joint_names": ",".join(JOINTS),
            "default_joint_pos": ",".join(str(NEUTRAL_POSE[n]) for n in JOINTS),
            "action_scale": ",".join(map(str, scales)), "policy_dt": str(dt)}, scales


def write_gait(folder, *, dt=POLICY_PERIOD_S, width=63):
    """A 63-D mjlab velocity export with a policy_contract.json sidecar, as the velocity importer expects."""
    folder.mkdir()
    meta, scales = gait_metadata(dt=dt)
    write_onnx(folder / "policy.onnx", meta, width=width)
    (folder / "policy_contract.json").write_text(json.dumps({**meta, "task": "velocity",
        "command_limits": {"vx": [-0.2, 0.9], "vy": [-0.1, 0.1], "vtheta": [-0.5, 0.5]}}))
    return scales


def test_gait_uses_the_63d_mjlab_order_history_and_joint_scales(tmp_path):
    folder = tmp_path / "run"
    scales = write_gait(folder)
    gait = WalkMove(bundle=load_bundle(folder))
    obs, command = observation(), MotorCommand()
    obs.robot_state.motor_positions[JOINTS[0]] += 0.031
    obs.robot_state.motor_velocities[JOINTS[1]] = -0.22
    gait.on_start(obs, command)
    first = gait.prepare_inference(obs)[0]
    assert first.shape == (63,)
    np.testing.assert_allclose(first[:3], obs.robot_state.gyro, atol=1e-7)        # gyro in sensor axes
    np.testing.assert_allclose(first[6:8], [0.031, 0.0], atol=1e-7)
    np.testing.assert_allclose(first[24:26], [0, -0.22], atol=1e-7)
    # A small unsaturated update checks that row i drives joint i, and the bounded action is the next history.
    gait.apply_action(np.full(18, 0.1), command)
    for name, scale in zip(JOINTS, scales):
        assert command.target_angles[name] == pytest.approx(NEUTRAL_POSE[name] + 0.1 * scale)
    np.testing.assert_allclose(gait.prepare_inference(obs)[0][42:60], np.full(18, 0.1), atol=1e-6)
    gait.on_start(obs, command)
    np.testing.assert_array_equal(gait.prepare_inference(obs)[0][42:60], np.zeros(18))


@pytest.mark.parametrize("width", [65, 73])
@pytest.mark.parametrize("builtin", [False, True])
def test_only_63d_velocity_policies_load(tmp_path, width, builtin):
    meta, _ = gait_metadata()
    write_onnx(tmp_path / "walk.onnx", meta, width=width)
    with pytest.raises(PolicyError, match="63-D"):
        VelocityBundle(tmp_path / "walk.onnx", builtin=builtin)


def test_versioned_velocity_contracts_are_rejected(tmp_path):
    meta, _ = gait_metadata()
    write_onnx(tmp_path / "walk.onnx", {**meta, "contract_version": "mozi-velocity-v1"})
    with pytest.raises(PolicyError, match="63-D"):
        VelocityBundle(tmp_path / "walk.onnx")


def test_named_velocity_selection_and_stale_results(tmp_path, monkeypatch):
    source, root = tmp_path / "run", tmp_path / "policies"
    write_gait(source)
    (source / "actor.pt").write_bytes(b"training only")
    tool = load_tool()
    target = tool.import_policy(source / "policy.onnx", root)
    assert {p.name for p in target.iterdir()} == {"policy.onnx", "policy.json"}
    runtime, clock = ready_runtime((0, -1, 0))
    runtime.policy_root = root
    assert runtime.reload_policies()["policies"][0]["role"] == "velocity"
    bundle = runtime.policies["run"]
    finish_ramp(runtime, clock)
    with pytest.raises(ValueError, match="requires playback"):
        runtime.set_mode("play", "run")
    with pytest.raises(ValueError, match="Unknown policy"):
        runtime.set_mode("walk", "missing")
    runtime.set_mode("walk", "run")
    runtime.tick()
    runtime.command(vx=1)
    assert runtime.status()["effective_velocity"]["vx"] == pytest.approx(0.9)
    runtime.tick()
    assert runtime.policy_trace["policy"] == "run" and len(runtime.policy_trace["observation"]) == 63
    assert runtime.status()["active_velocity_policy"] == "run"
    with pytest.raises(ValueError, match="switching"):
        runtime.set_mode("walk")
    clock.now += COMMAND_TIMEOUT_S + 0.01
    runtime.received_at = runtime.imu_received_at = clock.now
    assert runtime._observation().user_input.velocity == dict(vx=0, vy=0, vtheta=0)
    before = runtime.moves["walk"].inference_count

    def interrupt(observation):
        runtime.set_mode("hold")
        return np.zeros((1, len(JOINTS)), np.float32)

    monkeypatch.setattr(bundle, "infer", interrupt)
    runtime.tick()
    assert runtime.mode == "hold" and runtime.moves["walk"].inference_count == before
    runtime.set_mode("walk")
    assert runtime.moves["walk"] is runtime.default_walk
    assert runtime._observation().user_input.velocity == dict(vx=0, vy=0, vtheta=0)


def test_registry_rejects_contract_mismatches_and_checks_named_r5(tmp_path):
    root = tmp_path / "policies"
    tool = load_tool()
    target = tool.import_policy(WALK_FILE, root, name="custom_walk")
    write_gait(root / "wrong_rate", dt=0.01)
    source = root / "bad_contract"
    write_gait(source)
    sidecar = source / "policy_contract.json"
    metadata = json.loads(sidecar.read_text())
    metadata["action_scale"] = "0.5"
    sidecar.write_text(json.dumps(metadata))
    policies, errors = load_policies(root)
    assert list(policies) == ["custom_walk"] and "policy_dt" in errors["wrong_rate"] and "metadata" in errors["bad_contract"]
    default, named = WalkMove(), WalkMove(bundle=policies["custom_walk"])
    obs = observation()
    for n, speed in enumerate([0.2, -0.4, 0.0, 0.6, 0.6]):
        obs.user_input.velocity.update(vx=speed, vtheta=0.1 * n)
        a, b = MotorCommand(), MotorCommand()
        default.step(obs, a)
        named.step(obs, b)
        assert a.target_angles == b.target_angles and default._last_action == named._last_action
    (target / "policy.onnx").write_bytes((target / "policy.onnx").read_bytes() + b"0")
    with pytest.raises(PolicyError, match="SHA-256"):
        load_bundle(target)


def test_compact_motion_and_gait_share_importer(tmp_path):
    source = tmp_path / "dance"
    make_supermimic_export(source, frames=10, cyclic=True)
    root = tmp_path / "policies"
    target = load_tool().import_policy(source, root, name="dance", compact=True)
    assert {p.name for p in target.iterdir()} == {"policy.onnx", "policy.json"}
    original, compact = load_bundle(source), load_bundle(target)
    np.testing.assert_array_equal(original.reference.positions, compact.reference.positions)
    np.testing.assert_array_equal(original.reference.anchor_quats, compact.reference.anchor_quats)
    assert original.spec.actuator == compact.spec.actuator
    load_tool().import_policy(WALK_FILE, root, name="trot")
    loaded, errors = load_policies(root)
    assert not errors and {k: p.role for k, p in loaded.items()} == {"dance": "playback", "trot": "velocity"}
    runtime, clock = ready_runtime((0, -1, 0))
    runtime.policies = loaded
    finish_ramp(runtime, clock)
    with pytest.raises(ValueError, match="requires velocity"):
        runtime.set_mode("walk", "dance")
