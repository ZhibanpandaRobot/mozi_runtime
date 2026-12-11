"""Regression tests for low-latency ONNX compilation, scalar orientation math,
fast status JSON splicing, zero-box array serialization, and wakeup ordering.
"""

from __future__ import annotations

from array import array
import gc
import json
import math
from pathlib import Path
import shutil

import numpy as np
import pytest

from mozi import capture_writer, wire
from mozi.policy.actor import GRAPH_OPT_ENV, OnnxActor
from mozi.policy.bundle import default_policy_root, load_policies
from mozi.policy.graph_opt import compile_onnx_file
from mozi.policy.orientation import trunk_mat_scalars
from mozi.policy.pack import load_bundle_cached
from mozi.policy.velocity import WALK_BACKEND_ENV, VelocityBundle
from mozi.runtime import _to_float32_array
from policy_fixtures import make_mimic_export
from test_runtime import finish_ramp, ready_runtime


MODELS_DIR = default_policy_root()


def _ref_trunk_mat_scalars(gravity_body, yaw: float) -> tuple[float, ...]:
    gx, gy, gz = (float(v) for v in gravity_body)
    norm = math.sqrt(gx * gx + gy * gy + gz * gz)
    gx, gy, gz = gx / norm, gy / norm, gz / norm
    roll = math.atan2(-gy, -gz)
    pitch = math.atan2(gx, math.hypot(gy, gz))
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    return (
        cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
        sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
        -sp,     cp * sr,                cp * cr,
    )


@pytest.mark.parametrize(
    "model_rel,time_step_input,extra_outputs",
    [
        ("tiktok/policy.onnx", "time_step", True),
        ("walk/walk.onnx", None, False),
        ("getup_dr4b_9000/policy.onnx", None, False),
    ],
)
def test_graph_opt_compiled_equivalence_and_disk_cache(tmp_path, monkeypatch, model_rel, time_step_input, extra_outputs):
    onnx_path = MODELS_DIR / model_rel
    if not onnx_path.is_file():
        pytest.skip(f"Model fixture {model_rel} not present")

    cache_dir = tmp_path / "graph_cache"
    monkeypatch.setenv("MOZI_GRAPH_CACHE_DIR", str(cache_dir))

    # Cold compile populates persistent cache; second call hits cache identically.
    _, cbytes1, dyn1 = compile_onnx_file(onnx_path)
    assert cbytes1 is not None
    cache_files = list(cache_dir.glob("*.bin"))
    assert len(cache_files) == 1
    parsed2, cbytes2, dyn2 = compile_onnx_file(onnx_path)
    assert cbytes2 == cbytes1 and dyn2 == dyn1 and parsed2["inputs"]

    monkeypatch.setenv(GRAPH_OPT_ENV, "0")
    actor_raw = OnnxActor(onnx_path, time_step_input=time_step_input, extra_outputs=extra_outputs)
    monkeypatch.setenv(GRAPH_OPT_ENV, "1")
    actor_opt = OnnxActor(onnx_path, time_step_input=time_step_input, extra_outputs=extra_outputs)
    assert actor_opt._compiled is True and actor_raw._compiled is False

    rng = np.random.default_rng(20261126)
    batch = rng.normal(0.0, 0.5, size=(8, actor_raw.observation_dim)).astype(np.float32)
    np.testing.assert_allclose(actor_opt.infer(batch), actor_raw.infer(batch), rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(actor_opt.infer(batch[:1]), actor_raw.infer(batch[:1]), rtol=0.0, atol=1e-5)


def test_graph_opt_unrecognized_graph_falls_back_cleanly(tmp_path):
    src = tmp_path / "generic_mimic"
    make_mimic_export(src, frames=4)
    _, compiled_bytes, dyn = compile_onnx_file(src / "policy.onnx")
    assert compiled_bytes is None and dyn is False


def test_numpy_walk_matches_ort_and_preserves_batch_inference(monkeypatch):
    path = MODELS_DIR / "walk/walk.onnx"
    monkeypatch.setenv(GRAPH_OPT_ENV, "0")
    monkeypatch.setenv(WALK_BACKEND_ENV, "ort")
    reference = VelocityBundle(path, builtin=True)
    monkeypatch.setenv(WALK_BACKEND_ENV, "numpy")
    numpy_actor = VelocityBundle(path, builtin=True)
    assert numpy_actor.inference_backend == "numpy"
    obs = np.random.default_rng(20261130).normal(size=(64, reference.observation_dim)).astype(np.float32)
    actions = np.concatenate([numpy_actor.infer(row[None, :]) for row in obs])
    np.testing.assert_allclose(actions, reference.infer(obs), rtol=0, atol=2e-5)
    np.testing.assert_array_equal(numpy_actor.infer(obs), reference.infer(obs))
    obs[0, 0] = np.nan
    with pytest.raises(ValueError, match="Expected finite"):
        numpy_actor.infer(obs[:1])


def test_trunk_mat_scalars_algebraic_equivalence():
    rng = np.random.default_rng(42)
    for yaw in (0.0, -0.73, math.pi / 2, -math.pi):
        for g in rng.normal(size=(50, 3)):
            if np.linalg.norm(g) < 1e-3:
                continue
            np.testing.assert_allclose(trunk_mat_scalars(g, yaw), _ref_trunk_mat_scalars(g, yaw), rtol=0.0, atol=1e-14)
    # Near-gimbal-lock horizontal vector (hypot(gy, gz) == 0).
    for g_edge in ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (1.0, 1e-15, -1e-15)):
        np.testing.assert_allclose(
            trunk_mat_scalars(g_edge, 0.25),
            _ref_trunk_mat_scalars(g_edge, 0.25),
            rtol=0.0,
            atol=1e-14,
        )


def test_status_json_matches_status_dict_across_transitions(tmp_path):
    policy_root = tmp_path / "policies"
    policy_root.mkdir()
    make_mimic_export(policy_root / "clip_a", frames=4)

    runtime, clock = ready_runtime((0, -1, 0))
    runtime.policy_root = policy_root
    runtime.reload_policies()
    assert json.loads(runtime.status_json()) == runtime.status()

    finish_ramp(runtime, clock)
    runtime.set_mode("play", "clip_a")
    assert json.loads(runtime.status_json()) == runtime.status()

    runtime.set_mode("disarmed")
    make_mimic_export(policy_root / "clip_b", frames=5)
    runtime.reload_policies()
    parsed = json.loads(runtime.status_json())
    assert parsed == runtime.status()
    assert {p["name"] for p in parsed["policies"]} == {"clip_a", "clip_b"}


def test_incremental_load_policies_reuses_unchanged_bundles(tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    shutil.copytree(MODELS_DIR / "walk", root / "walk")
    make_mimic_export(root / "dance_1", frames=4)

    first, err1 = load_policies(root)
    assert not err1 and set(first) == {"walk", "dance_1"}

    second, err2 = load_policies(root, existing=first)
    assert not err2
    assert second["walk"] is first["walk"]
    assert second["dance_1"] is first["dance_1"]

    # Touching descriptor invalidates only the modified directory.
    desc = root / "dance_1" / "policy.json"
    if not desc.is_file():
        desc = root / "dance_1" / "policy_contract.json"
    doc = json.loads(desc.read_text(encoding="utf-8"))
    desc.write_text(json.dumps(doc, indent=2) + "\n\n", encoding="utf-8")
    third, err3 = load_policies(root, existing=second)
    assert not err3
    assert third["walk"] is second["walk"]
    assert third["dance_1"] is not second["dance_1"]


def test_float32_array_untracked_by_gc_and_writer_json_roundtrip():
    src = np.linspace(-2.5, 2.5, 944, dtype=np.float32)
    packed = _to_float32_array(src)
    assert isinstance(packed, array) and packed.typecode == "f"
    assert not any(isinstance(x, float) for x in gc.get_referents(packed))
    assert packed.buffer_info()[1] == 944
    encoded = json.dumps({"obs": packed}, default=capture_writer._json_default)
    decoded = json.loads(encoded)
    np.testing.assert_allclose(decoded["obs"], src, rtol=0.0, atol=1e-6)


def test_receive_drains_feedback_before_setting_tick_event():
    runtime, clock = ready_runtime((0, -1, 0))
    runtime.tick_event.clear()
    seen_seq_at_set = []
    orig_set = runtime.tick_event.set

    def spy_set():
        seen_seq_at_set.append(runtime.feedback.sequence if runtime.feedback else None)
        orig_set()

    runtime.tick_event.set = spy_set
    clock.now += 0.025
    pkt = wire.STATE.pack(
        b"MZS3", 3, wire.IMU_OK | wire.BRIDGE_OK | wire.HARDWARE_READY, 0,
        777, 500_000, 500_000, 0, wire.ALL_MASK, 0, 0, 0, 0,
        0.0, -1.0, 0.0, 0.0, 0.0, 0.0, *([0.0] * (2 * wire.COUNT)),
    )
    runtime.receive(pkt)
    assert seen_seq_at_set == [777]


def test_load_bundle_cached_reuses_unchanged_and_invalidates_on_edit(tmp_path):
    src = tmp_path / "export_src"
    make_mimic_export(src, frames=4)
    b1 = load_bundle_cached(src)
    b2 = load_bundle_cached(src)
    assert b1 is b2

    contract = src / "policy_contract.json"
    contract.write_text(contract.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    b3 = load_bundle_cached(src)
    assert b3 is not b1

