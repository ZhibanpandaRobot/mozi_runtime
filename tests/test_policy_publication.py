"""Verify JSON dispatch, offline publication and compatibility with installed velocity models."""

import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from mozi.policy import publisher, transport
from mozi.policy.bundle import POLICY_DIR_ENV, default_policy_root, load_bundle, load_policies
from mozi.policy.spec import PolicyError


MODELS = Path(__file__).resolve().parents[1] / "python/mozi/models"
WALK_DIR = MODELS / "walk"


@pytest.fixture
def export(tmp_path):
    directory = tmp_path / "source"
    directory.mkdir()
    for name in ("walk.onnx", "policy.json"):
        shutil.copyfile(WALK_DIR / name, directory / name)
    return directory


@pytest.mark.parametrize("edit", ("hash", "role", "metadata", "path"))
def test_rejects_mismatched_description(export, edit):
    path = export / "policy.json"
    document = json.loads(path.read_bytes())
    if edit == "hash":
        document["onnx"]["sha256"] = "0" * 64
    elif edit == "role":
        document["role"] = "playback"
    elif edit == "metadata":
        document["training_contract"]["action_scale"] = "2.0"
    else:
        document["onnx"]["file"] = "../source/walk.onnx"
    path.write_text(json.dumps(document))
    with pytest.raises(PolicyError):
        load_bundle(path)


def test_default_board_app_dir_avoids_hardcoded_home_and_tilde():
    assert publisher.BOARD_APP_DIR == "ArduinoApps/mozi_runtime"


@pytest.mark.parametrize("legacy", (False, True))
@pytest.mark.parametrize("app_dir_mode", ("absolute", "relative", "tilde"))
def test_offline_velocity_bundle_install_and_replay(export, tmp_path, monkeypatch, legacy, app_dir_mode):
    descriptor = export / "policy.json"
    pin = publisher._require_release(descriptor, strict=False)
    expected = {"walk_test": pin}
    planned = [("walk_test", descriptor)]
    with pytest.raises(SystemExit):
        publisher._require_release(descriptor, strict=True)
    report = dict(schema="mozi.velocity-replay/v1", recipe="v3", onnx_sha256=pin.onnx_sha256,
                  completed_steps=128, requested_steps=128, fell=False)
    report_path = export / "velocity_sim2sim_report.json"
    report_path.write_text(json.dumps(report))
    assert publisher._require_release(descriptor, strict=True).report_sha256
    report_path.write_text(json.dumps(dict(report, fell=True)))
    with pytest.raises(SystemExit):
        publisher._require_release(descriptor, strict=True)

    stage = tmp_path / "stage"
    bundles = publisher.import_bundles_locally(planned, dest_root=stage, loop=False,
                                               expected=expected, strict=False, legacy_runtime=legacy)
    # Re-importing the same policy name atomically replaces the existing local bundle.
    bundles = publisher.import_bundles_locally(planned, dest_root=stage, loop=False,
                                               expected=expected, strict=False, legacy_runtime=legacy)
    monkeypatch.setattr(transport, "_ssh_base", lambda *args, **kwargs: ["/bin/sh", "-c"])
    board = tmp_path / "fixture-board"
    if app_dir_mode == "absolute":
        app_dir = str(board)
    elif app_dir_mode == "relative":
        monkeypatch.chdir(tmp_path)
        app_dir = board.name
    else:
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.chdir(stage)
        app_dir = f"~/{board.name}"
    transport.upload_bundles_atomically("local", "local", app_dir, stage, bundles, expected)
    # Re-uploading atomically replaces the same-name bundle on the board.
    transport.upload_bundles_atomically("local", "local", app_dir, stage, bundles, expected)
    assert not (stage / "~").exists()
    registry = board / "python/mozi/models"
    # Built-in walk/ bundle coexists with deployed velocity/playback bundles in models/.
    shutil.copytree(WALK_DIR, registry / "walk")
    actors, errors = load_policies(registry)
    assert not errors and set(actors) == {"walk", "walk_test"}
    bundle = actors["walk_test"]
    assert bundle.role == "velocity" and actors["walk"].role == "velocity"
    filename = "policy_contract.json" if legacy else "policy.json"
    assert (registry / "walk_test" / filename).is_file()
    inputs = np.random.default_rng(17).normal(size=(3, bundle.observation_dim)).astype(np.float32)
    np.testing.assert_allclose(bundle.infer(inputs), load_bundle(descriptor).infer(inputs), rtol=0, atol=1e-6)


def test_default_policy_root_uses_models_dir(monkeypatch):
    monkeypatch.delenv(POLICY_DIR_ENV, raising=False)
    assert default_policy_root() == MODELS


def test_builtin_walk_dir_cannot_be_deleted():
    from test_runtime import ready_runtime
    runtime, _ = ready_runtime((0, -1, 0))
    runtime.policy_root = MODELS
    with pytest.raises(ValueError, match="Cannot delete built-in default walk policy"):
        runtime.delete_policy("walk")
