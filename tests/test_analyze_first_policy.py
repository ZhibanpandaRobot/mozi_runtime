# SPDX-License-Identifier: GPL-3.0-only
"""The offline analyzer must use the captured first frame and the actual model."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

from mozi.capture_analysis import first_policy as analyzer

ROOT = Path(__file__).resolve().parents[1]


def test_replay_first_frame_and_joint_order():
    model = ROOT / "python/mozi/models/walk/walk.onnx"
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    obs = np.zeros(63, dtype=np.float32)
    obs[5] = -1
    action = session.run(None, {session.get_inputs()[0].name: obs[None, :]})[0][0]
    document = {"evidence_provenance": {"original_capture_available": False},
                "fault_command_history": [{"sequence": 1, "policy": {
        "policy_steps": 1, "observation": obs.tolist(), "raw_action": action.tolist()}}]}
    result = analyzer.analyze(document, model)
    assert result["evidence_provenance"] == document["evidence_provenance"]
    assert result["replay_max_abs_error"] < 1e-6
    assert len(result["joints"]) == 18
    assert [item["id"] for item in result["joints"][:3]] == [40, 41, 42]
    assert result["counterfactuals"]["idealized"]["max_difference_from_recorded"] == 0


def test_missing_first_frame_is_not_mislabeled():
    with pytest.raises(ValueError, match="policy_steps=1"):
        analyzer.first_frame({"fault_command_history": [{"policy": {"policy_steps": 2}}]})


def test_capture_selects_actual_policy_command_not_mode_entry(tmp_path):
    import json
    records = [
        {"type": "metadata", "session_id": "test", "model_sha256": "hash"},
        {"type": "command", "session_id": "test", "sequence": 10, "policy": None},
        {"type": "command", "session_id": "test", "sequence": 11,
         "policy": {"policy_steps": 1}},
    ]
    path = tmp_path / "capture.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records))
    entry, _ = analyzer.first_frame(analyzer.load_document(path))
    assert entry["sequence"] == 11


def test_capture_unsent_policy_does_not_invent_command_sequence(tmp_path):
    import json
    records = [{"type": "metadata", "session_id": "test"},
               {"type": "policy", "session_id": "test", "policy_steps": 1, "committed": True}]
    path = tmp_path / "capture.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records))
    entry, _ = analyzer.first_frame(analyzer.load_document(path))
    assert entry.get("sequence") is None


def test_replay_refuses_different_capture_model():
    document = {"capture_model_sha256": "incorrect", "fault_command_history": [
        {"policy": {"policy_steps": 1}}]}
    with pytest.raises(ValueError, match="SHA-256"):
        analyzer.analyze(document, ROOT / "python/mozi/models/walk/walk.onnx")


def test_direction_hypothesis_reverses_absolute_position_not_position_error():
    """Defaults stay in model coordinates; action history is not sensor feedback."""
    model = ROOT / "python/mozi/models/walk/walk.onnx"
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    metadata = session.get_modelmeta().custom_metadata_map
    defaults = dict(zip(metadata["joint_names"].split(","),
                        map(float, metadata["default_joint_pos"].split(","))))
    names = analyzer.OBSERVATION_DOF_ORDER
    count = len(names)
    index = names.index("right_hip_pitch")
    obs = np.zeros(9 + 3 * count, dtype=np.float32)
    obs[5] = -1
    obs[6 + index] = 0.02
    obs[6 + count + index] = 0.5
    obs[6 + 2 * count + index] = 0.3
    action = session.run(None, {session.get_inputs()[0].name: obs[None, :]})[0][0]
    document = {"fault_command_history": [{"policy": {
        "policy_steps": 1, "observation": obs.tolist(), "raw_action": action.tolist()}}]}

    result = analyzer.analyze(document, model, [20])["feedback_direction_test"]
    expected = obs.copy()
    expected[6 + index] = -(obs[6 + index] + defaults[names[index]]) - defaults[names[index]]
    expected[6 + count + index] *= -1
    np.testing.assert_allclose(result["observation"], expected, atol=1e-7, rtol=0)
    expected_action = session.run(None, {session.get_inputs()[0].name: expected[None, :]})[0][0]
    np.testing.assert_allclose(result["raw_action"], expected_action, atol=1e-6, rtol=0)
    assert result["action_joint_ids"][index] == 20
    assert document["fault_command_history"][0]["policy"]["observation"] == obs.tolist()

    # A zero-position, zero-velocity joint (default_joint_pos == 0) cannot explain a changed first action
    # by its feedback sign alone, even with the other nonzero inputs above.
    zero_default_id = 22  # right_hip_yaw has default_joint_pos == 0.0 in walk.onnx
    assert defaults["right_hip_yaw"] == 0.0
    zero_joint_test = analyzer.analyze(document, model, [zero_default_id])["feedback_direction_test"]
    assert zero_joint_test["max_difference_from_recorded"] == 0
    with pytest.raises(ValueError, match="policy joint IDs"):
        analyzer.analyze(document, model, [50])
    with pytest.raises(ValueError, match="duplicate"):
        analyzer.analyze(document, model, [22, 22])


def test_zero_joint_positions_are_not_zero_model_position_errors():
    """Centering every servo and reaching the model default are different inputs."""
    from mozi.constants import POLICY_OBSERVATION_SIZE, SPATIAL_AXES

    model = ROOT / "python/mozi/models/walk/walk.onnx"
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    metadata = session.get_modelmeta().custom_metadata_map
    defaults = dict(zip(metadata["joint_names"].split(","),
                        map(float, metadata["default_joint_pos"].split(","))))
    count = len(analyzer.OBSERVATION_DOF_ORDER)
    start = 2 * SPATIAL_AXES
    end = start + count
    obs = np.linspace(-0.1, 0.1, POLICY_OBSERVATION_SIZE, dtype=np.float32)
    obs[SPATIAL_AXES:start] = [0, 0, -1]
    action = session.run(None, {session.get_inputs()[0].name: obs[None, :]})[0][0]
    document = {"fault_command_history": [{"policy": {
        "policy_steps": 1, "observation": obs.tolist(), "raw_action": action.tolist()}}]}
    original = obs.copy()
    variants = analyzer.analyze(document, model)["counterfactuals"]
    expected_errors = {
        "zero_joint_positions": [-defaults[name] for name in analyzer.OBSERVATION_DOF_ORDER],
        "neutral_joint_positions": [analyzer.NEUTRAL_POSE[name] - defaults[name]
                                    for name in analyzer.OBSERVATION_DOF_ORDER],
        "zero_position_error": [0] * count,
    }
    for name, errors in expected_errors.items():
        vector = np.asarray(variants[name]["observation"], dtype=np.float32)
        np.testing.assert_allclose(vector[start:end], errors, atol=1e-7, rtol=0)
        np.testing.assert_array_equal(vector[:start], original[:start])
        np.testing.assert_array_equal(vector[end:], original[end:])
        expected_action = session.run(None, {session.get_inputs()[0].name: vector[None, :]})[0][0]
        np.testing.assert_allclose(variants[name]["raw_action_rad"], expected_action, atol=1e-6)
    assert not np.allclose(expected_errors["zero_joint_positions"], expected_errors["zero_position_error"])
    np.testing.assert_array_equal(document["fault_command_history"][0]["policy"]["observation"], original)


def test_target_change_subtracts_feedback_not_model_default_twice():
    """A large absolute target need not imply the same change from measured position."""
    from mozi.constants import POLICY_ACTION_SCALE, POLICY_OBSERVATION_SIZE, SPATIAL_AXES

    model = ROOT / "python/mozi/models/walk/walk.onnx"
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    obs = np.zeros(POLICY_OBSERVATION_SIZE, dtype=np.float32)
    start = 2 * SPATIAL_AXES
    obs[SPATIAL_AXES:start] = [0, 0, -1]
    obs[start:start + len(analyzer.OBSERVATION_DOF_ORDER)] = 0.2
    action = session.run(None, {session.get_inputs()[0].name: obs[None, :]})[0][0]
    document = {"fault_command_history": [{"policy": {
        "policy_steps": 1, "observation": obs.tolist(), "raw_action": action.tolist()}}]}
    result = analyzer.analyze(document, model)
    for index, joint in enumerate(result["joints"]):
        assert joint["reconstructed_position_rad"] == pytest.approx(
            joint["model_default_rad"] + float(obs[start + index]))
        assert joint["neutral_position_error_rad"] == pytest.approx(
            joint["reconstructed_position_rad"] - joint["neutral_rad"])
        assert joint["recorded_target_rad"] == pytest.approx(
            joint["model_default_rad"] + float(action[index]) * POLICY_ACTION_SCALE)
        assert joint["requested_change_rad"] == pytest.approx(
            joint["recorded_target_rad"] - joint["reconstructed_position_rad"])
        assert result["action_joint_ids"][index] == joint["id"]
