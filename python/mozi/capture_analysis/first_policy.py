#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Replay a captured first policy frame offline; never connects to the robot."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from mozi.constants import (
    MOTOR_SIGN, MOTOR_TO_ID, NEUTRAL_POSE, OBSERVATION_DOF_ORDER,
    POLICY_ACTION_SCALE, POLICY_OBSERVATION_SIZE, SPATIAL_AXES, WORLD_GRAVITY,
)


def load_document(path):
    """Read diagnostics JSON or normalize capture JSONL without inventing a command.

    A first policy result can exist without ever being sent (for example if a
    protection trips immediately after inference). Keep its sequence unknown in
    that case; do not associate it with an earlier mode-entry command.
    """
    text = Path(path).read_text(encoding="utf-8")
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
        headers = [record for record in records if record.get("type") == "metadata"]
        if len(headers) != 1:
            raise ValueError("Capture must contain exactly one metadata record")
        header = headers[0]
        if any(record.get("session_id") != header.get("session_id") for record in records):
            raise ValueError("Capture contains inconsistent session IDs")
        history = [record for record in records if record.get("type") == "command"]
        # Preserve command evidence when present; otherwise replay an explicitly
        # committed policy record without claiming the MCU ever received it.
        if not any((record.get("policy") or {}).get("policy_steps") == 1 for record in history):
            history = [{"policy": record} for record in records
                       if record.get("type") == "policy" and record.get("committed")]
        document = {"fault_command_history": history,
                    "capture_model_sha256": header.get("model_sha256")}
    if not isinstance(document, dict):
        raise ValueError("Expected diagnostics object or capture JSONL")
    return document


def first_frame(document):
    """Extract the first recorded policy step, not merely the first available step."""
    for entry in document.get("fault_command_history", []):
        policy = entry.get("policy") or {}
        if policy.get("policy_steps") == 1:
            return entry, policy
    raise ValueError("No policy_steps=1 frame in fault_command_history; capture a first frame")


def analyze(document, model, reverse_feedback_ids=()):
    """Replay evidence and optional input-sign hypotheses, without changing control."""
    entry, policy = first_frame(document)
    model_sha256 = hashlib.sha256(Path(model).read_bytes()).hexdigest()
    recorded_hash = document.get("capture_model_sha256")
    if recorded_hash and recorded_hash != model_sha256:
        raise ValueError("Capture model SHA-256 differs from the replay model")
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    metadata = session.get_modelmeta().custom_metadata_map
    names = metadata["joint_names"].split(",")
    defaults = [float(value) for value in metadata["default_joint_pos"].split(",")]
    if (len(names) != len(defaults) or len(set(names)) != len(names) or
            not np.isfinite(defaults).all()):
        raise ValueError("Invalid model joint metadata")
    dofs = [name for name in names if name != "head"]
    if dofs != OBSERVATION_DOF_ORDER:
        raise ValueError("Model joint order differs from runtime observation order")
    expected_groups = "base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command"
    if metadata.get("observation_names") != expected_groups:
        raise ValueError("Model observation groups do not match this analyzer")
    count = len(dofs)
    obs = np.asarray(policy["observation"], dtype=np.float32)
    recorded = np.asarray(policy["raw_action"], dtype=np.float32)
    if obs.shape != (POLICY_OBSERVATION_SIZE,) or recorded.shape != (count,):
        raise ValueError("Unexpected observation or action length")
    if not np.isfinite(obs).all() or not np.isfinite(recorded).all():
        raise ValueError("Non-finite observation or action")

    def infer(vector):
        return np.asarray(session.run(None, {session.get_inputs()[0].name: vector[None, :]})[0]).reshape(-1)

    actual = infer(obs)
    if actual.shape != recorded.shape:
        raise ValueError("Unexpected model output shape")
    # A zero *position error* means q == model_default, not q == 0.
    # Keep those hypotheses separate from the source startup neutral pose.
    position_start = 2 * SPATIAL_AXES
    position_end = position_start + count
    default_by_name = dict(zip(names, defaults))
    default_vector = np.asarray([default_by_name[name] for name in dofs], dtype=np.float32)
    neutral_vector = np.asarray([NEUTRAL_POSE[name] for name in dofs], dtype=np.float32)
    position_slice = slice(position_start, position_end)
    variants = {}
    for name in ("recorded", "zero_gyro", "upright_gravity", "zero_position_error",
                 "zero_joint_positions", "neutral_joint_positions", "idealized"):
        vector = obs.copy()
        if name in ("zero_gyro", "idealized"):
            vector[:SPATIAL_AXES] = 0
        if name in ("upright_gravity", "idealized"):
            vector[SPATIAL_AXES:position_start] = WORLD_GRAVITY
        if name in ("zero_position_error", "idealized"):
            vector[position_slice] = 0
        if name == "zero_joint_positions":
            vector[position_slice] = -default_vector
        if name == "neutral_joint_positions":
            vector[position_slice] = neutral_vector - default_vector
        if name == "idealized":
            vector[position_end:] = 0
        output = infer(vector)
        peak = int(np.argmax(np.abs(output)))
        variants[name] = {
            "peak_id": MOTOR_TO_ID[dofs[peak]], "peak_action_rad": float(output[peak]),
            "max_difference_from_recorded": float(np.max(np.abs(output - actual))),
            # Full vectors make each offline hypothesis reproducible. These are
            # not calibration estimates and must never feed the control thread.
            "observation": vector.tolist(), "raw_action_rad": output.tolist(),
        }
    direction_test = None
    if reverse_feedback_ids:
        joint_ids = [MOTOR_TO_ID[name] for name in dofs]
        if len(set(reverse_feedback_ids)) != len(reverse_feedback_ids):
            raise ValueError("Feedback direction test contains duplicate joint IDs")
        if not set(reverse_feedback_ids).issubset(joint_ids):
            raise ValueError("Feedback direction test requires policy joint IDs (head excluded)")
        vector = obs.copy()
        # The input is q - default, not q. Reverse the measured absolute angle
        # before subtracting the unchanged model default. Velocity changes sign
        # too; model action history, IMU and command remain in model coordinates.
        for joint_id in reverse_feedback_ids:
            index = joint_ids.index(joint_id)
            absolute_position = obs[position_start + index] + default_by_name[dofs[index]]
            vector[position_start + index] = -absolute_position - default_by_name[dofs[index]]
            vector[position_end + index] *= -1
        output = infer(vector)
        direction_test = {
            "reversed_feedback_ids": list(reverse_feedback_ids),
            "observation": vector.tolist(),
            "raw_action": output.tolist(),
            "action_joint_ids": joint_ids,
            "max_abs_action": float(np.max(np.abs(output))),
            "max_difference_from_recorded": float(np.max(np.abs(output - actual))),
        }
    return {
        "model_sha256": model_sha256,
        # Preserve declared provenance when replaying an earlier derived artifact.
        # This is not an independent verification of the original capture.
        "evidence_provenance": document.get("evidence_provenance"),
        "model_run_path": metadata.get("run_path"), "action_scale": metadata.get("action_scale"),
        "command_sequence": entry.get("sequence"), "policy_steps": policy["policy_steps"],
        "feedback_sequence": policy.get("feedback_sequence"), "imu_sample_us": policy.get("imu_sample_us"),
        "replay_max_abs_error": float(np.max(np.abs(actual - recorded))),
        "gyro_rad_s": obs[:SPATIAL_AXES].tolist(),
        "projected_gravity": obs[SPATIAL_AXES:position_start].tolist(),
        "action_joint_ids": [MOTOR_TO_ID[name] for name in dofs],
        "position_evidence_scope": (
            "Positions are reconstructed from q-minus-default observation values, not independent "
            "encoder or physical-angle measurements. Counterfactuals do not establish a zero offset."),
        "joints": [{"id": MOTOR_TO_ID[name], "name": name, "sign": MOTOR_SIGN[name],
                    "model_default_rad": default_by_name[name], "neutral_rad": NEUTRAL_POSE[name],
                    "observed_position_error_rad": float(obs[position_start + i]),
                    "reconstructed_position_rad": float(obs[position_start + i]) + default_by_name[name],
                    "neutral_position_error_rad": (
                        float(obs[position_start + i]) + default_by_name[name] - NEUTRAL_POSE[name]),
                    "observed_velocity_rad_s": float(obs[position_end + i]),
                    "recorded_action_rad": float(recorded[i]),
                    "recorded_target_rad": (
                        default_by_name[name] + float(recorded[i]) * POLICY_ACTION_SCALE),
                    "requested_change_rad": (
                        float(recorded[i]) * POLICY_ACTION_SCALE - float(obs[position_start + i])),
                    } for i, name in enumerate(dofs)],
        "counterfactuals": variants,
        "feedback_direction_test": direction_test,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostics", type=Path, help="Diagnostics JSON or capture JSONL containing the first policy frame")
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[1] / "models/walk/walk.onnx")
    parser.add_argument("--reverse-feedback-ids", type=int, nargs="+", default=(), metavar="ID",
                        help="Offline hypothesis only: reverse absolute position and velocity feedback "
                             "for these policy IDs; does not change hardware or model defaults")
    args = parser.parse_args()
    try:
        result = analyze(load_document(args.diagnostics), args.model, args.reverse_feedback_ids)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"Analysis failed: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
