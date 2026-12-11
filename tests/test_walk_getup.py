"""Factory default walk = walk + get-up single policy (constants.WALK_GETUP_MODEL_FILE)."""
import hashlib

import numpy as np
import pytest

from mozi.constants import (MOTOR_TO_ID, NEUTRAL_POSE, OBSERVATION_DOF_ORDER, POLICY_PERIOD_S, SERVO_TARGET_ABS_MAX_RAD,
                            WALK_GETUP_HOLD_S, WALK_GETUP_MODEL_FILE, WALK_GETUP_TARGET_LIMITS)
from mozi.inputs import UserInput
from mozi.moves.move import MotorCommand
from mozi.moves.walk import DEFAULT_WALK_DIR, WalkMove
from mozi.observer import Observation, RobotState

pytestmark = pytest.mark.walk_getup


def _obs(gravity, vx=0.0):
    return Observation(RobotState(gyro=[0.0, 0.0, 0.0], projected_gravity=list(gravity),
                                  motor_positions=dict(NEUTRAL_POSE),
                                  motor_velocities=dict.fromkeys(MOTOR_TO_ID, 0.0)),
                       UserInput(velocity={"vx": vx, "vy": 0.0, "vtheta": 0.0}))


def test_factory_default_walk_is_the_walk_getup_model():
    assert WALK_GETUP_MODEL_FILE == "walkgetup.onnx"
    policy = WalkMove()
    model = DEFAULT_WALK_DIR.parent / WALK_GETUP_MODEL_FILE
    assert policy.walk_getup and policy.bundle.name == "walkgetup"
    assert policy.bundle.model_sha256 == hashlib.sha256(model.read_bytes()).hexdigest()
    assert len(policy.build_observation(_obs((0, 0, -1)))) == 63


def test_walk_getup_targets_use_the_training_bounds():
    """No arm envelope and no target margins: the training bounds, clipped to the servo target range."""
    policy = WalkMove()
    command = MotorCommand()
    for big, side in ((1e10, 1), (-1e10, 0)):
        policy.apply_action(np.full(len(OBSERVATION_DOF_ORDER), big, dtype=np.float32), command)
        for name in OBSERVATION_DOF_ORDER:
            bound = WALK_GETUP_TARGET_LIMITS[name][side]          # training bound, inside the servo target range
            expected = max(-SERVO_TARGET_ABS_MAX_RAD, min(SERVO_TARGET_ABS_MAX_RAD, bound))
            assert command.target_angles[name] == pytest.approx(expected)


def test_fallen_robot_keeps_inferring_with_zero_command_until_upright():
    policy = WalkMove()
    command = MotorCommand()
    policy.step(_obs((0, 0, -1), vx=1.0), command)
    assert not policy.getting_up and policy.inference_count == 1
    policy.step(_obs((0, 0, 1), vx=1.0), command)              # lying: no attitude stop, get-up starts
    assert policy.getting_up and policy.getup_count == 1 and policy.inference_count == 2
    assert policy._cmd_ramped == [0.0, 0.0, 0.0]                # command input held at 0 while getting up
    hold = max(1, int(round(WALK_GETUP_HOLD_S / POLICY_PERIOD_S)))
    for _ in range(hold):
        policy.step(_obs((0, 0, -1), vx=1.0), command)
    assert not policy.getting_up and policy.inference_count == 2 + hold


def test_runtime_reports_walk_getup_and_keeps_walking_when_fallen():
    from test_runtime import finish_ramp, force_body_gravity, ready_runtime

    runtime, clock = ready_runtime((0, -1, 0))
    finish_ramp(runtime, clock)
    runtime.set_mode("walk")
    runtime.tick()
    count = runtime.moves["walk"].inference_count
    force_body_gravity(runtime, [0, 0, 1])
    runtime.tick()
    status = runtime.status()
    assert runtime.mode == "walk" and runtime.moves["walk"].inference_count == count + 1
    assert "attitude_limit" not in status["walk_blockers"]
    assert status["walk_getup"]["getting_up"] and status["walk_getup"]["getup_count"] == 1
