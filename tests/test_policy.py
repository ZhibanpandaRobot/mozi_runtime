import pytest
import numpy as np

from mozi.constants import MOTOR_TO_ID, NEUTRAL_POSE, OBSERVATION_DOF_ORDER, SPATIAL_AXES
from mozi.inputs import UserInput, scale_velocity
from mozi.moves.move import MotorCommand, MoveState
from mozi.moves.walk import WalkMove
from mozi.observer import Observation, RobotState


def observation():
    return Observation(RobotState(gyro=[0.1, 0.2, 0.3], projected_gravity=[0, 0, -1],
                                  motor_positions=dict(NEUTRAL_POSE),
                                  motor_velocities=dict.fromkeys(MOTOR_TO_ID, 0.0)), UserInput())


def test_model_contract_and_history():
    policy = WalkMove()
    obs = observation()
    command = MotorCommand()
    policy.step(obs, command)
    tensor = policy.build_observation(obs)
    assert len(tensor) == 63
    np.testing.assert_array_equal(tensor[42:60], policy._last_action)
    assert command.target_angles["head"] == NEUTRAL_POSE["head"]
    for index, name in enumerate(OBSERVATION_DOF_ORDER):
        expected = policy._default_pose[name] + policy._last_action[index] * policy.action_scale
        np.testing.assert_allclose(command.target_angles[name], expected, atol=1e-7)


def test_targets_are_not_smoothed_across_steps():
    policy = WalkMove()
    command = MotorCommand()
    first = np.full(len(OBSERVATION_DOF_ORDER), 0.2, dtype=np.float32)
    second = np.full(len(OBSERVATION_DOF_ORDER), -0.1, dtype=np.float32)
    policy.apply_action(first, command)
    policy.apply_action(second, command)
    for index, name in enumerate(OBSERVATION_DOF_ORDER):
        expected = policy._default_pose[name] + second[index] * policy.action_scale
        np.testing.assert_allclose(command.target_angles[name], expected, atol=1e-7)
    np.testing.assert_array_equal(policy._last_action, second)


def test_all_zero_joint_feedback_is_not_zero_policy_position_error():
    """Policy positions are relative to model defaults, not calibration readbacks."""
    policy = WalkMove()
    obs = observation()
    obs.robot_state.motor_positions = dict.fromkeys(MOTOR_TO_ID, 0.0)
    tensor = policy.build_observation(obs)
    position_start = 2 * SPATIAL_AXES  # Gyro and projected gravity precede joint positions.
    position_stop = position_start + len(OBSERVATION_DOF_ORDER)
    expected = [-policy._default_pose[name] for name in OBSERVATION_DOF_ORDER]
    assert any(expected)
    np.testing.assert_allclose(tensor[position_start:position_stop], expected)
    assert policy.inference_count == 0  # Construction does not commit a policy action.


def test_session_is_warmed_without_modifying_policy_history():
    policy = WalkMove()
    options = policy._ort_session.get_session_options()
    assert options.intra_op_num_threads == 1
    assert options.inter_op_num_threads == 1
    assert options.get_session_config_entry("session.intra_op.allow_spinning") == "0"
    assert policy.inference_count == 0
    assert policy._last_action == [0] * len(OBSERVATION_DOF_ORDER)
    assert policy.state == MoveState.INACTIVE


def test_fall_fallback_preserves_last_action():
    policy = WalkMove()
    obs = observation()
    policy.step(obs, MotorCommand())
    previous = list(policy._last_action)
    obs.robot_state.projected_gravity = [0, 1, 0]
    command = MotorCommand()
    policy.step(obs, command)
    assert command.target_angles == NEUTRAL_POSE
    assert policy._last_action == previous


def test_velocity_scaling():
    """Full-scale normalized commands map to the configured caps (backward, lateral, turning while moving / in place)."""
    from mozi.constants import VX_MAX_BACKWARD, VY_MAX, VTHETA_MAX_MOVING, VTHETA_MAX_STATIONARY
    assert scale_velocity({"vx": -1, "vy": 1, "vtheta": 1}) == {"vx": -VX_MAX_BACKWARD, "vy": VY_MAX,
                                                                "vtheta": VTHETA_MAX_MOVING}
    assert scale_velocity({"vtheta": 1})["vtheta"] == VTHETA_MAX_STATIONARY


def test_walk_actions_are_bounded_to_limit_plus_margin_and_history_keeps_the_bound(monkeypatch):
    """Targets never exceed the joint limit by more than POLICY_TARGET_MARGIN_RAD (60% torque at P 5), and the
    bounded action is the policy's next last-action input, so a runaway cannot feed on itself."""
    import math
    import mozi.moves.walk as walk
    monkeypatch.setattr(walk, "POLICY_ARM_ENVELOPE_RAD", None)              # limit + margin only
    monkeypatch.setattr(walk, "POLICY_SHOULDER_PITCH_ENVELOPE_RAD", None)
    monkeypatch.setattr(walk, "POLICY_TARGET_MARGIN_OVERRIDES_RAD", {})
    from mozi.constants import POLICY_TARGET_LIMITS, POLICY_TARGET_MARGIN_RAD, SERVO_TARGET_ABS_MAX_RAD
    policy = WalkMove()
    command = MotorCommand()
    for big in (3.0, -3.0, 1e10, -1e10):
        action = np.full(len(OBSERVATION_DOF_ORDER), big, dtype=np.float32)
        policy.apply_action(action, command)
        for index, name in enumerate(OBSERVATION_DOF_ORDER):
            low, high = POLICY_TARGET_LIMITS[name]
            low = max(low - POLICY_TARGET_MARGIN_RAD, -SERVO_TARGET_ABS_MAX_RAD)
            high = min(high + POLICY_TARGET_MARGIN_RAD, SERVO_TARGET_ABS_MAX_RAD)
            target = command.target_angles[name]
            assert low - 1e-9 <= target <= high + 1e-9
            if abs(big) > 1e3:
                assert target == pytest.approx(high if big > 0 else low)    # at the bound
            assert policy._last_action[index] == pytest.approx((target - policy._default_pose[name]) / policy.action_scale)
    assert max(abs(v) for v in policy._last_action) < 4.0
    # Actions inside the bound pass unchanged (normal walking is not affected).
    small = np.full(len(OBSERVATION_DOF_ORDER), 0.1, dtype=np.float32)
    before = policy.bounded_actions
    policy.apply_action(small, command)
    np.testing.assert_allclose(policy._last_action, small, atol=1e-7)
    assert policy.bounded_actions == before


def test_optional_arm_envelope_bounds_arm_targets_around_the_default_pose(monkeypatch):
    import math
    import mozi.moves.walk as walk
    from mozi.constants import POLICY_TARGET_LIMITS, POLICY_TARGET_MARGIN_RAD, SERVO_TARGET_ABS_MAX_RAD
    monkeypatch.setattr(walk, "POLICY_ARM_ENVELOPE_RAD", math.radians(35.0))
    monkeypatch.setattr(walk, "POLICY_SHOULDER_PITCH_ENVELOPE_RAD", None)
    monkeypatch.setattr(walk, "POLICY_TARGET_MARGIN_OVERRIDES_RAD", {})
    policy = WalkMove()
    command = MotorCommand()
    policy.apply_action(np.full(len(OBSERVATION_DOF_ORDER), 1e6, dtype=np.float32), command)
    for name in OBSERVATION_DOF_ORDER:
        if "shoulder" in name or "elbow" in name:
            assert command.target_angles[name] <= policy._default_pose[name] + math.radians(35.0) + 1e-9
    # Legs are not affected by the arm envelope: they stop at joint limit + margin.
    knee_high = min(POLICY_TARGET_LIMITS["right_knee"][1] + POLICY_TARGET_MARGIN_RAD, SERVO_TARGET_ABS_MAX_RAD)
    assert command.target_angles["right_knee"] == pytest.approx(knee_high)



def test_runaway_guard_trips_on_sustained_raw_overrange_only():
    from mozi.constants import RUNAWAY_RAW_LIMIT_RAD, RUNAWAY_RAW_STEPS
    policy = WalkMove()
    command = MotorCommand()
    big = np.zeros(len(OBSERVATION_DOF_ORDER), dtype=np.float32)
    big[OBSERVATION_DOF_ORDER.index("right_knee")] = RUNAWAY_RAW_LIMIT_RAD + 0.5
    normal = np.full(len(OBSERVATION_DOF_ORDER), 0.3, dtype=np.float32)
    for _ in range(RUNAWAY_RAW_STEPS - 1):         # one step short, then a normal step: the count restarts
        policy.apply_action(big, command)
    policy.apply_action(normal, command)
    for _ in range(RUNAWAY_RAW_STEPS - 1):
        policy.apply_action(big, command)
    assert policy.runaway is None
    policy.apply_action(big, command)
    assert policy.runaway["reason"] == "raw_action_over_limit"
    assert policy.runaway["raw_max_joint"] == "right_knee"
    assert policy.runaway_trips == 1


def test_runaway_guard_trips_on_a_shoulder_pitch_held_on_its_plus_bound_not_on_other_bounds(monkeypatch):
    import mozi.moves.walk as walk
    from mozi.constants import RUNAWAY_SHOULDER_PIN_STEPS
    monkeypatch.setattr(walk, "RUNAWAY_SHOULDER_PIN_ENABLED", True)
    monkeypatch.setattr(walk, "POLICY_ARM_ENVELOPE_RAD", None)
    monkeypatch.setattr(walk, "POLICY_SHOULDER_PITCH_ENVELOPE_RAD", None)
    policy = WalkMove()
    command = MotorCommand()
    # Every leg joint far beyond its bound (but |raw| < 3) and the shoulder on its MINUS side: never a trip.
    action = np.full(len(OBSERVATION_DOF_ORDER), 2.5, dtype=np.float32)
    for name in ("right_shoulder_pitch", "left_shoulder_pitch"):
        action[OBSERVATION_DOF_ORDER.index(name)] = -2.5
    for _ in range(3 * RUNAWAY_SHOULDER_PIN_STEPS):
        policy.apply_action(action, command)
    assert policy.runaway is None and policy.bounded_actions > 0
    # Shoulder pitch pushed to its + bound (limit +60 deg + 30 deg margin = +90 deg) for the pin time: trip.
    action[OBSERVATION_DOF_ORDER.index("left_shoulder_pitch")] = 2.5
    for _ in range(RUNAWAY_SHOULDER_PIN_STEPS - 1):
        policy.apply_action(action, command)
    assert policy.runaway is None
    policy.apply_action(action, command)
    assert policy.runaway["reason"] == "shoulder_pitch_pinned"
    assert policy.runaway["pinned_joints"] == ["left_shoulder_pitch"]


def test_runaway_guard_follows_the_shoulder_pitch_envelope(monkeypatch):
    import math
    import mozi.moves.walk as walk
    from mozi.constants import RUNAWAY_SHOULDER_PIN_STEPS
    monkeypatch.setattr(walk, "RUNAWAY_SHOULDER_PIN_ENABLED", True)
    monkeypatch.setattr(walk, "POLICY_ARM_ENVELOPE_RAD", None)
    monkeypatch.setattr(walk, "POLICY_SHOULDER_PITCH_ENVELOPE_RAD", (math.radians(-65.0), math.radians(35.0)))
    policy = WalkMove()
    command = MotorCommand()
    action = np.zeros(len(OBSERVATION_DOF_ORDER), dtype=np.float32)
    index = OBSERVATION_DOF_ORDER.index("right_shoulder_pitch")
    action[index] = math.radians(50.0)
    policy.apply_action(action, command)
    assert command.target_angles["right_shoulder_pitch"] == pytest.approx(policy._default_pose["right_shoulder_pitch"] + math.radians(35.0))
    action[index] = math.radians(-80.0)
    policy.apply_action(action, command)
    assert command.target_angles["right_shoulder_pitch"] == pytest.approx(policy._default_pose["right_shoulder_pitch"] - math.radians(65.0))
    action[index] = math.radians(40.0)              # a +35 deg bound: held there -> trip
    for _ in range(RUNAWAY_SHOULDER_PIN_STEPS):
        policy.apply_action(action, command)
    assert policy.runaway["reason"] == "shoulder_pitch_pinned"


def test_runaway_guard_resets_when_walking_starts_again():
    from mozi.constants import RUNAWAY_RAW_STEPS
    policy = WalkMove()
    command = MotorCommand()
    big = np.full(len(OBSERVATION_DOF_ORDER), 10.0, dtype=np.float32)
    for _ in range(RUNAWAY_RAW_STEPS):
        policy.apply_action(big, command)
    assert policy.runaway is not None
    policy.on_start(observation(), command)
    assert policy.runaway is None and policy._raw_over_steps == 0






def test_builtin_velocity_actor_respects_configured_pure_turn_deadzone(monkeypatch):
    from mozi.moves import walk

    monkeypatch.setattr(walk, "POLICY_YAW_DEADZONE", 0.2)
    monkeypatch.setattr(walk, "POLICY_YAW_COMMAND_GAIN", (1.0, 1.0))
    policy = WalkMove()
    obs = observation()
    obs.user_input.velocity["vtheta"] = 0.1
    assert policy.build_observation(obs)[-1] == 0.0
    obs.user_input.velocity["vtheta"] = 0.3
    assert policy.build_observation(obs)[-1] > 0.0
