# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 Marc Duclusaud

import math
from pathlib import Path
import struct

import numpy as np

from mozi import constants as _constants
from mozi.constants import (
    MOTOR_TO_ID, GAIN_PROFILE_DEFAULT, GAIN_PROFILE_WALK, POLICY_OBSERVATION_SIZE, Z_AXIS,
    POLICY_IMU_OVERRIDE, POLICY_GYRO_SCALE, POLICY_TARGET_LIMITS, POLICY_TARGET_MARGIN_RAD, POLICY_TARGET_MARGIN_OVERRIDES_RAD, SERVO_TARGET_ABS_MAX_RAD, POLICY_ARM_ENVELOPE_RAD,
    POLICY_PERIOD_S, TRANSLATION_EPSILON,
    POLICY_SHOULDER_PITCH_ENVELOPE_RAD, RUNAWAY_GUARD_ENABLED, RUNAWAY_RAW_LIMIT_RAD, RUNAWAY_RAW_STEPS,
    RUNAWAY_SHOULDER_PIN_ENABLED, RUNAWAY_SHOULDER_PIN_STEPS,
    WALK_GETUP_MODEL_FILE, WALK_GETUP_UP_TILT_DEG, WALK_GETUP_UP_RATE, WALK_GETUP_UP_LEG_DEG, WALK_GETUP_CROUCH_KNEE_DEG,
    WALK_GETUP_HOLD_S, WALK_GETUP_RUNAWAY_RAW_LIMIT_RAD, WALK_GETUP_TARGET_LIMITS,
)
# Walk command shaping (see constants.py for meaning and units).
POLICY_YAW_COMMAND_GAIN = _constants.POLICY_YAW_COMMAND_GAIN
POLICY_YAW_COMMAND_MAX = _constants.POLICY_YAW_COMMAND_MAX
POLICY_TURN_TO_WALK_PAUSE_S = _constants.POLICY_TURN_TO_WALK_PAUSE_S
POLICY_CMD_RAMP_LINEAR = _constants.POLICY_CMD_RAMP_LINEAR
POLICY_CMD_RAMP_YAW = _constants.POLICY_CMD_RAMP_YAW
POLICY_VX_MIN = _constants.POLICY_VX_MIN
POLICY_YAW_DEADZONE = _constants.POLICY_YAW_DEADZONE
from mozi.imu import sensor_to_body_tuple
from mozi.policy.bundle import load_bundle
from mozi.policy.velocity import VelocityBundle
from mozi.interfaces import ControllerProtocol
from mozi.observer import Observation
from mozi.moves.move import MotorCommand, Move, MoveState


# Policy name
AGENT_NAME = "walk.onnx"
DEFAULT_WALK_DIR = Path(__file__).resolve().parents[1] / "models" / "walk"
# A velocity command component counts as nonzero above this magnitude (same test as scale_velocity()).
COMMAND_ACTIVE_EPSILON = TRANSLATION_EPSILON
# A shoulder-pitch target within this of its upper bound counts as pinned on it (runaway guard), rad.
SHOULDER_PIN_TOLERANCE_RAD = 1e-6


class WalkMove(Move):
    """Walk using a RL policy trained in simulation."""

    def __init__(
        self,
        controller: ControllerProtocol | None = None,
        bundle: VelocityBundle | None = None,
        *,
        builtin: bool = False,
    ) -> None:
        """Initialize policy inference, action history and runaway counters."""
        super().__init__()
        self._controller = controller
        # Walk + get-up single policy (constants.WALK_GETUP_MODEL_FILE): replaces the built-in walk model only.
        self.walk_getup = False
        if WALK_GETUP_MODEL_FILE and (bundle is None or builtin):   # the installed walk entry (models/walk) is replaced
            bundle = VelocityBundle(DEFAULT_WALK_DIR.parent / WALK_GETUP_MODEL_FILE, name="walkgetup", builtin=True)
            self.walk_getup = True
        if bundle is None:
            walk_dir = DEFAULT_WALK_DIR
            if (walk_dir / "policy.json").is_file() or (walk_dir / "policy_contract.json").is_file():
                bundle = load_bundle(walk_dir)
            else:
                bundle = VelocityBundle(walk_dir / AGENT_NAME, builtin=True)
        self.bundle = bundle
        self.joints = self.bundle.joints
        self._ort_session = self.bundle.session
        self._default_pose = self.bundle.default_pose
        scales = self.bundle.scales
        self.action_scale = float(scales[0]) if np.all(scales == scales[0]) else scales
        self._last_action = [0.0] * len(self.joints)
        self.bounded_actions = 0                # policy steps with at least one action at its bound
        self.runaway = None                     # set by apply_action when the runaway guard trips (runtime -> hold)
        self.runaway_trips = 0
        self._raw_over_steps = 0
        self._shoulder_pin_steps = {}
        # Lifetime successful inference count distinguishes requested mode from execution.
        self.inference_count = 0

        self._obs_width = POLICY_OBSERVATION_SIZE      # 63-D mjlab layout (VelocityBundle accepts no other width)
        self._obs_struct = struct.Struct(f"<{POLICY_OBSERVATION_SIZE}f")

        self._default_arr = np.array([self._default_pose[n] for n in self.joints], dtype=np.float64)
        self._default_tuple = tuple(self._default_pose[n] for n in self.joints)
        self._joint_defaults = tuple((n, self._default_pose[n]) for n in self.joints)
        self._bounds_key = None
        self._lo_a = None
        self._hi_a = None
        self._shoulder_pitch_high = ()
        self._refresh_action_bounds()

        # Safety parameters
        self._projected_gravity_z_threshold = self.bundle.fall_gravity_z
        self._wg_reset()
        if self.walk_getup:
            # Never treated as fallen: the policy itself gets up (runtime admission and per-tick attitude check read this).
            self._projected_gravity_z_threshold = 1.0

    def gain_profile(self) -> int:
        """Command-packet gain profile of the active policy (the MCU maps it to servo gains)."""
        return GAIN_PROFILE_WALK

    def ramped_command(self) -> list[float]:
        """Policy-side (vx, vy, vtheta) after the acceleration limit."""
        return list(getattr(self, "_cmd_ramped", None) or [0.0, 0.0, 0.0])

    def _refresh_action_bounds(self) -> None:
        """Cache per-joint action bounds; invalidates automatically if constants or scale change."""
        key = (
            id(self.action_scale),
            POLICY_TARGET_MARGIN_RAD,
            SERVO_TARGET_ABS_MAX_RAD,
            POLICY_ARM_ENVELOPE_RAD,
            POLICY_SHOULDER_PITCH_ENVELOPE_RAD,
            id(POLICY_TARGET_LIMITS),
            id(POLICY_TARGET_MARGIN_OVERRIDES_RAD),
        )
        if key == self._bounds_key:
            return
        lo_list, hi_list, sp_high = [], [], []
        scales = np.broadcast_to(self.action_scale, (len(self.joints),))
        for index, name in enumerate(self.joints):
            low, high = -SERVO_TARGET_ABS_MAX_RAD, SERVO_TARGET_ABS_MAX_RAD
            if self.walk_getup:
                # Training bounds; no arm envelope, no policy target margins.
                low = max(low, WALK_GETUP_TARGET_LIMITS[name][0]); high = min(high, WALK_GETUP_TARGET_LIMITS[name][1])
                scale = scales[index]; default = self._default_pose[name]
                lo_list.append((low - default) / scale); hi_list.append((high - default) / scale)
                continue
            if name in POLICY_TARGET_LIMITS:
                margin_low, margin_high = POLICY_TARGET_MARGIN_OVERRIDES_RAD.get(
                    name, (POLICY_TARGET_MARGIN_RAD, POLICY_TARGET_MARGIN_RAD))
                low = max(low, POLICY_TARGET_LIMITS[name][0] - margin_low)
                high = min(high, POLICY_TARGET_LIMITS[name][1] + margin_high)
            default = self._default_pose[name]
            # Arm envelope, as in training: shoulder pitch uses its own (low, high) range
            # INSTEAD of +- POLICY_ARM_ENVELOPE_RAD when one is configured.
            if POLICY_SHOULDER_PITCH_ENVELOPE_RAD is not None and "shoulder_pitch" in name:
                env_low, env_high = POLICY_SHOULDER_PITCH_ENVELOPE_RAD
                low, high = max(low, default + env_low), min(high, default + env_high)
            elif POLICY_ARM_ENVELOPE_RAD is not None and ("shoulder" in name or "elbow" in name):
                low, high = max(low, default - POLICY_ARM_ENVELOPE_RAD), min(high, default + POLICY_ARM_ENVELOPE_RAD)
            scale = scales[index]
            lo_a, hi_a = (low - default) / scale, (high - default) / scale
            lo_list.append(lo_a)
            hi_list.append(hi_a)
            if "shoulder_pitch" in name:
                sp_high.append((index, name, default, scale, high - SHOULDER_PIN_TOLERANCE_RAD))
        self._lo_a = np.array(lo_list, dtype=np.float64)
        self._hi_a = np.array(hi_list, dtype=np.float64)
        self._lo_tuple = tuple(lo_list)
        self._hi_tuple = tuple(hi_list)
        self._scale_tuple = tuple(float(s) for s in scales)
        self._shoulder_pitch_high = tuple(sp_high)
        self._bounds_key = key

    def on_start(self, obs: Observation, command: MotorCommand) -> None:
        """Begin a new episode: clear action history and command ramp, as training does on reset.

        A session that ended in a fault leaves large actions behind; feeding them to the
        first step of the next session made the policy start at full joint speed. History
        is still kept within one session (e.g. across attitude-limit pauses).
        """
        self._last_action = [0.0] * len(self.joints)
        self._pure_turn = False; self._turn_pause_steps = 0
        self._cmd_ramped = [0.0, 0.0, 0.0]   # policy-side (vx, vy, yaw) after the acceleration limit
        self._wg_reset()
        self.runaway = None
        self._raw_over_steps = 0
        self._shoulder_pin_steps = {}
        if self._controller is not None:
            ids = list(MOTOR_TO_ID.values())
            self._controller.sync_write_kp(ids, [self.gain_profile()] * len(ids))
        self.state = MoveState.ACTIVE

    def step(self, obs: Observation, command: MotorCommand) -> None:
        """Run one inference unless fallen; preserve raw actions for the next observation."""
        inputs = self.prepare_inference(obs)
        if inputs is not None:
            self.apply_action(self.infer(inputs), command)

    def prepare_inference(self, obs: Observation):
        """Snapshot trained inputs under the runtime lock before native inference."""
        # Safety check: if the robot is fallen, stop the policy
        if not self.walk_getup and obs.robot_state.projected_gravity[Z_AXIS] > self._projected_gravity_z_threshold:
            return
        if self.walk_getup:
            self._wg_update(obs)

        # Build [1, D] float32 observation via C struct.pack_into (skips NumPy sequence discovery)
        row = self.build_observation(obs)
        n = len(row)
        out = np.empty((1, n), dtype=np.float32)
        if n == self._obs_width:
            self._obs_struct.pack_into(memoryview(out).cast("B"), 0, *row)
        else:
            out[0] = row
        return out

    def infer(self, inputs):
        """Compute without touching runtime/move state; callbacks may run concurrently.

        The active bundle is read once, so a policy switch never mixes two sessions in one call.
        """
        bundle = self.bundle
        return bundle.infer(inputs)[0]

    def apply_action(self, action, command: MotorCommand):
        """Commit absolute joint radians after runtime admission, not position increments.

        Model reference angles are not servo zero offsets. Hardware direction and
        encoder-center conversion belong to the MCU, never to this policy step.
        """
        self._refresh_action_bounds()
        raw_list = action.tolist() if isinstance(action, np.ndarray) else [float(v) for v in action]
        if len(raw_list) == len(self.joints) and math.isfinite(sum(raw_list)):
            lo_t = self._lo_tuple
            hi_t = self._hi_tuple
            def_t = self._default_tuple
            sc_t = self._scale_tuple
            bounded_list = [
                lo if r < lo else (hi if r > hi else r)
                for r, lo, hi in zip(raw_list, lo_t, hi_t)
            ]
            for index, name, default, scale, high_thr in self._shoulder_pitch_high:
                pinned = default + scale * raw_list[index] >= high_thr
                self._shoulder_pin_steps[name] = self._shoulder_pin_steps.get(name, 0) + 1 if pinned else 0
            if bounded_list != raw_list:
                self.bounded_actions += 1
            raw_max = -1.0
            worst = 0
            for idx, r in enumerate(raw_list):
                ar = abs(r)
                if ar > raw_max:
                    raw_max = ar
                    worst = idx
            raw_limit = WALK_GETUP_RUNAWAY_RAW_LIMIT_RAD if self.walk_getup else RUNAWAY_RAW_LIMIT_RAD
            self._raw_over_steps = self._raw_over_steps + 1 if raw_max > raw_limit else 0
            if RUNAWAY_GUARD_ENABLED and self.runaway is None:
                pinned = ({n: k for n, k in self._shoulder_pin_steps.items() if k >= RUNAWAY_SHOULDER_PIN_STEPS}
                          if RUNAWAY_SHOULDER_PIN_ENABLED and not self.walk_getup else {})
                if self._raw_over_steps >= RUNAWAY_RAW_STEPS or pinned:
                    self.runaway = {
                        "reason": "raw_action_over_limit" if self._raw_over_steps >= RUNAWAY_RAW_STEPS else "shoulder_pitch_pinned",
                        "raw_max_abs": raw_max, "raw_max_joint": self.joints[worst],
                        "raw_limit": raw_limit, "raw_over_steps": self._raw_over_steps,
                        "shoulder_pin_steps": dict(self._shoulder_pin_steps), "pinned_joints": sorted(pinned),
                        "inference_count": self.inference_count + 1,
                        "raw_action": list(raw_list), "bounded_action": list(bounded_list),
                    }
                    self.runaway_trips += 1
            self._last_action = bounded_list
            self.inference_count += 1
            target_angles = command.target_angles
            for name, d, s, b in zip(self.joints, def_t, sc_t, bounded_list):
                target_angles[name] = d + s * b
            return

        # Fallback for non-finite / abnormal inputs: preserve exact legacy NumPy behavior.
        raw = np.asarray(action, dtype=np.float64)
        bounded = np.clip(raw, self._lo_a, self._hi_a)
        for index, name, default, scale, high_thr in self._shoulder_pitch_high:
            pinned = default + scale * float(raw[index]) >= high_thr
            self._shoulder_pin_steps[name] = self._shoulder_pin_steps.get(name, 0) + 1 if pinned else 0
        self.bounded_actions += int(np.any(bounded != raw))
        abs_raw = np.abs(raw)
        raw_max = float(np.max(abs_raw))
        raw_limit = WALK_GETUP_RUNAWAY_RAW_LIMIT_RAD if self.walk_getup else RUNAWAY_RAW_LIMIT_RAD
        self._raw_over_steps = self._raw_over_steps + 1 if raw_max > raw_limit else 0
        if RUNAWAY_GUARD_ENABLED and self.runaway is None:
            pinned = ({n: k for n, k in self._shoulder_pin_steps.items() if k >= RUNAWAY_SHOULDER_PIN_STEPS}
                      if RUNAWAY_SHOULDER_PIN_ENABLED and not self.walk_getup else {})
            if self._raw_over_steps >= RUNAWAY_RAW_STEPS or pinned:
                worst = int(np.argmax(abs_raw))
                self.runaway = {
                    "reason": "raw_action_over_limit" if self._raw_over_steps >= RUNAWAY_RAW_STEPS else "shoulder_pitch_pinned",
                    "raw_max_abs": raw_max, "raw_max_joint": self.joints[worst],
                    "raw_limit": raw_limit, "raw_over_steps": self._raw_over_steps,
                    "shoulder_pin_steps": dict(self._shoulder_pin_steps), "pinned_joints": sorted(pinned),
                    "inference_count": self.inference_count + 1,
                    "raw_action": raw.tolist(), "bounded_action": bounded.tolist(),
                }
                self.runaway_trips += 1
        self._last_action = bounded.tolist()
        self.inference_count += 1
        targets = (self._default_arr + self.action_scale * bounded).tolist()
        target_angles = command.target_angles
        for index, name in enumerate(self.joints):
            target_angles[name] = targets[index]

    def build_observation(self, obs: Observation) -> list[float]:
        """Build the trained input order without clipping or rescaling sensor inputs."""
        input_obs = []

        # Preserve the source deployment: gyro in sensor axes, gravity in body
        # axes. Metadata labels alone do not authorize an extra input rotation.
        if POLICY_IMU_OVERRIDE is not None:  # diagnostic: constant training-like IMU (constants.py)
            gyro, gravity = POLICY_IMU_OVERRIDE.get("gyro"), POLICY_IMU_OVERRIDE.get("gravity")
            input_obs.extend(obs.robot_state.gyro if gyro is None else gyro)
            input_obs.extend(obs.robot_state.projected_gravity if gravity is None else gravity)
        else:
            if POLICY_GYRO_SCALE == 1.0:
                input_obs.extend(obs.robot_state.gyro)
            else:
                input_obs.extend(POLICY_GYRO_SCALE * value for value in obs.robot_state.gyro)
            input_obs.extend(obs.robot_state.projected_gravity) # Three projected gravity components.

        # Motor positions & velocities (avoid 54 per-element list.append + dict lookups)
        positions = obs.robot_state.motor_positions
        velocities = obs.robot_state.motor_velocities
        input_obs.extend([positions[name] - d for name, d in self._joint_defaults])
        input_obs.extend([velocities[name] for name in self.joints])

        # Last action
        input_obs.extend(self._last_action) # Previous action for the eighteen joints.

        # Command
        vx, vy = float(obs.user_input.velocity["vx"]), float(obs.user_input.velocity["vy"])
        vtheta = float(obs.user_input.velocity["vtheta"])
        linear_ramp = POLICY_CMD_RAMP_LINEAR
        # pause between a pure turn and walking: translation held at 0 for POLICY_TURN_TO_WALK_PAUSE_S after the turn ends
        turning = abs(vtheta) > COMMAND_ACTIVE_EPSILON
        moving = abs(vx) > COMMAND_ACTIVE_EPSILON or abs(vy) > COMMAND_ACTIVE_EPSILON
        if turning and not moving:
            self._pure_turn = True; self._turn_pause_steps = 0
        elif getattr(self, "_pure_turn", False) and not turning:
            self._pure_turn = False; self._turn_pause_steps = int(round(POLICY_TURN_TO_WALK_PAUSE_S / POLICY_PERIOD_S))
        if getattr(self, "_turn_pause_steps", 0) > 0:
            self._turn_pause_steps -= 1
            if not turning: vx = vy = 0.0
        if POLICY_VX_MIN is not None:
            vx = max(vx, POLICY_VX_MIN)
        vtheta *= POLICY_YAW_COMMAND_GAIN[0] if vtheta > 0 else POLICY_YAW_COMMAND_GAIN[1]   # left / right turn gain
        vtheta = max(-POLICY_YAW_COMMAND_MAX, min(POLICY_YAW_COMMAND_MAX, vtheta))
        if POLICY_YAW_DEADZONE is not None and abs(vx) < COMMAND_ACTIVE_EPSILON and abs(vy) < COMMAND_ACTIVE_EPSILON and abs(vtheta) < POLICY_YAW_DEADZONE:
            vtheta = 0.0   # pure-turn deadzone, as in training
        if self.bundle.command_limits is not None:
            limits = self.bundle.command_limits
            vx = max(limits["vx"][0], min(limits["vx"][1], vx))
            vy = max(limits["vy"][0], min(limits["vy"][1], vy))
            vtheta = max(limits["vtheta"][0], min(limits["vtheta"][1], vtheta))
        if self.walk_getup and self.getting_up:
            # Training: the command input is 0 while getting up; it restarts from 0 through the ramp once upright.
            vx = vy = vtheta = 0.0
            self._cmd_ramped = [0.0, 0.0, 0.0]
        # acceleration-limited command, as in training: one step per inference
        ramped = getattr(self, "_cmd_ramped", None) or [0.0, 0.0, 0.0]
        if linear_ramp is None:
            ramped[0] = vx
            ramped[1] = vy
        else:
            step_lin = linear_ramp * POLICY_PERIOD_S
            dvx = vx - ramped[0]
            ramped[0] += -step_lin if dvx < -step_lin else (step_lin if dvx > step_lin else dvx)
            dvy = vy - ramped[1]
            ramped[1] += -step_lin if dvy < -step_lin else (step_lin if dvy > step_lin else dvy)
        if POLICY_CMD_RAMP_YAW is None:
            ramped[2] = vtheta
        else:
            step_yaw = POLICY_CMD_RAMP_YAW * POLICY_PERIOD_S
            dw = vtheta - ramped[2]
            ramped[2] += -step_yaw if dw < -step_yaw else (step_yaw if dw > step_yaw else dw)
        self._cmd_ramped = ramped
        input_obs.extend(ramped)
        return input_obs

    def _wg_reset(self) -> None:
        self.getting_up = False      # walk + get-up: command input held at 0 until upright for WALK_GETUP_HOLD_S
        self._wg_up_steps = 0
        self.getup_count = getattr(self, "getup_count", 0)

    def _wg_update(self, obs: Observation) -> None:
        """Walking <-> getting-up switch, as in training but with leg angles in place of the trunk height."""
        g = obs.robot_state.projected_gravity
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, -g[Z_AXIS]))))
        w = sensor_to_body_tuple(obs.robot_state.gyro)
        wxy = math.hypot(w[0], w[1])
        pos = obs.robot_state.motor_positions
        rel = lambda n: math.degrees(pos[n] - self._default_pose[n])
        knees = (rel("right_knee"), rel("left_knee"))
        legs_up = max(abs(knees[0]), abs(knees[1]), abs(rel("right_hip_pitch")), abs(rel("left_hip_pitch"))) < WALK_GETUP_UP_LEG_DEG
        if not self.getting_up:
            if tilt > min(26.0, max(15.0, 26.0 - 2.5 * wxy)) or min(knees) > WALK_GETUP_CROUCH_KNEE_DEG:
                self.getting_up = True
                self.getup_count += 1
                self._wg_up_steps = 0
            return
        upright = tilt < WALK_GETUP_UP_TILT_DEG and wxy < WALK_GETUP_UP_RATE and legs_up
        self._wg_up_steps = self._wg_up_steps + 1 if upright else 0
        if self._wg_up_steps >= max(1, int(round(WALK_GETUP_HOLD_S / POLICY_PERIOD_S))):
            self.getting_up = False

    def on_stop(self, obs: Observation, command: MotorCommand) -> None:
        """Restore the neutral profile without clearing the policy's action history."""
        if self._controller is not None:
            ids = list(MOTOR_TO_ID.values())
            self._controller.sync_write_kp(ids, [GAIN_PROFILE_DEFAULT] * len(ids))
        self.state = MoveState.INACTIVE
