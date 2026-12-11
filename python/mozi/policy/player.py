"""Per-run playback state: start-pose approach, observation assembly and action commit.

``prepare`` builds the observation without mutating state, so the runtime can run
inference outside its lock and discard the result; only ``commit`` advances the
reference clock, action memory, local yaw estimate and history (transactional,
like the demo pipeline).
"""

from __future__ import annotations

import math

import numpy as np

from mozi.constants import MOTOR_TO_ID
from mozi.policy.spec import POLICY_DT_MAX_S

# Measured positions of spec.unwrap_idx joints above this are shifted down by one turn.
UNWRAP_THRESHOLD_RAD = math.pi / 2
FULL_TURN_RAD = 2.0 * math.pi
from mozi.policy.orientation import (
    propagate_yaw_so3,
    propagate_yaw_so3_scalars,
    relative_ori_rot6d,
    relative_ori_rot6d_from_mats,
    trunk_mat_from_gravity_and_yaw,
    trunk_mat_scalars,
)

APPROACH, SETTLE, RUNNING, FINISHED = "approach", "settle", "running", "finished"

_OP_FALLBACK = 0
_OP_GRAVITY = 1
_OP_GYRO = 2
_OP_JOINT_POS = 3
_OP_JOINT_VEL_ENC = 4
_OP_JOINT_VEL_SERVO = 5
_OP_LAST_ACTION = 6
_OP_REF_JW_STATIC = 7
_OP_REF_ANCHOR_STATIC = 8
_OP_VELOCITY_COMMAND = 9


class _PendingState:
    """Transactional state prepared outside the lock and committed on accept."""

    __slots__ = ("obs_row", "est_yaw", "gait_phase_step")

    def __init__(self, obs_row: np.ndarray, est_yaw: float | None, gait_phase_step: int = 0):
        self.obs_row = obs_row
        self.est_yaw = est_yaw
        self.gait_phase_step = gait_phase_step


class PolicyPlayer:
    """Track one playback session and commit only accepted policy results."""

    def __init__(self, bundle, initial_positions: dict, rest_pose: dict, now: float):
        """Capture initial posture, policy targets and empty action history."""
        self.bundle = bundle
        self.spec = bundle.spec
        self.started_at = now
        self.initial = dict(initial_positions)
        # Joints the policy does not drive (e.g. the head) hold their rest pose.
        self.start_targets = dict(rest_pose)
        if self.spec.start_pose == "current":
            # Instant start (get-up from any pose, even disarmed): hold where the robot is, head included.
            self.start_targets.update({name: float(self.initial[name]) for name in self.start_targets
                                       if name in self.initial})
        else:
            start = bundle.start_pose()
            if self.spec.action_low is not None:
                # A home beyond the action limits (handstand reference at the encoder end) ramps to the limit.
                start = np.clip(start, self.spec.action_low, self.spec.action_high)
            self.start_targets.update(zip(self.spec.joints, start.tolist()))
        self.targets = dict(self.start_targets)
        self.step = 0
        self.inference_count = 0
        self._n_joints = len(self.spec.joints)
        self._joints = tuple(self.spec.joints)
        self._obs_joints = tuple(self.spec.obs_joints) if self.spec.obs_joints else self._joints
        self._obs_home = self.spec.obs_home if self.spec.obs_home is not None else self.spec.home
        self._home_t = tuple(float(v) for v in self.spec.home)
        self._obs_home_t = tuple(float(v) for v in self._obs_home)
        self._scale_t = tuple(float(v) for v in self.spec.action_scale)
        self._low_t = tuple(float(v) for v in self.spec.action_low) if self.spec.action_low is not None else None
        self._high_t = tuple(float(v) for v in self.spec.action_high) if self.spec.action_high is not None else None
        self.last_action = np.zeros(self._n_joints, dtype=np.float32)
        self._hist_row: np.ndarray | None = None
        self._legacy_history: dict | None = None
        self._gait_phase_step: int = 0
        self._has_gated_phase = any(
            term.name == "gait_phase" and float(term.params.get("active_threshold", 0.0)) > 0.0
            for term in self.spec.terms
        )
        self._tracks_yaw = any(term.name == "ref_anchor_ori_b" for term in self.spec.terms)
        self._heading_free_anchor = any(
            term.name == "ref_anchor_ori_b" and term.params.get("yaw_align", "none") == "current"
            for term in self.spec.terms
        )
        self.est_yaw: float | None = None
        self.loop_yaw_offset: float = 0.0
        # Precomputed layout for zero-concatenation observation assembly.
        motor_names = list(MOTOR_TO_ID)
        self._bridge_perm = tuple(motor_names.index(name) for name in self.spec.joints)
        self._bridge_perm_arr = np.array(self._bridge_perm, dtype=np.intp)
        self._perm_home = tuple(zip(self._bridge_perm, self._home_t))
        self._obs_bridge_perm = tuple(motor_names.index(name) for name in self._obs_joints)
        self._obs_bridge_perm_arr = np.array(self._obs_bridge_perm, dtype=np.intp)
        self._obs_perm_home = tuple(zip(self._obs_bridge_perm, self._obs_home_t))
        self._k6 = np.zeros((6, 6), dtype=np.float32)
        self._k6_flat = self._k6.reshape(-1)
        self._needs_pos = any(t.name == "joint_pos" for t in self.spec.terms)
        self._needs_servo_vel = any(
            t.name == "joint_vel" and t.params.get("source", "servo") != "encoder_fd"
            for t in self.spec.terms
        )
        self._needs_enc_vel = any(
            t.name == "joint_vel" and t.params.get("source", "servo") == "encoder_fd"
            for t in self.spec.terms
        )
        self._obs_buf = np.empty((1, self.spec.observation_dim), dtype=np.float32)
        self._all_joints_driven = set(self._joints) == set(self.start_targets)
        self._term_layout = []
        fast_terms = []
        ref = self.bundle.reference
        offset = 0
        for index, term in enumerate(self.spec.terms):
            size = term.width * term.history
            has_scale = not bool(np.all(term.scale == 1.0))
            scale_f32 = np.asarray(term.scale, dtype=np.float32) if has_scale else None
            lo, hi = offset, offset + size
            dst_lo = hi - term.width
            self._term_layout.append((index, term, lo, hi, term.width, term.history, scale_f32))
            op = _OP_FALLBACK
            arg1 = term
            arg2 = scale_f32
            tname = term.name
            if scale_f32 is None:
                if tname == "gravity":
                    op = _OP_GRAVITY
                elif tname == "gyro":
                    op = _OP_GYRO
                    arg1 = f"gyro_{term.params['frame']}"
                elif tname == "joint_pos" and not self.spec.unwrap_idx:
                    op = _OP_JOINT_POS
                elif tname == "joint_vel":
                    op = _OP_JOINT_VEL_ENC if term.params.get("source", "servo") == "encoder_fd" else _OP_JOINT_VEL_SERVO
                elif tname == "last_action":
                    op = _OP_LAST_ACTION
                elif tname == "velocity_command":
                    op = _OP_VELOCITY_COMMAND
                elif (tname == "ref_joint_window" and not self.spec.cyclic
                      and ref is not None and hasattr(ref, "static_windows")):
                    jw, _ = ref.static_windows(term.params["frames"], term.params["stride"])
                    op = _OP_REF_JW_STATIC
                    arg1 = jw
                elif (tname == "ref_anchor_ori_b" and not self.spec.cyclic
                      and ref is not None and hasattr(ref, "static_windows")
                      and getattr(ref, "anchor_rot6d_f32", None) is not None):
                    _, aw = ref.static_windows(term.params["frames"], term.params["stride"])
                    op = _OP_REF_ANCHOR_STATIC
                    arg1 = aw
                    arg2 = term.params.get("yaw_align", "none") == "current"
            fast_terms.append((op, lo, dst_lo, hi, term.width, term.history, arg1, arg2))
            offset += size
        self._fast_terms = tuple(fast_terms)

    @property
    def history(self) -> dict:
        """Lazily materialize per-term history dict on demand; empty before first commit."""
        if self._legacy_history is not None:
            return self._legacy_history
        if self._hist_row is None:
            return {}
        row = self._hist_row
        return {
            index: row[lo:hi].reshape(hist, width).copy()
            for index, _term, lo, hi, width, hist, _scale in self._term_layout
        }

    @history.setter
    def history(self, value: dict) -> None:
        if not value:
            self._hist_row = None
            self._legacy_history = None
        else:
            self._hist_row = None
            self._legacy_history = value

    # --- timeline -------------------------------------------------------------------
    def stage(self, now):
        """Determine approach, settle, running or finished from the timeline."""
        elapsed = now - self.started_at
        if elapsed < self.spec.ramp_s:
            return APPROACH
        if elapsed < self.spec.ramp_s + self.spec.settle_s:
            return SETTLE
        end = self.bundle.end_steps
        return FINISHED if end is not None and self.step >= end else RUNNING

    def ramp_targets(self, now):
        """Linear approach from measured positions to the start pose, then hold it."""
        progress = min(max((now - self.started_at) / self.spec.ramp_s, 0.0), 1.0)
        return {name: self.initial[name] + progress * (target - self.initial[name])
                for name, target in self.start_targets.items()}

    def sync_clock(self, now):
        """Time-clocked references: move the reference to the frame of the elapsed run time (never backwards)."""
        if self.spec.reference_clock != "time":
            return
        run = now - self.started_at - self.spec.ramp_s - self.spec.settle_s
        if run >= 0:
            self.step = max(self.step, int(run / self.spec.dt))

    def reference_index(self):
        """Return the current reference frame, or None without a reference."""
        if self.bundle.reference is None:
            return None
        if self.spec.cyclic:
            return max(int(self.step), 0) % self.bundle.reference.frames
        return self.bundle.reference.index(self.step)

    def progress(self, now):
        """Build a read-only playback progress summary."""
        end = self.bundle.end_steps
        reference = self.bundle.reference
        return {"policy": self.spec.name, "stage": self.stage(now), "step": self.step,
                "frame": self.reference_index(), "frames": reference.frames if reference else None,
                "end_steps": end, "progress": min(self.step / end, 1.0) if end else None,
                "elapsed_s": now - self.started_at, "policy_steps": self.inference_count}

    # --- observation ------------------------------------------------------------------
    def _term(self, term, sensors, root_mat=None, pos_arr=None, vel_arr=None, enc_vel_arr=None,
              scale_f32=None, win_cache=None, check_finite=False, phase_step=None):
        """Build and validate one scaled observation term in policy order."""
        spec = self.spec
        name = term.name
        if name == "gyro":
            value = sensors[f"gyro_{term.params['frame']}"]
        elif name == "gravity":
            value = sensors["gravity_body"]
        elif name == "joint_pos":
            if pos_arr is None:
                pos_arr = np.array([sensors["joint_pos"][j] for j in self._obs_joints], dtype=np.float32)
            if spec.unwrap_idx:
                pos_arr = pos_arr.copy()
                for i in spec.unwrap_idx:
                    if pos_arr[i] > UNWRAP_THRESHOLD_RAD:
                        pos_arr[i] -= FULL_TURN_RAD
            value = pos_arr - self._obs_home
        elif name == "joint_vel":
            if term.params.get("source", "servo") == "encoder_fd":
                if enc_vel_arr is not None:
                    value = enc_vel_arr
                elif "encoder_joint_vel" in sensors:
                    value = np.array([sensors["encoder_joint_vel"][j] for j in self._obs_joints], dtype=np.float32)
                elif vel_arr is not None:
                    value = vel_arr
                else:
                    value = np.array([sensors["joint_vel"][j] for j in self._obs_joints], dtype=np.float32)
            elif vel_arr is not None:
                value = vel_arr
            else:
                value = np.array([sensors["joint_vel"][j] for j in self._obs_joints], dtype=np.float32)
        elif name == "last_action":
            value = self.last_action
        elif name == "velocity_command":
            value = sensors.get("velocity_command", (0.0, 0.0, 0.0))
        elif name == "gait_phase":
            eff_step = self.step if phase_step is None else phase_step
            angle = FULL_TURN_RAD * eff_step * spec.dt / float(term.params["period_s"])
            pair = (math.sin(angle), math.cos(angle))
            value = pair if term.params["order"] == "sin_cos" else pair[::-1]
        elif name == "ref_joint_pos":
            ref = self.bundle.reference
            rel = getattr(ref, "positions_rel_home", None)
            idx0 = self.reference_index()
            value = rel[idx0] if rel is not None else (ref.positions[idx0] - spec.home)
        elif name == "ref_joint_vel":
            value = self.bundle.reference.velocities[self.reference_index()]
        elif name == "clip_phase":
            angle = 2 * math.pi * self.reference_index() / (self.bundle.reference.frames - 1)
            pair = (math.sin(angle), math.cos(angle))
            value = pair if term.params["order"] == "sin_cos" else pair[::-1]
        elif name == "ref_joint_window":
            ref = self.bundle.reference
            wkey = (term.params["frames"], term.params["stride"])
            cached = win_cache.get(wkey) if win_cache is not None else None
            if cached is None:
                cached = ref.window_indices(self.step, wkey[0], wkey[1], spec.cyclic, self.loop_yaw_offset)
                if win_cache is not None:
                    win_cache[wkey] = cached
            idx = cached[0]
            if hasattr(ref, "joint_pos_vel"):
                value = ref.joint_pos_vel[idx].reshape(-1)
            else:
                value = np.concatenate((ref.positions[idx], ref.velocities[idx]), axis=-1).reshape(-1)
        elif name == "ref_anchor_ori_b":
            ref = self.bundle.reference
            wkey = (term.params["frames"], term.params["stride"])
            cached = win_cache.get(wkey) if win_cache is not None else None
            if cached is None:
                cached = ref.window_indices(self.step, wkey[0], wkey[1], spec.cyclic, self.loop_yaw_offset)
                if win_cache is not None:
                    win_cache[wkey] = cached
            idx, yaw_shifts = cached
            eff_shifts = yaw_shifts
            if term.params.get("yaw_align", "none") == "current":
                yaw_r = math.atan2(float(root_mat[1, 0]), float(root_mat[0, 0]))
                if getattr(ref, "anchor_yaws", None) is not None:
                    yaw_0 = float(ref.anchor_yaws[idx[0]])
                else:
                    from mozi.policy.orientation import yaw_from_quat
                    yaw_0 = yaw_from_quat(ref.anchor_quats[idx[0]])
                if yaw_shifts is not None:
                    yaw_0 += float(yaw_shifts[0])
                    eff_shifts = np.asarray(yaw_shifts, dtype=np.float64) + (yaw_r - yaw_0)
                else:
                    eff_shifts = yaw_r - yaw_0
            if getattr(ref, "anchor_rot6d_f32", None) is not None and (eff_shifts is None or isinstance(eff_shifts, (int, float))):
                if isinstance(root_mat, tuple):
                    r00, r01, r02, r10, r11, r12, r20, r21, r22 = root_mat
                    rt00, rt01, rt02 = r00, r10, r20
                    rt10, rt11, rt12 = r01, r11, r21
                    rt20, rt21, rt22 = r02, r12, r22
                else:
                    rt = np.asarray(root_mat, dtype=np.float64).T
                    rt00, rt01, rt02 = float(rt[0, 0]), float(rt[0, 1]), float(rt[0, 2])
                    rt10, rt11, rt12 = float(rt[1, 0]), float(rt[1, 1]), float(rt[1, 2])
                    rt20, rt21, rt22 = float(rt[2, 0]), float(rt[2, 1]), float(rt[2, 2])
                if eff_shifts is not None:
                    c = math.cos(eff_shifts)
                    s = math.sin(eff_shifts)
                    m00, m10, m20 = c * rt00 + s * rt01, c * rt10 + s * rt11, c * rt20 + s * rt21
                    m01, m11, m21 = -s * rt00 + c * rt01, -s * rt10 + c * rt11, -s * rt20 + c * rt21
                    m02, m12, m22 = rt02, rt12, rt22
                else:
                    m00, m01, m02 = rt00, rt01, rt02
                    m10, m11, m12 = rt10, rt11, rt12
                    m20, m21, m22 = rt20, rt21, rt22
                kf = self._k6_flat
                kf[0] = kf[7] = m00; kf[2] = kf[9] = m10; kf[4] = kf[11] = m20
                kf[12] = kf[19] = m01; kf[14] = kf[21] = m11; kf[16] = kf[23] = m21
                kf[24] = kf[31] = m02; kf[26] = kf[33] = m12; kf[28] = kf[35] = m22
                value = (ref.anchor_rot6d_f32[idx] @ self._k6).reshape(-1)
            elif getattr(ref, "anchor_mats_2col", None) is not None:
                value = relative_ori_rot6d_from_mats(root_mat, ref.anchor_mats_2col[idx], eff_shifts)
            else:
                if isinstance(eff_shifts, (int, float)):
                    eff_shifts = np.full(len(idx), eff_shifts, dtype=np.float64)
                value = relative_ori_rot6d(root_mat, ref.anchor_quats[idx], eff_shifts)
        else:  # parse_spec rejects unknown terms; this guards future edits.
            raise ValueError(f"Unsupported term {name}")
        if type(value) is not np.ndarray or value.dtype != np.float32:
            value = np.asarray(value, dtype=np.float32)
        if value.shape != (term.width,) or (check_finite and not np.isfinite(value).all()):
            raise ValueError(f"Observation term {name} is invalid")
        return value * scale_f32 if scale_f32 is not None else value

    def prepare(self, sensors):
        """Return ([1, D] float32 observation, pending state, step) without committing."""
        root_mat = None
        rm_scalars = None
        next_yaw = None
        if self._tracks_yaw:
            if sensors.get("root_mat") is not None:
                root_mat = np.asarray(sensors["root_mat"], dtype=np.float64)
                if root_mat.shape != (3, 3) or not np.isfinite(root_mat).all():
                    raise ValueError("root_mat must be a finite 3x3 matrix")
            else:
                yaw = 0.0 if self._heading_free_anchor else (
                    self.est_yaw if self.est_yaw is not None else self.bundle.reference.initial_anchor_yaw
                )
                rm_scalars = trunk_mat_scalars(sensors["gravity_body"], yaw)
            if not self._heading_free_anchor:
                step_dt = float(sensors.get("dt", self.spec.dt))
                if not math.isfinite(step_dt) or not 0.0 <= step_dt <= POLICY_DT_MAX_S:
                    raise ValueError(f"Sensor dt must be finite and in [0, {POLICY_DT_MAX_S}] seconds")
                next_yaw = (
                    propagate_yaw_so3_scalars(rm_scalars, sensors["gyro_body"], step_dt)
                    if rm_scalars is not None
                    else propagate_yaw_so3(root_mat, sensors["gyro_body"], step_dt)
                )

        spec = self.spec
        obs_flat = self._obs_buf[0]
        hist_row = self._hist_row
        legacy_hist = self._legacy_history
        pos_tuple = sensors.get("positions_tuple")
        vel_tuple = sensors.get("velocities_tuple")
        enc_vel_tuple = sensors.get("encoder_velocities_tuple")

        next_phase_step = self._gait_phase_step
        if self._has_gated_phase:
            vc = sensors.get("velocity_command", (0.0, 0.0, 0.0))
            mag = (abs(float(vc[0])) + abs(float(vc[1])) + abs(float(vc[2]))) / 3.0
            thr = max(float(t.params.get("active_threshold", 0.0)) for t in self.spec.terms if t.name == "gait_phase")
            next_phase_step = (self._gait_phase_step + 1) if mag > thr else 0

        # Ultra-low-overhead fast path for real-time Runtime tuple sensors (avoids per-term NumPy C-dispatch).
        if pos_tuple is not None and vel_tuple is not None and legacy_hist is None:
            ref = self.bundle.reference
            step_idx = min(max(int(self.step), 0), ref.frames - 1) if ref is not None else 0
            perm_home = self._obs_perm_home
            bridge_perm = self._obs_bridge_perm
            for op, lo, dst_lo, hi, width, hist, arg1, arg2 in self._fast_terms:
                if hist > 1 and hist_row is not None:
                    obs_flat[lo:dst_lo] = hist_row[lo + width:hi]
                if op == _OP_GRAVITY:
                    g = sensors["gravity_body"]
                    if len(g) != 3:
                        raise ValueError("Observation term gravity is invalid")
                    obs_flat[dst_lo:hi] = g
                elif op == _OP_GYRO:
                    gy = sensors[arg1]
                    if len(gy) != 3:
                        raise ValueError("Observation term gyro is invalid")
                    obs_flat[dst_lo:hi] = gy
                elif op == _OP_JOINT_POS:
                    obs_flat[dst_lo:hi] = [pos_tuple[p] - h for p, h in perm_home]
                elif op == _OP_JOINT_VEL_ENC:
                    src_t = enc_vel_tuple if enc_vel_tuple is not None else vel_tuple
                    obs_flat[dst_lo:hi] = [src_t[p] for p in bridge_perm]
                elif op == _OP_JOINT_VEL_SERVO:
                    obs_flat[dst_lo:hi] = [vel_tuple[p] for p in bridge_perm]
                elif op == _OP_LAST_ACTION:
                    obs_flat[dst_lo:hi] = self.last_action
                elif op == _OP_VELOCITY_COMMAND:
                    vc = sensors.get("velocity_command", (0.0, 0.0, 0.0))
                    if len(vc) != 3:
                        raise ValueError("Observation term velocity_command is invalid")
                    obs_flat[dst_lo:hi] = vc
                elif op == _OP_REF_JW_STATIC:
                    obs_flat[dst_lo:hi] = arg1[step_idx]
                elif op == _OP_REF_ANCHOR_STATIC:
                    if rm_scalars is not None:
                        r00, r01, r02, r10, r11, r12, r20, r21, r22 = rm_scalars
                    else:
                        r00, r01, r02 = float(root_mat[0, 0]), float(root_mat[0, 1]), float(root_mat[0, 2])
                        r10, r11, r12 = float(root_mat[1, 0]), float(root_mat[1, 1]), float(root_mat[1, 2])
                        r20, r21, r22 = float(root_mat[2, 0]), float(root_mat[2, 1]), float(root_mat[2, 2])
                    rt00, rt01, rt02 = r00, r10, r20
                    rt10, rt11, rt12 = r01, r11, r21
                    rt20, rt21, rt22 = r02, r12, r22
                    if arg2:
                        yaw_r = 0.0 if (r10 == 0.0 and r00 > 0.0) else math.atan2(r10, r00)
                        dy = yaw_r - float(ref.anchor_yaws[step_idx])
                        c, s = math.cos(dy), math.sin(dy)
                        m00, m10, m20 = c * rt00 + s * rt01, c * rt10 + s * rt11, c * rt20 + s * rt21
                        m01, m11, m21 = -s * rt00 + c * rt01, -s * rt10 + c * rt11, -s * rt20 + c * rt21
                        m02, m12, m22 = rt02, rt12, rt22
                    else:
                        m00, m01, m02 = rt00, rt01, rt02
                        m10, m11, m12 = rt10, rt11, rt12
                        m20, m21, m22 = rt20, rt21, rt22
                    kf = self._k6_flat
                    kf[0] = kf[7] = m00; kf[2] = kf[9] = m10; kf[4] = kf[11] = m20
                    kf[12] = kf[19] = m01; kf[14] = kf[21] = m11; kf[16] = kf[23] = m21
                    kf[24] = kf[31] = m02; kf[26] = kf[33] = m12; kf[28] = kf[35] = m22
                    np.matmul(arg1[step_idx], self._k6, out=obs_flat[dst_lo:hi].reshape(-1, 6))
                else:
                    rm_arg = root_mat if root_mat is not None else (
                        np.array([rm_scalars[0:3], rm_scalars[3:6], rm_scalars[6:9]], dtype=np.float64)
                        if rm_scalars is not None else None
                    )
                    pos_arr = np.asarray(pos_tuple, dtype=np.float32)[self._obs_bridge_perm_arr]
                    vel_arr = np.asarray(vel_tuple, dtype=np.float32)[self._obs_bridge_perm_arr]
                    enc_arr = np.asarray(enc_vel_tuple, dtype=np.float32)[self._obs_bridge_perm_arr] if enc_vel_tuple is not None else None
                    obs_flat[dst_lo:hi] = self._term(
                        arg1, sensors, root_mat=rm_arg, pos_arr=pos_arr, vel_arr=vel_arr,
                        enc_vel_arr=enc_arr, scale_f32=arg2,
                        phase_step=next_phase_step if self._has_gated_phase else None,
                    )
                if hist > 1 and hist_row is None:
                    obs_flat[lo:hi].reshape(hist, width)[:] = obs_flat[dst_lo:hi]
            s_tot = float(obs_flat.sum())
            if not math.isfinite(s_tot) and not np.isfinite(obs_flat).all():
                rm_arg = root_mat if root_mat is not None else (
                    np.array([rm_scalars[0:3], rm_scalars[3:6], rm_scalars[6:9]], dtype=np.float64)
                    if rm_scalars is not None else None
                )
                for _index, term, _lo, _hi, _width, _hist, scale_f32 in self._term_layout:
                    self._term(term, sensors, root_mat=rm_arg, scale_f32=scale_f32, check_finite=True,
                               phase_step=next_phase_step if self._has_gated_phase else None)
                raise ValueError("Observation contains non-finite values")
            obs_out = self._obs_buf.copy()
            return obs_out, _PendingState(obs_out[0], next_yaw, next_phase_step), self.step

        if root_mat is None and rm_scalars is not None:
            root_mat = np.array([rm_scalars[0:3], rm_scalars[3:6], rm_scalars[6:9]], dtype=np.float64)

        perm = self._obs_bridge_perm_arr
        pos_arr = np.asarray(pos_tuple, dtype=np.float32)[perm] if (pos_tuple is not None and self._needs_pos) else None
        vel_arr = (np.asarray(vel_tuple, dtype=np.float32)[perm]
                   if (vel_tuple is not None and (self._needs_servo_vel or (self._needs_enc_vel and enc_vel_tuple is None))) else None)
        enc_vel_arr = np.asarray(enc_vel_tuple, dtype=np.float32)[perm] if (enc_vel_tuple is not None and self._needs_enc_vel) else None

        win_cache = {}
        for index, term, lo, hi, width, hist, scale_f32 in self._term_layout:
            value = self._term(
                term, sensors, root_mat=root_mat, pos_arr=pos_arr, vel_arr=vel_arr,
                enc_vel_arr=enc_vel_arr, scale_f32=scale_f32, win_cache=win_cache,
                phase_step=next_phase_step if self._has_gated_phase else None,
            )
            if hist == 1:
                obs_flat[lo:hi] = value
            elif hist_row is not None:
                obs_flat[lo:hi - width] = hist_row[lo + width:hi]
                obs_flat[hi - width:hi] = value
            elif legacy_hist is not None and index in legacy_hist:
                prev = legacy_hist[index]
                obs_flat[lo:hi - width] = prev[1:].reshape(-1)
                obs_flat[hi - width:hi] = value
            else:
                obs_flat[lo:hi].reshape(hist, width)[:] = value
        s = float(obs_flat.sum())
        if not math.isfinite(s) and not np.isfinite(obs_flat).all():
            for _index, term, _lo, _hi, _width, _hist, scale_f32 in self._term_layout:
                self._term(
                    term, sensors, root_mat=root_mat, pos_arr=pos_arr, vel_arr=vel_arr,
                    enc_vel_arr=enc_vel_arr, scale_f32=scale_f32, win_cache=win_cache, check_finite=True,
                    phase_step=next_phase_step if self._has_gated_phase else None,
                )
            raise ValueError("Observation contains non-finite values")
        if obs_flat.shape != (self.spec.observation_dim,):
            raise ValueError("Observation width differs from the description")
        obs_out = self._obs_buf.copy()
        return obs_out, _PendingState(obs_out[0], next_yaw, next_phase_step), self.step

    # --- action -------------------------------------------------------------------------
    def infer(self, inputs):
        """Run the shared actor on this control tick's observation."""
        return self.bundle.infer(inputs)[0]

    def action_targets(self, action):
        """Map one raw actor output to policy-ordered joint targets (pure function)."""
        spec = self.spec
        raw = action if (type(action) is np.ndarray and action.dtype == np.float32) else np.asarray(action, dtype=np.float32)
        if raw.shape != (self._n_joints,) or (not math.isfinite(float(raw.sum())) and not np.isfinite(raw).all()):
            raise ValueError("Policy action must be finite and joint-sized")
        clipped = raw if spec.action_clip is None else np.clip(raw, -spec.action_clip, spec.action_clip)
        base = (self.bundle.reference.positions[self.reference_index()]
                if spec.action_type == "reference_residual" else spec.home)
        target = base + spec.action_scale * clipped
        if spec.action_low is not None:
            target = np.clip(target, spec.action_low, spec.action_high)
        return raw, clipped, target

    def commit(self, action, pending, step):
        """Advance one policy step; reject results prepared for a different step."""
        time_clock = self.spec.reference_clock == "time"
        # A time-clocked reference may have moved on while the actor ran; the targets use the current frame.
        if step != self.step and not (time_clock and step < self.step):
            raise ValueError("Policy result belongs to a different playback step")
        spec = self.spec
        if type(action) is np.ndarray and action.dtype == np.float32 and action.shape == (self._n_joints,):
            raw_list = action.tolist()
            if math.isfinite(sum(raw_list)):
                clip_lim = spec.action_clip
                clipped_list = (
                    [-clip_lim if r < -clip_lim else (clip_lim if r > clip_lim else r) for r in raw_list]
                    if clip_lim is not None else raw_list
                )
                base_t = (self.bundle.reference.positions[self.reference_index()].tolist()
                          if spec.action_type == "reference_residual" else self._home_t)
                sc_t = self._scale_t
                lo_t, hi_t = self._low_t, self._high_t
                if lo_t is not None:
                    target_list = [
                        lo if (b + s * c) < lo else (hi if (b + s * c) > hi else (b + s * c))
                        for b, s, c, lo, hi in zip(base_t, sc_t, clipped_list, lo_t, hi_t)
                    ]
                else:
                    target_list = [b + s * c for b, s, c in zip(base_t, sc_t, clipped_list)]
                if spec.last_action == "clipped" and clip_lim is not None:
                    self.last_action = np.array(clipped_list, dtype=np.float32)
                else:
                    self.last_action = action.copy()
                if isinstance(pending, _PendingState):
                    self._hist_row = pending.obs_row
                    self._legacy_history = None
                    pending_yaw = pending.est_yaw
                    self._gait_phase_step = pending.gait_phase_step
                else:
                    self._hist_row = None
                    self._legacy_history = pending
                    pending_yaw = None
                if self._tracks_yaw:
                    self.est_yaw = pending_yaw
                if not time_clock:
                    if (spec.cyclic and spec.end == "run_until_stopped"
                            and self.bundle.reference is not None and self.step >= self.bundle.reference.frames - 1):
                        self.step = 0
                        self.loop_yaw_offset += self.bundle.reference.clip_yaw_delta
                    else:
                        self.step += 1
                self.inference_count += 1
                if self._all_joints_driven:
                    targets = dict(zip(self._joints, target_list))
                else:
                    targets = self.start_targets.copy()
                    targets.update(zip(self._joints, target_list))
                self.targets = targets
                return targets.copy()

        raw, clipped, target = self.action_targets(action)
        self.last_action = (clipped if self.spec.last_action == "clipped" else raw).copy()
        if isinstance(pending, _PendingState):
            self._hist_row = pending.obs_row
            self._legacy_history = None
            pending_yaw = pending.est_yaw
            self._gait_phase_step = pending.gait_phase_step
        else:
            self._hist_row = None
            self._legacy_history = pending
            pending_yaw = None
        if self._tracks_yaw:
            self.est_yaw = pending_yaw
        if not time_clock:
            if (self.spec.cyclic and self.spec.end == "run_until_stopped"
                    and self.bundle.reference is not None and self.step >= self.bundle.reference.frames - 1):
                self.step = 0
                self.loop_yaw_offset += self.bundle.reference.clip_yaw_delta
            else:
                self.step += 1
        self.inference_count += 1
        targets = dict(self.start_targets)
        for j, v in zip(self._joints, target.tolist()):
            targets[j] = v
        self.targets = targets
        return dict(targets)
