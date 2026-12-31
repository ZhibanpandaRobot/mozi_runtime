"""50 Hz policy state machine, feedback admission and exclusive service mode."""

from array import array
from collections import deque
import copy
from dataclasses import dataclass
import gc
import json
import math
import numpy as np
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import threading
import time
import traceback

from mozi.constants import (
    MOTOR_TO_ID, LEG_JOINTS, NEUTRAL_POSE, OBSERVATION_DOF_ORDER, GAIN_PROFILE_DEFAULT, GAIN_PROFILE_WALK,
    POLICY_PERIOD_S, POLICY_FALLBACK_PERIOD_S, RT_THREAD_NAME_PERIOD_S, POLICY_APPLY_DELAY_S, POLICY_TARGET_MARGIN_RAD, POLICY_TRIGGER_MIN_US, FEEDBACK_TIMEOUT_S, IMU_TIMEOUT_S, IMU_FUTURE_TOLERANCE_S, PLAY_FALL_ABORT_S, AUTO_POLICY_RAM_GAINS, GYRO_DRIFT_WARN_RAD_S, GYRO_DRIFT_STATIONARY_S, BATTERY_LOW_WARN_V, SERVO_TEMP_WARN_C, CALIBRATION_HEARTBEAT_TIMEOUT_S,
    CALIBRATION_RELEASED_TIMEOUT_S,
    SERVICE_REPLY_TIMEOUT_S, VERIFIED_WRITE_REPLY_TIMEOUT_S, COMMAND_TIMEOUT_S, NEUTRAL_RAMP_S, UINT32_MASK, UINT32_HALF_RANGE,
    MICROSECONDS_PER_SECOND, MILLISECONDS_PER_SECOND, IMU_GAP_US, IMU_FROM_STATE,
    TRANSLATION_EPSILON,
    NORMALIZED_COMMAND_LIMIT, VELOCITY_AXES, IMU_MODEL,
    FALL_GRAVITY_Z_THRESHOLD, Z_AXIS, STANDARD_GRAVITY_MS2, IMU_FUSION_METHOD,
    MOTOR_SIGN, IMU_MOUNT_QUAT, IMU_GRAVITY_TAU_S, IMU_GYRO_ALPHA,
    POLICY_GYRO_FRAME, POLICY_GYRO_FILTER, POLICY_GYRO_SCALE,
    JOINT_TEST, JOINT_TEST_RAMP_S, JOINT_TEST_HOLD_S, JOINT_TEST_MAX_RAD, SERVO_LIVE_KP, POLICY_IMU_OVERRIDE, IMU_CHIP_LPF_CTRL5,
    SERVO_GAIN_KP_RANGE, SERVO_GAIN_KD_RANGE, SERVO_MAX_DEVICE_ID, SERVO_GAIN_WRITE_MIN_INTERVAL_S, SERVO_GAIN_WRITE_LIMIT_PER_JOINT,
    POLICY_TARGET_LIMITS, JOINT_ZERO_OFFSET_RAD, MOTOR_SIGN_LOCKED, HOST_MOTOR_SIGN_OVERRIDE,
)
from mozi import motor_signs
from mozi.imu import Fusion, imu_quat_to_body, sensor_to_body, sensor_to_body_tuple
from mozi.health import health_blockers
from mozi.gyro_calibration import GyroCalibration
from mozi.accel_calibration import AccelCalibration
from mozi.inputs import UserInput, scale_velocity
from mozi.moves.move import MotorCommand, MoveState
from mozi import constants as _constants
from mozi.moves.walk import WalkMove
from mozi.observer import Observation, RobotState
from mozi.policy.bundle import default_policy_root, load_policies
from mozi.policy.player import PolicyPlayer, APPROACH, SETTLE, FINISHED
from mozi.policy.spec import MIN_GRAVITY_Z_OFF
from mozi import rt_threads, wire
from mozi.diagnostics import Diagnostics, SUMMARY_PERIOD_S, COMMAND_HISTORY_SIZE, MCU_FAULT_HISTORY_SIZE

# Reading /proc/thread-self/schedstat is file I/O that releases the GIL, which inflated the very
# stalls it measured (decode p50 0.15 -> 0.42 ms, feedback age p50 1.0 -> 2.3 ms).  Those captures showed run-queue
# wait ~0, so latency probes record wall + thread CPU only; MOZI_PROBE_SCHEDSTAT=1 restores the split.
_PROBE_SCHEDSTAT = os.environ.get("MOZI_PROBE_SCHEDSTAT") == "1"


def _probe_schedstat():
    """Run-queue split for latency probes, or None (default: no GIL-releasing file read on the hot path)."""
    return rt_threads.thread_schedstat() if _PROBE_SCHEDSTAT else None
from mozi.capture import CAPTURE_DEFAULT_SECONDS


def join_status_json(dynamic_dict, static_json):
    """/api/status body: the dynamic fields plus the pre-serialized static fragment (None: motion view)."""
    dyn_json = json.dumps(dynamic_dict, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return f"{dyn_json[:-1]},{static_json}}}" if static_json is not None else dyn_json


def _instant_start(bundle):
    """Bundles with lifecycle start_pose "current" (get-up) may start straight from disarmed, without the neutral ramp."""
    return bundle is not None and getattr(bundle.spec, "start_pose", None) == "current"


def imu_state_lag_s(sample_us, imu_us):
    """Signed MCU-clock lag of a state packet's IMU sample (negative: IMU stamped after the state).

    uint32 wraparound-safe; a lead within IMU_FUTURE_TOLERANCE_S is clamped to zero.
    """
    delta = (sample_us - imu_us) & UINT32_MASK
    if delta >= UINT32_HALF_RANGE:
        delta -= UINT32_MASK + 1
    lag = delta / MICROSECONDS_PER_SECOND
    return 0.0 if -IMU_FUTURE_TOLERANCE_S <= lag < 0.0 else lag


# Modes in which a policy consumes the fused gravity estimate; the accelerometer calibration session (which
# resets the fusion on solve) is refused while one of them is active.
POLICY_MODES = ("walk", "play")
_MOTOR_NAMES = tuple(MOTOR_TO_ID)
_MOTOR_IDS = tuple(MOTOR_TO_ID.values())
_NON_WALK_JOINTS = tuple(name for name in _MOTOR_NAMES if name not in set(OBSERVATION_DOF_ORDER))
_COMMAND_FLOATS = struct.Struct(f"<{wire.COUNT}f")
_COMMAND_FLOAT_OFFSET = wire.COMMAND.size - _COMMAND_FLOATS.size
_ZERO_VELOCITY = dict.fromkeys(VELOCITY_AXES, 0.0)


def _to_float32_array(seq) -> array:
    """Pack a 1D sequence/ndarray into an untracked C float32 array (zero PyFloat boxing)."""
    if isinstance(seq, np.ndarray):
        arr = seq if (seq.dtype == np.float32 and seq.flags.c_contiguous) else np.ascontiguousarray(seq, dtype=np.float32)
        buf = array("f")
        buf.frombytes(memoryview(arr).cast("B"))
        return buf
    if isinstance(seq, array) and seq.typecode == "f":
        return array("f", seq)
    return array("f", seq)
_STATIC_TARGET_LIMITS = {k: list(v) for k, v in POLICY_TARGET_LIMITS.items()}
# Hold-from-disarmed admission: hard limits = POLICY_TARGET_LIMITS (soft table) widened by 5 deg each side;
# shoulder pitch uses the shoulder190 firmware range -190..+100 deg.  Measured angles may exceed them by HOLD_LIMIT_TOL.
_HOLD_HARD_EXTRA = math.radians(5.0)
HOLD_LIMITS_RAD = {k: (lo - _HOLD_HARD_EXTRA, hi + _HOLD_HARD_EXTRA) for k, (lo, hi) in POLICY_TARGET_LIMITS.items()}
for _sp in ("right_shoulder_pitch", "left_shoulder_pitch"):
    if _sp in HOLD_LIMITS_RAD:
        HOLD_LIMITS_RAD[_sp] = (math.radians(-190.0), math.radians(100.0))
HOLD_LIMIT_TOL = math.radians(3.0)
_STATIC_GAIN_LIMITS = {
    "kp": list(SERVO_GAIN_KP_RANGE),
    "kd": list(SERVO_GAIN_KD_RANGE),
    "write_interval_s": SERVO_GAIN_WRITE_MIN_INTERVAL_S,
    "writes_per_joint": SERVO_GAIN_WRITE_LIMIT_PER_JOINT,
}
_RX_QUEUE_MAX = 32
SENDER_IDLE_WAIT_S = 0.05  # Sender thread wake-up interval while idle, so a stop request is noticed promptly.
SENDER_JOIN_TIMEOUT_S = 1.0  # Bounded wait for the sender thread to flush a queued DISARM and exit.
# The latency-capture session token is the first 8 hex digits (32 bits, the MCU token width) of the capture id.
LATENCY_TOKEN_HEX_DIGITS = 8
HEX_BASE = 16


@dataclass(slots=True)
class _PolicyTick:
    """One sensor snapshot owned by the single control worker."""
    controller: WalkMove | PolicyPlayer
    sample: np.ndarray | dict
    generation: int
    source: dict
    policy: str
    command: MotorCommand | None = None


class Runtime:
    """Coordinate business modes, feedback, device services and the policy loop."""

    def __init__(self, bridge, clock=time.monotonic, walk=None, diagnostics=None, policies=None,
                 policy_errors=None, gyro_calibration_path=None, accel_calibration_path=None,
                 policy_root=None, motor_signs_path=None):
        """Initialize disarmed state and bounded histories before starting workers."""
        self.bridge = bridge
        self.clock = clock
        self.policy_root = Path(policy_root) if policy_root is not None else default_policy_root()
        self.diagnostics = diagnostics or Diagnostics(clock)
        self.capture = self.diagnostics.capture
        self.mcu_diagnostic = None
        self.mcu_diagnostic_at = None
        self.servo_diagnostic = None
        self.servo_diagnostic_at = None
        self.last_sent_mode = None
        self.inference_generation = None
        self.last_health = None
        self.last_summary_at = -float("inf")
        self.command_send_ms = 0.0
        self.last_send_started_at = None
        self.feedback_history = deque(maxlen=COMMAND_HISTORY_SIZE)
        self.lock = threading.RLock()
        # Dedicated lightweight receive queue so Bridge.dispatch_loop never blocks on self.lock.
        # Lock hierarchy: self.lock -> self._rx_lock (never reversed).
        self._rx_lock = threading.Lock()
        self._rx_queue = deque(maxlen=_RX_QUEUE_MAX)
        self._rx_last_seq = None
        self._rx_last_at = 0.0
        # Dedicated single-writer command transport outside self.lock.
        # Lock hierarchy: self.lock -> self._send_cond (never reversed); self._tx_lock is only acquired outside self.lock.
        self._tx_lock = threading.Lock()
        self._send_cond = threading.Condition()
        self._pending_disarm = None
        self._pending_cmd = None
        self._sender_active = False
        self._sender_stop = False
        self._sender_thread = None
        self._gc_paused = False
        self._cached_policy_bundles = None
        self._cached_policy_summaries = []
        self._cached_static_status_key = None
        self._cached_static_status_dict = {}
        self._cached_static_status_json = ""
        self._cached_static_status_version = (0, "")  # (counter, JSON fragment), replaced as one object
        self._current_wake_reason = "direct"
        # Latency-capture stall probes (policy thread only): (monotonic_s, thread_time_s, schedstat or None).
        self._tick_lock_probe = None
        self._snapshot_probe = None
        self._last_inferred_feedback_seq = None
        self.stop_event = threading.Event()
        self.tick_event = threading.Event()      # set by receive() once per policy period of MCU time
        self.latency_token = 0
        self.latency_status = {}
        self.trigger_host_at = None
        self.command_sample_us = None            # sample time used by the next timed target
        self.late_drops = 0                      # timed targets skipped by the MCU after their due time
        self.trigger_sample_us = None
        self.fusion = Fusion()
        self.gyro_calibration = GyroCalibration(gyro_calibration_path)
        self.accel_calibration = AccelCalibration(accel_calibration_path)
        self.uncorrected_gyro = [0.0, 0.0, 0.0]
        self.feedback = None
        # 100 Hz encoder position ring buffer for lag-free 20 ms finite-difference velocity (`source="encoder_fd"`).
        self._pos_history = deque(maxlen=8)
        self.encoder_velocities = (0.0,) * len(_MOTOR_NAMES)
        self.received_at = 0.0
        self.imu_received_at = 0.0
        self.mode = "disarmed"
        self.fault = ""
        self.runaway_needs_neutral = False   # set by the runaway guard; walk is refused until neutral is entered
        self.hold_from_disarmed = False      # hold entered straight from disarmed: walk needs neutral first
        self.fault_details = None
        self.fault_events = []
        self.command_history = deque(maxlen=COMMAND_HISTORY_SIZE)
        self.fault_command_history = []
        self.mcu_fault_contexts = deque(maxlen=MCU_FAULT_HISTORY_SIZE)
        self.policy_trace = None
        self.motion_generation = 0
        self.policy_inference_ms = 0.0
        self.sequence = 0
        self.sent_command_sequence = 0
        self.kp = GAIN_PROFILE_DEFAULT
        # Each motion run owns a player; velocity bundles use the walk controller.
        self.policies = dict(policies or {})
        self.policy_errors = dict(policy_errors or {})
        default_walk_bundle = self.policies.get("walk")
        if walk is None and getattr(default_walk_bundle, "role", None) == "velocity":
            self.default_walk = WalkMove(self, default_walk_bundle, builtin=True)
        else:
            self.default_walk = walk or WalkMove(self)
        self.moves = {"walk": self.default_walk}
        self.walk_policy = None
        self.player = None
        self._play_fall_since = None
        self._playback_stats = None
        self.last_playback = None
        self._live_gains_seq = 0
        self._live_gains_active = False
        # Per-robot joint directions (mozi/motor_signs.py).  The MCU keeps the build default until it receives this
        # table and refuses to arm without one; telemetry echoes what it applied.  _motor_signs_confirmed: None = no
        # telemetry yet (the MCU's HARDWARE_READY covers that), False = sent or changed but not yet echoed.
        self.motor_signs_path = motor_signs_path
        self.motor_sign_overrides, self.motor_signs_error = motor_signs.load(motor_signs_path)
        self.motor_signs = motor_signs.effective(self.motor_sign_overrides)
        self._motor_signs_seq = 0
        self._motor_signs_confirmed = None
        self._mcu_motor_signs = None  # (signs_set, negative mask) from the last telemetry.
        self.servo_missing_counts = [0] * len(_MOTOR_NAMES)
        self._servo_last_seen = [float("-inf")] * len(_MOTOR_NAMES)
        # Web "scan bus" result (scan_servos): every answering bus ID, refreshed only by a new scan or an ID write.
        self.servo_scan = None
        self._servo_scan_generation = None  # motion_generation the last scan started in (one calibration session).
        self.servo_voltages_v = [None] * len(_MOTOR_NAMES)
        self.servo_temps_c = [None] * len(_MOTOR_NAMES)
        self.servo_loads_pct = [0.0] * len(_MOTOR_NAMES)
        self.telemetry_at = None
        # Last goal the MCU wrote to the bus (rad, mechanical) from 1 Hz telemetry; zeros until the first report,
        # as the MCU's own echo starts.
        self.mcu_targets = [0.0] * len(_MOTOR_NAMES)
        self._gyro_still_since = None
        self._gyro_drift_ema = 0.0
        self.velocity = {"vx": 0.0, "vy": 0.0, "vtheta": 0.0}
        self.command_at = 0.0
        self.service_at = 0.0
        self.service_pending = None
        self.service_reply = None
        # Calibration entry marks: the last command sequence before it (an MCU echo newer than this has seen the
        # calibration commands, so its FAULT flag is not a leftover of the previous disarm) and the MCU fault count.
        self.calibrate_sequence = 0
        self.calibrate_fault_count = 0
        # Joint indices the MCU holds with torque in calibration mode, from acknowledged service replies.
        # The MCU releases every joint on any failed operation, exit, or lost heartbeat; this mirrors that.
        self.held_joints = set()
        # Last hardware-confirmed P/D per joint index (GAINS_READ/GAINS_WRITE replies), and gain-write
        # bookkeeping that bounds EEPROM writes per runtime start.
        self.servo_gains = {}
        self.gain_writes = {}
        self.active_moves = set()
        self.targets = dict(NEUTRAL_POSE)
        self.started_at = clock()
        self.ramp_at = 0.0
        self.ramp_initial = dict(NEUTRAL_POSE)
        # Joint direction test: at most one joint offset from neutral at a time (neutral mode only).
        self.joint_test_active = None
        self.joint_test_results = {}
        self.overruns = 0
        self.invalid_feedback = 0
        self.imu_gaps = 0
        self.imu_timestamp_anomalies = 0
        self.diagnostics.emit("runtime_ready", **self.diagnostics.identity,
                              feedback_timeout_s=FEEDBACK_TIMEOUT_S, imu_timeout_s=IMU_TIMEOUT_S,
                              policy_period_s=POLICY_PERIOD_S)

    def _velocity_bundle(self):
        return getattr(self.moves["walk"], "bundle", None) if self.mode == "walk" else None

    def _gyro_frame(self):
        if self.mode == "play" and self.player:
            for term in self.player.spec.terms:
                if term.name == "gyro":
                    return "body" if term.params["frame"] == "body" else POLICY_GYRO_FRAME
        return POLICY_GYRO_FRAME

    def _evidence(self):
        """Capture sequence/age/flag evidence under the runtime lock, without bus reads."""
        now, feedback = self.clock(), self.feedback
        mask = feedback.mask if feedback else 0
        gyro_frame = self._gyro_frame()
        return {
            "mode": self.mode, "motion_generation": self.motion_generation,
            "sent_command_sequence": self.sent_command_sequence,
            "feedback_sequence": feedback.sequence if feedback else None,
            "mcu_command_sequence": feedback.command_sequence if feedback else None,
            "mcu_sample_us": feedback.sample_us if feedback else None,
            "feedback_age_ms": (now - self.received_at) * MILLISECONDS_PER_SECOND if feedback else None,
            "imu_age_ms": ((now - self.imu_received_at) * MILLISECONDS_PER_SECOND
                           if self.fusion.previous_us is not None and self.imu_received_at else None),
            "imu_timestamp_anomalies": self.imu_timestamp_anomalies,
            "mcu_flags": feedback.flags if feedback else None,
            "mcu_flag_names": wire.flag_names(feedback.flags) if feedback else [],
            "offline_ids": ([] if (feedback and mask == wire.ALL_MASK) else
                            [servo_id for index, servo_id in enumerate(_MOTOR_IDS)
                             if not feedback or not mask & (1 << index)]),
            "projected_gravity": list(self.fusion.gravity_tuple),
            "fusion_ready": self.fusion.ready, "policy_inference_ms": self.policy_inference_ms,
            "policy_steps": self._policy_steps(),
            "playback": self.player.progress(now) if self.player else None,
            "acceleration_g": list(self.fusion.acceleration), "gyro_rad_s": list(self.uncorrected_gyro),
            "policy_gyro_rad_s": list(sensor_to_body_tuple(self.fusion.raw_gyro) if gyro_frame == "body" else self.fusion.raw_gyro),
            "uncorrected_gyro_rad_s": list(self.uncorrected_gyro),
            "gyro_calibration": self.gyro_calibration.status(),
            "accel_calibration": self.accel_calibration.brief(),
            "body_gyro_rad_s": list(self.fusion.gyro_tuple), "fusion_method": IMU_FUSION_METHOD,
            "policy_gyro_frame": gyro_frame, "policy_gyro_filter": POLICY_GYRO_FILTER,
            "imu_sample_us": self.fusion.previous_us,
            "requested_velocity": dict(self.velocity),
            "input_fresh": now - self.command_at <= COMMAND_TIMEOUT_S,
            "command_send_ms": self.command_send_ms,
            "calibration_heartbeat_age_ms": ((now - self.service_at) * MILLISECONDS_PER_SECOND
                                             if self.mode == "calibrate" else None),
            "calibration_heartbeat_timeout_ms": (self._calibration_timeout_locked(now) * MILLISECONDS_PER_SECOND
                                                 if self.mode == "calibrate" else None),
            "service_pending": dict(self.service_pending) if self.service_pending else None,
            "service_pending_age_ms": ((now - self.service_pending["sent_at"]) * MILLISECONDS_PER_SECOND
                                       if self.service_pending else None),
            "mcu_overruns": feedback.overruns if feedback else None,
            "mcu_invalid_commands": feedback.invalid if feedback else None,
            "report_drops": feedback.drops if feedback else None,
            "overruns": self.overruns, "invalid_feedback": self.invalid_feedback, "imu_gaps": self.imu_gaps,
            "late_drops": self.late_drops,
            "policy_bounded_steps": getattr(self.moves.get("walk"), "bounded_actions", 0),
            "policy_runaway_trips": getattr(self.moves.get("walk"), "runaway_trips", 0),
            "mcu_diagnostic": self.mcu_diagnostic,
            "mcu_diagnostic_age_ms": ((now - self.mcu_diagnostic_at) * MILLISECONDS_PER_SECOND
                                      if self.mcu_diagnostic_at is not None else None),
        }

    def sync_write_kp(self, ids, gains):
        """Record a source policy profile; never write Feetech gain registers."""
        if ids != list(_MOTOR_IDS) or len(set(gains)) != 1:
            raise ValueError("Only uniform full-body policy gains are supported")
        self.kp = gains[0]

    def receive(self, payload):
        """Admit MCU snapshots without blocking Bridge.dispatch_loop on self.lock."""
        callback_at = self.clock()
        probe = (time.thread_time(), _probe_schedstat()) if self.capture.latency_enabled else None
        try:
            feedback = wire.decode_state(payload)
            decoded_at = self.clock() if self.capture.latency_enabled else None
        except (ValueError, TypeError, ArithmeticError) as exc:
            with self.lock:
                self._drain_rx_locked()
                self.invalid_feedback += 1
                self.diagnostics.emit("feedback_invalid", level="WARNING", interval=SUMMARY_PERIOD_S, error=str(exc))
            return

        # Enqueue under tiny _rx_lock; defer tick_event.set() until after opportunistic
        # drain + self.lock.release() so mozi-policy50 never wakes into a held lock/GIL.
        should_trigger = False
        with self._rx_lock:
            self._rx_queue.append((callback_at, decoded_at, feedback))
            forward = (self._rx_last_seq is None or wire.newer(feedback.sequence, self._rx_last_seq)
                       or callback_at - self._rx_last_at > FEEDBACK_TIMEOUT_S)
            if forward:
                self._rx_last_seq = feedback.sequence
                self._rx_last_at = callback_at
                last = self.trigger_sample_us
                if last is None or ((feedback.sample_us - last) & UINT32_MASK) >= POLICY_TRIGGER_MIN_US:
                    self.trigger_sample_us = feedback.sample_us
                    should_trigger = True

        # Opportunistic non-blocking drain: immediate visibility when uncontended (incl. unit tests),
        # zero wait on Bridge.dispatch_loop when self.lock is held by another thread.
        acquire = getattr(self.lock, "acquire", None)
        if acquire is None:
            with self.lock:
                self._drain_rx_locked()
        elif acquire(blocking=False):
            try:
                self._drain_rx_locked()
            finally:
                self.lock.release()

        if should_trigger:
            self.trigger_host_at = self.clock()
            self.tick_event.set()
            if probe is not None:
                self._submit_stall_probe("feedback_trigger", callback_at, self.trigger_host_at, probe,
                                         feedback_sequence=feedback.sequence, sample_us=feedback.sample_us)

    def _submit_stall_probe(self, stage, started_at, ended_at, probe, **fields):
        """Latency capture: split one interval of the calling thread into on-CPU, run-queue wait and sleep."""
        cpu0, sched0 = probe
        wall_ms = (ended_at - started_at) * MILLISECONDS_PER_SECOND
        cpu_ms = (time.thread_time() - cpu0) * MILLISECONDS_PER_SECOND
        sched1 = _probe_schedstat()
        record = {"stage": stage, "motion_generation": self.motion_generation, **fields,
                  "started_monotonic_s": started_at, "ended_monotonic_s": ended_at,
                  "wall_ms": wall_ms, "thread_cpu_ms": cpu_ms, "run_delay_ms": None, "sleep_ms": None}
        if sched0 is not None and sched1 is not None:
            delay_ms = (sched1[1] - sched0[1]) * MILLISECONDS_PER_SECOND
            record["run_delay_ms"] = delay_ms
            record["sleep_ms"] = wall_ms - cpu_ms - delay_ms
        self.capture.submit("host_timing", record)

    def _drain_rx_locked(self):
        """Under self.lock: admit all buffered MCU snapshots in order, preserving every IMU sample."""
        with self._rx_lock:
            if not self._rx_queue:
                return
            batch = list(self._rx_queue)
            self._rx_queue.clear()
        for callback_at, decoded_at, feedback in batch:
            self._admit_feedback_locked(callback_at, decoded_at, feedback)

    def _admit_feedback_locked(self, callback_at, decoded_at, feedback):
        """Under self.lock: admit one validated MCU state snapshot."""
        now = self.clock()
        if self.feedback and not wire.newer(feedback.sequence, self.feedback.sequence):
            if now - self.received_at <= FEEDBACK_TIMEOUT_S:
                self.diagnostics.emit("feedback_out_of_order", interval=SUMMARY_PERIOD_S,
                                      incoming=feedback.sequence, previous=self.feedback.sequence)
                return
            self.diagnostics.emit("mcu_stream_restart", level="WARNING", **self._evidence())
            self.fusion = Fusion()
            self._pos_history.clear()
            self._disarm("MCU stream restarted")
        previous = self.feedback
        if (previous and self.mode == "walk" and previous.flags & wire.ENABLED and
                wire.newer(feedback.command_sequence, previous.command_sequence)):
            # Commands are applied in order; a skipped sequence was a late timed target.
            self.late_drops += ((feedback.command_sequence - previous.command_sequence) & UINT32_MASK) - 1
        gap_ms = (now - self.received_at) * MILLISECONDS_PER_SECOND if previous else None
        if self.held_joints and not feedback.flags & wire.ENABLED:
            self.held_joints.clear()  # The MCU reports no torqued joint (released after an error or timeout).
        self.feedback = feedback
        self._update_encoder_velocities_locked(feedback)
        self.received_at = callback_at
        if decoded_at is not None:
            self.capture.submit("host_timing", {"stage": "feedback_admitted",
                "motion_generation": self.motion_generation, "feedback_sequence": feedback.sequence,
                "sample_us": feedback.sample_us, "command_sequence": feedback.command_sequence,
                "callback_monotonic_s": callback_at, "decoded_monotonic_s": decoded_at,
                "admitted_monotonic_s": now, "decode_ms": (decoded_at - callback_at) * MILLISECONDS_PER_SECOND,
                "lock_wait_ms": (now - decoded_at) * MILLISECONDS_PER_SECOND})
        # Only differences of MCU timestamps are comparable to host elapsed time.
        sample_interval_ms = (((feedback.sample_us - previous.sample_us) & UINT32_MASK)
                              / (MICROSECONDS_PER_SECOND / MILLISECONDS_PER_SECOND)
                              if previous and wire.newer(feedback.sequence, previous.sequence) else None)
        self.feedback_history.append({
            "monotonic_s": now, "sequence": feedback.sequence,
            "sample_us": feedback.sample_us, "command_sequence": feedback.command_sequence,
            "mask": feedback.mask,
            "arrival_gap_ms": gap_ms, "sample_interval_ms": sample_interval_ms,
            "arrival_excess_ms": gap_ms - sample_interval_ms if sample_interval_ms is not None else None,
            "invalid_commands": feedback.invalid, "overruns": feedback.overruns,
            "drops": feedback.drops,
        })
        if self.capture.wants("feedback"):
            self.capture.submit("feedback", {
                **self.feedback_history[-1], "mode": self.mode,
                "motion_generation": self.motion_generation, "imu_us": feedback.imu_us,
                "flags": feedback.flags, "mask": feedback.mask, "overrange": feedback.overrange,
                "positions_rad": list(feedback.positions),
                "velocities_rad_s": list(feedback.velocities),
                "acceleration_g": list(feedback.acc), "gyro_rad_s": list(feedback.gyro),
                "host_overruns": self.overruns,
            })
        imu_ok = bool(feedback.flags & wire.IMU_OK)
        imu_lag = imu_state_lag_s(feedback.sample_us, feedback.imu_us)
        imu_plausible = 0.0 <= imu_lag <= IMU_TIMEOUT_S
        if IMU_FROM_STATE and imu_ok and imu_plausible:
            # The state packet carries the latest IMU sample; the MCU no longer sends it twice.
            self._admit_imu(feedback.imu_us, feedback.acc, feedback.gyro)
        elif IMU_FROM_STATE and imu_ok:
            # One inconsistent timestamp pair must not fault the robot: skip the sample and let freshness
            # age out on the host clock (health imu_stale after IMU_TIMEOUT_S without an accepted sample).
            self.imu_timestamp_anomalies += 1
            self.diagnostics.emit("imu_timestamp_anomaly", level="WARNING", interval=SUMMARY_PERIOD_S,
                                  feedback_sequence=feedback.sequence, sample_us=feedback.sample_us,
                                  imu_us=feedback.imu_us, lag_ms=imu_lag * MILLISECONDS_PER_SECOND,
                                  count=self.imu_timestamp_anomalies)
        if not imu_ok:
            # The MCU itself reports the IMU invalid/stale: block motion immediately.
            self.imu_received_at = 0.0
        # Per-ID bus drop counter (exact across every 100 Hz MCU feedback frame).
        missing_mask = wire.ALL_MASK & ~feedback.mask
        for index, sid in enumerate(_MOTOR_IDS):
            if missing_mask & (1 << index):
                self.servo_missing_counts[index] += 1
                if self._playback_stats is not None and self.mode == "play":
                    self._playback_stats["offline_ticks"][sid] = (
                        self._playback_stats["offline_ticks"].get(sid, 0) + 1
                    )
            else:
                self._servo_last_seen[index] = callback_at
        self._update_gyro_drift_locked(now)
        if not previous or (previous.flags, previous.mask) != (feedback.flags, feedback.mask):
            self.diagnostics.emit("feedback_transition", interval=SUMMARY_PERIOD_S,
                                  previous_flags=previous.flags if previous else None,
                                  arrival_gap_ms=gap_ms, **self._evidence())

    def _update_encoder_velocities_locked(self, feedback):
        """Compute 20 ms window encoder finite-difference velocities from the 100 Hz position stream.

        Uses the newest prior sample aged >= 15 ms (nominally 20 ms = 2 MCU ticks, matching POLICY_DT
        and yielding 0.0767 rad/s quantization without Feetech 0x3A 20-30 ms filter lag or attenuation).
        Falls back cleanly to shorter dt (>= 4 ms) or servo 0x3A velocities on startup/gaps.
        """
        sample_us = feedback.sample_us
        positions = feedback.positions
        ref_sample = None
        fallback_sample = None
        for old_us, old_pos in reversed(self._pos_history):
            delta_us = (sample_us - old_us) & UINT32_MASK
            if delta_us == 0 or delta_us >= UINT32_HALF_RANGE:
                continue
            dt_s = delta_us / MICROSECONDS_PER_SECOND
            if dt_s > 0.10:
                break
            if dt_s >= 0.015:
                ref_sample = (dt_s, old_pos)
                break
            if fallback_sample is None and dt_s >= 0.004:
                fallback_sample = (dt_s, old_pos)
        chosen = ref_sample if ref_sample is not None else fallback_sample
        if chosen is not None:
            dt_s, old_pos = chosen
            inv_dt = 1.0 / dt_s
            self.encoder_velocities = tuple([
                -25.0 if (v := (p - op) * inv_dt) < -25.0 else (25.0 if v > 25.0 else v)
                for p, op in zip(positions, old_pos)
            ])
        else:
            self.encoder_velocities = tuple(feedback.velocities)
        self._pos_history.append((sample_us, positions))

    def receive_imu(self, payload):
        """Separate IMU stream (older MCU firmware); duplicates of state-packet samples are ignored."""
        try:
            sample_us, acceleration, gyro = wire.decode_imu(payload)
            with self.lock:
                self._drain_rx_locked()
                self._admit_imu(sample_us, acceleration, gyro)
        except (ValueError, TypeError, ArithmeticError) as exc:
            with self.lock:
                self.invalid_feedback += 1
                self.diagnostics.emit("imu_invalid", level="WARNING", interval=SUMMARY_PERIOD_S, error=str(exc))

    def _admit_imu(self, sample_us, acceleration, gyro):
        """Under lock: fuse one ordered IMU sample using MCU timestamps, not arrival times.

        Sources: the IMU fields of every MCU state packet (current firmware, no separate IMU message) or
        the legacy mozi_imu stream; Fusion admits each sample_us once, so both may coexist.
        """
        ready = self.fusion.ready
        previous = self.fusion.previous_us
        if previous is not None and not wire.newer(sample_us, previous):
            return
        if previous is not None and wire.newer(sample_us, previous) and ((sample_us - previous) & UINT32_MASK) > IMU_GAP_US:
            self.imu_gaps += 1
        calibration = self.gyro_calibration
        if calibration.state == "collecting":
            gap = (self.clock() - self.imu_received_at > IMU_TIMEOUT_S or
                   (previous is not None and ((sample_us - previous) & UINT32_MASK) > IMU_GAP_US))
            if gap or not self._gyro_calibration_safe():
                calibration.fail("Calibration interrupted: sample gap or robot not disarmed")
            else:
                try:
                    if calibration.add(self.clock(), acceleration, gyro):
                        self.fusion = Fusion()
                        self.diagnostics.emit("gyro_calibrated", **calibration.status())
                except OSError as exc:
                    calibration.fail("Cannot save calibration: " + str(exc))
        gx, gy, gz = float(gyro[0]), float(gyro[1]), float(gyro[2])
        self.uncorrected_gyro = [gx, gy, gz]
        bias = calibration.bias
        corrected = (gx - float(bias[0]), gy - float(bias[1]), gz - float(bias[2]))
        accel_cal = self.accel_calibration
        if accel_cal.collecting:
            # Raw (uncorrected) samples feed the session; a stream gap or a policy start voids the orientation.
            gap = (self.clock() - self.imu_received_at > IMU_TIMEOUT_S or
                   (previous is not None and ((sample_us - previous) & UINT32_MASK) > IMU_GAP_US))
            if gap:
                accel_cal.fail_capture("Orientation capture interrupted: IMU sample gap")
            elif self.mode in POLICY_MODES:
                accel_cal.fail_capture("Orientation capture interrupted: a policy started")
            elif accel_cal.add(self.clock(), acceleration, gyro):
                self.diagnostics.emit("accel_orientation_captured", index=len(accel_cal.poses),
                                      **accel_cal.poses[-1])
        # Measured per-unit accelerometer calibration (logs/accel-calibration.json); raw values stay in the capture.
        acceleration_corrected = accel_cal.correct(acceleration)
        accepted = self.fusion.update(sample_us, acceleration_corrected, corrected)
        if accepted:
            self.imu_received_at = self.clock()
        if self.capture.wants("imu"):
            raw = self.fusion.raw_gyro
            self.capture.submit("imu", {
                "sample_us": sample_us, "previous_us": previous, "accepted": accepted,
                "sample_interval_us": ((sample_us - previous) & UINT32_MASK) if previous is not None else None,
                "mode": self.mode, "motion_generation": self.motion_generation,
                "acceleration_g": list(acceleration), "acceleration_corrected_g": list(acceleration_corrected),
                "raw_gyro_rad_s": list(gyro),
                "gyro_bias_rad_s": calibration.bias.tolist(),
                "policy_gyro_rad_s": list(sensor_to_body_tuple(raw) if self._gyro_frame() == "body" else raw),
                "body_gyro_rad_s": list(self.fusion.gyro_tuple),
                "projected_gravity": list(self.fusion.gravity_tuple),
                "sensor_tilt_quaternion": self.fusion.quaternion.tolist(),
                "fusion_ready": self.fusion.ready, "imu_gaps": self.imu_gaps,
            })
        if ready != self.fusion.ready or previous is None:
            self.diagnostics.emit("imu_transition", sample_us=sample_us, ready=self.fusion.ready,
                                  acceleration_g=acceleration, gyro_rad_s=gyro)

    def receive_servo_diagnostic(self, payload):
        """Retain the MCU's fault-time cycle ring and bus parser counters."""
        try:
            diagnostic = wire.decode_servo_diagnostic(payload)
        except (ValueError, TypeError) as exc:
            self.diagnostics.emit("servo_diagnostic_invalid", level="WARNING", interval=SUMMARY_PERIOD_S, error=str(exc))
            return
        with self.lock:
            self.servo_diagnostic = diagnostic
            self.servo_diagnostic_at = self.clock()

    def receive_telemetry(self, payload):
        """Admit 1 Hz MCU hardware telemetry: boot-cached EEPROM/RAM gains, voltage, temp, load."""
        try:
            tel = wire.decode_telemetry(payload)
        except (ValueError, TypeError, ArithmeticError) as exc:
            self.diagnostics.emit("telemetry_invalid", level="WARNING", interval=SUMMARY_PERIOD_S, error=str(exc))
            return
        with self.lock:
            now = self.clock()
            self.telemetry_at = now
            self.servo_voltages_v = list(tel["voltage_v"])
            self.servo_temps_c = list(tel["temp_c"])
            self.servo_loads_pct = list(tel["load_pct"])
            self.mcu_targets = list(tel["targets_rad"])
            signs_payload = self._check_motor_signs_locked(tel["signs_set"], tel["negative_signs"])
            for index in range(len(_MOTOR_NAMES)):
                ep = tel["eeprom_p"][index]
                if ep > 0:
                    self.servo_gains[index] = {
                        "eeprom_p": ep,
                        "eeprom_d": tel["eeprom_d"][index],
                        "live_p": tel["live_p"][index] or ep,
                        "live_d": tel["live_d"][index],
                        "read_at": now,
                    }
            if self._playback_stats is not None and self.mode == "play":
                for index, load in enumerate(tel["load_pct"]):
                    if abs(load) > self._playback_stats["max_load_pct"]:
                        self._playback_stats["max_load_pct"] = round(abs(load), 1)
                        self._playback_stats["max_load_joint"] = _MOTOR_NAMES[index]
        self._send_motor_signs(signs_payload)

    def _update_gyro_drift_locked(self, now):
        """Monitor stationary gyro drift while disarmed so the operator gets a gentle recalibrate prompt."""
        if self.mode != "disarmed" or not self.fusion.ready or self.gyro_calibration.state == "collecting":
            self._gyro_still_since = None
            return
        acc = self.fusion.acceleration
        acc_norm = math.sqrt(acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2])
        raw_g = self.fusion.raw_gyro
        gyro_norm = math.sqrt(raw_g[0] * raw_g[0] + raw_g[1] * raw_g[1] + raw_g[2] * raw_g[2])
        if abs(acc_norm - 1.0) <= 0.05 and gyro_norm <= 0.08:
            if self._gyro_still_since is None:
                self._gyro_still_since = now
                self._gyro_drift_ema = gyro_norm
            else:
                self._gyro_drift_ema = 0.9 * self._gyro_drift_ema + 0.1 * gyro_norm
        else:
            self._gyro_still_since = None

    def _gyro_drift_warning_locked(self, now):
        if self._gyro_still_since is None or now - self._gyro_still_since < GYRO_DRIFT_STATIONARY_S:
            return {
                "drifting": False,
                "norm_rad_s": round(self._gyro_drift_ema, 4),
                "deg_s": round(math.degrees(self._gyro_drift_ema), 2),
            }
        drifting = self._gyro_drift_ema >= GYRO_DRIFT_WARN_RAD_S
        return {
            "drifting": drifting,
            "norm_rad_s": round(self._gyro_drift_ema, 4),
            "deg_s": round(math.degrees(self._gyro_drift_ema), 2),
        }

    def _desired_ram_gains(self, bundle):
        """Resolve per-joint integer P gains (Bridge order) from bundle actuator metadata, or None."""
        act = getattr(bundle.spec, "actuator", None) or {}
        if not isinstance(act, dict):
            return None
        kp_lo, kp_hi = SERVO_GAIN_KP_RANGE

        def clamp_p(val):
            return max(kp_lo, min(kp_hi, int(round(float(val)))))

        per_joint = act.get("kp_fw_per_joint")
        if isinstance(per_joint, dict) and per_joint:
            default_p = act.get("kp_fw_others", act.get("kp_fw", 5.0))
            return tuple(clamp_p(per_joint.get(name, default_p)) for name in _MOTOR_NAMES)
        if "kp_fw_legs" in act and "kp_fw_others" in act:
            p_leg = clamp_p(act["kp_fw_legs"])
            p_other = clamp_p(act["kp_fw_others"])
            return tuple(p_leg if name in LEG_JOINTS else p_other for name in _MOTOR_NAMES)
        if "kp_fw" in act and "kp_fw_arms" in act:
            p_leg = clamp_p(act["kp_fw"])
            p_arm = clamp_p(act["kp_fw_arms"])
            return tuple(p_leg if name in LEG_JOINTS else p_arm for name in _MOTOR_NAMES)
        if "kp_fw" in act and bundle.spec.source != "mozi-supermimic-v1":
            p_all = clamp_p(act["kp_fw"])
            return (p_all,) * len(_MOTOR_NAMES)
        return None

    def _prepare_live_gains_locked(self, p_values):
        """Encode a RAM-only live-gains message under lock without doing Bridge I/O."""
        self._live_gains_seq = (self._live_gains_seq + 1) & UINT32_MASK
        self._live_gains_active = any(v > 0 for v in p_values)
        return wire.encode_live_gains(self._live_gains_seq, p_values)

    def _send_live_gains(self, payload):
        """Send RAM-only per-policy gains outside self.lock; tolerated on older MCU firmware."""
        if payload is None:
            return
        try:
            self.bridge.notify("mozi_live_gains", payload)
        except Exception as exc:
            with self.lock:
                self.diagnostics.emit("live_gains_send_failed", level="WARNING", error=str(exc))

    # ---- per-robot joint directions (logs/motor-signs.json -> MCU) -------------------------------------------------
    def _motor_signs_mask(self):
        return wire.negative_sign_mask([int(self.motor_signs[name]) for name in _MOTOR_NAMES])

    def _prepare_motor_signs_locked(self):
        """Encode the direction table under lock; the caller sends it outside the lock."""
        self._motor_signs_seq = (self._motor_signs_seq + 1) & UINT32_MASK
        return wire.encode_motor_signs(self._motor_signs_seq, [int(self.motor_signs[name]) for name in _MOTOR_NAMES])

    def _check_motor_signs_locked(self, signs_set, negative_mask):
        """Compare the MCU's echoed table with ours; return a payload to (re)send when they differ.

        Runs on every telemetry packet (1 Hz, and at once after the MCU applies a table), so a rebooted or
        reconnected MCU gets the table again within a second.
        """
        self._mcu_motor_signs = (signs_set, negative_mask)
        confirmed = signs_set and negative_mask == self._motor_signs_mask()
        if confirmed != self._motor_signs_confirmed:
            self.diagnostics.emit("motor_signs_" + ("confirmed" if confirmed else "unconfirmed"),
                                  level="INFO" if confirmed else "WARNING", mcu_signs_set=signs_set,
                                  mcu_negative_mask=negative_mask, negative_mask=self._motor_signs_mask())
        self._motor_signs_confirmed = confirmed
        return None if confirmed else self._prepare_motor_signs_locked()

    def _send_motor_signs(self, payload):
        """Send the direction table outside self.lock; a failure is retried at the next telemetry."""
        if payload is None:
            return
        try:
            self.bridge.notify("mozi_motor_signs", payload)
        except Exception as exc:
            with self.lock:
                self.diagnostics.emit("motor_signs_send_failed", level="WARNING", interval=SUMMARY_PERIOD_S,
                                      error=str(exc))

    def motor_signs_status_locked(self):
        """Direction table for the web page; the caller holds the runtime lock."""
        mcu = self._mcu_motor_signs
        return {"signs": dict(self.motor_signs), "defaults": {name: MOTOR_SIGN[name] for name in _MOTOR_NAMES},
                "overrides": dict(self.motor_sign_overrides), "locked": list(MOTOR_SIGN_LOCKED),
                "confirmed": self._motor_signs_confirmed, "error": self.motor_signs_error,
                "persistent": self.motor_signs_path is not None,
                "mcu_signs_set": None if mcu is None else mcu[0],
                "mcu_signs": None if mcu is None else {
                    name: -1.0 if mcu[1] >> index & 1 else 1.0 for index, name in enumerate(_MOTOR_NAMES)}}

    def set_motor_sign(self, name=None, sign=None, reset=False):
        """Web: change one joint's direction (or reset all to the build default), save it, send it to the MCU.

        Only while disarmed: the MCU applies a table only with every servo torque-off, and arming waits until
        telemetry echoes it (blocker motor_signs_unconfirmed).  The joint's direction-test verdict is cleared, since it
        was recorded with the old direction.
        """
        with self.lock:
            if self.mode != "disarmed":
                raise ValueError("Disarm before changing a joint direction")
            if reset is True:
                overrides = {}
            elif reset is not False:
                raise ValueError("reset must be a boolean")
            else:
                if name not in MOTOR_TO_ID:
                    raise ValueError(f"Unknown joint: {name}")
                if type(sign) not in (int, float) or sign not in (1, -1):
                    raise ValueError("sign must be 1 or -1")
                overrides = dict(self.motor_sign_overrides)
                overrides[name] = int(sign)
            overrides = motor_signs.normalize(overrides)
            if self.motor_signs_path is not None:
                try:
                    motor_signs.save(self.motor_signs_path, overrides)
                except OSError as exc:
                    self.diagnostics.emit("motor_signs_save_failed", level="ERROR", error=str(exc))
                    raise ValueError(f"Could not save the joint directions: {exc}") from exc
            previous = dict(self.motor_signs)
            self.motor_sign_overrides = overrides
            self.motor_signs = motor_signs.effective(overrides)
            self.motor_signs_error = None
            changed = [joint for joint in _MOTOR_NAMES if self.motor_signs[joint] != previous[joint]]
            for joint in changed:
                self.joint_test_results.pop(joint, None)
            self._motor_signs_confirmed = False
            payload = self._prepare_motor_signs_locked()
            self.diagnostics.emit("motor_signs_changed", changed=changed, overrides=overrides, reset=reset,
                                  negative_mask=self._motor_signs_mask(), **self._evidence())
            result = self.motor_signs_status_locked()
        self._send_motor_signs(payload)
        return result

    def motor_signs_status(self):
        with self.lock:
            return self.motor_signs_status_locked()

    def _begin_playback_stats(self, policy_name):
        self._playback_stats = {
            "policy": policy_name,
            "max_tilt_deg": 0.0,
            "max_tilt_frame": 0,
            "max_pitch_deg": 0.0,
            "max_roll_deg": 0.0,
            "err_sum": [0.0] * len(_MOTOR_NAMES),
            "err_max": [0.0] * len(_MOTOR_NAMES),
            "err_samples": 0,
            "inf_sum_ms": 0.0,
            "inf_max_ms": 0.0,
            "inf_count": 0,
            "offline_ticks": {},
            "max_load_pct": 0.0,
            "max_load_joint": None,
        }

    def _record_playback_sample_locked(self, frame, gravity_body, inference_ms=None):
        st = self._playback_stats
        if st is None:
            return
        gx, gy, gz = gravity_body
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, -gz))))
        pitch = math.degrees(math.atan2(gx, -gz))
        roll = math.degrees(math.atan2(gy, -gz))
        if tilt > st["max_tilt_deg"]:
            st["max_tilt_deg"] = tilt
            st["max_tilt_frame"] = int(frame) if frame is not None else 0
        if abs(pitch) > abs(st["max_pitch_deg"]):
            st["max_pitch_deg"] = pitch
        if abs(roll) > abs(st["max_roll_deg"]):
            st["max_roll_deg"] = roll
        if self.feedback is not None:
            pos = self.feedback.positions
            # Tracking error against the committed host target (state v3 no longer echoes the MCU's applied
            # target; the two differ only by the fixed apply delay).
            mcu_tgt = [self.targets[name] for name in _MOTOR_NAMES]
            err_sum = st["err_sum"]
            err_max = st["err_max"]
            for i in range(len(_MOTOR_NAMES)):
                e = abs(mcu_tgt[i] - pos[i])
                err_sum[i] += e
                if e > err_max[i]:
                    err_max[i] = e
            st["err_samples"] += 1
        if inference_ms is not None:
            st["inf_sum_ms"] += inference_ms
            if inference_ms > st["inf_max_ms"]:
                st["inf_max_ms"] = inference_ms
            st["inf_count"] += 1

    def _finish_playback_stats(self, reason):
        st = self._playback_stats
        self._playback_stats = None
        if st is None:
            return None
        n = max(1, st["err_samples"])
        per_joint = [
            {
                "id": _MOTOR_IDS[i],
                "joint": _MOTOR_NAMES[i],
                "mae_rad": round(st["err_sum"][i] / n, 3),
                "max_rad": round(st["err_max"][i], 3),
            }
            for i in range(len(_MOTOR_NAMES))
        ] if st["err_samples"] > 0 else []
        top_lag = sorted(per_joint, key=lambda x: x["mae_rad"], reverse=True)[:3]
        max_tilt = round(st["max_tilt_deg"], 1)
        offline = {str(k): v for k, v in sorted(st["offline_ticks"].items())}
        if reason == "attitude_limit" or max_tilt > 45.0:
            verdict = "fail"
        elif offline or max_tilt > 30.0:
            verdict = "warn"
        else:
            verdict = "ok"
        return {
            "verdict": verdict,
            "max_tilt_deg": max_tilt,
            "max_tilt_frame": st["max_tilt_frame"],
            "max_pitch_deg": round(st["max_pitch_deg"], 1),
            "max_roll_deg": round(st["max_roll_deg"], 1),
            "top_lag_joints": top_lag,
            "offline_ticks": offline,
            "inference_ms_mean": round(st["inf_sum_ms"] / st["inf_count"], 2) if st["inf_count"] else 0.0,
            "inference_ms_max": round(st["inf_max_ms"], 2),
            "max_load_pct": st["max_load_pct"],
            "max_load_joint": st["max_load_joint"],
        }

    def reload_policies(self):
        """Hot-reload policy bundles from disk without restarting the container (disarmed only)."""
        with self.lock:
            if self.mode != "disarmed":
                raise ValueError("Disarm before reloading policies")
            root = self.policy_root
            prev_policies = dict(self.policies)
        policies, policy_errors = load_policies(root, existing=prev_policies)
        bundle_changed = (
            set(policies) != set(prev_policies)
            or any(policies[k] is not prev_policies[k] for k in policies)
        )
        with self.lock:
            if self.mode != "disarmed":
                raise ValueError("Mode changed while reloading policies")
            old_walk_bundle = self.policies.get("walk")
            self.policies = dict(policies)
            self.policy_errors = dict(policy_errors)
            default_walk_bundle = self.policies.get("walk")
            if (isinstance(self.default_walk, WalkMove)
                    and getattr(default_walk_bundle, "role", None) == "velocity"
                    and default_walk_bundle is not old_walk_bundle):
                self.default_walk = WalkMove(self, default_walk_bundle, builtin=True)
                self.moves["walk"] = self.default_walk
            summary = [bundle.summary() for bundle in self.policies.values()]
            errors = dict(self.policy_errors)
            self.diagnostics.emit("policies_reloaded", level="WARNING" if errors else "INFO",
                                  root=str(root), policies=sorted(self.policies), errors=errors)
        if bundle_changed and hasattr(gc, "freeze") and gc.get_freeze_count() > 0:
            gc.unfreeze()
            gc.collect()
            gc.freeze()
        return {"policies": summary, "policy_errors": errors}

    def delete_policy(self, name):
        """Delete one policy bundle folder under policy_root and hot-reload (disarmed only)."""
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ValueError("Invalid policy name")
        with self.lock:
            if self.mode != "disarmed":
                raise ValueError("Disarm before deleting a policy")
            root = self.policy_root.resolve()
        target = (root / name).resolve()
        if target == (Path(__file__).resolve().parent / "models" / "walk").resolve():
            raise ValueError("Cannot delete built-in default walk policy")
        if target.parent != root or not target.is_dir():
            raise ValueError(f"Unknown policy directory: {name}")
        shutil.rmtree(target)
        return self.reload_policies()

    def receive_diagnostic(self, payload):
        """Receive optional, latched MCU fault evidence independently of motor ABI v2."""
        try:
            diagnostic = wire.decode_diagnostic(payload)
        except (ValueError, TypeError) as exc:
            self.diagnostics.emit("mcu_diagnostic_invalid", level="WARNING", interval=SUMMARY_PERIOD_S, error=str(exc))
            return
        with self.lock:
            self._drain_rx_locked()
            previous = self.mcu_diagnostic
            self.mcu_diagnostic = diagnostic
            self.mcu_diagnostic_at = self.clock()
            if previous != diagnostic:
                self.diagnostics.emit("mcu_diagnostic", **diagnostic)
            fault_key = ("fault_count", "fault_us", "fault_command_sequence")
            if diagnostic["fault_count"] and (previous is None or
                    any(previous[key] != diagnostic[key] for key in fault_key)):
                # A delayed latch must use the fault's sequence, not current targets.
                sequence = diagnostic["fault_command_sequence"]
                command = next((record for record in reversed(self.command_history)
                                if record["sequence"] == sequence), None)
                if command is None:
                    command = next((record for record in reversed(self.fault_command_history)
                                    if record["sequence"] == sequence), None)
                # Retain the first fault's timing even after later re-arms clear the live ring.
                context = {"diagnostic": diagnostic, "command": command,
                           "recent_commands": list(self.command_history),
                           "recent_feedback": list(self.feedback_history)}
                self.mcu_fault_contexts.append(context)
                self.diagnostics.emit("mcu_fault_context", **context)

    def receive_reply(self, payload):
        """Accept only the acknowledgement matching the outstanding service."""
        try:
            reply = wire.decode_reply(payload)
        except ValueError as exc:
            self.diagnostics.emit("service_reply_invalid", level="WARNING", error=str(exc))
            return
        with self.lock:
            # Admit state packets queued before this reply first: an older packet without ENABLED must not clear
            # held_joints after the reply has added the joint.
            self._drain_rx_locked()
            pending = self.service_pending
            if pending and all(reply[key] == pending[key] for key in ("sequence", "operation", "index")):
                if reply["operation"] in wire.GAIN_OPERATIONS:
                    if reply["error"] == 0:
                        reply["gains"] = wire.decode_gains(reply["value"])
                        self.servo_gains[reply["index"]] = {**reply["gains"], "read_at": self.clock()}
                    else:
                        self.servo_gains.pop(reply["index"], None)  # Unknown after a failed operation.
                self._track_held_joint_locked(reply)
                self.service_pending = None
                if reply["operation"] == wire.SCAN_IDS:
                    self._scan_reply_locked(reply)
                else:
                    if pending.get("source_id") is not None:
                        reply["source_id"] = pending["source_id"]
                    self.service_reply = reply
                    if reply["operation"] == wire.SET_SERVO_ID and not reply["error"]:
                        if pending.get("source_id") in _MOTOR_IDS:
                            self.held_joints.discard(_MOTOR_IDS.index(pending["source_id"]))
                        self._scan_renamed_locked(pending.get("source_id"), reply["index"])
                    elif reply["operation"] == wire.RESET_SERVO and not reply["error"]:
                        # A factory reset may change the servo ID/baud rate.  Force a fresh scan before any
                        # further ID or reset operation.
                        self.servo_scan = None
                        self._servo_scan_generation = None
                self.diagnostics.emit("service_reply", duration_ms=(self.clock() - pending["sent_at"]) * MILLISECONDS_PER_SECOND,
                                      **reply)
            else:
                self.diagnostics.emit("service_reply_unmatched", level="WARNING", reply=reply,
                                      pending=dict(pending) if pending else None, mode=self.mode)

    def _hold_limit_violations(self):
        """Joints whose measured angle is past its hard limit (soft table + HOLD_HARD_EXTRA, shoulder pitch -190/+100 deg
        for shoulder190 firmware) by more than HOLD_LIMIT_TOL.  Joints without a table entry (head) are
        only checked by the MCU (online, encoder range)."""
        out = []
        for name, pos in zip(_MOTOR_NAMES, self.feedback.positions):
            lim = HOLD_LIMITS_RAD.get(name)
            if lim is not None and not (lim[0] - HOLD_LIMIT_TOL <= pos <= lim[1] + HOLD_LIMIT_TOL):
                out.append(f"{name} {math.degrees(pos):.1f} deg")
        return out

    def _healthy(self):
        """Require fresh IMU, every joint and MCU preflight before motion."""
        return not self._health_blockers()

    def _health_blockers(self, *, running=None):
        """Use strict admission when disarmed; tolerate only MCU-approved running gaps."""
        if running is None:
            running = self.mode not in ("disarmed", "calibrate")
        now = self.clock()
        blockers = health_blockers(self.feedback, self.received_at, self.imu_received_at,
                                   self.fusion.ready, now, running=running)
        if self.motor_signs_error:
            blockers.append("motor_signs_file_invalid")
        if self._motor_signs_confirmed is False:
            blockers.append("motor_signs_unconfirmed")
        return blockers

    def _walk_blockers(self, base_blockers=None, now=None, *, gravity_limit=None):
        """Use the policy's unchanged attitude limit and require MCU enable acknowledgement."""
        if now is None:
            now = self.clock()
        blockers = list(base_blockers) if base_blockers is not None else self._health_blockers()
        if self.mode not in ("neutral", "walk", "hold"):
            blockers.append("enter_neutral")
        elif now - self.ramp_at < NEUTRAL_RAMP_S:
            blockers.append("neutral_ramping")
        if not self.feedback or not self.feedback.flags & wire.ENABLED:
            blockers.append("mcu_not_enabled")
        walk_getup = getattr(self.moves["walk"], "walk_getup", False)
        if gravity_limit is None:
            gravity_limit = (getattr(self.moves["walk"], "_projected_gravity_z_threshold", FALL_GRAVITY_Z_THRESHOLD)
                             if self.mode == "walk" or walk_getup else FALL_GRAVITY_Z_THRESHOLD)
        if self.fusion.ready and self.fusion.gravity_tuple[Z_AXIS] > gravity_limit:
            blockers.append("attitude_limit")
        if walk_getup and self.mode == "walk" and getattr(self.moves["walk"], "getting_up", False):
            blockers.append("getting_up")   # walk + get-up policy: command held at 0 until upright (status / UI only)
        return blockers

    def _policy_steps(self):
        """Return committed inference count for the currently selected policy."""
        if self.mode == "play" and self.player:
            return self.player.inference_count
        return getattr(self.moves["walk"], "inference_count", 0)

    def _play_blockers(self, bundle=None, base_blockers=None, now=None):
        """Admission for bundle playback: neutral/hold, MCU enable and the bundle's attitude limit."""
        if now is None:
            now = self.clock()
        blockers = list(base_blockers) if base_blockers is not None else self._health_blockers()
        if not any(bundle.role == "playback" for bundle in self.policies.values()):
            blockers.append("no_policy")
        if _instant_start(bundle):
            # Get-up bundles hold the measured pose and arm themselves: no neutral, ramp or prior enable needed.
            if self.mode not in ("disarmed", "neutral", "hold"):
                blockers.append("enter_neutral")
        else:
            if self.mode not in ("neutral", "hold"):
                blockers.append("enter_neutral")
            elif now - self.ramp_at < NEUTRAL_RAMP_S:
                blockers.append("neutral_ramping")
            if not self.feedback or not self.feedback.flags & wire.ENABLED:
                blockers.append("mcu_not_enabled")
        limit = bundle.spec.fall_gravity_z if bundle else FALL_GRAVITY_Z_THRESHOLD
        if self.fusion.ready and self.fusion.gravity_tuple[Z_AXIS] > limit:
            blockers.append("attitude_limit")
        return blockers

    def _end_playback(self, reason):
        """Record the finished run; the caller decides the following mode."""
        if self.player:
            summary = self._finish_playback_stats(reason)
            self.last_playback = {**self.player.progress(self.clock()), "reason": reason,
                                  **({"summary": summary} if summary is not None else {})}
            self.diagnostics.emit("playback_end", **self.last_playback)
        else:
            self._playback_stats = None
        self.player = None
        self._play_fall_since = None

    def _disarm(self, reason=""):
        """Clear active moves and current-proxy history; the caller sends torque-off."""
        evidence = self._evidence()
        self.diagnostics.emit("disarm", level="ERROR" if reason else "INFO", reason=reason,
                              interval=SUMMARY_PERIOD_S if self.mode == "disarmed" else 0.0, **evidence)
        if reason and not self.fault_details:
            self.fault_details = {"reason": reason, **evidence}
            self.fault_events = self.diagnostics.snapshot()["events"]
            self.fault_command_history = list(self.command_history)
        self.mode = "disarmed"
        self.motion_generation += 1
        self._last_inferred_feedback_seq = None
        self.fault = reason
        self.active_moves.clear()
        self.velocity = dict.fromkeys(self.velocity, 0.0)
        self.kp = GAIN_PROFILE_DEFAULT
        self.policy_trace = None
        self.service_pending = None
        if self.servo_scan and self.servo_scan["state"] == "running":
            self.servo_scan["state"] = "cancelled"
        self.held_joints.clear()
        self._joint_test_abort("disarmed")
        self._end_playback(reason or "disarmed")
        for move in self.moves.values():
            move.abort()
        self.moves["walk"] = self.default_walk
        self.walk_policy = None

    def _calibration_fault_locked(self):
        """Under lock: the disarm reason for an MCU fault latched during this calibration session, else None."""
        feedback = self.feedback
        if (not feedback or not feedback.flags & wire.FAULT or
                not wire.newer(feedback.command_sequence, self.calibrate_sequence)):
            return None
        reason = "MCU fault during calibration"
        diagnostic = self.mcu_diagnostic
        if diagnostic and diagnostic["fault_count"] != self.calibrate_fault_count:
            if diagnostic["fault_names"]:
                reason += ": " + ", ".join(diagnostic["fault_names"])
            if diagnostic["fault_offline_ids"]:
                reason += " (offline IDs " + ", ".join(map(str, diagnostic["fault_offline_ids"])) + ")"
        return reason + "; inspect hardware before retrying"

    def _disarm_unhealthy(self, extra_blockers=()):
        """Latch evidence before disarm clears MCU faults or fresh feedback hides a gap."""
        blockers = self._health_blockers(running=self.mode not in ("disarmed", "calibrate")) + list(extra_blockers)
        if not blockers:
            return False
        self.fault_details = {"blockers": blockers, **self._evidence()}
        self.diagnostics.emit("safety_fault", level="ERROR", **self.fault_details)
        self.fault_events = self.diagnostics.snapshot()["events"]
        self.fault_command_history = list(self.command_history)
        self._disarm("Safety fault: " + ", ".join(blockers))
        return True

    def set_mode(self, mode, policy=None):
        """Log admission and rejection under the same lock as the mode transition."""
        send_item = None
        live_gains_payload = None
        with self.lock:
            self._drain_rx_locked()
            self.diagnostics.emit("mode_request", requested_mode=mode, policy=policy, **self._evidence())
            try:
                result, send_item, live_gains_payload = self._set_mode_locked(mode, policy)
            except (ValueError, TypeError) as exc:
                self.diagnostics.emit("mode_rejected", level="WARNING", requested_mode=mode,
                                      error=str(exc), **self._evidence())
                raise
            self.diagnostics.emit("mode_accepted", **self._evidence())
        if live_gains_payload is not None:
            self._send_live_gains(live_gains_payload)
        if send_item is not None:
            self._dispatch_send(send_item)
        return result

    def _gyro_calibration_safe(self):
        """Require fresh, disarmed MCU feedback before collecting stationary samples."""
        return (self.mode == "disarmed" and self.feedback is not None
                and self.clock() - self.received_at <= FEEDBACK_TIMEOUT_S
                and not self.feedback.flags & (wire.ENABLED | wire.CALIBRATING))

    def calibrate_gyro(self, action="start"):
        """Manual declaration of stationarity; never enable torque or move joints."""
        with self.lock:
            self._drain_rx_locked()
            if action == "cancel":
                self.gyro_calibration.fail("Cancelled")
            elif action == "start":
                if self.gyro_calibration.state == "collecting":
                    raise ValueError("Gyro calibration already running")
                if (not self._gyro_calibration_safe() or not self.fusion.ready
                        or self.clock() - self.imu_received_at > IMU_TIMEOUT_S):
                    raise ValueError("Disarm and wait for fresh MCU/IMU feedback before calibration")
                self.gyro_calibration.start(self.clock())
            else:
                raise ValueError("Unknown calibration action")
            return self.gyro_calibration.status()

    def calibrate_accel(self, action="start"):
        """Web-driven multi-orientation accelerometer calibration (start / capture / undo / solve / cancel).

        Allowed in any mode except a running policy (POLICY_MODES): the operator holds the robot, typically
        disarmed or enabled in the default pose, in each orientation.  A successful solve resets the gravity fusion
        so the new calibration takes effect from a clean state.
        """
        with self.lock:
            self._drain_rx_locked()
            cal = self.accel_calibration
            if action == "cancel":
                cal.cancel()
                return cal.status()
            if self.mode in POLICY_MODES:
                raise ValueError("Stop the walk / play policy before accelerometer calibration")
            if action == "start":
                cal.start()
            elif action == "capture":
                if not self.fusion.ready or self.clock() - self.imu_received_at > IMU_TIMEOUT_S:
                    raise ValueError("Fresh IMU samples required")
                cal.capture(self.clock())
            elif action == "undo":
                cal.undo()
            elif action == "solve":
                try:
                    applied = cal.solve()
                except OSError as exc:
                    raise ValueError("Cannot save accelerometer calibration: " + str(exc)) from exc
                if applied:
                    self.fusion = Fusion()
                    self.diagnostics.emit("accel_calibrated", **cal.brief(), fit=cal.result)
            else:
                raise ValueError("Unknown accelerometer calibration action")
            return cal.status()

    def _set_mode_locked(self, mode, policy=None):
        """Under lock: enforce explicit arming, neutral ramp and exclusive calibration."""
        if mode not in ("disarmed", "neutral", "walk", "hold", "calibrate", "play"):
            raise ValueError("Unsupported mode")
        if mode == "play" and not policy:
            raise ValueError("A policy name is required for play")
        if policy is not None and (mode not in ("walk", "play") or not isinstance(policy, str) or not policy):
            raise ValueError("A policy name is supported only for play or walk")
        send_item = None
        live_gains_payload = None
        if self.gyro_calibration.state == "collecting" and mode != "disarmed":
            raise ValueError("Finish or cancel gyro calibration before changing mode")
        self._joint_test_abort(f"mode_{mode}")
        if mode == "disarmed":
            self._disarm()
            if self._live_gains_active:
                live_gains_payload = self._prepare_live_gains_locked((0,) * len(_MOTOR_NAMES))
            send_item = self._prepare_send_locked(wire.DISARM)
        elif mode == "calibrate":
            if self.mode != "disarmed":
                raise ValueError("Disarm before calibration")
            if not self.feedback or self.clock() - self.received_at > FEEDBACK_TIMEOUT_S:
                raise ValueError("Fresh MCU feedback required")
            self.mode = mode
            self.service_at = self.clock()
            self.calibrate_sequence = self.sequence
            self.calibrate_fault_count = self.mcu_diagnostic["fault_count"] if self.mcu_diagnostic else 0
        else:
            if not self._healthy():
                raise ValueError("Motion blocked: " + ", ".join(self._health_blockers()))
            if self.mode == "calibrate":
                raise ValueError("Exit calibration before movement")
            if self.mode == "disarmed":
                instant = mode == "play" and _instant_start(self.policies.get(policy))
                if mode == "hold":
                    # Hold straight from disarmed = enable at the measured pose, no neutral ramp.  Health
                    # (all joints online, no encoder overrange) is checked above; also refuse joints past a hard limit.
                    beyond = self._hold_limit_violations()
                    if beyond:
                        raise ValueError("Hold blocked, joints beyond limits: " + ", ".join(beyond))
                    instant = True
                    self.hold_from_disarmed = True
                if mode != "neutral" and not instant:
                    raise ValueError("Enter neutral first")
                if not instant:
                    self.ramp_at = self.clock()
                    self.ramp_initial = dict(zip(_MOTOR_NAMES, self.feedback.positions))
            if mode == "walk" and self.hold_from_disarmed:
                raise ValueError("Hold was entered from disarmed: enter neutral (pose ramp) before walking")
            if mode == "walk" and self.runaway_needs_neutral:
                raise ValueError("Runaway guard tripped: enter neutral (pose ramp) before walking again")
            if mode == "neutral":
                self.runaway_needs_neutral = False
                self.hold_from_disarmed = False
            if mode == "walk" and self.clock() - self.ramp_at < NEUTRAL_RAMP_S:
                raise ValueError("Wait for the two-second neutral ramp")
            bundle = None
            if policy is not None:
                bundle = self.policies.get(policy)
                if bundle is None:
                    raise ValueError(f"Unknown policy: {policy}")
                role = "velocity" if mode == "walk" else "playback"
                if bundle.role != role:
                    raise ValueError(f"{policy} is a {bundle.role} policy; {mode} requires {role}")
            if mode == "walk":
                if self.mode == "walk" and policy != self.walk_policy:
                    raise ValueError("Enter neutral or hold before switching velocity policies")
                limit = (bundle.fall_gravity_z if bundle else
                         getattr(self.default_walk, "_projected_gravity_z_threshold", FALL_GRAVITY_Z_THRESHOLD))
                blockers = self._walk_blockers(gravity_limit=limit)
                if blockers:
                    raise ValueError("Walking blocked: " + ", ".join(blockers))
            if mode == "play":
                blockers = self._play_blockers(bundle)
                if blockers:
                    raise ValueError("Playback blocked: " + ", ".join(blockers))
            previous = self.mode
            if previous == "play":
                self._end_playback(f"mode_{mode}")
            if mode == "neutral" and previous in ("play", "hold", "walk"):
                # Never jump from a policy/held pose to neutral; ramp from measured positions.
                self.ramp_at = self.clock()
                self.ramp_initial = dict(zip(_MOTOR_NAMES, self.feedback.positions))
            if mode == "play":
                self.player = PolicyPlayer(bundle, dict(zip(_MOTOR_NAMES, self.feedback.positions)),
                                           NEUTRAL_POSE, self.clock())
                self._play_fall_since = None
                self._begin_playback_stats(bundle.name)
                if AUTO_POLICY_RAM_GAINS:
                    desired_p = self._desired_ram_gains(bundle)
                    if desired_p is not None:
                        live_gains_payload = self._prepare_live_gains_locked(desired_p)
                    elif self._live_gains_active:
                        live_gains_payload = self._prepare_live_gains_locked((0,) * len(_MOTOR_NAMES))
                self.active_moves.clear()
                self.kp = GAIN_PROFILE_DEFAULT
                for move in self.moves.values():
                    move.abort()
                self.diagnostics.emit("playback_begin", policy=bundle.name, **bundle.summary())
            elif mode == "hold":
                self.targets = dict(zip(_MOTOR_NAMES, self.feedback.positions))
                self.active_moves.clear()
                self.kp = GAIN_PROFILE_DEFAULT
                for move in self.moves.values():
                    move.abort()
            else:
                if mode == "walk":
                    if previous != "walk":
                        self.moves["walk"].abort()
                        self.moves["walk"] = WalkMove(self, bundle) if bundle is not None else self.default_walk
                        self.walk_policy = policy
                        self.velocity = dict.fromkeys(VELOCITY_AXES, 0.0)
                        self.command_at = -float("inf")
                    wg_gains = (getattr(_constants, "WALK_GETUP_RAM_GAINS", None)
                                if getattr(self.moves["walk"], "walk_getup", False) else None)
                    if wg_gains:
                        # Walk + get-up policy trained with legs / others at these servo P gains (RAM only, not EEPROM).
                        live_gains_payload = self._prepare_live_gains_locked(
                            tuple(wg_gains[0] if name in LEG_JOINTS else wg_gains[1] for name in _MOTOR_NAMES))
                    elif self._live_gains_active:
                        live_gains_payload = self._prepare_live_gains_locked((0,) * len(_MOTOR_NAMES))
                self.active_moves = {"walk"} if mode == "walk" else set()
            self.mode = mode
            self.fault = ""
            self.fault_details = None
            self.fault_events = []
            self.fault_command_history = []
        self.motion_generation += 1
        self._last_inferred_feedback_seq = None
        return {"mode": self.mode}, send_item, live_gains_payload

    def command(self, vx=0.0, vy=0.0, vtheta=0.0):
        """Validate normalized input and renew its independent lease."""
        values = (vx, vy, vtheta)
        if not all(type(value) in (int, float) and math.isfinite(value) and abs(value) <= NORMALIZED_COMMAND_LIMIT for value in values):
            raise ValueError("Velocity controls must be finite numbers in [-1, 1]")
        with self.lock:
            if self.mode not in ("neutral", "walk"):
                raise ValueError("Movement is not enabled")
            self.velocity = dict(zip(VELOCITY_AXES, values))
            self.command_at = self.clock()
            return {"velocity": scale_velocity(self.velocity)}

    # ---- joint direction test (web panel; neutral mode only) ------------------------------------------------
    def joint_test(self, action, name=None, matches=None):
        """start / stop one joint's neutral offset, record the operator's verdict, or clear the results."""
        with self.lock:
            self._drain_rx_locked()
            if action == "start":
                if name not in JOINT_TEST:
                    raise ValueError(f"Unknown joint: {name}")
                if self.mode != "neutral":
                    raise ValueError("Enter neutral mode first")
                if self.clock() - self.ramp_at < NEUTRAL_RAMP_S:
                    raise ValueError("Wait for the neutral ramp to finish")
                if not self._healthy():
                    raise ValueError("Motion blocked: " + ", ".join(self._health_blockers()))
                if self.joint_test_active is not None:
                    raise ValueError(f"Joint test already running: {self.joint_test_active['name']}")
                offset = JOINT_TEST[name][0]
                if abs(offset) > JOINT_TEST_MAX_RAD:
                    raise ValueError("Joint test offset too large")
                index = _MOTOR_NAMES.index(name)
                start = self.feedback.positions[index] if self.feedback else 0.0
                self.joint_test_active = {"name": name, "offset": offset, "started_at": self.clock(),
                                          "start_position": float(start), "peak_delta": 0.0}
                self.diagnostics.emit("joint_test_begin", joint=name, servo_id=MOTOR_TO_ID[name], offset_rad=offset,
                                      motor_sign=self.motor_signs[name], start_position=float(start), **self._evidence())
            elif action == "stop":
                self._joint_test_abort("user_stop")
            elif action == "result":
                if name not in JOINT_TEST or not isinstance(matches, bool):
                    raise ValueError("A joint name and a boolean verdict are required")
                sign = self.motor_signs[name]
                previous = self.joint_test_results.get(name, {})
                self.joint_test_results[name] = {
                    "matches": matches, "motor_sign": sign, "suggested_sign": sign if matches else -sign,
                    "measured_delta_rad": previous.get("measured_delta_rad"), "recorded_at": time.time()}
                self.diagnostics.emit("joint_test_result", joint=name, servo_id=MOTOR_TO_ID[name], matches=matches,
                                      motor_sign=sign, suggested_sign=sign if matches else -sign,
                                      measured_delta_rad=previous.get("measured_delta_rad"))
            elif action == "clear":
                self.joint_test_results.clear()
            else:
                raise ValueError("Unknown joint test action")
            return self.joint_test_status_locked()

    def joint_test_status(self):
        """Read the joint-test snapshot while holding the runtime lock."""
        with self.lock:
            return self.joint_test_status_locked()

    def joint_test_status_locked(self):
        """Build joint-test status; the caller must hold the runtime lock."""
        rows = [{"name": name, "id": servo_id, "offset_rad": JOINT_TEST[name][0], "description": JOINT_TEST[name][1],
                 "motor_sign": self.motor_signs[name], "sign_locked": name in MOTOR_SIGN_LOCKED,
                 **({"result": self.joint_test_results[name]}
                                                    if name in self.joint_test_results else {})}
                for name, servo_id in MOTOR_TO_ID.items() if name in JOINT_TEST]
        return {"joints": rows, "active": self._joint_test_snapshot(),
                "ramp_s": JOINT_TEST_RAMP_S, "hold_s": JOINT_TEST_HOLD_S,
                "motor_signs_python": {name: MOTOR_SIGN[name] for name in MOTOR_TO_ID},
                "suggested_signs": {name: self.joint_test_results.get(name, {}).get("suggested_sign",
                                                                                    self.motor_signs[name])
                                    for name in MOTOR_TO_ID},
                "motor_signs": self.motor_signs_status_locked()}

    def _joint_test_snapshot(self):
        """Describe the active joint test without changing its state."""
        test = self.joint_test_active
        if test is None:
            return None
        elapsed = self.clock() - test["started_at"]
        return {"name": test["name"], "offset_rad": test["offset"], "elapsed_s": elapsed,
                "total_s": 2 * JOINT_TEST_RAMP_S + JOINT_TEST_HOLD_S, "peak_delta_rad": test["peak_delta"]}

    def _joint_test_abort(self, reason):
        """Stop an active joint test and retain diagnostic evidence."""
        test = self.joint_test_active
        if test is not None:
            self.diagnostics.emit("joint_test_end", joint=test["name"], reason=reason, peak_delta_rad=test["peak_delta"])
            self.joint_test_active = None

    def _joint_test_apply(self, command):
        """Ramp in / hold / ramp out the offset on the tested joint; track the measured displacement."""
        test = self.joint_test_active
        elapsed = self.clock() - test["started_at"]
        ramp, hold = JOINT_TEST_RAMP_S, JOINT_TEST_HOLD_S
        if elapsed < ramp:
            fraction = elapsed / ramp
        elif elapsed < ramp + hold:
            fraction = 1.0
        elif elapsed < 2 * ramp + hold:
            fraction = 1.0 - (elapsed - ramp - hold) / ramp
        else:
            fraction = None
        name = test["name"]
        if self.feedback:
            delta = float(self.feedback.positions[_MOTOR_NAMES.index(name)]) - test["start_position"]
            if abs(delta) > abs(test["peak_delta"]):
                test["peak_delta"] = delta
        if fraction is None:
            self.joint_test_results.setdefault(name, {})["measured_delta_rad"] = test["peak_delta"]
            self._joint_test_abort("completed")
            return
        command.target_angles[name] = command.target_angles[name] + fraction * test["offset"]

    def _calibration_timeout_locked(self, now, operation=None):
        """Only grant the idle lease on fresh, released MCU feedback and no torque-producing request."""
        flags = self.feedback.flags if self.feedback else 0
        if (flags & wire.CALIBRATING and flags & wire.BRIDGE_OK and not flags & (wire.ENABLED | wire.FAULT)
                and now - self.received_at <= FEEDBACK_TIMEOUT_S and not self.held_joints
                and operation not in wire.HOLD_OPERATIONS
                and not (self.service_pending and self.service_pending["operation"] in wire.HOLD_OPERATIONS)):
            return CALIBRATION_RELEASED_TIMEOUT_S
        return CALIBRATION_HEARTBEAT_TIMEOUT_S

    def heartbeat(self):
        """Renew calibration authorization without enabling normal motion."""
        requested_at = self.clock()
        with self.lock:
            self._drain_rx_locked()
            if self.mode != "calibrate":
                self.diagnostics.emit("calibration_heartbeat_rejected", level="WARNING", mode=self.mode,
                                      lock_wait_ms=(self.clock() - requested_at) * MILLISECONDS_PER_SECOND,
                                      interval=SUMMARY_PERIOD_S)
                raise ValueError("Not in calibration mode")
            now = self.clock()
            gap = now - self.service_at
            timeout = self._calibration_timeout_locked(now)
            if gap > timeout:
                self._disarm("Calibration heartbeat expired")
                raise ValueError("Calibration heartbeat expired")
            if gap >= timeout / 2:
                self.diagnostics.emit("calibration_heartbeat_delayed", level="WARNING", gap_ms=gap * MILLISECONDS_PER_SECOND,
                                      lock_wait_ms=(now - requested_at) * MILLISECONDS_PER_SECOND,
                                      service_pending=dict(self.service_pending) if self.service_pending else None)
            self.service_at = now
            return {"ok": True}

    def _track_held_joint_locked(self, reply):
        """Under lock: update held_joints from one matched service reply (see wire.HOLD_OPERATIONS)."""
        if reply["error"]:
            self.held_joints.clear()
        elif reply["operation"] in wire.HOLD_OPERATIONS:
            self.held_joints.add(reply["index"])
        elif reply["operation"] in wire.RELEASE_OPERATIONS:
            self.held_joints.discard(reply["index"])

    def service(self, action, index, confirm=False, kp=None, kd=None, source_id=None):
        """Submit one acknowledged joint operation; never auto-retry mid, gain or ID writes.

        Actions (calibration mode only): read, center, zero (confirm), gains_read, gains_write (confirm),
        enable (torque one joint on at its present position), release (torque one joint off),
        set_id (confirm; rewrite the servo answering at source_id to this joint's configured bus ID),
        reset (confirm; send the factory-reset instruction to the scanned servo at source_id).
        """
        operations = {"zero": wire.ZERO, "center": wire.CENTER, "read": wire.READ,
                      "gains_read": wire.GAINS_READ, "gains_write": wire.GAINS_WRITE,
                      "enable": wire.JOINT_ENABLE, "release": wire.JOINT_RELEASE, "set_id": wire.SET_SERVO_ID,
                      "reset": wire.RESET_SERVO}
        if action not in operations or (action in ("zero", "gains_write", "set_id", "reset") and confirm is not True):
            raise ValueError("Unknown action, or zero calibration / gain write / ID write / reset not confirmed")
        if (source_id is not None) != (action in ("set_id", "reset")):
            raise ValueError("source_id is required by set_id/reset and only accepted by those actions")
        value = 0
        if action in ("set_id", "reset"):
            if type(source_id) is not int or not 0 <= source_id <= SERVO_MAX_DEVICE_ID:
                raise ValueError(f"source_id must be an integer in [0, {SERVO_MAX_DEVICE_ID}]")
            if type(index) is not int or not 0 <= index < len(_MOTOR_IDS):
                raise ValueError("Invalid joint index")
            if action == "set_id" and source_id == _MOTOR_IDS[index]:
                raise ValueError("The servo already has this joint's ID")
            value = source_id
        if action == "gains_write":
            for name, gain, (low, high) in (("kp", kp, SERVO_GAIN_KP_RANGE), ("kd", kd, SERVO_GAIN_KD_RANGE)):
                if type(gain) is not int or not low <= gain <= high:
                    raise ValueError(f"{name} must be an integer in [{low}, {high}]")
            value = wire.encode_gains(kp, kd)
        elif kp is not None or kd is not None:
            raise ValueError("kp/kd are only accepted by gains_write")
        with self.lock:
            self._check_service_ready_locked(operations[action])
            if action == "gains_write":
                self._check_gain_write(index, kp, kd)
            if action == "set_id":
                self._check_id_write_locked(index, source_id)
            if action == "reset":
                self._check_reset_locked(source_id)
            self.service_reply = None
            sequence = self._submit_service_locked(
                operations[action], index, value, action=action,
                **({"source_id": source_id} if action in ("set_id", "reset") else {}),
                **({"kp": kp, "kd": kd} if action == "gains_write" else {}))
            if action == "gains_write":
                self._record_gain_write(index, kp, kd)
            return {"sequence": sequence, "pending": True}

    def _check_service_ready_locked(self, operation=None):
        """Under lock: a service request needs calibration mode, a live heartbeat, MCU acknowledgement, no pending."""
        self._drain_rx_locked()
        now = self.clock()
        if self.mode != "calibrate" or now - self.service_at > self._calibration_timeout_locked(now, operation):
            raise ValueError("Calibration heartbeat required")
        if self.service_pending:
            raise ValueError("A service operation is still pending")
        if not self.feedback or not self.feedback.flags & wire.CALIBRATING or self.clock() - self.received_at > FEEDBACK_TIMEOUT_S:
            raise ValueError("Wait for MCU calibration mode acknowledgement")

    def _submit_service_locked(self, operation, index, value, *, action, source_id=None, **fields):
        """Under lock: send one service packet and make it the pending operation."""
        self.sequence = (self.sequence + 1) & UINT32_MASK
        payload = wire.encode_service(self.sequence, operation, index, value)
        self.service_pending = dict(sequence=self.sequence, operation=operation, index=index, sent_at=self.clock(),
                                    **({"source_id": source_id} if source_id is not None else {}))
        try:
            self.bridge.notify("mozi_service", payload)
            self.diagnostics.emit("service_submitted", action=action, index=index, sequence=self.sequence,
                                  value=value, **fields)
        except Exception:
            self.service_pending = None
            raise
        return self.sequence

    def scan_servos(self):
        """Probe every bus ID (0..SERVO_MAX_DEVICE_ID) for answering servos, read-only, in calibration mode.

        The MCU scans SERVO_SCAN_BLOCK_IDS IDs per request and stops at each ID that answers; each reply submits the
        next request (_scan_reply_locked), so one scan is ~16 requests plus one per servo found, each well inside
        SERVICE_REPLY_TIMEOUT_S.  An ID answered by several servos is reported `shared`: the bus cannot address
        them one at a time, so an ID write from it is refused.
        """
        with self.lock:
            self._check_service_ready_locked()
            self.servo_scan = {"state": "running", "next_id": 0, "max_id": SERVO_MAX_DEVICE_ID, "found": [],
                               "error": 0}
            self._servo_scan_generation = self.motion_generation
            sequence = self._submit_service_locked(wire.SCAN_IDS, 0, 0, action="scan")
            return {"sequence": sequence, "pending": True}

    def _scan_reply_locked(self, reply):
        """Under lock: record one SCAN_IDS reply and continue from the next ID, or finish."""
        scan = self.servo_scan
        if scan is None or scan["state"] != "running":
            return
        if reply["error"]:
            scan.update(state="failed", error=reply["error"])
            self.service_reply = reply  # The MCU released every joint; show it like any failed operation.
            return
        result = wire.decode_scan(reply["value"])
        if result["found"]:
            joint = next((index for index, motor_id in enumerate(_MOTOR_IDS) if motor_id == result["id"]), None)
            scan["found"].append({**{key: result[key]
                                     for key in ("id", "position", "status", "shared", "unstable", "device_error")},
                                  "joint": _MOTOR_NAMES[joint] if joint is not None else None, "joint_index": joint})
        scan["next_id"] = result["id"] + 1
        if scan["next_id"] > SERVO_MAX_DEVICE_ID:
            scan["state"] = "done"
            self.diagnostics.emit("servo_scan", found=scan["found"])
            return
        try:
            self._submit_service_locked(wire.SCAN_IDS, 0, scan["next_id"], action="scan")
        except Exception as exc:  # Bridge down: the scan cannot continue; the tick loop handles the link.
            scan.update(state="failed", error=0, message=str(exc))

    def _scan_renamed_locked(self, source_id, index):
        """Under lock: after a confirmed ID write, the scanned servo at source_id now answers at the joint's ID."""
        if not self.servo_scan or source_id is None:
            return
        for entry in self.servo_scan["found"]:
            if entry["id"] == source_id:
                entry.update(id=_MOTOR_IDS[index], joint=_MOTOR_NAMES[index], joint_index=index)
        self.servo_scan["found"].sort(key=lambda entry: entry["id"])

    def _check_id_write_locked(self, index, source_id):
        """Under lock: refuse an ID write from a shared ID, from an unchecked online joint, or to a target online.

        A source ID that several servos answer cannot be addressed one servo at a time.  A source ID owned by an
        online joint (e.g. an ID written by mistake) may be rewritten only after a completed bus scan in this
        calibration session found exactly one servo there; the MCU probes the source again before writing.  If the
        target joint already answers, its ID is taken; the MCU re-checks the target too.
        """
        scan = self.servo_scan
        scanned = next((entry for entry in (scan or {}).get("found", []) if entry["id"] == source_id), None)
        if scanned and scanned["shared"]:
            raise ValueError(f"Several servos answer at ID {source_id} (bus scan); connect only one of them and scan again")
        mask = self.feedback.mask
        for other, motor_id in enumerate(_MOTOR_IDS):
            if motor_id == source_id and mask & (1 << other):
                fresh = (scan is not None and scan["state"] == "done" and
                         self._servo_scan_generation == self.motion_generation)
                if not (fresh and scanned):
                    raise ValueError(f"ID {source_id} belongs to online joint {_MOTOR_NAMES[other]}; "
                                     "scan the bus in this calibration session first")
        if mask & (1 << index):
            raise ValueError(f"Joint {_MOTOR_NAMES[index]} (ID {_MOTOR_IDS[index]}) already answers on the bus")

    def _check_reset_locked(self, source_id):
        """Under lock: factory reset needs a fresh single-servo scan result and no held joints."""
        if self.held_joints:
            raise ValueError("Release all held joints before resetting a servo")
        scan = self.servo_scan
        fresh = (scan is not None and scan["state"] == "done" and
                 self._servo_scan_generation == self.motion_generation)
        if not fresh:
            raise ValueError("Scan the bus in this calibration session before resetting a servo")
        scanned = next((entry for entry in scan["found"] if entry["id"] == source_id), None)
        if scanned is None:
            raise ValueError(f"No scanned servo at ID {source_id}; scan the bus first")
        if scanned["shared"]:
            raise ValueError(f"Several servos answer at ID {source_id}; connect only one of them and scan again")

    def _check_gain_write(self, index, kp, kd):
        """EEPROM endurance guard: space writes per joint and cap the count that can reach EEPROM."""
        record = self.gain_writes.get(index)
        if record and self.clock() - record["last_at"] < SERVO_GAIN_WRITE_MIN_INTERVAL_S:
            raise ValueError(f"Gain writes to one joint must be {SERVO_GAIN_WRITE_MIN_INTERVAL_S:g} s apart")
        if record and record["count"] >= SERVO_GAIN_WRITE_LIMIT_PER_JOINT and self._gain_write_changes_eeprom(index, kp, kd):
            raise ValueError(f"Gain write limit ({SERVO_GAIN_WRITE_LIMIT_PER_JOINT} per joint) reached; "
                             "restart the app to allow more")

    def _gain_write_changes_eeprom(self, index, kp, kd):
        """Conservatively count unknown or changed persistent gains as a write."""
        known = self.servo_gains.get(index)
        return not known or (known["eeprom_p"], known["eeprom_d"]) != (kp, kd)

    def _record_gain_write(self, index, kp, kd):
        """Record submission time and possible EEPROM wear for one joint."""
        record = self.gain_writes.setdefault(index, {"count": 0, "last_at": 0.0})
        if self._gain_write_changes_eeprom(index, kp, kd):
            record["count"] += 1
        record["last_at"] = self.clock()

    def _servo_gains_snapshot(self):
        """Per joint: last hardware-confirmed gains (None until read) plus write bookkeeping."""
        now = self.clock()
        return [{**({key: value for key, value in self.servo_gains[index].items() if key != "read_at"}
                    | {"age_s": round(now - self.servo_gains[index]["read_at"], 1)}
                    if index in self.servo_gains else {}),
                 "known": index in self.servo_gains,
                 "eeprom_writes": self.gain_writes.get(index, {}).get("count", 0)}
                for index in range(len(_MOTOR_NAMES))]

    # ---- Command preparation & lock-free single-writer transport -----------------------------

    def _prepare_send_locked(self, mode):
        """Under lock: encode one command packet and capture its metadata without doing I/O."""
        self.sequence = (self.sequence + 1) & UINT32_MASK
        sample_us = self.feedback.sample_us if self.feedback else 0
        if mode == wire.TIMED_TARGET and self.command_sample_us is not None:
            # Fresh policy output becomes a timed target at this sample time + apply delay.
            sample_us = self.command_sample_us
        self.command_sample_us = None
        targets_list = [self.targets[name] for name in _MOTOR_NAMES]
        payload = wire.encode_command(self.sequence, sample_us, mode, targets_list, self.kp)
        trace = self.policy_trace
        policy = (trace if mode == wire.TIMED_TARGET and trace and
                  trace["motion_generation"] == self.motion_generation else None)
        changed = self.last_sent_mode != mode
        if changed:
            self.diagnostics.emit("command_send_begin", command_mode=mode, sequence=self.sequence, **self._evidence())
            self.last_sent_mode = mode
        return {
            "sequence": self.sequence,
            "sample_us": sample_us,
            "mode": mode,
            "generation": self.motion_generation,
            "payload": payload,
            "policy": policy,
            "changed": changed,
            "feedback_sequence": self.feedback.sequence if self.feedback else None,
            "has_feedback": self.feedback is not None,
            "received_at": self.received_at,
            "imu_sample_us": self.fusion.previous_us,
            "kp": self.kp,
            "latency_enabled": self.capture.latency_enabled,
        }

    def _transmit_send(self, item, *, _lock_held=False, sender_dequeued_at=None):
        """Outside self.lock: serialize socket notify, then commit send timing/history."""
        mode = item["mode"]
        payload = item["payload"]
        # Exact float32 wire targets, back in the mechanical frame of feedback positions.
        unpacked = _COMMAND_FLOATS.unpack_from(payload, _COMMAND_FLOAT_OFFSET)
        wire_targets = list(wire.decode_joint_positions(unpacked))
        if not _lock_held:
            self._tx_lock.acquire()
        try:
            # Never emit a stale motion command after a disarm or mode transition.
            if mode != wire.DISARM and item["generation"] != self.motion_generation:
                return
            started = self.clock()
            send_cpu = time.thread_time() if item["latency_enabled"] else None
            send_gap_ms = ((started - self.last_send_started_at) * MILLISECONDS_PER_SECOND
                           if self.last_send_started_at is not None else None)
            feedback_age_ms = ((started - item["received_at"]) * MILLISECONDS_PER_SECOND
                               if item["has_feedback"] else None)
            try:
                self.bridge.notify("mozi_command", payload)
            except Exception as exc:
                duration_ms = (self.clock() - started) * MILLISECONDS_PER_SECOND
                with self.lock:
                    self.command_send_ms = duration_ms
                    self.diagnostics.emit("command_send_failed", level="ERROR", interval=SUMMARY_PERIOD_S,
                                          error=str(exc), sequence=item["sequence"], **self._evidence())
                raise
            send_finished = self.clock()
            send_cpu_ms = (time.thread_time() - send_cpu) * MILLISECONDS_PER_SECOND if send_cpu is not None else None
            duration_ms = (send_finished - started) * MILLISECONDS_PER_SECOND
            self.last_send_started_at = started
        finally:
            self._tx_lock.release()

        record = {
            "sequence": item["sequence"], "monotonic_s": started, "command_mode": mode,
            **({"send_finished_monotonic_s": send_finished,
                "send_thread_cpu_ms": send_cpu_ms,
                "send_dispatch_monotonic_s": item.get("dispatch_at"),
                "sender_dequeued_monotonic_s": sender_dequeued_at} if send_cpu_ms is not None else {}),
            "motion_generation": item["generation"],
            "sample_us": item["sample_us"],
            "feedback_sequence": item["feedback_sequence"],
            "feedback_age_ms": feedback_age_ms,
            "send_gap_ms": send_gap_ms,
            "send_duration_ms": duration_ms,
            "targets_rad": wire_targets,
            "policy": item["policy"], "imu_sample_us": item["imu_sample_us"], "kp": item["kp"],
        }
        with self.lock:
            self.sent_command_sequence = item["sequence"]
            self.command_send_ms = duration_ms
            self.command_history.append(record)
            policy = item["policy"]
            if self.capture.wants("command") or (self.capture.enabled and policy and policy["policy_steps"] == 1):
                self.capture.submit("command", record)
            if duration_ms >= POLICY_PERIOD_S * MILLISECONDS_PER_SECOND:
                self.diagnostics.emit("command_transport_slow", level="WARNING", interval=SUMMARY_PERIOD_S,
                                      sequence=item["sequence"], duration_ms=duration_ms)
            if item["changed"]:
                self.diagnostics.emit("command_submitted", command_mode=mode, sequence=item["sequence"],
                                      duration_ms=duration_ms)

    def _start_sender(self):
        """Start the dedicated async sender thread when run() begins."""
        with self._send_cond:
            if self._sender_thread is not None and self._sender_thread.is_alive():
                self._sender_active = True
                return
            self._sender_stop = False
            self._sender_active = True
            self._sender_thread = threading.Thread(target=self._sender_loop, name="mozi-sender", daemon=True)
            self._sender_thread.start()

    def _stop_sender(self, timeout=SENDER_JOIN_TIMEOUT_S):
        """Flush any queued DISARM and join the async sender thread."""
        with self._send_cond:
            self._sender_stop = True
            self._sender_active = False
            self._send_cond.notify_all()
            thread = self._sender_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        with self._send_cond:
            if self._sender_thread is thread:
                self._sender_thread = None

    def _sender_loop(self):
        """Dedicated single sender: preserves ordering, coalesces stale commands, prioritizes DISARM."""
        try:
            if os.environ.get("MOZI_CPU_ISOLATION", "1") != "0" and (os.cpu_count() or 0) >= 4 and hasattr(os, "sched_setaffinity"):
                os.sched_setaffinity(0, {0, 1})
        except OSError:
            pass
        while True:
            with self._send_cond:
                while self._pending_disarm is None and self._pending_cmd is None and not self._sender_stop:
                    self._send_cond.wait(SENDER_IDLE_WAIT_S)
                if self._pending_disarm is not None:
                    item = self._pending_disarm
                    self._pending_disarm = None
                    self._pending_cmd = None
                elif self._pending_cmd is not None and not self._sender_stop:
                    item = self._pending_cmd
                    self._pending_cmd = None
                else:
                    return
                dequeued_at = self.clock() if item["latency_enabled"] else None
            try:
                self._transmit_send(item, sender_dequeued_at=dequeued_at)
            except Exception as exc:
                with self.lock:
                    if self.mode != "disarmed":
                        self._disarm(f"Command transport error: {exc}")

    def _dispatch_send(self, item):
        """Outside self.lock: non-blocking direct fast path when _tx_lock is free, async fallback if busy."""
        if item is None:
            return
        if item["latency_enabled"]:
            item["dispatch_at"] = self.clock()
        if self._sender_active:
            if self._tx_lock.acquire(blocking=False):
                drop = False
                with self._send_cond:
                    if item["mode"] == wire.DISARM:
                        self._pending_cmd = None
                        self._pending_disarm = None
                    elif self._pending_disarm is not None:
                        drop = True
                    else:
                        self._pending_cmd = None
                if drop:
                    self._tx_lock.release()
                    return
                try:
                    self._transmit_send(item, _lock_held=True)
                except Exception as exc:
                    with self.lock:
                        if self.mode != "disarmed":
                            self._disarm(f"Command transport error: {exc}")
                return
            with self._send_cond:
                if self._sender_active:
                    if item["mode"] == wire.DISARM:
                        self._pending_cmd = None
                        self._pending_disarm = item
                    else:
                        self._pending_cmd = item
                    self._send_cond.notify()
                    return
        self._transmit_send(item)

    def _send(self, mode):
        """Encode and transmit one command (compatibility helper for direct callers)."""
        with self.lock:
            item = self._prepare_send_locked(mode)
        self._dispatch_send(item)

    def _finish_tick_mode_locked(self):
        """Determine the wire command mode for the current business mode."""
        return (wire.DISARM if self.mode == "disarmed" else
                wire.TIMED_TARGET if self.mode == "walk" or (self.mode == "play" and self.kp == GAIN_PROFILE_WALK) else
                wire.HOLD if self.mode == "hold" else wire.ARM)

    def _observation(self, *, include_quat=True):
        """Preserve the source observation contract, not just its vector length.

        The source reader returns unfiltered sensor-frame gyro; only projected
        gravity passes through the mounting rotation. Body-frame gyro remains
        available for fusion/display, but is not a substitute model input.
        """
        feedback = self.feedback
        now = self.clock()
        if include_quat:
            q = self.fusion.quaternion
            quat_list = list(q)
            body_quat_list = list(imu_quat_to_body(q))
        else:
            quat_list = []
            body_quat_list = []
        state = RobotState(
            time_s=now - self.started_at, acc=list(self.fusion.acceleration), gyro=list(self.fusion.raw_gyro),
            quat=quat_list, body_quat=body_quat_list,
            projected_gravity=list(self.fusion.gravity_tuple),
            motor_positions=dict(zip(_MOTOR_NAMES, feedback.positions)),
            motor_velocities=dict(zip(_MOTOR_NAMES, feedback.velocities)),
        )
        velocity = self.velocity if now - self.command_at <= COMMAND_TIMEOUT_S else dict.fromkeys(self.velocity, 0.0)
        bundle = self._velocity_bundle()
        return Observation(state, UserInput(set(self.active_moves), scale_velocity(
            velocity, bundle.command_limits if bundle else None)))

    def tick(self):
        """Snapshot under lock, infer without blocking feedback, then recheck and commit."""
        pending_inference = None
        send_item = None
        emit_summary = False
        with self.lock:
            if self.capture.latency_enabled:
                self._tick_lock_probe = (self.clock(), time.thread_time(), _probe_schedstat())
            self._drain_rx_locked()
            now = self.clock()
            blockers = tuple(self._health_blockers())
            if blockers != self.last_health:
                self.diagnostics.emit("health_transition", blockers=list(blockers), interval=SUMMARY_PERIOD_S,
                                      **self._evidence())
                self.last_health = blockers
            if now - self.last_summary_at >= SUMMARY_PERIOD_S:
                self.last_summary_at = now
                emit_summary = True
            if self.mode == "calibrate":
                mcu_fault = self._calibration_fault_locked()
                if now - self.service_at > self._calibration_timeout_locked(now):
                    self._disarm("Calibration heartbeat expired")
                elif mcu_fault and not self.service_pending:
                    # The MCU has released every joint and serves nothing until disarm; a pending request first
                    # gets its error reply (or times out below).
                    self._disarm(mcu_fault)
                elif self.service_pending and now - self.service_pending["sent_at"] > (
                        VERIFIED_WRITE_REPLY_TIMEOUT_S if self.service_pending["operation"] in (wire.ZERO, wire.GAINS_WRITE)
                        else SERVICE_REPLY_TIMEOUT_S):
                    hint = (" (gain operations need the MCU firmware with GAINS_READ/GAINS_WRITE)"
                            if self.service_pending["operation"] in wire.GAIN_OPERATIONS else "")
                    self._disarm("Calibration reply timed out; inspect hardware before retrying" + hint)
                else:
                    send_item = self._prepare_send_locked(wire.MAINTENANCE)
            if send_item is None:
                if self.mode != "disarmed":
                    self._disarm_unhealthy()
                if self.mode == "disarmed":
                    send_item = self._prepare_send_locked(wire.DISARM)
                else:
                    ramping = self.mode not in ("hold", "play") and now - self.ramp_at < NEUTRAL_RAMP_S
                    stale_fallback = (self._current_wake_reason == "fallback" and
                                      self.feedback is not None and
                                      self.feedback.sequence == self._last_inferred_feedback_seq)
                    if ramping:
                        progress = min((now - self.ramp_at) / NEUTRAL_RAMP_S, 1.0)
                        self.targets = {name: self.ramp_initial[name] + progress * (target - self.ramp_initial[name])
                                        for name, target in NEUTRAL_POSE.items()}
                    elif self.mode == "play":
                        if not stale_fallback:
                            pending_inference = self._play_tick()
                    elif self.mode != "hold":
                        observation = self._observation(include_quat=False)
                        if self.mode == "walk":
                            # No policy output means keep the last sent body targets, not neutral.
                            # The head is not policy-driven and keeps its neutral default.
                            ta = dict(self.targets)
                            for joint in _NON_WALK_JOINTS:
                                ta[joint] = NEUTRAL_POSE[joint]
                            command = MotorCommand(ta)
                        else:
                            command = MotorCommand()
                        for name, move in self.moves.items():
                            if name in self.active_moves and move.state == MoveState.INACTIVE:
                                move.state = MoveState.STARTING
                            elif name not in self.active_moves and move.state in (MoveState.STARTING, MoveState.ACTIVE):
                                move.state = MoveState.STOPPING
                            if move.state == MoveState.STARTING:
                                move.on_start(observation, command)
                            elif move.state == MoveState.ACTIVE:
                                if name == "walk":
                                    if not stale_fallback:
                                        inputs = move.prepare_inference(observation)
                                        if inputs is not None:
                                            self._last_inferred_feedback_seq = self.feedback.sequence
                                            pending_inference = _PolicyTick(
                                                move, inputs, self.motion_generation, self._inference_source(),
                                                self.walk_policy or "walk", command)
                                else:
                                    move.step(observation, command)
                            elif move.state == MoveState.STOPPING:
                                move.on_stop(observation, command)
                        if self.mode == "neutral" and self.joint_test_active is not None:
                            self._joint_test_apply(command)
                        if pending_inference is None:
                            self.targets = command.target_angles
                    if pending_inference is None:
                        send_item = self._prepare_send_locked(self._finish_tick_mode_locked())

        if send_item is not None:
            self._dispatch_send(send_item)
        else:
            self._execute_policy(pending_inference)
        if emit_summary:
            with self.lock:
                summary_blockers = list(self._health_blockers())
                summary_ev = self._evidence()
            self.diagnostics.emit("chain_summary", blockers=summary_blockers, **summary_ev)

    def _runaway_trip_locked(self, move, policy_record):
        """Under lock: the walk policy ran away -> never send its targets; freeze at the measured pose (hold)."""
        details = dict(move.runaway)
        if policy_record is not None:
            policy_record.update(committed=False, reason="runaway_guard")
            self.capture.submit("policy", policy_record)
        self.diagnostics.emit("policy_runaway_guard", level="ERROR", **details, **self._evidence())
        self.targets = dict(zip(_MOTOR_NAMES, self.feedback.positions))
        self.active_moves.clear()
        self.kp = GAIN_PROFILE_DEFAULT
        for other in self.moves.values():
            other.abort()
        self.mode = "hold"
        self.motion_generation += 1
        self._last_inferred_feedback_seq = None
        self.runaway_needs_neutral = True
        self.fault = (f"Policy runaway guard: {details['reason']} (max |raw| {details['raw_max_abs']:.2f} rad at "
                      f"{details['raw_max_joint']}); holding the measured pose")
        self.fault_details = details
        return self._prepare_send_locked(self._finish_tick_mode_locked())

    def _inference_source(self):
        """Capture the feedback and IMU timestamps associated with inference."""
        now = self.clock()
        if self.capture.latency_enabled:
            self._snapshot_probe = (now, time.thread_time(), _probe_schedstat())
        return {
            "feedback_sequence": self.feedback.sequence,
            "feedback_sample_us": self.feedback.sample_us,
            "imu_sample_us": self.fusion.previous_us,
            "snapshot_monotonic_s": now,
            "feedback_received_monotonic_s": self.received_at,
            "feedback_age_ms": (now - self.received_at) * MILLISECONDS_PER_SECOND,
            "imu_age_ms": (now - self.imu_received_at) * MILLISECONDS_PER_SECOND,
        }

    def _play_tick(self):
        """Under lock: approach the start pose, finish the clip, or take a lightweight sensor snapshot.

        Observation assembly (PolicyPlayer.prepare) is pure/transactional and runs outside
        self.lock alongside ONNX inference, cutting pre-inference lock hold to < 30 us.
        """
        player, now = self.player, self.clock()
        player.sync_clock(now)
        stage = player.stage(now)
        if stage in (APPROACH, SETTLE):
            self.kp = GAIN_PROFILE_DEFAULT
            self.targets = player.ramp_targets(now)
            return None
        if stage == FINISHED:
            # Hold the final commanded pose; leaving hold requires an explicit request.
            self._end_playback("completed")
            self.mode = "hold"
            self.kp = GAIN_PROFILE_DEFAULT
            self.motion_generation += 1
            self._last_inferred_feedback_seq = None
            return None
        self.kp = GAIN_PROFILE_WALK
        gravity_body = self.fusion.gravity_tuple
        if gravity_body[Z_AXIS] < player.spec.min_gravity_z:
            # Below the lower attitude window (handstand not yet inverted): a deliberate wait, not a fall.
            # Hold the last targets and the reference clock without counting toward the fall abort.
            self._play_fall_since = None
            return None
        if gravity_body[Z_AXIS] > player.spec.fall_gravity_z:
            self._record_playback_sample_locked(player.reference_index(), gravity_body)
            if self._play_fall_since is None:
                self._play_fall_since = now
            elif now - self._play_fall_since >= PLAY_FALL_ABORT_S:
                # Sustained fall: end playback permanently and hold measured pose so picking the
                # robot back up never unexpectedly resumes motion in the operator's hands.
                self._end_playback("attitude_limit")
                self.targets = dict(zip(_MOTOR_NAMES, self.feedback.positions))
                self.mode = "hold"
                self.kp = GAIN_PROFILE_DEFAULT
                self.motion_generation += 1
                self._last_inferred_feedback_seq = None
            return None  # Brief glitch (< PLAY_FALL_ABORT_S): keep last targets and reference clock.
        self._play_fall_since = None
        self._last_inferred_feedback_seq = self.feedback.sequence
        gyro = tuple(self.fusion.raw_gyro)
        sensors = {"gyro_sensor": gyro, "gyro_body": sensor_to_body_tuple(gyro), "gravity_body": gravity_body,
                   "positions_tuple": self.feedback.positions, "velocities_tuple": self.feedback.velocities,
                   "encoder_velocities_tuple": self.encoder_velocities}
        return _PolicyTick(player, sensors, self.motion_generation, self._inference_source(), player.spec.name)

    def _execute_policy(self, tick):
        """Run one actor outside the lock. Recheck session and sensor health before sending targets."""
        controller, generation, source = tick.controller, tick.generation, tick.source
        playback = tick.command is None
        mode = "play" if playback else "walk"
        started = self.clock()
        first_inference = self.inference_generation != generation
        if first_inference:
            self.inference_generation = generation
            self.diagnostics.emit("policy_inference_begin", motion_generation=generation, policy=tick.policy)
        timing_enabled = self.capture.latency_enabled
        infer_cpu = time.thread_time() if timing_enabled else None
        infer_entered = self.clock()
        details = {"policy": tick.policy}
        try:
            if playback:
                inputs, pending, step = controller.prepare(tick.sample)
                details["playback_step"] = step
            else:
                inputs = tick.sample
            action = controller.infer(inputs)
            infer_returned = self.clock()
            infer_cpu_ms = (time.thread_time() - infer_cpu) * MILLISECONDS_PER_SECOND if timing_enabled else None
        except Exception as exc:
            disarm_item = None
            with self.lock:
                self.diagnostics.emit("policy_inference_error", level="ERROR", motion_generation=generation,
                                      error=str(exc), traceback=traceback.format_exc())
                if generation == self.motion_generation:
                    self._disarm(f"Control error: {exc}")
                    disarm_item = self._prepare_send_locked(wire.DISARM)
            if disarm_item is not None:
                self._dispatch_send(disarm_item)
            return

        # Pack observation and action into untracked C float32 arrays outside self.lock
        # (eliminates ~963 PyFloat allocations/tick and removes ~120k floats from Gen-2 GC).
        obs_list = _to_float32_array(inputs[0])
        act_list = _to_float32_array(action)

        out_send = None
        lock_requested_at = self.clock() if timing_enabled else None
        with self.lock:
            lock_acquired_at = self.clock() if timing_enabled else None
            self._drain_rx_locked()
            commit_lock_at = self.clock()
            self.policy_inference_ms = (commit_lock_at - started) * MILLISECONDS_PER_SECOND
            capture_policy = self.capture.wants("policy") or (first_inference and self.capture.enabled)
            policy_record = ({**source, **details, "motion_generation": generation, "observation": obs_list,
                              "raw_action": act_list, "duration_ms": self.policy_inference_ms,
                              **({"infer_started_monotonic_s": infer_entered, "infer_returned_monotonic_s": infer_returned,
                                  "commit_lock_monotonic_s": commit_lock_at,
                                  "inference_wall_ms": (infer_returned - infer_entered) * MILLISECONDS_PER_SECOND,
                                  "inference_thread_cpu_ms": infer_cpu_ms,
                                  "commit_lock_requested_monotonic_s": lock_requested_at,
                                  "commit_lock_acquired_monotonic_s": lock_acquired_at,
                                  "post_inference_pack_ms": (lock_requested_at - infer_returned) * MILLISECONDS_PER_SECOND,
                                  "commit_mutex_wait_ms": (lock_acquired_at - lock_requested_at) * MILLISECONDS_PER_SECOND,
                                  "commit_rx_drain_ms": (commit_lock_at - lock_acquired_at) * MILLISECONDS_PER_SECOND,
                                  "post_inference_lock_wait_ms": (commit_lock_at - infer_returned) * MILLISECONDS_PER_SECOND}
                                 if timing_enabled else {}),
                              "committed": False, "reason": "session_changed"}
                             if capture_policy else None)
            if (generation != self.motion_generation or self.mode != mode
                    or controller is not (self.player if playback else self.moves["walk"])):
                if policy_record is not None:
                    self.capture.submit("policy", policy_record)
                self.diagnostics.emit("policy_result_discarded", motion_generation=generation,
                                      current_generation=self.motion_generation, reason="session_changed")
                return
            if first_inference:
                self.diagnostics.emit("policy_inference_end", motion_generation=generation, policy=tick.policy,
                                      duration_ms=self.policy_inference_ms)
            expired = ("policy_inference_timeout",) if self.clock() - started >= FEEDBACK_TIMEOUT_S else ()
            if self._disarm_unhealthy(expired):
                if policy_record is not None:
                    policy_record["reason"] = "unhealthy_or_expired"
                    self.capture.submit("policy", policy_record)
                out_send = self._prepare_send_locked(wire.DISARM)
            else:
                gravity = self.fusion.gravity_tuple
                limit = (controller.spec.fall_gravity_z if playback else
                         getattr(controller, "_projected_gravity_z_threshold", FALL_GRAVITY_Z_THRESHOLD))
                low = controller.spec.min_gravity_z if playback else MIN_GRAVITY_Z_OFF
                if low <= gravity[Z_AXIS] <= limit:
                    if playback:
                        self.targets = controller.commit(action, pending, step)
                        self._record_playback_sample_locked(controller.reference_index(), gravity,
                                                            inference_ms=self.policy_inference_ms)
                    else:
                        controller.apply_action(action, tick.command)
                        if getattr(controller, "runaway", None) is not None:
                            out_send = self._runaway_trip_locked(controller, policy_record)
                    if out_send is None:
                        self.command_sample_us = source["feedback_sample_us"]
                        self.policy_trace = {**source, **details, "motion_generation": generation,
                                             "policy_steps": controller.inference_count,
                                             "observation": obs_list, "raw_action": act_list}
                        if policy_record is not None:
                            policy_record.update(committed=True, reason="committed", policy_steps=controller.inference_count)
                        if first_inference:
                            self.diagnostics.emit("policy_action_committed", motion_generation=generation,
                                                  policy=tick.policy, policy_steps=controller.inference_count)
                else:
                    if playback and self._play_fall_since is None:
                        self._play_fall_since = self.clock()
                    if policy_record is not None:
                        policy_record["reason"] = "attitude_limit"
                if out_send is None:
                    if not playback:
                        self.targets = tick.command.target_angles
                    if policy_record is not None:
                        self.capture.submit("policy", policy_record)
                    out_send = self._prepare_send_locked(self._finish_tick_mode_locked())
        if out_send is not None:
            self._dispatch_send(out_send)


    def _ensure_static_status(self, policy_bundles):
        """Cache static status metadata and its pre-serialized JSON fragment across polls."""
        if policy_bundles != self._cached_policy_bundles:
            self._cached_policy_bundles = policy_bundles
            self._cached_policy_summaries = [bundle.summary() for bundle in policy_bundles]
        static_key = (
            policy_bundles, SERVO_LIVE_KP, IMU_CHIP_LPF_CTRL5,
            POLICY_IMU_OVERRIDE, POLICY_GYRO_SCALE, AUTO_POLICY_RAM_GAINS,
            BATTERY_LOW_WARN_V, SERVO_TEMP_WARN_C,
        )
        if static_key != self._cached_static_status_key:
            static_dict = {
                "name": "mozi", "servo_model": "Feetech 1910", "imu_model": IMU_MODEL,
                "servo_gain_mode": "eeprom", "servo_live_kp": SERVO_LIVE_KP,
                "imu_chip_lpf_ctrl5": IMU_CHIP_LPF_CTRL5,
                "policy_target_limits": _STATIC_TARGET_LIMITS,
                "policy_imu_override": POLICY_IMU_OVERRIDE, "policy_gyro_scale": POLICY_GYRO_SCALE,
                "current_feedback_available": False,
                "software_current_protection_available": False,
                "joints": list(_MOTOR_NAMES), "ids": list(_MOTOR_IDS),
                "policies": self._cached_policy_summaries,
                "gravity_z_limit": FALL_GRAVITY_Z_THRESHOLD,
                "fusion_method": IMU_FUSION_METHOD, "policy_gyro_filter": POLICY_GYRO_FILTER,
                "servo_gain_limits": _STATIC_GAIN_LIMITS,
                "auto_policy_ram_gains": AUTO_POLICY_RAM_GAINS,
                "battery_low_warn_v": BATTERY_LOW_WARN_V,
                "servo_temp_warn_c": SERVO_TEMP_WARN_C,
            }
            self._cached_static_status_dict = static_dict
            self._cached_static_status_json = json.dumps(
                static_dict, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )[1:-1]
            self._cached_static_status_key = static_key
            self._cached_static_status_version = (self._cached_static_status_version[0] + 1,
                                                  self._cached_static_status_json)
        return self._cached_static_status_dict, self._cached_static_status_json

    def _recent_servo_mask(self, now):
        """Display only: joints heard from in the last two seconds, including between HTTP polls."""
        return sum(1 << i for i, seen in enumerate(self._servo_last_seen) if now - seen <= 2.0)

    def _status_parts(self, timing=None):
        """Snapshot lightweight state under lock, then assemble dynamic + cached static parts outside lock."""
        if timing is not None:
            timing["lock_requested_monotonic_s"] = self.clock()
        with self.lock:
            if timing is not None:
                timing["lock_acquired_monotonic_s"] = self.clock()
            self._drain_rx_locked()
            if timing is not None:
                timing["rx_drained_monotonic_s"] = self.clock()
            now = self.clock()
            if (self.gyro_calibration.state == "collecting"
                    and now - self.imu_received_at > IMU_TIMEOUT_S):
                self.gyro_calibration.fail("IMU stream timed out")
            if self.accel_calibration.collecting and now - self.imu_received_at > IMU_TIMEOUT_S:
                self.accel_calibration.fail_capture("IMU stream timed out")
            feedback = self.feedback
            recent_servo_mask = self._recent_servo_mask(now)
            base_blockers = self._health_blockers()
            walk_blockers = self._walk_blockers(base_blockers=base_blockers, now=now)
            play_blockers = self._play_blockers(base_blockers=base_blockers, now=now)
            snap = (
                now,
                feedback,
                self.mode,
                self.fault,
                self.fault_details,
                self.policy_inference_ms,
                self.mcu_diagnostic,
                self.mcu_diagnostic_at,
                self.fusion.ready,
                self.fusion.previous_us is not None,
                self.fusion.gravity_tuple,
                self.fusion.gyro_tuple,
                tuple(self.fusion.acceleration),
                tuple(self.fusion.raw_gyro),
                tuple(self.uncorrected_gyro),
                self.received_at,
                self.imu_received_at,
                self.command_at,
                self.ramp_at,
                dict(self.velocity),
                tuple(self.targets.values()),
                self.kp,
                base_blockers,
                walk_blockers,
                play_blockers,
                self._policy_steps(),
                getattr(self.moves.get("walk"), "runaway_trips", 0),
                self.runaway_needs_neutral,
                self.moves["walk"].state,
                self.walk_policy,
                self._velocity_bundle(),
                self._gyro_frame(),
                tuple(self.policies.values()),
                dict(self.policy_errors),
                self.player.progress(now) if self.player else None,
                self.last_playback,
                self.sent_command_sequence,
                self.imu_gaps,
                self.overruns,
                self.invalid_feedback,
                self.service_pending,
                self.service_reply,
                sorted(self.held_joints),
                self._servo_gains_snapshot(),
                self._joint_test_snapshot(),
                self.gyro_calibration.status(),
                dict(self.latency_status),
                self.accel_calibration.status(),
                list(self.servo_missing_counts),
                list(self.servo_voltages_v),
                list(self.servo_temps_c),
                list(self.servo_loads_pct),
                self.telemetry_at,
                list(self.mcu_targets),
                self._gyro_drift_warning_locked(now),
                self._live_gains_active,
                copy.deepcopy(self.servo_scan),
            )
            if timing is not None:
                timing["lock_released_monotonic_s"] = self.clock()

        # Assemble the JSON payload completely outside self.lock.
        (now, feedback, mode, fault, fault_details, policy_inference_ms,
         mcu_diagnostic, mcu_diagnostic_at, fusion_ready, imu_sample_received,
         gravity_t, gyro_t, acc_t, raw_gyro_t, uncorr_gyro_t,
         received_at, imu_received_at, command_at, ramp_at,
         velocity, target_vals, kp, base_blockers, walk_blockers, play_blockers,
         policy_steps, runaway_trips, runaway_needs_neutral, walk_state, walk_policy, active_gait, gyro_frame,
         policy_bundles, policy_errors, playback, last_playback,
         sent_command_sequence, imu_gaps, overruns, invalid_feedback,
         service_pending, service_reply, held_joints, servo_gains,
         joint_test_snap, gyro_cal_status, latency_status, accel_cal_status,
         servo_missing_counts, servo_voltages_v, servo_temps_c, servo_loads_pct,
         telemetry_at, mcu_targets, gyro_drift_warning, live_gains_active, servo_scan) = snap

        valid_v = [v for v in servo_voltages_v if v is not None]
        valid_t = [t for t in servo_temps_c if t is not None]
        max_load = max((abs(v) for v in servo_loads_pct), default=0.0)

        acceleration_norm_g = (math.sqrt(acc_t[0] * acc_t[0] + acc_t[1] * acc_t[1] + acc_t[2] * acc_t[2])
                               if imu_sample_received else None)
        imu_age_ms = (now - imu_received_at) * MILLISECONDS_PER_SECOND if imu_received_at else None
        input_fresh = now - command_at <= COMMAND_TIMEOUT_S
        effective_velocity = velocity if input_fresh and mode == "walk" and not walk_blockers else dict.fromkeys(VELOCITY_AXES, 0.0)
        static_dict, static_json = self._ensure_static_status(policy_bundles)
        dynamic_dict = {
            "gyro_calibration": gyro_cal_status,
            "accel_calibration": accel_cal_status,
            "uncorrected_gyro_rad_s": list(uncorr_gyro_t),
            "imu_accel_offset_g": accel_cal_status["offset_g"],
            "imu_accel_scale": accel_cal_status["scale"],
            "mode": mode, "fault": fault, "healthy": not base_blockers,
            "fault_details": fault_details, "policy_inference_ms": policy_inference_ms,
            "diagnostics": self.diagnostics.snapshot(include_events=False),
            "capture": {**self.capture.snapshot(), "latency": latency_status},
            "mcu_diagnostic": mcu_diagnostic,
            "mcu_diagnostic_age_ms": ((now - mcu_diagnostic_at) * MILLISECONDS_PER_SECOND
                                      if mcu_diagnostic_at is not None else None),
            "imu_ready": fusion_ready, "enabled": bool(feedback and feedback.flags & wire.ENABLED),
            "feedback_age_ms": round((now - received_at) * MILLISECONDS_PER_SECOND, 1) if feedback else None,
            "positions": list(feedback.positions) if feedback else [],
            "velocities": list(feedback.velocities) if feedback else [],
            "mcu_targets": mcu_targets,
            "targets": [float(value) for value in target_vals], "kp": kp,
            "health_blockers": base_blockers, "walk_blockers": walk_blockers,
            "walk_ready": not walk_blockers,
            "walk_getup": ({"model_sha256": self.default_walk.bundle.model_sha256,
                            "getting_up": bool(getattr(self.default_walk, "getting_up", False)),
                            "getup_count": int(getattr(self.default_walk, "getup_count", 0))}
                           if getattr(self.default_walk, "walk_getup", False) else None),
            "policy_steps": policy_steps,
            "policy_runaway_trips": runaway_trips,
            "runaway_needs_neutral": runaway_needs_neutral,
            "policy_state": (("starting" if playback["stage"] in (APPROACH, SETTLE) else "running")
                             if playback else
                             "inactive" if mode != "walk" else "blocked" if walk_blockers else
                             "running" if walk_state == MoveState.ACTIVE else "starting"),
            "active_velocity_policy": walk_policy if mode == "walk" else None,
            "policy_errors": policy_errors,
            "play_blockers": play_blockers, "play_ready": not play_blockers,
            "playback": playback, "last_playback": last_playback,
            "projected_gravity": list(gravity_t),
            "acceleration_g": list(acc_t), "gyro_rad_s": list(uncorr_gyro_t),
            "policy_gyro_rad_s": list(sensor_to_body_tuple(raw_gyro_t) if gyro_frame == "body" else raw_gyro_t),
            "body_gyro_rad_s": list(gyro_t),
            "policy_gyro_frame": gyro_frame,
            "acceleration_ms2": [value * STANDARD_GRAVITY_MS2 for value in acc_t],
            "acceleration_norm_ms2": (acceleration_norm_g * STANDARD_GRAVITY_MS2
                                      if acceleration_norm_g is not None else None),
            "imu_sample_received": imu_sample_received,
            "imu_age_ms": imu_age_ms,
            "imu_sample_fresh": bool(imu_age_ms is not None and
                                     imu_age_ms <= IMU_TIMEOUT_S * MILLISECONDS_PER_SECOND and
                                     now - received_at <= FEEDBACK_TIMEOUT_S and
                                     feedback and feedback.flags & wire.IMU_OK),
            "acceleration_norm_g": acceleration_norm_g,
            "input_fresh": input_fresh, "requested_velocity": velocity,
            "effective_velocity": scale_velocity(effective_velocity, active_gait.command_limits if active_gait else None),
            "neutral_remaining_s": max(0.0, NEUTRAL_RAMP_S - (now - ramp_at)) if mode == "neutral" else 0.0,
            "sent_command_sequence": sent_command_sequence,
            "mcu_invalid_commands": feedback.invalid if feedback else 0,
            "calibration_acknowledged": bool(feedback and feedback.flags & wire.CALIBRATING and
                                            now - received_at <= FEEDBACK_TIMEOUT_S),
            "hardware_ready": bool(feedback and feedback.flags & wire.HARDWARE_READY),
            "imu_gaps": imu_gaps,
            "mask": feedback.mask if feedback else 0, "command_sequence": feedback.command_sequence if feedback else 0,
            "overrange_joints": ([name for index, name in enumerate(MOTOR_TO_ID) if feedback.overrange >> index & 1]
                                 if feedback and feedback.overrange else []),
            "feedback_degraded": bool(feedback and feedback.flags & wire.FEEDBACK_DEGRADED),
            "feedback_degraded_age_ms": (feedback.degraded_age_ms +
                max(0, now - received_at) * MILLISECONDS_PER_SECOND
                if feedback and feedback.flags & wire.FEEDBACK_DEGRADED else None),
            "overruns": overruns, "mcu_overruns": feedback.overruns if feedback else 0,
            "report_drops": feedback.drops if feedback else 0, "invalid_feedback": invalid_feedback,
            "service_pending": service_pending, "service_reply": service_reply, "held_joints": held_joints,
            "servo_scan": servo_scan,
            "servo_gains": servo_gains,
            "live_gains_active": live_gains_active,
            "servo_missing_counts": servo_missing_counts,
            "recent_servo_mask": recent_servo_mask,
            "servo_voltages_v": servo_voltages_v,
            "servo_temps_c": servo_temps_c,
            "servo_loads_pct": servo_loads_pct,
            "battery_min_v": min(valid_v) if valid_v else None,
            "servo_max_temp_c": max(valid_t) if valid_t else None,
            "servo_max_load_pct": round(max_load, 1) if telemetry_at is not None else None,
            "telemetry_age_ms": round((now - telemetry_at) * MILLISECONDS_PER_SECOND, 1) if telemetry_at is not None else None,
            "gyro_drift_warning": gyro_drift_warning,
            "joint_test": joint_test_snap,
        }
        return dynamic_dict, static_dict, static_json

    def status(self):
        """Snapshot lightweight state under lock, then assemble the JSON dict outside lock."""
        dynamic_dict, static_dict, _ = self._status_parts()
        return {**dynamic_dict, **static_dict}

    def _motion_status(self, timing):
        """Read fresh walking controls without running the full diagnostics snapshot."""
        if timing is not None:
            timing["lock_requested_monotonic_s"] = self.clock()
        with self.lock:
            if timing is not None:
                timing["lock_acquired_monotonic_s"] = self.clock()
            now = self.clock()
            doc = {"mode": self.mode}
            if self.mode == "walk":
                feedback = self.feedback
                health = self._health_blockers()
                blockers = self._walk_blockers(base_blockers=health, now=now)
                doc.update(
                    healthy=not health, walk_ready=not blockers, walk_blockers=blockers,
                    fault=self.fault, fault_details=self.fault_details,
                    active_velocity_policy=self.walk_policy,
                    policy_state=("blocked" if blockers else "running"
                                  if self.moves["walk"].state == MoveState.ACTIVE else "starting"),
                    feedback_age_ms=round((now - self.received_at) * MILLISECONDS_PER_SECOND, 1) if feedback else None,
                    mask=feedback.mask if feedback else 0, imu_ready=self.fusion.ready,
                    recent_servo_mask=self._recent_servo_mask(now),
                    enabled=bool(feedback and feedback.flags & wire.ENABLED),
                    hardware_ready=bool(feedback and feedback.flags & wire.HARDWARE_READY),
                )
                latency_status = dict(self.latency_status)
            if timing is not None:
                timing["lock_released_monotonic_s"] = self.clock()
        if doc["mode"] == "walk":
            doc["capture"] = {**self.capture.snapshot(), "latency": latency_status}
        return doc

    def status_payload(self, *, motion_only=False, static_version=None):
        """Control-process half of /api/status: (dynamic dict, static version, static JSON fragment or None).

        The web process formats the JSON (join_status_json), so float repr never runs under this process's GIL.
        The ~25 KB static fragment is sent only when the caller's cached `static_version` is stale; a version of
        None means "do not cache" (the fragment changed while this call assembled it)."""
        session = self.capture.session_id if self.capture.latency_enabled else None
        timing = ({"stage": "http_status", "view": "motion" if motion_only else "full",
                   "started_monotonic_s": self.clock()} if session else None)
        if motion_only:
            dynamic_dict, version, static_json = self._motion_status(timing), None, None
        else:
            dynamic_dict, _, static_json = self._status_parts(timing)
            version, cached_json = self._cached_static_status_version
            if cached_json is not static_json:
                version = None
            elif version == static_version:
                static_json = None
        if timing is not None:
            timing["serialized_started_monotonic_s"] = self.clock()
            self.capture.submit("host_timing", {**timing, "ended_monotonic_s": self.clock(),
                                                "mode": dynamic_dict["mode"]}, expected_session_id=session)
        return dynamic_dict, version, static_json

    def status_json(self, *, motion_only=False) -> str:
        """Single-process /api/status body (tests and tools); the app's web process uses status_payload."""
        dynamic_dict, _, static_json = self.status_payload(motion_only=motion_only)
        return join_status_json(dynamic_dict, static_json if not motion_only else None)

    def receive_trace(self, payload):
        """Capture a bounded MCU-side first-policy transaction without controlling motion."""
        try:
            trace = wire.decode_trace(payload)
            if self.capture.enabled:
                self.capture.submit("mcu_trace", {**trace, "host_received_monotonic_s": self.clock()})
        except (ValueError, TypeError) as exc:
            self.diagnostics.emit("mcu_trace_invalid", level="WARNING", error=str(exc))

    def receive_latency(self, payload):
        """Receive additive MCU evidence. Tokens prevent an old batch entering a new file."""
        try:
            batch = wire.decode_latency(payload)
            if not self.capture.latency_receiving or batch["token"] != self.latency_token:
                return
            previous = self.latency_status.get("emitted_us")
            if previous is not None and not wire.newer(batch["emitted_us"], previous):
                return
            self.latency_status = {"firmware_acknowledged": True, "token": batch["token"],
                                   "mcu_dropped": batch["dropped"], "active": batch["active"],
                                   "emitted_us": batch["emitted_us"]}
            self.capture.submit("mcu_latency", {**batch, "host_received_monotonic_s": self.clock()})
            self.capture.note_latency_status(batch["dropped"], batch["drained"])
        except (ValueError, TypeError) as exc:
            self.diagnostics.emit("mcu_latency_invalid", level="WARNING", error=str(exc))

    def configure_capture(self, enabled, profile="balanced", duration_s=CAPTURE_DEFAULT_SECONDS):
        """Web-controlled recording only; does not arm, disarm or alter policy state."""
        if not isinstance(enabled, bool):
            raise ValueError("Capture enabled must be boolean")
        with self.lock:
            self._drain_rx_locked()
            if not enabled:
                if self.capture.profile == "latency" and self.latency_token:
                    self.bridge.notify("mozi_latency_config", wire.LATENCY_CONFIG.pack(wire.LATENCY_MAGIC, self.latency_token, 0))
                else:
                    self.bridge.notify("mozi_trace_config", wire.TRACE_CONFIG.pack(0))
                return self.capture.stop()
            move = self.moves["walk"]
            walk_actor = move.bundle
            gyro_frame = self._gyro_frame()
            metadata = {
                **self.diagnostics.identity, "run_id": self.diagnostics.run_id,
                "servo_model": "Feetech 1910", "imu_model": IMU_MODEL,
                "servo_gain_mode": "eeprom", "servo_live_kp": SERVO_LIVE_KP, "servo_gains": self._servo_gains_snapshot(), "imu_chip_lpf_ctrl5": IMU_CHIP_LPF_CTRL5, "imu_accel_offset_g": self.accel_calibration.offset.tolist(), "imu_accel_scale": self.accel_calibration.scale.tolist(), "accel_calibration": self.accel_calibration.brief(), "policy_target_limits": _STATIC_TARGET_LIMITS,
                "policy_imu_override": POLICY_IMU_OVERRIDE, "policy_gyro_scale": POLICY_GYRO_SCALE,
                "current_feedback_available": False,
                "software_current_protection_available": False,
                "joints": list(_MOTOR_NAMES), "ids": list(_MOTOR_IDS),
                "motor_signs": [self.motor_signs[name] for name in _MOTOR_NAMES],
                "motor_sign_overrides": dict(self.motor_sign_overrides),
                "observation_dof_order": list(move.joints),
                "action_scale": np.asarray(move.action_scale).tolist(), "default_pose_rad": dict(move._default_pose),
                "imu_mount_quaternion": IMU_MOUNT_QUAT, "fusion_method": IMU_FUSION_METHOD,
                "imu_mount_quaternion_role": "virtual_policy_sensor_to_body",
                "policy_gyro_frame": gyro_frame, "policy_gyro_filter": POLICY_GYRO_FILTER,
                "gravity_tau_s": IMU_GRAVITY_TAU_S, "gyro_alpha": IMU_GYRO_ALPHA,
                "policy_period_s": POLICY_PERIOD_S, "initial_state": self._evidence(),
                "walk_inference": {"model": walk_actor.path.name, "sha256": walk_actor.model_sha256,
                                   "backend": walk_actor.inference_backend,
                                   "backend_error": walk_actor.inference_backend_error},
                "python_switch_interval_s": sys.getswitchinterval(), "rt_threads": rt_threads.name_threads(),
                "policy_apply_delay_s": POLICY_APPLY_DELAY_S,
                "joint_zero_offset_rad": dict(JOINT_ZERO_OFFSET_RAD),
                "host_motor_sign_override": dict(HOST_MOTOR_SIGN_OVERRIDE),
                "latency_contract": {"version": wire.LATENCY_MAGIC.decode("ascii"), "requested": profile == "latency",
                    "policy_observations_included": profile != "latency",
                    "zero_rate_means": "every event", "firmware_ack_required": profile == "latency"},
                "policy_target_margin_rad": POLICY_TARGET_MARGIN_RAD,
                "policy_bundles": [bundle.summary() for bundle in self.policies.values()],
                "time_contract": "UTC wall-clock anchor; host monotonic seconds; wrapping MCU uint32 microseconds",
                "units": {"acceleration": "g", "gyro": "rad/s", "joint": "rad", "velocity": "rad/s"},
            }
            result = self.capture.start(metadata, profile=profile, duration_s=duration_s)
            try:
                if profile == "latency":
                    self.latency_token = int(self.capture.session_id[:LATENCY_TOKEN_HEX_DIGITS], HEX_BASE) or 1
                    self.latency_status = {"firmware_acknowledged": False, "token": self.latency_token}
                    stop_packet = wire.LATENCY_CONFIG.pack(wire.LATENCY_MAGIC, self.latency_token, 0)
                    # Byte/time caps also stop extra MCU traffic; never notify from
                    # a recorder producer or while holding its queue lock.
                    self.capture.on_stop = lambda: self.bridge.notify("mozi_latency_config", stop_packet)
                    self.bridge.notify("mozi_latency_config", wire.LATENCY_CONFIG.pack(
                        wire.LATENCY_MAGIC, self.latency_token, max(1, int(duration_s * MILLISECONDS_PER_SECOND))))
                else:
                    self.latency_status = {}
                    self.bridge.notify("mozi_trace_config", wire.TRACE_CONFIG.pack(max(1, int(duration_s * MILLISECONDS_PER_SECOND))))
            except Exception:
                self.capture.stop()
                raise
            return result

    def diagnostic_report(self):
        """Export on demand instead of streaming the event ring in every web poll."""
        status_doc = self.status()
        with self.lock:
            self._drain_rx_locked()
            return {**status_doc, "diagnostics": self.diagnostics.snapshot(),
                    "servo_diagnostic": self.servo_diagnostic,
                    "servo_diagnostic_age_ms": ((self.clock() - self.servo_diagnostic_at) * MILLISECONDS_PER_SECOND
                                                if self.servo_diagnostic_at is not None else None),
                    "fault_events": list(self.fault_events),
                    "command_history": list(self.command_history),
                    "feedback_history": list(self.feedback_history),
                    "fault_command_history": list(self.fault_command_history),
                    "mcu_fault_contexts": list(self.mcu_fault_contexts)}

    def run(self):
        """Feedback-triggered scheduling: one tick per POLICY_PERIOD_S of MCU time, started as soon as the state
        packet that completes the period has been admitted (fresh joints + IMU, no timer phase or sleep jitter).
        A timer fallback (POLICY_FALLBACK_PERIOD_S) keeps disarm/keepalive commands flowing without feedback."""
        try:
            if os.environ.get("MOZI_CPU_ISOLATION", "1") != "0" and (os.cpu_count() or 0) >= 4 and hasattr(os, "sched_setaffinity"):
                os.sched_setaffinity(0, {2, 3})
        except OSError:
            pass
        self._start_sender()
        rt_threads.name_threads()
        last_start = None
        last_named = self.clock()
        try:
            while not self.stop_event.is_set():
                want_gc_pause = self.mode in POLICY_MODES
                if want_gc_pause and not self._gc_paused:
                    gc.collect(0)
                    gc.disable()
                    self._gc_paused = True
                elif not want_gc_pause and self._gc_paused:
                    gc.enable()
                    self._gc_paused = False
                wake_reason = "initial"
                if last_start is not None:
                    wake_reason = "already_due"
                    remaining = last_start + POLICY_FALLBACK_PERIOD_S - self.clock()
                    if remaining > 0:
                        wake_reason = "feedback" if self.tick_event.wait(remaining) else "fallback"
                self.tick_event.clear()
                if self.stop_event.is_set():
                    break
                last_start = self.clock()
                timing_enabled = self.capture.latency_enabled
                tick_cpu = time.thread_time() if timing_enabled else None
                tick_sched = _probe_schedstat() if timing_enabled else None
                self._tick_lock_probe = self._snapshot_probe = None
                trigger_at = self.trigger_host_at
                trigger_sample = self.trigger_sample_us
                self._current_wake_reason = wake_reason
                try:
                    self.tick()
                except Exception as exc:
                    with self.lock:
                        self.diagnostics.emit("control_error", level="ERROR", interval=SUMMARY_PERIOD_S,
                                              error=str(exc), traceback=traceback.format_exc(), **self._evidence())
                        self._disarm(f"Control error: {exc}")
                finally:
                    self._current_wake_reason = "direct"
                if self.clock() - last_start > POLICY_PERIOD_S:
                    self.overruns += 1
                if timing_enabled:
                    ended = self.clock()
                    record = {"stage": "control_tick", "motion_generation": self.motion_generation,
                        "tick_started_monotonic_s": last_start, "tick_finished_monotonic_s": ended,
                        "trigger_monotonic_s": trigger_at, "trigger_sample_us": trigger_sample, "wake_reason": wake_reason,
                        "trigger_to_tick_ms": (last_start - trigger_at) * MILLISECONDS_PER_SECOND if trigger_at is not None else None,
                        "tick_wall_ms": (ended - last_start) * MILLISECONDS_PER_SECOND,
                        "tick_thread_cpu_ms": (time.thread_time() - tick_cpu) * MILLISECONDS_PER_SECOND}
                    # Stall split: tick start -> lock acquired -> policy snapshot -> end.  Each segment's
                    # wall = thread CPU + run-queue wait (preempted) + sleep (GIL / lock).
                    end_sched = _probe_schedstat()
                    points = [("tick", (last_start, tick_cpu, tick_sched))]
                    if self._tick_lock_probe is not None:
                        points.append(("lock", self._tick_lock_probe))
                    if self._snapshot_probe is not None:
                        points.append(("snapshot", self._snapshot_probe))
                    points.append(("end", (ended, time.thread_time(), end_sched)))
                    record["lock_acquired_monotonic_s"] = (self._tick_lock_probe or (None,))[0]
                    record["snapshot_monotonic_s"] = (self._snapshot_probe or (None,))[0]
                    for (name0, (t0, c0, s0)), (name1, (t1, c1, s1)) in zip(points, points[1:]):
                        key = f"{name0}_to_{name1}"
                        wall_ms = (t1 - t0) * MILLISECONDS_PER_SECOND
                        cpu_ms = (c1 - c0) * MILLISECONDS_PER_SECOND
                        delay_ms = (s1[1] - s0[1]) * MILLISECONDS_PER_SECOND if s0 and s1 else None
                        record[f"{key}_wall_ms"] = wall_ms
                        record[f"{key}_cpu_ms"] = cpu_ms
                        record[f"{key}_run_delay_ms"] = delay_ms
                        record[f"{key}_sleep_ms"] = wall_ms - cpu_ms - delay_ms if delay_ms is not None else None
                    self.capture.submit("host_timing", record)
                # The command is out: let the recorder pickle this tick's records now, in the idle part of the
                # cycle, instead of contending for the GIL while the next state is being admitted.
                self.capture.kick()
                if self.clock() - last_named >= RT_THREAD_NAME_PERIOD_S:
                    # After the command was sent, outside the measured tick (~0.1 ms every 5 s).
                    last_named = self.clock()
                    rt_threads.name_threads()
        finally:
            if self._gc_paused:
                gc.enable()
                self._gc_paused = False
            self._stop_sender()

    def _trigger_tick(self, sample_us):
        """Under _rx_lock, per incoming state packet: wake run() once per policy period of MCU sample time."""
        last = self.trigger_sample_us
        if last is None or ((sample_us - last) & UINT32_MASK) >= POLICY_TRIGGER_MIN_US:
            self.trigger_sample_us = sample_us
            self.trigger_host_at = self.clock()
            self.tick_event.set()

    def stop(self):
        """Stop scheduling and request torque-off before worker shutdown."""
        self.stop_event.set()
        self.tick_event.set()
        with self.lock:
            self._drain_rx_locked()
            self._disarm()
            disarm_item = self._prepare_send_locked(wire.DISARM)
        self._dispatch_send(disarm_item)
        self._stop_sender()
