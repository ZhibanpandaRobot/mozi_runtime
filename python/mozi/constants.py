# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 Marc Duclusaud

"""Source policy constants, not Feetech electrical or gain specifications.

KP values identify source policy profiles; mozi preserves configured Feetech
gains. Joint signs, neutral pose and observation order describe the robot/model
coordinates; hardware units and chip configuration belong to the MCU drivers.
"""

import math
import numpy as np

# Physical IDs are grouped by left leg, right leg, left arm, right arm, then head.
# Insertion order is the bridge joint order, not a contiguous physical ID range.
# Keep sketch/mozi_config.h and docs/zh/部署.md synchronized; policy order is separate.
MOTOR_TO_ID = {
    "left_hip_yaw": 12,
    "left_hip_roll": 11,
    "left_hip_pitch": 10,
    "left_knee": 13,
    "left_ankle_pitch": 14,
    "left_ankle_roll": 15,
    "right_hip_yaw": 22,
    "right_hip_roll": 21,
    "right_hip_pitch": 20,
    "right_knee": 23,
    "right_ankle_pitch": 24,
    "right_ankle_roll": 25,
    "left_shoulder_pitch": 30,
    "left_shoulder_roll": 31,
    "left_elbow": 32,
    "right_shoulder_pitch": 40,
    "right_shoulder_roll": 41,
    "right_elbow": 42,
    "head": 50,
}

# Model-coordinate neutral target in radians; it is not a hardware zero operation.
NEUTRAL_POSE = {
    "left_hip_yaw": float(np.deg2rad(0.0)),
    "left_hip_roll": float(np.deg2rad(0.0)),
    "left_hip_pitch": float(np.deg2rad(0.0)),
    "left_knee": float(np.deg2rad(0.0)),
    "left_ankle_pitch": float(np.deg2rad(0.0)),
    "left_ankle_roll": float(np.deg2rad(0.0)),
    "right_hip_yaw": float(np.deg2rad(0.0)),
    "right_hip_roll": float(np.deg2rad(0.0)),
    "right_hip_pitch": float(np.deg2rad(0.0)),
    "right_knee": float(np.deg2rad(0.0)),
    "right_ankle_pitch": float(np.deg2rad(0.0)),
    "right_ankle_roll": float(np.deg2rad(0.0)),
    "left_shoulder_pitch": float(np.deg2rad(0.0)),
    "left_shoulder_roll": float(np.deg2rad(0.0)),
    "left_elbow": float(np.deg2rad(0.0)),
    "right_shoulder_pitch": float(np.deg2rad(0.0)),
    "right_shoulder_roll": float(np.deg2rad(0.0)),
    "right_elbow": float(np.deg2rad(0.0)),
    "head": float(np.deg2rad(0.0)),
}

# Model-positive rotation relative to encoder-positive rotation. These signs
# describe each installed joint, not a servo model; never copy a different robot
# direction table merely because its actuator type is identical.
# This table is the BUILD DEFAULT (must match sketch/mozi_config.h MOTOR_SIGNS).  A robot whose joints turn the
# other way keeps its own directions in logs/motor-signs.json, set from the web joint direction test
# (mozi/motor_signs.py); the runtime sends them to the MCU after every bridge connect.
MOTOR_SIGN = {
    "left_hip_yaw": 1.0,
    "left_hip_roll": -1.0,
    "left_hip_pitch": -1.0,
    "left_knee": -1.0,
    "left_ankle_pitch": 1.0,
    "left_ankle_roll": 1.0,
    "right_hip_yaw": 1.0,
    "right_hip_roll": -1.0,
    "right_hip_pitch": 1.0,
    "right_knee": 1.0,
    "right_ankle_pitch": -1.0,
    "right_ankle_roll": 1.0,
    "left_shoulder_pitch": -1.0,
    "left_shoulder_roll": 1.0,
    "left_elbow": -1.0,  # model axis +X -> left +0.3 = outward; must match sketch/mozi_config.h MOTOR_SIGNS
    "right_shoulder_pitch": 1.0,
    "right_shoulder_roll": 1.0,
    "right_elbow": -1.0,
    "head": -1.0,
}
# Directions that cannot change at runtime: the shoulder pitch servo mid is shifted by +-45 deg in the sign's
# direction (SERVO_CENTERS, ZERO offset write), so flipping one needs a rebuild and a re-zero
# (sketch/mozi_config.h SIGN_LOCKED_MASK).
MOTOR_SIGN_LOCKED = ("left_shoulder_pitch", "right_shoulder_pitch")
MOTOR_SIGNS_FILE_VERSION = 1  # logs/motor-signs.json schema version.

LEG_JOINTS = frozenset({
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle_pitch", "right_ankle_roll",
})

# Source profile identifiers kept for the command ABI; never Feetech gain writes.
GAIN_PROFILE_DEFAULT: int = 400
GAIN_PROFILE_WALK: int = 125
# Expected Feetech P gain (sketch/mozi_config.h SERVO_LIVE_KP): the HLS1910 training value kp_fw = 5.  The servo
# EEPROM P/D (0x15/0x16) are the source of truth (copied into RAM 50/51 at preflight and every
# arm); this value is only the reference the web page compares the read-back gains against.
SERVO_LIVE_KP: int = 5
# Gain writes (GAINS_WRITE service, the only EEPROM write path).  EEPROM endurance is limited, so writes are
# user-initiated only, never retried automatically, spaced per joint and capped per joint per runtime start.
# The MCU additionally skips the EEPROM write when it already holds the requested values.
SERVO_GAIN_KP_RANGE = (1, 255)  # P = 0 would leave a limp joint; the MCU rejects it too.
SERVO_GAIN_KD_RANGE = (0, 255)
SERVO_GAIN_WRITE_MIN_INTERVAL_S = 2.0
SERVO_GAIN_WRITE_LIMIT_PER_JOINT = 10
# Walk-policy target limits (rad) = the joint ranges the policy was trained with (URDF limits).  In simulation the joints stop at these limits, so the policies learned to
# push targets past them (ankle roll ~50 % of the time); on the real robot nothing stops the joint, it went past them
# (ankle roll -23..+16 deg, knee to 54 deg).  apply_action() clips every walk target to this range.  Recorded in the
# capture metadata.  Joints not listed are not clipped.
# Policy targets may exceed the physical joint limit only by POLICY_TARGET_MARGIN_RAD: with the position error
# needed for 60% of stall torque at firmware P 5 (BAM servo model: duty = e * P * 0.166 * 1.322, max 0.97 ->
# e60 = 0.53 rad = 30.4 deg, full torque at 51 deg) a joint still pushes hard near its limit, and nothing beyond is
# meaningful.  The policy action is bounded to [limit - margin, limit + margin] BEFORE it is used, so both the servo
# target and the policy's own last-action input stay bounded (no last-action positive feedback / runaway).
# Recompute the margin if SERVO_LIVE_KP changes.
POLICY_TARGET_MARGIN_RAD = 0.24434609527920614
# Per-joint (below-limit, above-limit) margins that replace POLICY_TARGET_MARGIN_RAD.  The +30 deg margin only makes
# sense where the URDF limit is a MECHANICAL stop (the joint is held there and the extra error becomes contact force).
# Ankle roll and hip roll have SOFT limits in the URDF (ankle roll can be pushed to about +0.67 / -0.61 rad); with a
# +30 deg margin there, targets reach +-42 deg and the real ankle rolls to +-35..39 deg (lateral sway).
# Margin 0 = targets clipped at the URDF limit.  The leg entries of POLICY_TARGET_LIMITS are the SOFT limits: the
# policy keeps the joints inside them by itself (trained with a soft-limit penalty on a hard-stop model), so leg
# targets may go to soft +- the default margin (torque reserve beyond the mechanical stop).
POLICY_TARGET_MARGIN_OVERRIDES_RAD: dict[str, tuple[float, float]] = {'right_shoulder_pitch': (0.5235987755982988, 0.5235987755982988), 'left_shoulder_pitch': (0.5235987755982988, 0.5235987755982988), 'right_shoulder_roll': (0.5235987755982988, 0.5235987755982988), 'left_shoulder_roll': (0.5235987755982988, 0.5235987755982988), 'right_elbow': (0.5235987755982988, 0.5235987755982988), 'left_elbow': (0.5235987755982988, 0.5235987755982988)}
# Never command a target beyond the servo's single-turn range (shoulder pitch/roll limits reach +-180/160 deg).
SERVO_TARGET_ABS_MAX_RAD = 3.0543261909900767
# Optional arm envelope (models trained with --arm-envelope): shoulder/elbow targets also stay within default pose
# +- this.  None = off.  Must match the deployed model's training.
POLICY_ARM_ENVELOPE_RAD = 0.3490658503988659  # +-20 deg
# Optional shoulder-pitch range (models trained with --shoulder-pitch-envelope): shoulder pitch targets within
# default + (low, high) instead of +- POLICY_ARM_ENVELOPE_RAD.  None = off.
POLICY_SHOULDER_PITCH_ENVELOPE_RAD: tuple[float, float] | None = (-0.5235987755982988, 0.5235987755982988)  # -30/+30 deg
# Runaway guard (walk): switch to hold (= freeze at the MEASURED pose) and log policy_runaway_guard when
#  - the RAW policy output exceeds RUNAWAY_RAW_LIMIT_RAD on any joint for RUNAWAY_RAW_STEPS consecutive steps
#    (a runaway grows |a| 2.6 -> 12 -> 1e4 within 1.3 s; normal walking stays below ~1.2), or
#  - a shoulder pitch target sits on its + side bound (towards the +60 deg limit, where runaways were seen to start)
#    for RUNAWAY_SHOULDER_PIN_STEPS consecutive steps (~0.5 s at 50 Hz).
# "Some joint on its bound" is deliberately NOT a trigger: models may touch a bound in normal walking.
RUNAWAY_GUARD_ENABLED = True
RUNAWAY_RAW_LIMIT_RAD = 3.0
RUNAWAY_RAW_STEPS = 5
# Shoulder-pitch pin guard disabled: the bundled walk holds the arms at the limit even standing still.
RUNAWAY_SHOULDER_PIN_ENABLED = False
RUNAWAY_SHOULDER_PIN_STEPS = 25  # Consecutive policy steps at the limit before the guard trips (~0.5 s at 50 Hz).
POLICY_TARGET_LIMITS: dict[str, tuple[float, float]] = {'right_shoulder_pitch': (-3.0543261909900767, 1.4835298641951802), 'left_shoulder_pitch': (-3.0543261909900767, 1.4835298641951802), 'right_shoulder_roll': (-3.0543261909900767, -0.08726646259971647), 'left_shoulder_roll': (0.08726646259971647, 3.0543261909900767), 'right_elbow': (-1.4835298641951802, 1.4835298641951802), 'left_elbow': (-1.4835298641951802, 1.4835298641951802), 'right_hip_yaw': (-1.4835298641951802, 1.4835298641951802), 'left_hip_yaw': (-1.4835298641951802, 1.4835298641951802), 'right_hip_roll': (-1.6580627893946132, 0.4363323129985824), 'left_hip_roll': (-0.4363323129985824, 1.6580627893946132), 'right_hip_pitch': (-1.4835298641951802, 1.4835298641951802), 'left_hip_pitch': (-1.4835298641951802, 1.4835298641951802), 'right_knee': (0.08726646259971647, 2.181661564992912), 'left_knee': (0.08726646259971647, 2.181661564992912), 'right_ankle_pitch': (-0.7853981633974483, 0.7853981633974483), 'left_ankle_pitch': (-0.7853981633974483, 0.7853981633974483), 'right_ankle_roll': (-0.4363323129985824, 0.4363323129985824), 'left_ankle_roll': (-0.4363323129985824, 0.4363323129985824)}
# QMI8658 CTRL5 on-chip low-pass written by the MCU (sketch/mozi_config.h QMI_LPF_CONFIG): 0x77 = gyro + accel LPF,
# mode 11 = 13.37 % of ODR (~60 Hz at ODR code 4, ~448 Hz); 0x33 = mode 01 (~16 Hz, adds ~10 ms gyro lag);
# 0x00 = off.  Recorded in capture metadata.
IMU_CHIP_LPF_CTRL5: int = 0x77  # Mirrors mozi_config.h QMI_LPF_CONFIG.
STANDARD_GRAVITY_MS2 = 9.80665  # m/s^2 per g; display conversion and calibration limits; policy inputs stay in g.
# Accelerometer calibration is MEASURED per IMU unit on the web page (Diagnostics -> multi-orientation accelerometer
# calibration, python/mozi/accel_calibration.py) and persisted in logs/accel-calibration.json.  This file holds no
# per-unit calibration values: without that file the runtime applies offset 0 / scale 1 ("uncalibrated").
# Model, in policy-sensor axes and g:  a_corrected = (a_raw - offset_g) / scale.
ACCEL_CAL_SECONDS = 1.5                       # Averaging window per orientation, s.
ACCEL_CAL_MIN_SAMPLES = 90                    # Fresh samples required inside one window.
ACCEL_CAL_ACC_STD_MAX = 0.30 / STANDARD_GRAVITY_MS2   # g, vector norm of the per-axis std (same as the gyro check).
ACCEL_CAL_ACC_PEAK_MAX = 1.0 / STANDARD_GRAVITY_MS2   # g, largest single-sample deviation from the window mean.
ACCEL_CAL_GYRO_STD_MAX = math.radians(5.0)    # rad/s; looser than the gyro bias check because the robot is hand-held.
ACCEL_CAL_MIN_POSES = 8                       # 6 unknowns + 2 redundant orientations so the residual is meaningful.
ACCEL_CAL_POSE_SEPARATION_DEG = 20.0          # Reject an orientation this close to an already accepted one.
ACCEL_CAL_AXIS_COVERAGE_G = 0.5               # Every sensor axis must be seen at <= -0.5 g and >= +0.5 g.
ACCEL_CAL_OFFSET_MAX_G = 0.25                 # Sanity bound on |fitted offset| per axis, g.
ACCEL_CAL_SCALE_RANGE = (0.9, 1.1)            # Sanity bound on a fitted scale.
ACCEL_CAL_RESIDUAL_MAX_G = 0.01               # Max rms of |a_corrected| - 1 over the orientations, g.
ACCEL_CAL_FILE_VERSION = 1                    # accel-calibration.json schema version.
# Levenberg-Marquardt solver settings for the offset / scale fit (numerical, not acceptance limits).
ACCEL_CAL_LM_MAX_ITERATIONS = 200             # Upper bound on LM iterations.
ACCEL_CAL_LM_LAMBDA_INITIAL = 1e-3            # Initial damping factor.
ACCEL_CAL_LM_LAMBDA_DECREASE = 3.0            # Damping divisor after an accepted step.
ACCEL_CAL_LM_LAMBDA_INCREASE = 5.0            # Damping multiplier after a rejected step.
ACCEL_CAL_LM_DIAGONAL_FLOOR = 1e-12           # Added to the Hessian diagonal so a flat direction stays solvable.
ACCEL_CAL_LM_STEP_TOLERANCE = 1e-10           # Stop when the largest parameter step is below this.

# Mirror mozi_config.h for diagnostic decoding only, not software motion limits.
SERVO_POSITION_MAX = 4095
SERVO_MAX_DEVICE_ID = 0xFD  # Highest Feetech bus ID (0xFE = broadcast); mirrors mozi_config.h SERVO_MAX_DEVICE_ID.
SERVO_POSITION_STEPS = float(SERVO_POSITION_MAX)
SERVO_CENTER_POS = 2047
# Per-joint encoder raw at model angle 0; mirrors sketch/mozi_config.h SERVO_CENTERS (checked by
# test_linux_mcu_configuration_contract).  Shoulder pitch (-190..+100 deg) has its servo mid at model -45 deg
# (SHOULDER_PITCH_MID_STEPS = 45 deg), so the encoder wrap lies outside the range; the web ZERO sets this through
# the servo offset register.  The MCU does every raw <-> radian conversion, Python only uses this in tests.
SHOULDER_PITCH_MID_STEPS = 512
SERVO_CENTERS = {name: SERVO_CENTER_POS for name in MOTOR_TO_ID}
SERVO_CENTERS.update({name: SERVO_CENTER_POS + int(MOTOR_SIGN[name]) * SHOULDER_PITCH_MID_STEPS
                      for name in ("left_shoulder_pitch", "right_shoulder_pitch")})

# Velocity command limits [m/s, m/s, rad/s], applied centrally to every input source.
# Input sources emit normalized commands in [-1, 1]; scale_velocity() maps them to these.
# Rotation gets a wider range when turning in place (vx = vy = 0) than while translating.
VX_MAX: float = 0.5
VX_MAX_BACKWARD: float = 0.5
VY_MAX: float = 0.3
VTHETA_MAX_STATIONARY: float = 0.75
VTHETA_MAX_MOVING: float = 0.75

# Retain the source quaternion-composition contract, not its physical IMU mount.
# MCU maps QMI chip axes to virtual source-sensor axes; q_body = q_sensor * conj(q_mount).
# Thus source-sensor vectors map to body vectors with R(q_mount); see migration audit.
IMU_MODEL = "QMI8658"
# No extra pitch mount term: with all joints at 0 and both soles flat, leg-FK trunk pitch and the fused IMU agree within
# ~1 deg; a +2.69 deg term made the IMU read ~3 deg too far back.
IMU_MOUNT_QUAT: tuple[float, float, float, float] = (0.5, -0.5, -0.5, 0.5)

# Joint direction test (web panel "joint direction test"): neutral mode only, one joint at a time, a small offset from
# NEUTRAL_POSE that ramps in, holds and ramps back.  The offset sign is chosen so the motion is natural and visible;
# the description is what that joint-space motion does in the TRAINING model (robot body frame: front = chest side,
# left = the robot's own left).  If the real joint moves the other way, its MOTOR_SIGN (here AND MOTOR_SIGNS in
# sketch/mozi_config.h) is reversed.  Support the trunk so the limbs move freely.
JOINT_TEST_RAMP_S = 0.6
JOINT_TEST_HOLD_S = 2.5
JOINT_TEST_MAX_RAD = 0.45
JOINT_TEST = {
    "left_hip_yaw": (0.3, "左脚尖转向机器人左侧（向外转）"),
    "left_hip_roll": (0.3, "整条左腿向机器人左侧摆开（向外，远离右腿）"),
    "left_hip_pitch": (-0.3, "左大腿向前抬起（像迈步抬腿）"),
    "left_knee": (0.4, "左膝弯曲：小腿向后弯，脚跟靠近屁股"),
    "left_ankle_pitch": (0.3, "左脚脚尖向下压（脚背绷直）"),
    "left_ankle_roll": (0.3, "左脚外侧边（小脚趾一侧）抬起"),
    "right_hip_yaw": (0.3, "右脚尖转向机器人左侧（向内转）"),
    "right_hip_roll": (0.3, "整条右腿向机器人左侧摆（向内，靠近左腿）"),
    "right_hip_pitch": (-0.3, "右大腿向前抬起（像迈步抬腿）"),
    "right_knee": (0.4, "右膝弯曲：小腿向后弯，脚跟靠近屁股"),
    "right_ankle_pitch": (0.3, "右脚脚尖向下压（脚背绷直）"),
    "right_ankle_roll": (0.3, "右脚内侧边（大脚趾一侧）抬起"),
    "left_shoulder_pitch": (-0.3, "左臂向前抬起"),
    "left_shoulder_roll": (0.3, "左臂向外（机器人左侧）张开"),
    "left_elbow": (0.3, "左肘弯曲：前臂向机器人左侧（向外）摆开"),  # model axis +X: left +0.3 = outward
    "right_shoulder_pitch": (-0.3, "右臂向前抬起"),
    "right_shoulder_roll": (-0.3, "右臂向外（机器人右侧）张开"),
    "right_elbow": (-0.3, "右肘弯曲：前臂向机器人右侧（向外）摆开"),
    "head": (0.3, "头转向机器人左侧"),
}

# Observation DoF ordering
OBSERVATION_DOF_ORDER = [
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_elbow",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle_pitch",
    "right_ankle_roll",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_elbow",
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle_pitch",
    "left_ankle_roll"
]

# Scheduler deadlines in seconds; keep MCU leases in mozi_config.h aligned.
POLICY_PERIOD_S = 0.02  # 50 Hz inference, independent of 100 Hz servo control.
# Ticks start when a state packet completes a policy period of MCU time (every 2nd 10 ms state packet);
# 15 ms (not 20) so one late packet does not skip a period.  Without feedback a timer keeps ticking.
POLICY_TRIGGER_MIN_US = 15_000
POLICY_FALLBACK_PERIOD_S = 0.03
# Re-apply kernel thread names (mozi/rt_threads.py) this often, so Bridge reconnects and sender restarts get
# real-time priority from the host service again.
RT_THREAD_NAME_PERIOD_S = 5.0
# Mirror of sketch/mozi_config.h TIMED_TARGET_APPLY_DELAY_US: the MCU writes a fresh timed target at
# (sample time of the joint feedback it was computed from) + this delay, and drops it if it arrives later.
POLICY_APPLY_DELAY_S = 0.0  # apply-on-arrival
SERVO_FEEDBACK_MAX_AGE_S = 0.030  # Keep aligned with MCU SERVO_FEEDBACK_MAX_AGE_US.
SERVO_MISSING_JOINTS_FAULT_COUNT = 5  # Keep aligned with MCU simultaneous missing-ID limit.
POLICY_INFERENCE_THREADS = 1  # Leave CPU time for Bridge callbacks and IMU fusion.
POLICY_WARMUP_RUNS = 3  # Complete first-run allocation before motion is possible.
FEEDBACK_TIMEOUT_S = 0.15
IMU_TIMEOUT_S = 0.5
# State packets may carry an IMU timestamp slightly AFTER the state timestamp (older MCU firmware read the
# IMU snapshot after stamping sampleUs).  A lead up to this bound is treated as zero age, never as uint32
# underflow; a larger lead or an age > IMU_TIMEOUT_S is a timestamp anomaly: the sample is not fused and
# freshness ages out on the host clock (IMU_TIMEOUT_S) instead of faulting on a single packet.
IMU_FUTURE_TOLERANCE_S = 0.020
# Sustained attitude violation duration during policy play before ending playback into safe hold.
PLAY_FALL_ABORT_S = 0.30
# Automatically sync policy-declared per-joint P gains to servo RAM (0x32, zero EEPROM wear) when entering play.
AUTO_POLICY_RAM_GAINS = True
# Stationary gyro thermal drift reminder thresholds (only evaluated while disarmed & stationary).
GYRO_DRIFT_WARN_RAD_S = 0.015
GYRO_DRIFT_STATIONARY_S = 2.0
# Hardware health warning thresholds surfaced in the UI (informational; never override MCU limits).
BATTERY_LOW_WARN_V = 7.2
SERVO_TEMP_WARN_C = 65
# Web calibration lease while holding, about to enable torque, or missing fresh MCU confirmation.
CALIBRATION_HEARTBEAT_TIMEOUT_S = 1.5
# Operator setup / numbering with fresh calibration feedback reporting all joints released.
CALIBRATION_RELEASED_TIMEOUT_S = 30.0
# MCU staleness for Linux MAINTENANCE commands (sketch SERVICE_STALE_US); the runtime sends one every tick.
MCU_SERVICE_STALE_S = 0.25
SERVICE_REPLY_TIMEOUT_S = 1.0
VERIFIED_WRITE_REPLY_TIMEOUT_S = 5.0  # ZERO / GAINS_WRITE: three 1 s retries plus readback and bridge latency.
COMMAND_TIMEOUT_S = 0.3  # Lost browser input zeros velocity, not motor torque.
NEUTRAL_RAMP_S = 2.0
WORKER_JOIN_TIMEOUT_S = 2.0
WEB_PORT = 1024  # Web UI / HTTP API port; must match app.yaml "ports".

# MCU timestamps and sequence numbers use unsigned 32-bit wraparound.
UINT32_MASK = 0xFFFFFFFF
UINT32_HALF_RANGE = 0x80000000
MICROSECONDS_PER_SECOND = 1_000_000
MILLISECONDS_PER_SECOND = 1_000

# IMU complementary fusion; acceleration is in g, angular rate in rad/s.
IMU_PERIOD_S = 0.01
# IMU samples now ride on the 100 Hz state packet; the MCU IMU and control tasks are not phase-locked, so one
# sample is occasionally skipped (~20 ms interval).  A gap is more than one skipped sample.
IMU_GAP_US = 30_000
# Fuse the IMU sample carried by every state packet (current firmware sends no separate mozi_imu stream).
IMU_FROM_STATE = True
IMU_MIN_ACCEL_NORM = 1e-6
IMU_MIN_DT_S = 0.001  # Reference integration clamp; never integrate a whole outage.
IMU_RESET_GAP_S = 0.1
IMU_MAX_DT_S = 0.1
IMU_GRAVITY_TAU_S = 0.3  # Accelerometer correction time constant.
IMU_ACCEL_TRUST_BAND_G = 0.2  # Suppress correction as |acc| departs from 1 g.
IMU_GYRO_ALPHA = 0.5  # EMA retention at the reference 100 Hz interval.
IMU_FILTER_REFERENCE_S = 0.01
# Stationary calibration uses a 1.5 s sample window, with limits in rad/s and g.
GYRO_CAL_SECONDS = 1.5
GYRO_CAL_MIN_SAMPLES = 90
GYRO_CAL_G = 9.80665
GYRO_CAL_GYRO_STD_MAX = 1.125 * np.pi / 180.0  # vector norm, rad/s.
GYRO_CAL_GYRO_PEAK_MAX = 4.5 * np.pi / 180.0  # vector deviation, rad/s.
GYRO_CAL_BIAS_MAX = 12.0 * np.pi / 180.0  # per axis, rad/s.
GYRO_CAL_ACCEL_STD_MAX = 0.30 / GYRO_CAL_G  # vector norm, g.
GYRO_CAL_ACCEL_PEAK_MAX = 1.0 / GYRO_CAL_G  # vector deviation, g.
GYRO_CAL_ACCEL_NORM_RANGE = (7.0 / GYRO_CAL_G, 12.5 / GYRO_CAL_G)
GYRO_CAL_UPRIGHT_COS = float(np.cos(np.deg2rad(45.0)))
IMU_FUSION_METHOD = "gravity-complementary-v1"
# Source deployment input semantics; independent of the fusion/display filter.
POLICY_GYRO_FRAME = "policy_sensor"
POLICY_GYRO_FILTER = "none"
# Scale applied only to the live gyro sent to the walking policy; gravity and safety checks stay real.
POLICY_GYRO_SCALE = 1.0
# DIAGNOSTIC ONLY (suspended robot): replace the walk policy's IMU inputs by constant training-like values
# (gyro = 0, projected gravity = mean of walking in the training env, 11.3 deg forward lean).  Safety checks
# (fall / attitude limits) still use the real IMU.  The policy cannot balance with this -- NEVER walk on the ground
# with it.  None = normal operation (real IMU).
POLICY_IMU_OVERRIDE: dict | None = None
# Joint zero compensation:
# MECHANICAL angle = ENCODER angle + offset (rad, joint space, MOTOR_SIGN already applied by the MCU).  Applied once
# at the wire boundary (wire.decode_state / encode_command): every mode, the policy observation, the safety logic and
# the captured feedback see the mechanical angle; the MCU receives target - offset.  Evidence: feet flat, IMU - FK
# = -1.5 deg on both ankle rolls; a native sim with a stiffer right ankle roll matches the uncompensated walk best with
# a -3 deg ankle-roll zero error.  A/B switch: JOINT_ZERO_OFFSET_ENABLED (restart to apply);
# recorded in the capture metadata as joint_zero_offset_rad ({} when off).
JOINT_ZERO_OFFSET_ENABLED = False
JOINT_ZERO_OFFSET_VALUES_RAD: dict[str, float] = {
    "right_ankle_roll": math.radians(-3.0), "left_ankle_roll": math.radians(-3.0),
}
JOINT_ZERO_OFFSET_RAD: dict[str, float] = dict(JOINT_ZERO_OFFSET_VALUES_RAD) if JOINT_ZERO_OFFSET_ENABLED else {}
# The current MCU firmware sets MOTOR_SIGNS[14] = -1 for left_elbow (ID 32).
# A host override is only for a compatible board whose firmware reports the opposite sign.
HOST_MOTOR_SIGN_OVERRIDE_ENABLED = False
HOST_MOTOR_SIGN_OVERRIDE_VALUES: dict[str, float] = {"left_elbow": -1.0}
HOST_MOTOR_SIGN_OVERRIDE: dict[str, float] = (
    dict(HOST_MOTOR_SIGN_OVERRIDE_VALUES) if HOST_MOTOR_SIGN_OVERRIDE_ENABLED else {}
)
# experiment value (suspended, walking mean): {"gyro": (0.0, 0.0, 0.0), "gravity": (0.1952, 0.0, -0.9807)}
# gyro-only (ground test; real gravity, zero gyro): {"gyro": (0.0, 0.0, 0.0), "gravity": None}
WORLD_GRAVITY = (0.0, 0.0, -1.0)
SPATIAL_AXES = 3
Z_AXIS = 2

# ONNX input: gyro, gravity, position, velocity, previous action, command.
VELOCITY_AXES = ("vx", "vy", "vtheta")
POLICY_JOINT_COUNT = len(OBSERVATION_DOF_ORDER)
POLICY_JOINT_CHANNELS = 3
POLICY_OBSERVATION_SIZE = 2 * SPATIAL_AXES + POLICY_JOINT_CHANNELS * POLICY_JOINT_COUNT + len(VELOCITY_AXES)
POLICY_ACTION_SCALE = 1.0  # Preserve source output without new smoothing/clipping.
FALL_GRAVITY_Z_THRESHOLD = -0.5
NORMALIZED_COMMAND_LIMIT = 1.0
TRANSLATION_EPSILON = 1e-6  # Classifies turning in place in scale_velocity().

# Real turn tests: left turns reach ~60 % of the command, right turns ~90 % (asymmetric robot / ground).
# The policy sees vtheta * gain (left = vtheta > 0, right = vtheta < 0), clipped to +-POLICY_YAW_COMMAND_MAX (training range).
POLICY_YAW_COMMAND_GAIN: tuple[float, float] = (1.3, 1.0)  # (left, right)
POLICY_YAW_COMMAND_MAX: float = 1.0
# After a pure turn (vtheta only) ends, translation commands (vx / vy) are fed to the policy as 0 for this long
# (turn -> walk switches made the stance foot spin and the robot nearly fall).  Turning while walking is not affected.
POLICY_TURN_TO_WALK_PAUSE_S: float = 0.75
# The policy was trained on acceleration-limited commands (vx / vy U(0.4, 0.8) m/s^2, yaw 2 rad/s^2, from 0 at reset);
# a step command makes it lean far forward.  WalkMove feeds the policy the user command
# through the same limit (one step per POLICY_PERIOD_S, restarting from 0 when walk starts).  None = off.
POLICY_CMD_RAMP_LINEAR: float | None = 0.6   # m/s^2, vx and vy each
POLICY_CMD_RAMP_YAW: float | None = 2.0      # rad/s^2, on the policy-side yaw (after gain / clip)
# Large backward commands run away (sim: -0.1 .. -0.3 all give ~-0.3 m/s, trunk leaning forward) -> vx clipped
# to >= POLICY_VX_MIN before the ramp.  None = off.
POLICY_VX_MIN: float | None = -0.15  # backward allowed, capped
# Trained with --yaw-deadzone 0.2: a pure turn (vx = vy = 0) whose policy-side yaw (after gain / clip) is
# below this magnitude is fed as 0 (stand).  Turning while walking is not affected.  None = off.
POLICY_YAW_DEADZONE: float | None = 0.2

# ---- Walk + get-up single policy ---------------------------------------------------------
# When WALK_GETUP_MODEL_FILE is set (file under models/), the built-in walk runs that 63-D policy instead of walk/walk.onnx:
# it keeps running when the robot falls (no attitude stop, no attitude admission) and gets itself up.  Training contract:
#   * the command input is 0 while getting up; it returns (through the normal command ramp, from 0) after the robot is
#     upright for WALK_GETUP_HOLD_S: tilt < WALK_GETUP_UP_TILT_DEG, roll/pitch rate < WALK_GETUP_UP_RATE, and legs
#     extended (|knee|, |hip pitch| - home < WALK_GETUP_UP_LEG_DEG; training used trunk height > 0.85 stand height).
#   * walking -> getting up when tilt > clip(26 - 2.5 * |roll/pitch rate|, 15, 26) deg, or both knees > WALK_GETUP_CROUCH_KNEE_DEG.
#   * actions bounded by WALK_GETUP_TARGET_LIMITS (absolute rad = training bounds; no arm envelope),
#     previous-action input = bounded action.
# Factory default: walk + get-up (models/walkgetup.onnx).  Set WALK_GETUP_MODEL_FILE = None before flashing to run the
# walk-only policy (models/walk/walk.onnx, unchanged behaviour).  See docs/en/deployment.md "Default walking policy".
WALK_GETUP_MODEL_FILE: str | None = "walkgetup.onnx"
WALK_GETUP_UP_TILT_DEG: float = 15.0
WALK_GETUP_UP_RATE: float = 1.0           # rad/s, |(wx, wy)| in body axes
WALK_GETUP_UP_LEG_DEG: float = 35.0
WALK_GETUP_CROUCH_KNEE_DEG: float = 90.0
WALK_GETUP_HOLD_S: float = 0.2
WALK_GETUP_RAM_GAINS: tuple[int, int] | None = None   # (legs, others) servo P in RAM on walk start; None = EEPROM
WALK_GETUP_RUNAWAY_RAW_LIMIT_RAD: float = 6.0   # raw-output guard for this policy (arm bounds reach +-175 deg)
WALK_GETUP_TARGET_LIMITS: dict[str, tuple[float, float]] = {
    "right_shoulder_pitch": (-3.228733539581299, 1.6577335596084595),
    "right_shoulder_roll": (-3.0547335147857666, -0.0872664600610733),
    "right_elbow": (-1.4837335348129272, 1.4837335348129272),
    "right_hip_yaw": (-1.4837335348129272, 1.4837335348129272),
    "right_hip_roll": (-1.6577335596084595, 0.43673354387283325),
    "right_hip_pitch": (-2.0071334838867188, 2.0071334838867188),
    "right_knee": (0.0, 2.1817336082458496),
    "right_ankle_pitch": (-0.7857335209846497, 0.7857335209846497),
    "right_ankle_roll": (-0.43673354387283325, 0.43673354387283325),
    "left_shoulder_pitch": (-3.228733539581299, 1.6577335596084595),
    "left_shoulder_roll": (0.0872664600610733, 3.0547335147857666),
    "left_elbow": (-1.4837335348129272, 1.4837335348129272),
    "left_hip_yaw": (-1.4837335348129272, 1.4837335348129272),
    "left_hip_roll": (-0.43673354387283325, 1.6577335596084595),
    "left_hip_pitch": (-2.0071334838867188, 2.0071334838867188),
    "left_knee": (0.0, 2.1817336082458496),
    "left_ankle_pitch": (-0.7857335209846497, 0.7857335209846497),
    "left_ankle_roll": (-0.43673354387283325, 0.43673354387283325),
}
# ---- end walk + get-up

