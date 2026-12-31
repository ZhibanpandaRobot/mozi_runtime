#pragma once
#include <stdint.h>

// Joint order/signs must match python/mozi/constants.py and the trained model.
constexpr unsigned MOTOR_COUNT = 19;
constexpr uint32_t ALL_MASK = (1u << MOTOR_COUNT) - 1;
// Physical IDs grouped by limb; joint-index mapping is in docs/en/deployment.md.
// Highest addressable Feetech device ID (254 = broadcast); bounds SET_SERVO_ID requests.
constexpr uint8_t SERVO_MAX_DEVICE_ID = 0xFD;
constexpr uint8_t MOTOR_IDS[MOTOR_COUNT] = {
  12, 11, 10, 13, 14, 15,  // Left leg (hip yaw = 12, hip pitch = 10).
  22, 21, 20, 23, 24, 25,  // Right leg (hip yaw = 22, hip pitch = 20).
  30, 31, 32,              // Left arm.
  40, 41, 42,              // Right arm.
  50                       // Head.
};
constexpr float MOTOR_SIGNS[MOTOR_COUNT] = {
  1, -1, -1, -1, 1, 1,
  1, -1, 1, 1, -1, 1,
  -1, 1, -1,
  1, 1, -1,
  -1
};
// Internal Linux link and external servo bus are separate UARTs.
constexpr uint32_t BRIDGE_BAUD = 2000000;
constexpr uint32_t SERVO_BAUD = 1000000;
// Periods and safety leases are in microseconds; keep Linux deadlines aligned.
constexpr uint32_t CONTROL_US = 10000;
// 400 Hz IMU reads.  The control task publishes the mean of the newest
// IMU_AVERAGE_SAMPLES reads (~10 ms boxcar = anti-alias decimation to the 100 Hz state stream, ~3.75 ms group delay)
// instead of one read that was on average 5 ms old plus taken ~5.5 ms before the state was published.
constexpr uint32_t IMU_US = 2500;
constexpr unsigned IMU_AVERAGE_SAMPLES = 4;
constexpr uint32_t IMU_STALE_US = 500000;
constexpr uint32_t HOST_STALE_US = 150000;
constexpr uint32_t SERVICE_STALE_US = 250000;
// Fixed-latency device-target pipeline: a timed target computed from the state sampled at sampleUs is written to
// the servos at sampleUs + TIMED_TARGET_APPLY_DELAY_US; one that reaches the MCU later than that (+ tolerance) is dropped
// and the previous goals are held.  Measured sample -> MCU arrival: p50 19 ms, p90 45 ms.
// Apply-on-arrival is used: delay 0 = a timed target is due as soon as it
// arrives and is written at once (the control task is woken by commandReady); lateness tolerance = HOST_STALE_US,
// so no frame is dropped for being late -- only commands older than the stale limit are rejected on receive.
constexpr uint32_t TIMED_TARGET_APPLY_DELAY_US = 0;
constexpr uint32_t TIMED_TARGET_LATE_TOLERANCE_US = HOST_STALE_US;
// Compatibility aliases for existing tools and captured configuration reports.
constexpr uint32_t POLICY_APPLY_DELAY_US = TIMED_TARGET_APPLY_DELAY_US;
constexpr uint32_t POLICY_LATE_TOLERANCE_US = TIMED_TARGET_LATE_TOLERANCE_US;
// Opt-in diagnostic side channel: fixed memory, bounded traffic, never block control.
constexpr unsigned LATENCY_RING_SIZE = 128, LATENCY_BATCH_MAX = 8;
// Minimum spacing of latency batches.  While phase-locked, secondary traffic only follows the state between two
// policy states (one chance per 20 ms), so this must stay below 20 ms or every other chance is lost.
constexpr uint32_t LATENCY_REPORT_US = 15000, LATENCY_MAX_MS = 300000;
constexpr float PI_VALUE = 3.14159265358979323846f;
constexpr unsigned SPATIAL_AXES = 3;
// QMI8658 chip axes -> virtual source-policy sensor frame (NOT body frame): policy[axis] =
// QMI8658 chip axes -> virtual source-policy sensor frame (NOT body frame): policy[axis] =
// QMI_TO_POLICY_SIGN[axis] * chip[QMI_TO_POLICY_AXIS[axis]].  With the current signs {1, -1, -1} this is
// (+chip X, -chip Y, -chip Z); constants.py IMU_MOUNT_QUAT then maps the policy-sensor frame to the body.  The same
// proper rotation is applied to specific force and gyro; see docs/en/deployment.md.
constexpr unsigned QMI_TO_POLICY_AXIS[SPATIAL_AXES] = {0, 1, 2};
// One mapping for every robot, {1, -1, -1}, verified with a tilt test (with {-1, -1, 1} nose-down read
// x = -0.39 and left-down y = -0.28, both reversed; correct with {1, -1, -1}).  The two mappings differ by a 180 deg turn about the body vertical (chip X and Z
// flipped), i.e. an IMU board mounted the other way round.  After changing this, redo gyro and accelerometer
// calibration: both are stored in the policy frame, so their x/z biases change sign.
constexpr int QMI_TO_POLICY_SIGN[SPATIAL_AXES] = {1, -1, -1};

// Reject duplicate axes, reflections and invalid signs at build time.
constexpr bool validImuAxisMapping() {
  int determinant = 1;
  for (unsigned axis = 0; axis < SPATIAL_AXES; ++axis) {
    if (QMI_TO_POLICY_AXIS[axis] >= SPATIAL_AXES ||
        (QMI_TO_POLICY_SIGN[axis] != 1 && QMI_TO_POLICY_SIGN[axis] != -1)) return false;
    determinant *= QMI_TO_POLICY_SIGN[axis];
    for (unsigned other = axis + 1; other < SPATIAL_AXES; ++other) {
      if (QMI_TO_POLICY_AXIS[axis] == QMI_TO_POLICY_AXIS[other]) return false;
      if (QMI_TO_POLICY_AXIS[axis] > QMI_TO_POLICY_AXIS[other]) determinant = -determinant;
    }
  }
  return determinant == 1;
}
static_assert(validImuAxisMapping(), "IMU mapping must be a right-handed signed axis permutation");
constexpr unsigned WORD_BYTES = 2;
constexpr uint32_t MICROSECONDS_PER_SECOND = 1000000;
// UART 8N1 character: start bit + 8 data bits + stop bit.
constexpr uint32_t UART_BITS_PER_BYTE = 10;
constexpr unsigned BYTE_BITS = 8;
constexpr uint8_t BYTE_MASK = 0xFF;
constexpr int SERVO_DIRECTION_PIN = -1;  // Auto-direction interface; no DE GPIO.
constexpr uint32_t SERVO_REPLY_US = 6000;
// 19-servo SYNC_READ completes in ~3.66 ms; tighter feedback timeout bounds missing-servo stalls.
constexpr uint32_t SERVO_FEEDBACK_TIMEOUT_US = 5200;
// Period of the full 6-byte goal write (position + zero time/speed).  New policy targets go out position-only
// (2 bytes/servo, ~0.8 ms less bus time); this refresh restores time/speed on a browned-out servo and also
// re-sends the goal when the command sequence has not changed.
constexpr uint32_t GOAL_REFRESH_US = 50000;
// Phase-locked feedback reads.  Uplink + host + downlink is ~9.9 ms, about one control cycle, so every
// policy command used to reach the MCU while the next feedback read was still on the bus (p50 0.8 ms, up to ~4 ms
// bus wait).  The 50 Hz policy uses every other state: each command carries the sampleUs of its state, so the MCU
// knows which cycles are policy cycles.  Those stay on the 10 ms grid (policy states 20 ms apart, as trained); the
// cycle between them starts FEEDBACK_EARLY_US early (states 7.5 / 12.5 ms apart), its read ends ~7.5 ms after the
// policy state and the bus is idle when the command arrives.  Host POLICY_TRIGGER_MIN_US (15 ms) never triggers on
// the early state.  0 = uniform 10 ms reads.
// With state v3 (216 B) and the web process split, commands reach the MCU 7.2 ms (p50) after the policy state; a
// 2500 us early read (4.4 ms) ended at +8.1 ms, so every command waited ~0.9 ms for the bus.  3200 is the largest value the static_assert below allows (worst-case policy-cycle read must finish).
constexpr uint32_t FEEDBACK_EARLY_US = 3200;
// Phase lock is dropped when no policy command was applied for this long.
constexpr uint32_t FEEDBACK_PHASE_HOLD_US = 100000;
static_assert(SERVO_FEEDBACK_TIMEOUT_US <= SERVO_REPLY_US && SERVO_FEEDBACK_TIMEOUT_US < CONTROL_US,
              "feedback timeout must fit within one control cycle");
static_assert(FEEDBACK_EARLY_US + SERVO_FEEDBACK_TIMEOUT_US + 1500 < CONTROL_US,
              "early cycle must start after the policy cycle's goal write + feedback read");
// Provisional safety limits: validate bus timing and stopping behaviour on supported hardware.
constexpr unsigned SERVO_MISSING_CONFIRM_CYCLES = 3;  // Same ID in consecutive feedback reads.
// Maximum age of any last valid sample while enabled.  It must outlast SERVO_MISSING_CONFIRM_CYCLES misses, including
// a phase-locked early read and the last read's timeout; at 30 ms two misses faulted even when the third read was valid.
constexpr uint32_t SERVO_FEEDBACK_MAX_AGE_US = 45000;
constexpr uint32_t MICROSECONDS_PER_MILLISECOND = 1000;  // Rounded-up age unit in the degraded state packet.
static_assert(SERVO_MISSING_CONFIRM_CYCLES > 0, "missing confirmation must be nonzero");
static_assert(SERVO_FEEDBACK_MAX_AGE_US > SERVO_MISSING_CONFIRM_CYCLES * CONTROL_US + FEEDBACK_EARLY_US +
                                              SERVO_FEEDBACK_TIMEOUT_US + 1500,
              "feedback age must not expire before the missing confirmation cycles");
// Error status byte of a servo reply (Feetech STS memory table 0x41: 1 voltage, 2 encoder, 4 overheat, 8 overcurrent,
// 32 overload).  The servo answered, so it is online: a status
// never faults the robot.  With the encoder bit set, a position more than this far from the
// last one is not trusted and counts as a missing reply.
constexpr uint8_t SERVO_STATUS_SENSOR = 2;
constexpr float SERVO_SENSOR_MAX_STEP_RAD = 0.35f;
constexpr unsigned SERVO_FEEDBACK_HISTORY_SIZE = 16;  // MCU cycles retained in each diagnostic snapshot.
struct ServoFeedbackStats {
  uint32_t noValidResponse, checksumErrors, lengthErrors, deviceErrors;
  uint32_t invalidPositions, duplicateIds, receiveTimeouts;  // invalidPositions: kept for the ABI, always 0 now.
};
constexpr uint16_t SERVO_POSITION_MAX = 4095;
// A joint pushed past an encoder end, or with a far-off position offset, reports present position beyond 0..4095
// (15-bit sign-magnitude, bit 15 = negative: -32767..32767).  Every checksummed value is decoded, so such a joint
// stays online (visible, zeroable); it only blocks arming / faults an enabled MCU (DIAG_JOINT_RANGE).
constexpr uint16_t SERVO_POSITION_SIGN = 0x8000;
constexpr float SERVO_POSITION_STEPS = float(SERVO_POSITION_MAX);
// Feetech 1910 reference conversion: position divisor 4095, speed divisor 4096.
// Present speed is sign-magnitude; one magnitude unit represents 50 steps/s.
constexpr float SERVO_SPEED_STEPS = 4096.0f;
constexpr float SERVO_SPEED_UNIT = 50.0f;
constexpr int32_t SERVO_CENTER_POS = 2047;  // Policy radians-to-position origin.
constexpr uint16_t CAL_HOLD_POS = 2048;  // Firmware mid command's center value.
// Shoulder pitch spans -190..+100 deg (models/shoulder190), more than the +-180 deg around a mid at the joint zero.
// Its servo mid (raw 2048) therefore sits at model angle -45 deg, the middle of that range, so the encoder wrap
// point lies 180 deg away (+135 / -225 deg), outside the range.  SERVO_MID_SHIFT = raw at model 0 minus the mid,
// a design constant, the same on every robot.  The web ZERO still runs at the joint's mechanical zero: RESET_MID,
// then the servo's position offset register is moved by the shift (ServoService), so model 0 reads
// CAL_HOLD_POS + SERVO_MID_SHIFT.  Firmware older than this used per-robot hand-measured centers: after flashing,
// zero both shoulder pitch joints once from the web page.
constexpr int32_t SHOULDER_PITCH_MID_STEPS = 512;  // 45 deg = 4096 / 8 steps.
constexpr unsigned LEFT_SHOULDER_PITCH_INDEX = 12, RIGHT_SHOULDER_PITCH_INDEX = 15;
constexpr int32_t SERVO_MID_SHIFT[MOTOR_COUNT] = {
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  int32_t(MOTOR_SIGNS[LEFT_SHOULDER_PITCH_INDEX]) * SHOULDER_PITCH_MID_STEPS, 0, 0,
  int32_t(MOTOR_SIGNS[RIGHT_SHOULDER_PITCH_INDEX]) * SHOULDER_PITCH_MID_STEPS, 0, 0,
  0
};
// Policy radians-to-position origin per joint (raw at model angle 0).
constexpr int32_t servoCenter(unsigned index) { return SERVO_CENTER_POS + SERVO_MID_SHIFT[index]; }
// Raw position the calibration services hold and verify at the joint's zero (CENTER / ZERO).
constexpr uint16_t calZeroPosition(unsigned index) { return uint16_t(CAL_HOLD_POS + SERVO_MID_SHIFT[index]); }
constexpr int32_t SERVO_CENTERS[MOTOR_COUNT] = {
  servoCenter(0), servoCenter(1), servoCenter(2), servoCenter(3), servoCenter(4), servoCenter(5),
  servoCenter(6), servoCenter(7), servoCenter(8), servoCenter(9), servoCenter(10), servoCenter(11),
  servoCenter(12), servoCenter(13), servoCenter(14), servoCenter(15), servoCenter(16), servoCenter(17),
  servoCenter(18)
};
static_assert(SERVO_CENTERS[0] == SERVO_CENTER_POS, "legs keep the default center");
// Joint directions on the wire: bit i set = joint i turns with sign -1.  MOTOR_SIGNS is only the build default; the
// host sends each robot's table (logs/motor-signs.json, set from the web joint direction test) after every bridge
// connect, and the MCU refuses to arm until it has one (DIAG_MOTOR_SIGNS).  Shoulder pitch is locked to its default:
// its shifted mid (SERVO_MID_SHIFT) and the offset written at ZERO depend on the sign, so flipping it needs a rebuild
// and a re-zero.
constexpr uint32_t negativeSignMask() {
  uint32_t mask = 0;
  for (unsigned index = 0; index < MOTOR_COUNT; ++index) if (MOTOR_SIGNS[index] < 0) mask |= 1u << index;
  return mask;
}
constexpr uint32_t signLockedMask() {
  uint32_t mask = 0;
  for (unsigned index = 0; index < MOTOR_COUNT; ++index) if (SERVO_MID_SHIFT[index]) mask |= 1u << index;
  return mask;
}
constexpr uint32_t DEFAULT_NEGATIVE_SIGN_MASK = negativeSignMask();
constexpr uint32_t SIGN_LOCKED_MASK = signLockedMask();
constexpr bool validNegativeSignMask(uint32_t mask) {
  return !(mask & ~ALL_MASK) && !((mask ^ DEFAULT_NEGATIVE_SIGN_MASK) & SIGN_LOCKED_MASK);
}
static_assert(SIGN_LOCKED_MASK == ((1u << LEFT_SHOULDER_PITCH_INDEX) | (1u << RIGHT_SHOULDER_PITCH_INDEX)),
              "only the shifted shoulder pitch joints have a locked direction");
static_assert(SERVO_MID_SHIFT[LEFT_SHOULDER_PITCH_INDEX] == -SHOULDER_PITCH_MID_STEPS &&
              SERVO_MID_SHIFT[RIGHT_SHOULDER_PITCH_INDEX] == SHOULDER_PITCH_MID_STEPS,
              "shoulder pitch mid sits at model -45 deg on both sides");
// Feetech position offset (EEPROM 0x1F): sign-magnitude, bit 15 = negative.  RESET_MID rewrites it so the present
// position reads CAL_HOLD_POS; present = encoder - offset, so raising the offset lowers the reading by the same
// amount.  ZERO computes the offset from the shaft angle within one turn (see ServoService::advanceOffset).
constexpr uint16_t SERVO_OFFSET_SIGN = 0x8000;
constexpr int32_t SERVO_OFFSET_MAX = 2047;  // Documented for the STS series; a servo may accept more.
constexpr int32_t SERVO_TURN_STEPS = 4096;  // Encoder steps in one shaft turn.
// Persistent mid commands are spaced across control ticks, not blocking delays.
constexpr unsigned CAL_ZERO_MAX_RETRIES = 3;  // In addition to the initial RESET_MID.
constexpr unsigned CAL_PROBE_ATTEMPTS = 2;  // Retry only read-only contact, never a failed mid sequence.
// ZERO / CENTER: a stage whose bus transaction failed (lost reply or readback) is retried on the next ticks, up to
// this many attempts in all. These bus retries do not consume zero-position rewrite attempts.
constexpr unsigned CAL_STAGE_ATTEMPTS = 3;
// A calibration hold is released only after its joint has had no valid feedback this long.  Held joints keep a fixed
// goal (no motion command runs in calibration), so this tolerates bus noise; motion keeps SERVO_FEEDBACK_MAX_AGE_US.
constexpr uint32_t CAL_HOLD_MAX_AGE_US = 100000;
// SCAN_IDS: bus IDs probed per request, one per control tick (an empty ID costs a full SERVO_REPLY_US wait), so a
// request finishes well inside the host's 1 s service reply timeout.  An answering ID is read SERVO_SCAN_PROBES
// times; any collision, extra frame or stray byte in one of them marks the ID as shared by several servos.
constexpr unsigned SERVO_SCAN_BLOCK_IDS = 16;
constexpr unsigned SERVO_SCAN_PROBES = 3;
constexpr uint32_t CAL_MID_INTERVAL_US = 1000000;
constexpr uint32_t CAL_MID_SETTLE_US = 100000;
// Feetech RESET (factory defaults) can reboot the servo; give it time before reporting the command complete so the
// web UI can start a fresh bus scan without racing the reboot.  Keep this below SERVICE_REPLY_TIMEOUT_S.
constexpr uint32_t SERVO_RESET_SETTLE_US = 500000;
constexpr int32_t CAL_CENTER_TOLERANCE = int32_t(0.05f * SERVO_POSITION_STEPS / 6.283185307f);

// Source policy profiles are metadata, never Feetech P/D register values.
constexpr uint16_t GAIN_PROFILE_DEFAULT = 400;
constexpr uint16_t GAIN_PROFILE_WALK = 125;
// Expected Feetech position P gain.  The policies were trained with the BAM hd1910M model at kp_fw = 5.
// The factory P (~32) makes the real joints 4-5x faster / stiffer than the model (suspended knee steps).
// The servo EEPROM gains (0x15/0x16) are the source of truth: preflight copies them into RAM
// (50/51) and every arm re-sends them; the web GAINS_WRITE service is the only path that writes EEPROM.  This
// value is no longer written by the firmware; it is the reference the web page flags mismatches against.
// Keep in sync with constants.py SERVO_LIVE_KP.
constexpr uint8_t SERVO_LIVE_KP = 5;
// Wait for the EEPROM write to complete before relocking. The wait spans multiple control ticks.
constexpr uint32_t GAIN_EEPROM_SETTLE_US = 10000;
constexpr unsigned GAIN_READBACK_RETRIES = 3;  // Shared by the pre-write comparison and final verification.
constexpr uint32_t GAIN_READBACK_INTERVAL_US = 1000000;
// QMI8658 CTRL5 on-chip low-pass = anti-alias filter before the MCU reads (the chip runs at ODR code 4,
// ~448 Hz; with the LPF off, servo-impact vibration above 50 Hz folded into the gyro the policy sees).
// Bits (datasheet): aLPF_EN 0, aLPF_MODE 2:1, gLPF_EN 4, gLPF_MODE 6:5; mode 00/01/10/11 = 2.66/3.63/5.39/13.37 % of
// ODR. 0x33 = gyro + accel, mode 01 (~16 Hz at ~448 Hz ODR). 0x00 = off.
// 0x77 = gyro + accel, mode 11 (~60 Hz): the 16 Hz filter cost ~10 ms of gyro lag; anti-aliasing now
// comes from 400 Hz reads + the 4-sample mean in the MCU (IMU_US / IMU_AVERAGE_SAMPLES).
// Keep in sync with constants.py IMU_CHIP_LPF_CTRL5 (recorded in capture metadata).
constexpr uint8_t QMI_LPF_CONFIG = 0x77;
constexpr uint32_t IMU_RETRY_US = 1000000;
constexpr unsigned IMU_FAILURE_LIMIT = 12;  // consecutive failed reads before re-init: 30 ms at 400 Hz (was 3 at 100 Hz)
constexpr unsigned THREAD_STACK_BYTES = 4096;
// Lower Zephyr priority number runs first; RPC cannot block the bus owner.
// Control is not the highest priority: its servo-bus transactions busy-wait (~5.5 ms per 10 ms cycle), which starved
// the RouterBridge update thread (library UPDATE_THREAD_PRIORITY 5) that parses incoming commands, so every
// command arriving in that window waited for it to end (measured: commands only admitted 0-5 ms after each state).
// Now IMU (4) and the Bridge update thread (5) preempt control; the servo UART RX is IRQ + ring buffer, the bus is
// auto-direction (no DE pin), so a short preemption loses nothing.  Bridge reconnect task and report stay below.
constexpr int CONTROL_PRIORITY = 6, IMU_PRIORITY = 4, BRIDGE_PRIORITY = 7, REPORT_PRIORITY = 8;
constexpr uint32_t BRIDGE_RETRY_MIN_MS = 250;
constexpr uint32_t BRIDGE_RETRY_MAX_MS = 2000;
constexpr uint32_t BRIDGE_PROBE_MS = 2000;
constexpr unsigned RETRY_MULTIPLIER = 2;
constexpr uint32_t IDLE_SLEEP_MS = 100;
// Diagnostic snapshots are low-priority and rate-limited, never printed on the bus UART.
constexpr uint32_t DIAGNOSTIC_REPORT_US = 1000000;
constexpr uint32_t DIAGNOSTIC_REPORT_ENABLED_US = 3000000;
