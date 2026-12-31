#pragma once
#include <stdint.h>
#include "mozi_config.h"

// Motor ABI v2 rejects packets using incompatible actuator semantics.  State v3 (MZS3) carries positions and
// velocities only: the reserved current channel and the applied-target echo (2 x 76 bytes, ~0.76 ms of 2 Mbps
// UART per state) moved out; the applied targets ride on the 1 Hz telemetry packet (MZH2) instead.
// The state carries `overrange` (216 -> 220 bytes, magic unchanged; the exact size checks on both sides reject a
// mixed firmware and runtime): joints that answered with a position outside the encoder range (online, but they
// block arming).
constexpr unsigned MAGIC_BYTES = 4;
constexpr uint8_t STATE_VERSION = 3;
constexpr char COMMAND_MAGIC[] = "MZC2", STATE_MAGIC[] = "MZS3", SERVICE_MAGIC[] = "MZV2";
constexpr char REPLY_MAGIC[] = "MZA2", IMU_MAGIC[] = "MZI1";
// Diagnostic side channels (python/mozi/wire.py LATENCY_MAGIC / TRACE_MAGIC).
constexpr char LATENCY_MAGIC[] = "MZL1", TRACE_MAGIC[] = "MZT1";
// Exact byte counts are protocol contracts, deliberately independent of sizeof.
constexpr unsigned COMMAND_BYTES = 92, STATE_BYTES = 220, SERVICE_BYTES = 16, REPLY_BYTES = 16, IMU_BYTES = 32;
constexpr unsigned TRACE_BYTES = 252;
constexpr unsigned LATENCY_CONFIG_BYTES = 12, LATENCY_HEADER_BYTES = 24, LATENCY_EVENT_BYTES = 40;
// LatencyHeader.flags: recording active; stopped and this batch is the final one (drained).
constexpr uint32_t LATENCY_FLAG_ACTIVE = 1, LATENCY_FLAG_DRAINED = 2;
// Hardware telemetry and RAM-only live gain channels (python/mozi/wire.py TELEMETRY_MAGIC / LIVE_GAINS_MAGIC).
// Telemetry v3 (MZH3) adds the active joint direction mask and whether the host has set it since the bridge connected.
constexpr char TELEMETRY_MAGIC[] = "MZH3", LIVE_GAINS_MAGIC[] = "MZG1";
constexpr unsigned TELEMETRY_BYTES = 238, LIVE_GAINS_BYTES = 46;
// Per-robot joint directions from the host (python/mozi/wire.py MOTOR_SIGNS_MAGIC): see validNegativeSignMask.
constexpr char MOTOR_SIGNS_MAGIC[] = "MZD1";
constexpr unsigned MOTOR_SIGNS_BYTES = 12;
// Completion errors identify the failed device transaction stage; zero means success.
enum ServiceError : uint16_t {
  SERVICE_OK = 0, SERVICE_READBACK_FAILED = 2, SERVICE_CENTER_FAILED = 4, SERVICE_HOST_LOST = 5,
  SERVICE_PROBE_FAILED = 6, SERVICE_TORQUE_OFF_FAILED = 7, SERVICE_GOAL_FAILED = 8,
  SERVICE_TORQUE_ON_FAILED = 9, SERVICE_MID_READ_FAILED = 10,
  SERVICE_GAIN_READ_FAILED = 11, SERVICE_GAIN_UNLOCK_FAILED = 12, SERVICE_GAIN_LOCK_FAILED = 13,
  SERVICE_GAIN_VERIFY_FAILED = 14,
  // SET_SERVO_ID: the target ID already answers (another servo owns it), EEPROM unlock / relock failed,
  // or the servo does not answer at the target ID with that ID in its register after the write.
  SERVICE_ID_CONFLICT = 15, SERVICE_ID_UNLOCK_FAILED = 16, SERVICE_ID_LOCK_FAILED = 17,
  SERVICE_ID_VERIFY_FAILED = 18,
  // ZERO that rewrites the position offset (shoulder pitch, or a servo turned by whole turns): EEPROM unlock / relock
  // failed, or position / offset readback after the write mismatches.  19 is retired (offset out of register range).
  SERVICE_OFFSET_UNLOCK_FAILED = 20, SERVICE_OFFSET_LOCK_FAILED = 21, SERVICE_OFFSET_VERIFY_FAILED = 22,
  // JOINT_ENABLE of a joint whose present position is outside the encoder range 0..4095 (zero it first).
  SERVICE_OUT_OF_RANGE = 23,
  // SET_SERVO_ID: more than one servo answers at the source ID; the bus cannot address one of them, so nothing is
  // written (connect only one of them and retry).
  SERVICE_ID_SHARED = 24,
  // The MCU faulted while the request ran (e.g. a held joint lost feedback): every joint was released and the
  // request stopped where it was.  The fault stays latched until disarm; read the MCU diagnostic for its cause.
  SERVICE_ABORTED_FAULT = 26,  // 25 is reserved.
  SERVICE_ZERO_TIMEOUT = 27,  // The initial zero and three spaced rewrites failed position verification.
  // ZERO stored the right offset, but the servo still counts whole turns made since power-up and reads that many turns
  // away (also: CENTER of such a joint).  The joint stays released; it reads its zero after a servo power cycle.
  SERVICE_ZERO_POWER_CYCLE = 28,
  // RESET_SERVO: a joint is still held by calibration; release all holds before resetting a servo.
  SERVICE_RESET_BLOCKED = 29
};

// V2 wire values describe device execution; legacy names remain source-compatible.
enum Mode : uint8_t {
  DISARM = 0, ARM = 1, TIMED_TARGET = 2, HOLD = 3, MAINTENANCE = 4,
  POLICY = TIMED_TARGET, CALIBRATE = MAINTENANCE
};
// GAINS_READ/GAINS_WRITE: servo P/D gains.  Reply value = EEPROM P | EEPROM D << 8 | RAM P << 16 | RAM D << 24.
// GAINS_WRITE request value = P | D << 8 (P >= 1); it is the only request with a nonzero value.
// JOINT_ENABLE: torque one joint on, holding its present position (reply value = held raw position).
// JOINT_RELEASE: torque one joint off (reply value 0).  Both act only in MAINTENANCE mode, like CENTER.
// SET_SERVO_ID: request value = the servo's current bus ID (e.g. a factory-new servo); it is rewritten to the
// joint's configured MOTOR_IDS[index] (persistent EEPROM) and left torque-off.  Reply value = the new ID.
// SCAN_IDS: read-only bus scan; request value = first ID to probe, index is ignored and torque is untouched.  The
// MCU probes up to SERVO_SCAN_BLOCK_IDS IDs and stops at the first that answers.  Reply value: bits 0..7 = that ID
// (or the last ID probed when none answered), SCAN_* flags, bits 16..31 = raw present position (SCAN_POSITION).
// RESET_SERVO: request value = the bus ID to send the Feetech RESET instruction to, index is ignored.  The factory
// reset may restore the servo ID, baud rate and EEPROM settings; the operator must rescan afterwards.
// Several failed operations put the raw servo status byte in the reply value (see SERVICE_ERRORS in the web UI).
// Errors that already define a value keep it: SERVICE_ID_VERIFY_FAILED carries the read-back ID, while
// SERVICE_OUT_OF_RANGE / SERVICE_ZERO_TIMEOUT / SERVICE_ZERO_POWER_CYCLE carry the position.
enum Operation : uint8_t { ZERO, CENTER, READ, GAINS_READ, GAINS_WRITE, JOINT_ENABLE, JOINT_RELEASE, SET_SERVO_ID,
                           SCAN_IDS, RESET_SERVO };
// SCAN_IDS reply flags (python/mozi/wire.py decode_scan mirrors them).  FOUND: the ID answered.  SHARED: two frames,
// a collision or stray bytes, i.e. several servos at one ID.  UNSTABLE: it missed some of its probes.  DEVICE_ERROR:
// it answered with an error status.  POSITION: bits 16..31 hold a valid present position word.  STATUS: bits 16..31
// hold the raw error status byte instead of a position (mutually exclusive with POSITION).
constexpr uint32_t SCAN_ID_MASK = 0xFF, SCAN_FOUND = 1u << 8, SCAN_SHARED = 1u << 9, SCAN_UNSTABLE = 1u << 10,
                   SCAN_DEVICE_ERROR = 1u << 11, SCAN_POSITION = 1u << 12, SCAN_STATUS = 1u << 13;
constexpr unsigned SCAN_POSITION_SHIFT = 16;
// Bit positions of the gain bytes in a GAINS_READ/GAINS_WRITE value (python/mozi/wire.py mirrors them).
constexpr unsigned GAIN_EEPROM_P_SHIFT = 0, GAIN_EEPROM_D_SHIFT = BYTE_BITS;
constexpr unsigned GAIN_RAM_P_SHIFT = 2 * BYTE_BITS, GAIN_RAM_D_SHIFT = 3 * BYTE_BITS;
constexpr uint32_t GAINS_REQUEST_MASK = 0xFFFFu;  // A GAINS_WRITE request carries only the EEPROM P/D bytes.
constexpr uint8_t LAST_OPERATION = RESET_SERVO;
// State bits describe MCU-wide status; ENABLED is not per-joint torque readback.
enum Flag : uint8_t { IMU_OK = 1, ENABLED = 2, BRIDGE_OK = 4, CALIBRATING = 8, FAULT = 16,
                      HARDWARE_READY = 32, FEEDBACK_DEGRADED = 64 };

// No padding: Linux uses little-endian struct packing with the same field order.
#pragma pack(push, 1)
struct CommandPacket {
  char magic[MAGIC_BYTES];
  uint32_t sequence, sampleUs;
  uint8_t mode, reserved;
  uint16_t kp;
  float targets[MOTOR_COUNT];
};
// Timestamps are MCU microseconds; mask bits and arrays use MOTOR_IDS order.
struct StatePacket {
  char magic[MAGIC_BYTES];
  uint8_t version, flags;
  uint16_t reserved;
  uint32_t sequence, sampleUs, imuUs, commandSequence, mask, overruns, drops, invalid, overrange;
  float acceleration[SPATIAL_AXES], gyro[SPATIAL_AXES];
  float positions[MOTOR_COUNT], velocities[MOTOR_COUNT];
};
struct ServicePacket {
  char magic[MAGIC_BYTES];
  uint32_t sequence;
  uint8_t operation, index;
  uint16_t reserved;
  int32_t value;
};
struct ReplyPacket {
  char magic[MAGIC_BYTES];
  uint32_t sequence;
  uint8_t operation, index;
  uint16_t error;
  int32_t value;
};
// One optional snapshot of the first applied policy command in a capture.
struct TracePacket {
  char magic[MAGIC_BYTES];
  uint32_t commandSequence, receivedUs, goalUs, feedbackUs, mask;
  float targets[MOTOR_COUNT];
  uint16_t goals[MOTOR_COUNT], positions[MOTOR_COUNT], speeds[MOTOR_COUNT], loads[MOTOR_COUNT];
};
struct ImuPacket {
  char magic[MAGIC_BYTES];
  uint32_t sampleUs;
  float acceleration[SPATIAL_AXES], gyro[SPATIAL_AXES];
};
struct LatencyConfig { char magic[MAGIC_BYTES]; uint32_t token, durationMs; };
struct LatencyHeader { char magic[MAGIC_BYTES]; uint32_t token, count, dropped, emittedUs, flags; };
struct LatencyEvent {
  uint32_t eventSequence, commandSequence, sampleUs, receivedUs, dueUs;
  uint32_t eventUs, auxUs, code, queueDepth, detail;
};
// Additive 1 Hz hardware telemetry (gains, voltage, temperature, peak load) and RAM-only per-policy gains.
struct TelemetryPacket {
  char magic[MAGIC_BYTES];
  uint8_t commissioned, signsSet;  // signsSet: the host's direction table is active (else the build default).
  uint8_t eepromP[MOTOR_COUNT], eepromD[MOTOR_COUNT];
  uint8_t liveP[MOTOR_COUNT], liveD[MOTOR_COUNT];
  uint8_t voltageDeciV[MOTOR_COUNT], tempC[MOTOR_COUNT];
  int16_t loadPermille[MOTOR_COUNT];
  float targets[MOTOR_COUNT];  // Last goal written to the bus (encoder frame), for the web view.
  uint32_t negativeSigns;  // Active direction mask: bit i set = joint i has sign -1.
};
struct LiveGainsPacket {
  char magic[MAGIC_BYTES];
  uint32_t sequence;
  uint8_t p[MOTOR_COUNT], d[MOTOR_COUNT];
};
// The whole table every time (idempotent, no ordering): the host resends it until telemetry echoes it.
struct MotorSignsPacket {
  char magic[MAGIC_BYTES];
  uint32_t sequence, negativeSigns;
};
#pragma pack(pop)
static_assert(sizeof(CommandPacket) == COMMAND_BYTES, "command ABI");
static_assert(sizeof(StatePacket) == STATE_BYTES, "state ABI");
static_assert(sizeof(ServicePacket) == SERVICE_BYTES, "service ABI");
static_assert(sizeof(ReplyPacket) == REPLY_BYTES, "reply ABI");
static_assert(sizeof(ImuPacket) == IMU_BYTES, "IMU ABI");
static_assert(sizeof(TracePacket) == TRACE_BYTES, "trace ABI");
static_assert(sizeof(LatencyConfig) == LATENCY_CONFIG_BYTES && sizeof(LatencyHeader) == LATENCY_HEADER_BYTES &&
              sizeof(LatencyEvent) == LATENCY_EVENT_BYTES, "latency ABI");
static_assert(sizeof(TelemetryPacket) == TELEMETRY_BYTES, "telemetry ABI");
static_assert(sizeof(LiveGainsPacket) == LIVE_GAINS_BYTES, "live gains ABI");
static_assert(sizeof(MotorSignsPacket) == MOTOR_SIGNS_BYTES, "motor signs ABI");
enum LatencyCode : uint32_t {
  LAT_RECEIVED = 1, LAT_GOAL = 2, LAT_LATE = 3, LAT_SUPERSEDED = 4, LAT_OVERFLOW = 5,
  LAT_CANCELLED = 6, LAT_REJECTED = 7, LAT_GOAL_FAILED = 8, LAT_FEEDBACK = 9
};

// Fixed-latency device-target decision.
enum class TargetDue : uint8_t { NotYet, Apply, Drop };

// GAINS_WRITE carries two gain bytes (a zero P, a limp joint, is rejected); SET_SERVO_ID, SCAN_IDS and RESET_SERVO
// carry a bus ID; every other operation carries 0.
inline bool validServiceValue(uint8_t operation, int32_t value) {
  if (operation == SET_SERVO_ID || operation == SCAN_IDS || operation == RESET_SERVO)
    return value >= 0 && value <= SERVO_MAX_DEVICE_ID;
  if (operation != GAINS_WRITE) return value == 0;
  return (static_cast<uint32_t>(value) & ~GAINS_REQUEST_MASK) == 0 && (value & BYTE_MASK) != 0;
}

// Compare sequence numbers modulo 2^32 within the forward half-range.
inline bool sequenceNewer(uint32_t sequence, uint32_t previous) {
  return static_cast<int32_t>(sequence - previous) > 0;
}
