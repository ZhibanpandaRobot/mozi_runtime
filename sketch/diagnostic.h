#pragma once
#include <string.h>
#include "protocol.h"

// Additive side-channel: do not change the motor/IMU ABI for logging.
constexpr char DIAGNOSTIC_MAGIC[] = "MZD1";
constexpr unsigned DIAGNOSTIC_BYTES = 52;
constexpr char SERVO_DIAGNOSTIC_MAGIC[] = "MZF1";
constexpr unsigned SERVO_FEEDBACK_HEADER_WORDS = 2;   // count, faultCount.
constexpr unsigned SERVO_FEEDBACK_COUNTER_WORDS = 7;  // ServoFeedbackStats fields.
constexpr unsigned SERVO_FEEDBACK_CYCLE_WORDS = 4;    // ServoFeedbackCycle fields.
constexpr unsigned SERVO_DIAGNOSTIC_BYTES = MAGIC_BYTES + SERVO_FEEDBACK_HEADER_WORDS * sizeof(uint32_t) +
                                             SERVO_FEEDBACK_COUNTER_WORDS * sizeof(uint32_t) +
                                             SERVO_FEEDBACK_HISTORY_SIZE * SERVO_FEEDBACK_CYCLE_WORDS * sizeof(uint32_t);
// Latched fault bits can be combined when several safety checks fail together.
enum FaultReason : uint32_t {
  DIAG_BRIDGE_LOST = 1, DIAG_HOST_WATCHDOG = 2, DIAG_IMU_STALE = 4,
  DIAG_PREFLIGHT = 8, DIAG_ARM_CANCELLED = 16, DIAG_JOINTS_MISSING = 32,
  DIAG_INVALID_GOAL = 64,
  // A joint reports a position outside the encoder range while arming or enabled (fault mask clears its bit).
  DIAG_JOINT_RANGE = 128,
  // Arming before the host sent this robot's joint directions since the bridge connected (MOZI_SIGNS).
  DIAG_MOTOR_SIGNS = 256
};
// Rejection bits identify why a received command was not admitted.
enum RejectionReason : uint32_t {
  REJECT_PACKET = 1, REJECT_SEQUENCE = 2, REJECT_BRIDGE = 4, REJECT_SAMPLE_AGE = 8
};
#pragma pack(push, 1)
struct DiagnosticPacket {
  char magic[MAGIC_BYTES];
  uint32_t faultCount, faultUs, faultCommandSequence, faultMask, faultReasons;
  uint32_t faultHostAgeUs, faultImuAgeUs;
  uint32_t rejectedCount, rejectedSequence, rejectionReasons, commissionIndex, bridgeReconnects;
};
struct ServoFeedbackCycle {
  uint32_t sequence, startedUs, elapsedUs, mask;
};
struct ServoFeedbackDiagnostic {
  char magic[MAGIC_BYTES];
  uint32_t count, faultCount;
  ServoFeedbackStats counters;
  ServoFeedbackCycle cycles[SERVO_FEEDBACK_HISTORY_SIZE];
};
static_assert(sizeof(ServoFeedbackStats) == SERVO_FEEDBACK_COUNTER_WORDS * sizeof(uint32_t), "servo feedback counters ABI");
static_assert(sizeof(ServoFeedbackCycle) == SERVO_FEEDBACK_CYCLE_WORDS * sizeof(uint32_t), "servo feedback cycle ABI");
static_assert(sizeof(ServoFeedbackDiagnostic) == SERVO_DIAGNOSTIC_BYTES, "servo feedback diagnostic ABI");
#pragma pack(pop)
static_assert(sizeof(DiagnosticPacket) == DIAGNOSTIC_BYTES, "diagnostic ABI");

// Keep a full ring on uint32 wrap, while retaining the same next slot and wire ABI.
// count is a ring cursor after wrap, not a lifetime total.
static_assert(SERVO_FEEDBACK_HISTORY_SIZE &&
              (uint64_t(UINT32_MAX) + 1) % SERVO_FEEDBACK_HISTORY_SIZE == 0,
              "history size must divide the counter range");
inline void recordServoFeedback(ServoFeedbackDiagnostic& history, const ServoFeedbackCycle& cycle) {
  history.cycles[history.count % SERVO_FEEDBACK_HISTORY_SIZE] = cycle;
  if (++history.count == 0) history.count = SERVO_FEEDBACK_HISTORY_SIZE;
}

// Capture only the fault edge: disarm/recovery must not overwrite its evidence.
inline void latchFault(DiagnosticPacket& diagnostic, uint32_t reasons, uint32_t now,
                       uint32_t sequence, uint32_t mask, uint32_t hostAge, uint32_t imuAge) {
  ++diagnostic.faultCount;
  diagnostic.faultUs = now;
  diagnostic.faultCommandSequence = sequence;
  diagnostic.faultMask = mask;
  diagnostic.faultReasons = reasons;
  diagnostic.faultHostAgeUs = hostAge;
  diagnostic.faultImuAgeUs = imuAge;
}
