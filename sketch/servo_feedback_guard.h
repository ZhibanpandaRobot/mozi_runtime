#pragma once
#include "mozi_config.h"

// One bus owner updates these timestamps; bits always describe actual valid replies.
class ServoFeedbackGuard {
 public:
  void update(uint32_t mask, uint32_t now) {
    for (unsigned index = 0; index < MOTOR_COUNT; ++index) {
      const uint32_t bit = 1u << index;
      if (mask & bit) { lastValid[index] = now; seen |= bit; missingCycles[index] = 0; }
      else if (missingCycles[index] < SERVO_MISSING_CONFIRM_CYCLES) ++missingCycles[index];
    }
  }

  // Fault on the simultaneous threshold or a per-joint consecutive threshold.
  bool missingFault(uint32_t mask) const {
    const uint32_t missing = ALL_MASK & ~mask;
    unsigned missingCount = 0;
    for (unsigned index = 0; index < MOTOR_COUNT; ++index) {
      if (!(missing & (1u << index))) continue;
      if (++missingCount >= SERVO_MISSING_JOINTS_FAULT_COUNT ||
          missingCycles[index] >= SERVO_MISSING_CONFIRM_CYCLES) return true;
    }
    return false;
  }

  uint32_t expiredMask(uint32_t now, uint32_t maxAgeUs = SERVO_FEEDBACK_MAX_AGE_US) const {
    uint32_t expired = ALL_MASK & ~seen;
    for (unsigned index = 0; index < MOTOR_COUNT; ++index)
      if ((seen & (1u << index)) && now - lastValid[index] >= maxAgeUs)
        expired |= 1u << index;
    return expired;
  }

  // Calibration holds whose joint has had no valid sample for CAL_HOLD_MAX_AGE_US.  Dropped or corrupt sync reads
  // do not lose a hold; a servo that stops answering does.
  uint32_t lostHolds(uint32_t heldMask, uint32_t now) const { return heldMask & expiredMask(now, CAL_HOLD_MAX_AGE_US); }

  // Wake the bus task by the first age deadline, even without an incoming command.
  uint32_t untilExpiry(uint32_t now) const {
    if (seen != ALL_MASK) return 0;
    uint32_t remaining = SERVO_FEEDBACK_MAX_AGE_US;
    for (unsigned index = 0; index < MOTOR_COUNT; ++index) {
      const uint32_t age = now - lastValid[index];
      if (age >= SERVO_FEEDBACK_MAX_AGE_US) return 0;
      const uint32_t left = SERVO_FEEDBACK_MAX_AGE_US - age;
      if (left < remaining) remaining = left;
    }
    return remaining;
  }

  void resetMissing() { for (unsigned index = 0; index < MOTOR_COUNT; ++index) missingCycles[index] = 0; }

 private:
  uint32_t lastValid[MOTOR_COUNT] = {}, seen = 0;
  unsigned missingCycles[MOTOR_COUNT] = {};
};
