#pragma once
#include "feetech_bus.h"
#include "protocol.h"

// Tick-driven calibration keeps watchdog and feedback processing alive between mids.
// Holds accumulate: an operation releases only its own joint and adds it back on success,
// so joints already held stay torqued while the next one is serviced. The caller still
// releases every joint on any error, exit, stale heartbeat or held-joint loss.  ZERO / CENTER retry a
// failed idempotent bus step (lost reply or readback) on the next ticks before reporting an error.
//
// Per-operation stage sequences (each stage runs on its own control tick):
//   ZERO          PREPARE -> PROBE -> DISABLE_TORQUE -> RESET_MID -> VERIFY_MID -> OFFSET_READ [-> OFFSET_*]
//                 -> HOLD_CENTER -> ENABLE_TORQUE (held)
//                 A joint that moved off its zero before torque-on goes back to RESET_MID (see retryZero).
//                 OFFSET_READ finds the shaft angle without the turns the servo counted; when the offset RESET_MID
//                 wrote is not the one that puts this angle at the joint's zero raw (shoulder pitch: shifted mid;
//                 any joint: a servo turned by whole turns), OFFSET_* unlock EEPROM, write it, relock and verify.
//   CENTER        PREPARE -> PROBE -> DISABLE_TORQUE -> HOLD_CENTER -> ENABLE_TORQUE                (held)
//                 Both hold calZeroPosition(index): raw 2048, or the shifted zero raw for shoulder pitch.
//   JOINT_ENABLE  PREPARE -> PROBE -> HOLD_PRESENT -> ENABLE_TORQUE                                 (held)
//   JOINT_RELEASE PREPARE -> DISABLE_TORQUE                                                         (released)
//   GAINS_WRITE   PREPARE -> PROBE -> DISABLE_TORQUE -> GAIN_* (see advanceGainWrite)               (released)
//   SET_SERVO_ID  PREPARE -> ID_* (see advanceSetId): probe source ID, check target ID is free,
//                 torque off, unlock EEPROM, write ID, relock at the new ID, verify                 (released)
//                 A source ID answered by several servos fails with SERVICE_ID_SHARED before any write.
//   SCAN_IDS      one bus ID per tick from the request value; stops at the first that answers (probed
//                 SERVO_SCAN_PROBES times) or after SERVO_SCAN_BLOCK_IDS IDs.  Read-only: torque and holds untouched.
//   RESET_SERVO   probe the source ID, require no held joints, send the Feetech factory RESET and wait before
//                 completing.  The caller should rescan: some servo models restore ID/baud rate with this command.
//   READ / GAINS_READ complete on the first tick without touching torque.
class ServoService {
 public:
  // Report or stop the local transaction; cancellation cannot undo hardware writes.
  bool busy() const { return running; }
  void cancel() { running = false; }
  // Stop a running request because the MCU faulted and fill its reply with `error`; false if none was running.
  bool abort(ReplyPacket& reply, uint16_t error) {
    if (!running) return false;
    reply = {};
    memcpy(reply.magic, REPLY_MAGIC, MAGIC_BYTES);
    reply.sequence = operation.sequence;
    reply.operation = operation.operation;
    reply.index = operation.index;
    return fail(reply, error);
  }
  // Start one request; the caller enforces service/motion exclusivity.
  void start(const ServicePacket& request) {
    operation = request;
    stage = PREPARE;
    zeroRetries = 0;
    gainReadRetries = 0;
    probes = 0;
    unlocked = false;
    offsetWrapped = false;
    lockId = MOTOR_IDS[request.index];
    scanId = static_cast<uint8_t>(request.value);
    scanFlags = 0;
    scanPosition = 0;
    scanStatus = 0;
    nextUs = micros();  // Not 0: micros() - 0 reads negative as int32 after 2^31 us (35.8 min) of uptime.
    attemptStage = -1;
    attempts = 0;
    running = true;
  }

  // Returns true exactly once on completion; the caller releases all joints on error.
  bool advance(FeetechBus& bus, uint32_t& heldMask, ReplyPacket& reply) {
    const bool done = advanceImpl(bus, heldMask, reply);
    if (done && reply.error && errorCarriesStatus(reply.error)) reply.value = bus.transactionStatus();
    return done;
  }

 private:
  bool advanceImpl(FeetechBus& bus, uint32_t& heldMask, ReplyPacket& reply) {
    if (!running || ((stage == RESET_MID || stage == VERIFY_MID || stage == RESET_SERVO_SETTLE ||
                      stage == GAIN_LOCK || stage == ID_LOCK || stage == OFFSET_LOCK ||
                      stage == GAIN_COMPARE || stage == GAIN_VERIFY) &&
                     static_cast<int32_t>(micros() - nextUs) < 0)) return false;
    reply = {};
    memcpy(reply.magic, REPLY_MAGIC, MAGIC_BYTES);
    reply.sequence = operation.sequence;
    reply.operation = operation.operation;
    reply.index = operation.index;
    const uint8_t id = MOTOR_IDS[operation.index];
    if (operation.operation == READ) {
      // Signed ticks: an over-range joint reads below 0 or above 4095 instead of failing.
      if (!readPresent(bus, id, reply.value)) reply.error = SERVICE_READBACK_FAILED;
      running = false;
      return true;
    }
    if (operation.operation == GAINS_READ) {
      // Read-only: torque and holds are untouched.
      if (!readAllGains(bus, id, reply.value)) reply.error = SERVICE_GAIN_READ_FAILED;
      running = false;
      return true;
    }
    if (operation.operation == SCAN_IDS) return advanceScan(bus, reply);
    if (operation.operation == RESET_SERVO) return advanceReset(bus, heldMask, reply);
    if (stage == PREPARE) {
      // Only the target leaves the held set; its torque is cleared by DISABLE_TORQUE (JOINT_ENABLE keeps it
      // torqued if it already was, and re-holds it at its present position).
      heldMask &= ~(1u << operation.index);
      stage = operation.operation == JOINT_RELEASE ? DISABLE_TORQUE :
              operation.operation == SET_SERVO_ID ? ID_PROBE_SOURCE : PROBE;
      return false;
    }
    if (operation.operation == SET_SERVO_ID) return advanceSetId(bus, id, heldMask, reply);
    if (stage == PROBE) {
      // Establish contact before any persistent operation, like a manual read-first.
      ++probes;
      // An over-range joint still answers, so ZERO / CENTER can bring it back; only holding its present
      // position (JOINT_ENABLE) needs an encodable goal.
      if (!readPresent(bus, id, reply.value)) {
        if (probes < CAL_PROBE_ATTEMPTS) return false;
        return fail(reply, SERVICE_PROBE_FAILED);
      }
      if (operation.operation == JOINT_ENABLE && !FeetechBus::inEncoderRange(reply.value))
        return fail(reply, SERVICE_OUT_OF_RANGE);
      // A whole turn away from the zero is a turn the servo still counts, not a position the joint can be driven from.
      if (operation.operation == CENTER &&
          abs(reply.value - int32_t(calZeroPosition(operation.index))) > SERVO_TURN_STEPS * 3 / 4)
        return fail(reply, SERVICE_ZERO_POWER_CYCLE);
      presentPosition = static_cast<uint16_t>(reply.value);
      stage = operation.operation == JOINT_ENABLE ? HOLD_PRESENT : DISABLE_TORQUE;
      return false;
    }
    if (stage == DISABLE_TORQUE) {
      if (!bus.writeVerified(id, FeetechBus::TORQUE, FeetechBus::TORQUE_OFF)) return retryOrFail(reply, SERVICE_TORQUE_OFF_FAILED);
      if (operation.operation == JOINT_RELEASE) {
        reply.value = 0;
        running = false;
        return true;
      }
      stage = operation.operation == ZERO ? RESET_MID : operation.operation == GAINS_WRITE ? GAIN_COMPARE : HOLD_CENTER;
      return false;
    }
    if (stage == HOLD_PRESENT) {
      // Goal = the probed present position, so enabling torque does not move the joint.
      if (!bus.holdGoal(id, presentPosition)) return fail(reply, SERVICE_GOAL_FAILED);
      stage = ENABLE_TORQUE;
      return false;
    }
    if (operation.operation == GAINS_WRITE) return advanceGainWrite(bus, id, reply);
    if (stage == RESET_MID) {
      lastMidUs = micros();
      bus.resetMid(id);
      nextUs = lastMidUs + CAL_MID_SETTLE_US;
      stage = VERIFY_MID;
      return false;
    }
    if (stage == VERIFY_MID) {
      if (!readPresent(bus, id, reply.value)) return retryOrFail(reply, SERVICE_MID_READ_FAILED);
      // Whole turns are not a zero error; OFFSET_READ takes them out.
      if (abs(turnRemainder(reply.value - int32_t(CAL_HOLD_POS))) > CAL_CENTER_TOLERANCE) return retryZero(reply);
      midPosition = reply.value;
      stage = OFFSET_READ;
      return false;
    }
    if (stage >= OFFSET_READ && stage <= OFFSET_VERIFY) return advanceOffset(bus, id, reply);
    if (stage == HOLD_CENTER) {
      if (!bus.centerGoal(id, operation.index)) return retryOrFail(reply, SERVICE_GOAL_FAILED);
      stage = ENABLE_TORQUE;
      return false;
    }
    if (operation.operation == ZERO) {
      // The joint can move while released. Check the final (possibly shifted) zero immediately before torque-on.
      if (!readPresent(bus, id, reply.value)) return retryOrFail(reply, SERVICE_MID_READ_FAILED);
      if (abs(reply.value - int32_t(calZeroPosition(operation.index))) > CAL_CENTER_TOLERANCE) return retryZero(reply);
      // A missing write ACK leaves torque uncertain; do not start another zero cycle in that state.
      if (!bus.writeVerified(id, FeetechBus::TORQUE, FeetechBus::TORQUE_ON)) return fail(reply, SERVICE_TORQUE_ON_FAILED);
    } else if (!bus.writeVerified(id, FeetechBus::TORQUE, FeetechBus::TORQUE_ON)) return retryOrFail(reply, SERVICE_TORQUE_ON_FAILED);
    reply.value = operation.operation == JOINT_ENABLE ? presentPosition : calZeroPosition(operation.index);
    heldMask |= 1u << operation.index;
    running = false;
    return true;
  }

  ServicePacket operation = {};
  bool running = false;
  // Stages keep device ordering and delays local to the single bus owner.
  enum Stage { PREPARE, PROBE, DISABLE_TORQUE, RESET_MID, VERIFY_MID, HOLD_CENTER, HOLD_PRESENT, ENABLE_TORQUE,
               RESET_SERVO_SETTLE,
               GAIN_COMPARE, GAIN_UNLOCK, GAIN_EEPROM, GAIN_LOCK, GAIN_RAM, GAIN_VERIFY,
               ID_PROBE_SOURCE, ID_CHECK_TARGET, ID_TORQUE_OFF, ID_UNLOCK, ID_WRITE, ID_LOCK, ID_VERIFY,
               OFFSET_READ, OFFSET_UNLOCK, OFFSET_WRITE, OFFSET_LOCK, OFFSET_VERIFY };
  uint8_t scanId = 0;  // SCAN_IDS: the bus ID probed on the next tick (then the one found).
  uint32_t scanFlags = 0;  // SCAN_IDS: SCAN_* flags gathered for scanId.
  uint16_t scanPosition = 0;  // SCAN_IDS: first present position word read at scanId (sign-magnitude, as sent).
  uint8_t scanStatus = 0;  // SCAN_IDS: raw servo status bits seen across the probes for scanId.
  uint8_t lockId = 0;  // Bus ID to relock after a failed EEPROM write (changes to the new ID after an ID write).
  uint16_t presentPosition = 0;  // JOINT_ENABLE: raw position read in PROBE, used as the hold goal.
  int32_t midPosition = 0;  // ZERO: position read back after RESET_MID (within tolerance of CAL_HOLD_POS).
  int32_t targetOffset = 0;  // ZERO: offset register value that puts the joint's zero at its zero raw.
  bool offsetWrapped = false;  // ZERO: targetOffset already is the whole-turn equivalent inside the documented range.
  bool unlocked = false;

  // Ticks reduced to the nearest whole turn: 0 = the same shaft angle.
  static int32_t turnRemainder(int32_t ticks) {
    const int32_t half = SERVO_TURN_STEPS / 2;
    return ((ticks + half) % SERVO_TURN_STEPS + SERVO_TURN_STEPS) % SERVO_TURN_STEPS - half;
  }

  // ZERO: the joint stands at its mechanical zero, torque off, and RESET_MID made it read midPosition.
  //   present = encoder - offset (measured), and a powered servo counts whole turns, so encoder = offset + midPosition
  //   may lie any number of turns outside one encoder turn.  Those turns are lost at power-off: an offset that contains
  //   them reads whole turns off after the next power-up.  The offset is therefore computed from the shaft angle alone:
  //   (encoder within 0..4095) - zero raw.  It is written only when it differs from what RESET_MID stored.
  // The result can exceed the documented register range (SERVO_OFFSET_MAX) by up to 512 steps.  If the servo does not
  // take it, the whole-turn equivalent inside the range is written instead.
  // OFFSET_VERIFY torques the joint only if it reads its zero raw exactly.  A reading whole turns away means the stored
  // offset is right but the servo still counts old turns: driving it would turn the joint all the way round, so the
  // request ends with SERVICE_ZERO_POWER_CYCLE and the joint stays released.
  bool advanceOffset(FeetechBus& bus, uint8_t id, ReplyPacket& reply) {
    const int32_t zero = calZeroPosition(operation.index);
    if (stage == OFFSET_READ) {
      int32_t offset = 0;
      if (!bus.readOffset(id, offset)) return retryOrFail(reply, SERVICE_MID_READ_FAILED);
      const int32_t encoder = ((offset + midPosition) % SERVO_TURN_STEPS + SERVO_TURN_STEPS) % SERVO_TURN_STEPS;
      targetOffset = encoder - zero;
      // Exactly half a turn: one step less is inside the documented range on the same side.
      if (abs(targetOffset) == SERVO_OFFSET_MAX + 1) targetOffset += targetOffset > 0 ? -1 : 1;
      const bool stored = abs(targetOffset - offset) <= CAL_CENTER_TOLERANCE &&
                          abs(midPosition - zero) <= CAL_CENTER_TOLERANCE;
      stage = stored ? HOLD_CENTER : OFFSET_UNLOCK;
      return false;
    }
    if (stage == OFFSET_UNLOCK) {
      unlocked = true;  // Relock on every later failure, even if this readback fails.
      if (!bus.writeVerified(id, FeetechBus::EEPROM_LOCK, FeetechBus::EEPROM_UNLOCKED)) return retryOrFail(reply, SERVICE_OFFSET_UNLOCK_FAILED);
      stage = OFFSET_WRITE;
      return false;
    }
    if (stage == OFFSET_WRITE) {
      bus.writeOffset(id, targetOffset);
      nextUs = micros() + GAIN_EEPROM_SETTLE_US;
      stage = OFFSET_LOCK;
      return false;
    }
    if (stage == OFFSET_LOCK) {
      if (!bus.writeVerified(id, FeetechBus::EEPROM_LOCK, FeetechBus::EEPROM_LOCKED)) return retryOrFail(reply, SERVICE_OFFSET_LOCK_FAILED);
      unlocked = false;
      stage = OFFSET_VERIFY;
      return false;
    }
    int32_t offset = 0;
    if (!bus.readOffset(id, offset) || !readPresent(bus, id, reply.value)) return retryOrFail(reply, SERVICE_OFFSET_VERIFY_FAILED);
    if (offset == targetOffset && abs(reply.value - zero) <= CAL_CENTER_TOLERANCE) {
      stage = HOLD_CENTER;
      return false;
    }
    if (attemptLeft()) return false;  // The servo may still be applying the write.
    if (offset == targetOffset && abs(turnRemainder(reply.value - zero)) <= CAL_CENTER_TOLERANCE)
      return fail(reply, SERVICE_ZERO_POWER_CYCLE);
    if (offsetWrapped || abs(targetOffset) <= SERVO_OFFSET_MAX) {
      // Stored but not at the zero: the released joint moved after RESET_MID; zero it again.
      return offset == targetOffset ? retryZero(reply) : fail(reply, SERVICE_OFFSET_VERIFY_FAILED);
    }
    targetOffset += targetOffset > 0 ? -SERVO_TURN_STEPS : SERVO_TURN_STEPS;
    offsetWrapped = true;
    attemptStage = -1;
    stage = OFFSET_UNLOCK;
    return false;
  }

  static bool readPresent(FeetechBus& bus, uint8_t id, int32_t& ticks) {
    int32_t raw = 0;
    if (!bus.readRegister(id, FeetechBus::PRESENT, WORD_BYTES, raw)) return false;
    ticks = FeetechBus::decodePosition(static_cast<uint16_t>(raw));
    return true;
  }

  uint8_t sourceId() const { return static_cast<uint8_t>(operation.value); }

  // SCAN_IDS: an empty ID is probed once; an answering one SERVO_SCAN_PROBES times (probes counts them), then the
  // request completes with that ID.  Never writes to the bus beyond read requests.
  bool advanceScan(FeetechBus& bus, ReplyPacket& reply) {
    int32_t position = 0;
    bool positionValid = false, deviceError = false;
    const FeetechBus::Probe result = bus.probe(scanId, position, positionValid, deviceError);
    scanStatus |= bus.transactionStatus();
    if (!(scanFlags & SCAN_FOUND)) {
      if (result == FeetechBus::Probe::None) {
        const unsigned last = sourceId() + SERVO_SCAN_BLOCK_IDS - 1;
        if (scanId >= SERVO_MAX_DEVICE_ID || scanId >= last) return finishScan(reply);
        ++scanId;
        return false;
      }
      scanFlags |= SCAN_FOUND;
    }
    if (result == FeetechBus::Probe::None) scanFlags |= SCAN_UNSTABLE;
    if (result == FeetechBus::Probe::Shared) scanFlags |= SCAN_SHARED;
    if (deviceError) scanFlags |= SCAN_DEVICE_ERROR;
    if (positionValid && !(scanFlags & SCAN_POSITION)) {
      scanFlags |= SCAN_POSITION;
      scanPosition = static_cast<uint16_t>(position < 0 ? (uint32_t(-position) | SERVO_POSITION_SIGN) : uint32_t(position));
    }
    if (++probes < SERVO_SCAN_PROBES) return false;
    return finishScan(reply);
  }

  bool finishScan(ReplyPacket& reply) {
    if (scanStatus) {
      scanFlags |= SCAN_STATUS;
      scanFlags &= ~SCAN_POSITION;
    }
    const uint32_t detail = scanStatus ? uint32_t(scanStatus) : uint32_t(scanPosition);
    reply.value = static_cast<int32_t>(uint32_t(scanId) | scanFlags | detail << SCAN_POSITION_SHIFT);
    running = false;
    return true;
  }

  // RESET_SERVO: send the Feetech factory RESET to one scanned bus ID.  It is a best-effort recovery command:
  // the servo may reboot and/or restore its ID and baud rate, so the host must rescan afterwards.
  bool advanceReset(FeetechBus& bus, uint32_t heldMask, ReplyPacket& reply) {
    const uint8_t source = sourceId();
    if (stage == PREPARE) {
      if (heldMask) return fail(reply, SERVICE_RESET_BLOCKED);
      int32_t position = 0;
      bool positionValid = false, deviceError = false;
      const FeetechBus::Probe result = bus.probe(source, position, positionValid, deviceError);
      if (result == FeetechBus::Probe::Shared) return fail(reply, SERVICE_ID_SHARED);
      if (result == FeetechBus::Probe::None) return fail(reply, SERVICE_PROBE_FAILED);
      // Error status is expected here: the reset is an attempt to recover exactly that condition.
      bus.resetServo(source);
      nextUs = micros() + SERVO_RESET_SETTLE_US;
      stage = RESET_SERVO_SETTLE;
      return false;
    }
    reply.value = source;
    running = false;
    return true;
  }

  // SET_SERVO_ID: rewrite the bus ID of the servo answering at sourceId() to the joint's configured ID.  Never
  // writes when another servo already answers at the target ID.  The servo is left torque-off.
  bool advanceSetId(FeetechBus& bus, uint8_t targetId, uint32_t& heldMask, ReplyPacket& reply) {
    const uint8_t source = sourceId();
    int32_t value = 0;
    if (stage == ID_PROBE_SOURCE) {
      ++probes;
      bool positionValid = false, deviceError = false;
      const FeetechBus::Probe result = bus.probe(source, value, positionValid, deviceError);
      // Writing a shared ID would rename every servo at it and leave them sharing the new ID.
      if (result == FeetechBus::Probe::Shared) return fail(reply, SERVICE_ID_SHARED);
      if (result == FeetechBus::Probe::None) {
        if (probes < CAL_PROBE_ATTEMPTS) return false;
        return fail(reply, SERVICE_PROBE_FAILED);
      }
      stage = source == targetId ? ID_VERIFY : ID_CHECK_TARGET;
      return false;
    }
    if (stage == ID_CHECK_TARGET) {
      if (bus.readRegister(targetId, FeetechBus::PRESENT, WORD_BYTES, value)) return fail(reply, SERVICE_ID_CONFLICT);
      stage = ID_TORQUE_OFF;
      return false;
    }
    if (stage == ID_TORQUE_OFF) {
      if (!bus.writeVerified(source, FeetechBus::TORQUE, FeetechBus::TORQUE_OFF)) return fail(reply, SERVICE_TORQUE_OFF_FAILED);
      // The source will disappear at ID_WRITE. Stop watching its hold only after verified torque-off.
      for (unsigned i = 0; i < MOTOR_COUNT; ++i)
        if (MOTOR_IDS[i] == source) heldMask &= ~(1u << i);
      stage = ID_UNLOCK;
      return false;
    }
    if (stage == ID_UNLOCK) {
      unlocked = true;  // Relock on every later failure, even if this readback fails.
      lockId = source;
      if (!bus.writeVerified(source, FeetechBus::EEPROM_LOCK, FeetechBus::EEPROM_UNLOCKED)) return fail(reply, SERVICE_ID_UNLOCK_FAILED);
      stage = ID_WRITE;
      return false;
    }
    if (stage == ID_WRITE) {
      bus.writeByte(source, FeetechBus::SERVO_ID, targetId);
      lockId = targetId;  // From now on the servo answers at the new ID.
      nextUs = micros() + GAIN_EEPROM_SETTLE_US;
      stage = ID_LOCK;
      return false;
    }
    if (stage == ID_LOCK) {
      if (!bus.writeVerified(targetId, FeetechBus::EEPROM_LOCK, FeetechBus::EEPROM_LOCKED)) return fail(reply, SERVICE_ID_LOCK_FAILED);
      unlocked = false;
      stage = ID_VERIFY;
      return false;
    }
    if (!bus.readRegister(targetId, FeetechBus::SERVO_ID, 1, value) || value != targetId) return fail(reply, SERVICE_ID_VERIFY_FAILED);
    reply.value = targetId;
    running = false;
    return true;
  }

  uint8_t requestedP() const { return (operation.value >> GAIN_EEPROM_P_SHIFT) & BYTE_MASK; }
  uint8_t requestedD() const { return (operation.value >> GAIN_EEPROM_D_SHIFT) & BYTE_MASK; }

  static bool readAllGains(FeetechBus& bus, uint8_t id, int32_t& value) {
    uint8_t p = 0, d = 0, liveP = 0, liveD = 0;
    if (!bus.readGains(id, FeetechBus::PERMANENT_GAINS, p, d) || !bus.readGains(id, FeetechBus::LIVE_GAINS, liveP, liveD)) return false;
    value = static_cast<int32_t>(uint32_t(p) << GAIN_EEPROM_P_SHIFT | uint32_t(d) << GAIN_EEPROM_D_SHIFT |
                                 uint32_t(liveP) << GAIN_RAM_P_SHIFT | uint32_t(liveD) << GAIN_RAM_D_SHIFT);
    return true;
  }

  // The target joint is already released and verified torque-off.  EEPROM wear: the EEPROM is written at most
  // once per request and only when its current value differs; RAM is always refreshed.  The joint stays released.
  bool advanceGainWrite(FeetechBus& bus, uint8_t id, ReplyPacket& reply) {
    const uint8_t p = requestedP(), d = requestedD();
    if (stage == GAIN_COMPARE) {
      uint8_t currentP = 0, currentD = 0;
      if (!bus.readGains(id, FeetechBus::PERMANENT_GAINS, currentP, currentD)) return retryGainRead(reply, SERVICE_GAIN_READ_FAILED);
      stage = currentP == p && currentD == d ? GAIN_RAM : GAIN_UNLOCK;
      return false;
    }
    if (stage == GAIN_UNLOCK) {
      unlocked = true;  // Relock on every later failure, even if this readback fails.
      if (!bus.writeVerified(id, FeetechBus::EEPROM_LOCK, FeetechBus::EEPROM_UNLOCKED)) return fail(reply, SERVICE_GAIN_UNLOCK_FAILED);
      stage = GAIN_EEPROM;
      return false;
    }
    if (stage == GAIN_EEPROM) {
      bus.writeGains(id, FeetechBus::PERMANENT_GAINS, p, d);
      nextUs = micros() + GAIN_EEPROM_SETTLE_US;
      stage = GAIN_LOCK;
      return false;
    }
    if (stage == GAIN_LOCK) {
      if (!bus.writeVerified(id, FeetechBus::EEPROM_LOCK, FeetechBus::EEPROM_LOCKED)) return fail(reply, SERVICE_GAIN_LOCK_FAILED);
      unlocked = false;
      stage = GAIN_RAM;
      return false;
    }
    if (stage == GAIN_RAM) {
      bus.writeGains(id, FeetechBus::LIVE_GAINS, p, d);
      stage = GAIN_VERIFY;
      return false;
    }
    if (!readAllGains(bus, id, reply.value)) return retryGainRead(reply, SERVICE_GAIN_READ_FAILED);
    const uint32_t expected = uint32_t(p) << GAIN_EEPROM_P_SHIFT | uint32_t(d) << GAIN_EEPROM_D_SHIFT |
                              uint32_t(p) << GAIN_RAM_P_SHIFT | uint32_t(d) << GAIN_RAM_D_SHIFT;
    if (static_cast<uint32_t>(reply.value) != expected) return retryGainRead(reply, SERVICE_GAIN_VERIFY_FAILED);
    bus.setCachedGains(operation.index, p, d);
    running = false;
    return true;
  }

  Stage stage = PREPARE;
  unsigned zeroRetries = 0;
  unsigned gainReadRetries = 0;
  uint32_t lastMidUs = 0;
  unsigned probes = 0;
  uint32_t nextUs = 0;
  int attemptStage = -1;  // Stage the attempts count belongs to (-1: none yet).
  unsigned attempts = 0;

  bool retryGainRead(ReplyPacket& reply, uint16_t error) {
    if (gainReadRetries == GAIN_READBACK_RETRIES) return fail(reply, error);
    ++gainReadRetries;
    nextUs = micros() + GAIN_READBACK_INTERVAL_US;
    return false;  // Stay in the read-only stage; never replay a persistent write.
  }

  bool retryZero(ReplyPacket& reply) {
    if (zeroRetries == CAL_ZERO_MAX_RETRIES) return fail(reply, SERVICE_ZERO_TIMEOUT);
    ++zeroRetries;
    attemptStage = -1;
    offsetWrapped = false;
    nextUs = lastMidUs + CAL_MID_INTERVAL_US;
    stage = RESET_MID;
    return false;
  }

  bool fail(ReplyPacket& reply, uint16_t error) {
    reply.error = error;
    running = false;
    return true;
  }

  // These failures are bus transactions whose last reply carried the raw Feetech status byte.  The public
  // advance() wrapper copies it into reply.value for the web UI.  Errors with a defined value (the position in
  // SERVICE_ZERO_TIMEOUT, or the ID in SERVICE_ID_VERIFY_FAILED) are deliberately not in this set.
  static bool errorCarriesStatus(uint16_t error) {
    switch (error) {
      case SERVICE_READBACK_FAILED:
      case SERVICE_PROBE_FAILED:
      case SERVICE_TORQUE_OFF_FAILED:
      case SERVICE_GOAL_FAILED:
      case SERVICE_TORQUE_ON_FAILED:
      case SERVICE_MID_READ_FAILED:
      case SERVICE_GAIN_READ_FAILED:
      case SERVICE_GAIN_UNLOCK_FAILED:
      case SERVICE_GAIN_LOCK_FAILED:
      case SERVICE_GAIN_VERIFY_FAILED:
      case SERVICE_ID_UNLOCK_FAILED:
      case SERVICE_ID_LOCK_FAILED:
      case SERVICE_OFFSET_UNLOCK_FAILED:
      case SERVICE_OFFSET_LOCK_FAILED:
      case SERVICE_OFFSET_VERIFY_FAILED:
        return true;
      default:
        return false;
    }
  }
  // ZERO / CENTER: an idempotent bus step that failed stays in its stage and runs again on the next tick,
  // CAL_STAGE_ATTEMPTS times in all, before the request fails.  Other operations fail at once, as before.
  bool retryOrFail(ReplyPacket& reply, uint16_t error) {
    if ((operation.operation == ZERO || operation.operation == CENTER) && attemptLeft()) return false;
    return fail(reply, error);
  }
  bool attemptLeft() {
    if (attemptStage != int(stage)) { attemptStage = int(stage); attempts = 0; }
    return ++attempts < CAL_STAGE_ATTEMPTS;
  }
 public:
  // Best-effort relock after a failed or cancelled gain / ID write; the caller owns the bus.
  void relock(FeetechBus& bus) {
    if (unlocked) bus.writeVerified(lockId, FeetechBus::EEPROM_LOCK, FeetechBus::EEPROM_LOCKED);
    unlocked = false;
  }
};
