#pragma once
#include <Arduino.h>
#include <math.h>
#include <string.h>
#ifdef ARDUINO_ARCH_ZEPHYR
#include <zephyr/kernel.h>
#endif
#include "mozi_config.h"

// Single-owner Feetech 1910 protocol driver; never call from Bridge/IMU threads.
class FeetechBus {
 public:
  const ServoFeedbackStats& feedbackStats() const { return feedbackCounters; }
  // Control table addresses.  Gains are P/D byte pairs: EEPROM 0x15/0x16 is the
  // persistent source of truth, RAM 50/51 is what the servo uses.  EEPROM is only written by the GAINS_WRITE
  // service (unlock 0x37, write once, relock, verify); preflight and arming only copy it into RAM.
  static constexpr uint8_t TORQUE = 0x28;
  static constexpr uint8_t LIVE_GAINS = 0x32;  // 50: temporary P (RAM), 51: temporary D.
  static constexpr uint8_t GOAL = 0x2A;
  static constexpr uint8_t PRESENT = 0x38;
  static constexpr uint8_t PRESENT_VOLTAGE_TEMP = 0x3E;  // 0x3E: 0.1 V (1B), 0x3F: temp C (1B).
  static constexpr uint8_t STATUS = 0x41;  // 0=normal; 1 voltage, 2 encoder, 4 overheat, 8 overcurrent, 32 overload.
  static constexpr uint8_t PERMANENT_GAINS = 0x15;  // 21: P (EEPROM), 22: D.
  static constexpr uint8_t EEPROM_LOCK = 0x37;  // 0 = EEPROM writable, 1 = locked.
  static constexpr uint8_t SERVO_ID = 0x05;  // EEPROM: the servo's bus ID (written only by SET_SERVO_ID).
  static constexpr uint8_t POSITION_OFFSET = 0x1F;  // EEPROM: position offset (set by RESET_MID; ZERO of shifted joints).
  static constexpr uint8_t TORQUE_OFF = 0, TORQUE_ON = 1;  // TORQUE register values.
  static constexpr uint8_t EEPROM_UNLOCKED = 0, EEPROM_LOCKED = 1;  // EEPROM_LOCK register values.
  static constexpr unsigned GAIN_BYTES = 2;

  // Wire format: FF FF ID LENGTH INSTRUCTION/ERROR PARAMS CHECKSUM.
  static constexpr uint8_t HEADER = 0xFF, BROADCAST_ID = 0xFE, MAX_DEVICE_ID = SERVO_MAX_DEVICE_ID;
  static constexpr uint8_t READ_REGISTER = 0x02, WRITE_REGISTER = 0x03, RESET_MID = 0x0B;
  static constexpr uint8_t RESET_SERVO = 0x06;  // Factory reset instruction: control table returns to defaults.
  static constexpr uint8_t SYNC_READ = 0x82, SYNC_WRITE = 0x83;
  static constexpr unsigned ID_OFFSET = 2, LENGTH_OFFSET = 3, STATUS_OFFSET = 4, PAYLOAD_OFFSET = 5;
  static constexpr unsigned PACKET_OVERHEAD = 6;  // Includes checksum, excludes params.
  static constexpr unsigned LENGTH_OVERHEAD = 2;  // Instruction/error + checksum.
  static constexpr unsigned LENGTH_BASE = 4;  // Header, ID and length itself.
  static constexpr unsigned ADDRESS_WIDTH_BYTES = 2;  // Register + byte count.
  static constexpr unsigned GOAL_BYTES = 6;  // Position, time, speed (uint16 LE each).
  static constexpr unsigned GOAL_POSITION_BYTES = 2;  // Position only (time/speed registers untouched).
  static constexpr unsigned FEEDBACK_BYTES = 6;  // Position, speed, load (not current).
  static constexpr unsigned MAX_PAYLOAD_BYTES = 32;
  static constexpr unsigned RECEIVE_BUFFER_BYTES = 40;
  static constexpr unsigned MAX_SYNC_PARAMS = ADDRESS_WIDTH_BYTES + MOTOR_COUNT * (1 + GOAL_BYTES);
  static constexpr uint16_t SPEED_SIGN_MASK = 0x8000, SPEED_MAGNITUDE_MASK = 0x7FFF;
  static constexpr uint16_t LOAD_SIGN_MASK = 0x0400, LOAD_MAGNITUDE_MASK = 0x03FF;
  static constexpr uint32_t RECEIVE_POLL_US = 10;
  static constexpr uint32_t RECEIVE_SLEEP_US = 100;  // 1 Zephyr tick (10 kHz) yields CPU while RX ISR buffers bytes.
  // Bytes still parsed after the receive deadline (already buffered by the RX ISR): one 12-byte feedback status
  // frame per motor plus resync slack, so a stream of noise cannot hold the bus owner forever.
  static constexpr unsigned PAST_DEADLINE_BYTE_BUDGET = MOTOR_COUNT * 16;
  static constexpr uint32_t TX_FLUSH_MARGIN_US = 300;  // Wake before final bytes shift out, then finish with flush().

  // Serial1 uses either auto-direction hardware or the configured active-high DE.
  void begin() {
    if (SERVO_DIRECTION_PIN >= 0) {
      pinMode(SERVO_DIRECTION_PIN, OUTPUT);
      digitalWrite(SERVO_DIRECTION_PIN, LOW);
    }
    Serial1.begin(SERVO_BAUD);
  }

  // Decode sign-magnitude velocity, not a two's-complement signed integer.
  static int32_t signedSpeed(uint16_t raw) {
    const int32_t magnitude = raw & SPEED_MAGNITUDE_MASK;
    return raw & SPEED_SIGN_MASK ? -magnitude : magnitude;
  }

  // Decode sign-magnitude load permille (bit 10 = direction sign, bits 0..9 = 0..1000).
  static int16_t signedLoadPermille(uint16_t raw) {
    int32_t magnitude = raw & LOAD_MAGNITUDE_MASK;
    if (magnitude > 1000) magnitude = 1000;
    return static_cast<int16_t>((raw & LOAD_SIGN_MASK) ? -magnitude : magnitude);
  }

  // Present position word -> signed encoder ticks.  0..4095 is the encoder range; past an end (or with a far-off
  // offset) the servo reports sign-magnitude negatives (bit 15) or values above 4095.  Every value is decoded.
  static int32_t decodePosition(uint16_t raw) {
    return raw & SERVO_POSITION_SIGN ? -int32_t(raw & ~SERVO_POSITION_SIGN) : int32_t(raw);
  }
  static bool inEncoderRange(int32_t ticks) { return ticks >= 0 && ticks <= int32_t(SERVO_POSITION_MAX); }

  // Active joint directions (see validNegativeSignMask): the build default until the host sends the robot's table.
  float sign(unsigned index) const { return negativeSigns & (1u << index) ? -1.0f : 1.0f; }
  uint32_t negativeSignMask() const { return negativeSigns; }
  bool setNegativeSignMask(uint32_t mask) {
    if (!validNegativeSignMask(mask)) return false;
    negativeSigns = mask;
    return true;
  }

  // Saturate finite targets at encoder endpoints; never wrap a joint through 360 degrees.
  // Encoder endpoints are not mechanical joint limits. Reject NaN/Inf before conversion.
  bool encodePosition(float angle, unsigned index, uint16_t& raw) const {
    if (index >= MOTOR_COUNT || !isfinite(angle)) return false;
    const float delta = angle * sign(index) * SERVO_POSITION_STEPS / (2 * PI_VALUE);
    const int32_t center = SERVO_CENTERS[index];
    if (delta <= -center) raw = 0;
    else if (delta >= SERVO_POSITION_MAX - center) raw = SERVO_POSITION_MAX;
    else raw = center + static_cast<int32_t>(delta);
    return true;
  }

  // Write only the on/off byte at TORQUE; mask bits select joints, not torque levels.
  // Existing servo gains, torque/current limits and operating mode are preserved.
  void torque(uint32_t mask) {
    uint8_t values[MOTOR_COUNT];
    for (unsigned index = 0; index < MOTOR_COUNT; ++index) values[index] = (mask >> index) & 1;
    syncWrite(TORQUE, 1, values);
  }

  // Send position with zero time/speed fields, matching the hardware reference.
  // This does not configure a host-side speed/acceleration limit or target ramp.
  // positionOnly writes just the 2-byte goal position (65-byte packet instead of 141, ~0.8 ms less bus time);
  // the time/speed registers keep the zeros of the last full write.  Callers do a full write on arming and on
  // the periodic refresh so a browned-out servo (RAM reset) gets the zero time/speed fields back.
  bool goals(const float* targets, uint16_t* traceGoals = nullptr, bool positionOnly = false) {
    const unsigned width = positionOnly ? GOAL_POSITION_BYTES : GOAL_BYTES;
    uint8_t values[MOTOR_COUNT * GOAL_BYTES] = {};
    for (unsigned index = 0; index < MOTOR_COUNT; ++index) {
      uint16_t raw = 0;
      if (!encodePosition(targets[index], index, raw)) return false;
      putWord(values + index * width, raw);
      if (traceGoals) traceGoals[index] = raw;
    }
    syncWrite(GOAL, width, values);
    return true;
  }

  // Joints of the last feedback() that answered with a position outside the encoder range (subset of its mask).
  uint32_t overrangeMask() const { return overrange; }
  // Raw error-status byte seen in the last bus transaction, including frames that were rejected because the
  // status was nonzero.  0 means no such frame was seen.  The service layer uses this as failure detail.
  uint8_t transactionStatus() const { return transactionStatus_; }

  // Return a freshness mask; duplicate/error frames cannot make missing joints valid.  An over-range joint stays
  // in the mask (it answered) and is reported through overrangeMask().  A checksummed reply with an error status is a
  // valid sample too; with the encoder error bit only if its position is plausible.
  uint32_t feedback(float* positions, float* velocities, float* reservedCurrents,
                    uint16_t* rawPositions = nullptr, uint16_t* rawSpeeds = nullptr,
                    uint16_t* rawLoads = nullptr, int16_t* loadPermille = nullptr) {
    drain();
    transactionStatus_ = 0;
    uint8_t parameters[ADDRESS_WIDTH_BYTES + MOTOR_COUNT] = {PRESENT, FEEDBACK_BYTES};
    memcpy(parameters + ADDRESS_WIDTH_BYTES, MOTOR_IDS, MOTOR_COUNT);
    send(BROADCAST_ID, SYNC_READ, parameters, sizeof(parameters));
    uint32_t mask = 0;
    overrange = 0;
    const uint32_t deadline = micros() + SERVO_FEEDBACK_TIMEOUT_US;
    // Always drain bytes already buffered by the RX ISR even if preemption pushed us past deadline.
    while ((static_cast<int32_t>(deadline - micros()) > 0 || Serial1.available()) && mask != ALL_MASK) {
      uint8_t id = 0, status = 0, payload[MAX_PAYLOAD_BYTES];
      unsigned length = 0;
      if (!receive(id, payload, length, deadline, &feedbackCounters, &status)) break;
      if (length != FEEDBACK_BYTES) { ++feedbackCounters.lengthErrors; continue; }
      const int32_t ticks = decodePosition(word(payload));
      for (unsigned index = 0; index < MOTOR_COUNT; ++index) {
        if (id != MOTOR_IDS[index]) continue;
        if (mask & (1u << index)) { ++feedbackCounters.duplicateIds; break; }
        const float position = (ticks - SERVO_CENTERS[index]) *
                               (2 * PI_VALUE / SERVO_POSITION_STEPS) * sign(index);
        if ((status & SERVO_STATUS_SENSOR) &&
            (!inEncoderRange(ticks) || fabsf(position - positions[index]) > SERVO_SENSOR_MAX_STEP_RAD)) break;
        if (!inEncoderRange(ticks)) overrange |= 1u << index;
        const uint16_t rawLoad = word(payload + 2 * WORD_BYTES);
        if (rawPositions) rawPositions[index] = word(payload);
        if (rawSpeeds) rawSpeeds[index] = word(payload + WORD_BYTES);
        if (rawLoads) rawLoads[index] = rawLoad;
        if (loadPermille) loadPermille[index] = signedLoadPermille(rawLoad);
        positions[index] = position;
        velocities[index] = signedSpeed(word(payload + WORD_BYTES)) * SERVO_SPEED_UNIT *
                            (2 * PI_VALUE / SERVO_SPEED_STEPS) * sign(index);
        reservedCurrents[index] = 0;
        mask |= 1u << index;
      }
    }
    if (mask != ALL_MASK) ++feedbackCounters.receiveTimeouts;
    for (unsigned index = 0; index < MOTOR_COUNT; ++index)
      if (!(mask & (1u << index))) ++feedbackCounters.noValidResponse;
    return mask;
  }

  // Read only matching ID/width responses within a bounded reply deadline.
  bool readRegister(uint8_t id, uint8_t address, unsigned width, int32_t& value) {
    if (id > MAX_DEVICE_ID || (width != 1 && width != WORD_BYTES)) return false;
    drain();
    transactionStatus_ = 0;
    const uint8_t parameters[] = {address, static_cast<uint8_t>(width)};
    send(id, READ_REGISTER, parameters, sizeof(parameters));
    const uint32_t deadline = micros() + SERVO_REPLY_US;
    uint8_t receivedId = 0, payload[MAX_PAYLOAD_BYTES];
    unsigned length = 0;
    while (receive(receivedId, payload, length, deadline)) {
      if (receivedId != id || length != width) continue;
      value = width == 1 ? payload[0] : word(payload);
      return true;
    }
    return false;
  }

  // Who answers one READ of the present position at `id`.  The whole reply window is collected: one servo sends
  // exactly one clean frame; two frames, a corrupt frame or any extra byte mean several servos share the ID (their
  // replies overlap on the half-duplex line).  The Feetech protocol has no serial number, so a shared ID can be
  // detected but never addressed one servo at a time.
  enum class Probe : uint8_t { None, Single, Shared };
  Probe probe(uint8_t id, int32_t& position, bool& positionValid, bool& deviceError) {
    positionValid = deviceError = false;
    if (id > MAX_DEVICE_ID) return Probe::None;
    drain();
    transactionStatus_ = 0;
    const uint8_t parameters[] = {PRESENT, static_cast<uint8_t>(WORD_BYTES)};
    send(id, READ_REGISTER, parameters, sizeof(parameters));
    const uint32_t deadline = micros() + SERVO_REPLY_US;
    const uint32_t bytesBefore = receivedBytes;
    ServoFeedbackStats stats = {};
    unsigned frames = 0, foreign = 0;
    uint8_t receivedId = 0, payload[MAX_PAYLOAD_BYTES];
    unsigned length = 0;
    while (receive(receivedId, payload, length, deadline, &stats)) {
      if (receivedId != id || length != WORD_BYTES) { ++foreign; continue; }
      if (!frames) { position = decodePosition(word(payload)); positionValid = true; }
      ++frames;
    }
    const unsigned answers = frames + stats.deviceErrors;
    const uint32_t bytes = receivedBytes - bytesBefore;
    deviceError = stats.deviceErrors != 0;
    if (!answers && !bytes) return Probe::None;
    if (answers == 1 && !foreign && !stats.checksumErrors && !stats.lengthErrors && bytes == PACKET_OVERHEAD + WORD_BYTES)
      return Probe::Single;
    return Probe::Shared;
  }

  // Verify a byte write by readback rather than trusting a transmit completion.
  bool writeVerified(uint8_t id, uint8_t address, uint8_t value) {
    drain();
    const uint8_t parameters[] = {address, value};
    send(id, WRITE_REGISTER, parameters, sizeof(parameters));
    finishWriteReply();
    int32_t actual = 0;
    return readRegister(id, address, 1, actual) && actual == value;
  }

  // Write one joint's goal (raw position) and verify it by readback; gains and torque are unchanged.
  bool holdGoal(uint8_t id, uint16_t position) {
    drain();
    uint8_t parameters[1 + GOAL_BYTES] = {GOAL};
    putWord(parameters + 1, position);
    send(id, WRITE_REGISTER, parameters, sizeof(parameters));
    finishWriteReply();
    int32_t actual = 0;
    return readRegister(id, GOAL, WORD_BYTES, actual) && actual == position;
  }

  // Hold the joint's calibrated zero (the internal mid, shifted for shoulder pitch) without changing gains.
  bool centerGoal(uint8_t id, unsigned index) { return holdGoal(id, calZeroPosition(index)); }

  // Position offset register (EEPROM, sign-magnitude); the caller unlocks / relocks the EEPROM.
  bool readOffset(uint8_t id, int32_t& offset) {
    int32_t raw = 0;
    if (!readRegister(id, POSITION_OFFSET, WORD_BYTES, raw)) return false;
    offset = raw & SERVO_OFFSET_SIGN ? -(raw & ~int32_t(SERVO_OFFSET_SIGN)) : raw;
    return true;
  }
  static uint16_t encodeOffset(int32_t offset) {
    return offset < 0 ? uint16_t(SERVO_OFFSET_SIGN | uint16_t(-offset)) : uint16_t(offset);
  }
  void writeOffset(uint8_t id, int32_t offset) {
    drain();
    uint8_t parameters[1 + WORD_BYTES] = {POSITION_OFFSET};
    putWord(parameters + 1, encodeOffset(offset));
    send(id, WRITE_REGISTER, parameters, sizeof(parameters));
    finishWriteReply();
  }

  // Persistent internal midpoint reset; caller spaces repeats and verifies position.  The servo answers late
  // (it writes EEPROM): finish that reply window like any write, or the status frame collides with the next
  // sync read and drops this and neighbouring joints from one feedback cycle.
  void resetMid(uint8_t id) {
    drain();
    send(id, RESET_MID, nullptr, 0);
    finishWriteReply();
  }

  // Send the Feetech RESET instruction.  The servo's control table returns to factory defaults (some models
  // also restore ID/baud), so callers must rescan afterwards.  The instruction may have no immediate reply.
  void resetServo(uint8_t id) {
    drain();
    transactionStatus_ = 0;
    send(id, RESET_SERVO, nullptr, 0);
    finishWriteReply();
  }

  // Read one P/D pair (EEPROM or RAM) in a single two-byte register read.
  bool readGains(uint8_t id, uint8_t address, uint8_t& p, uint8_t& d) {
    int32_t value = 0;
    if (!readRegister(id, address, GAIN_BYTES, value)) return false;
    p = value & BYTE_MASK;
    d = (value >> BYTE_BITS) & BYTE_MASK;
    return true;
  }

  // Write one P/D pair once; the caller verifies by readback.  For EEPROM this is the only write path.
  // Unverified single-byte write (used for the ID register, whose readback must use the new ID).
  void writeByte(uint8_t id, uint8_t address, uint8_t value) {
    drain();
    const uint8_t parameters[] = {address, value};
    send(id, WRITE_REGISTER, parameters, sizeof(parameters));
    finishWriteReply();
  }

  void writeGains(uint8_t id, uint8_t address, uint8_t p, uint8_t d) {
    drain();
    const uint8_t parameters[] = {address, p, d};
    send(id, WRITE_REGISTER, parameters, sizeof(parameters));
    finishWriteReply();
  }

  // Read present voltage (0x3E, 0.1 V units) and temperature (0x3F, deg C) in one 2-byte read.
  bool readVoltageTemp(uint8_t id, uint8_t& deciV, uint8_t& tempC) {
    int32_t value = 0;
    if (!readRegister(id, PRESENT_VOLTAGE_TEMP, WORD_BYTES, value)) return false;
    deciV = value & BYTE_MASK;
    tempC = (value >> BYTE_BITS) & BYTE_MASK;
    return true;
  }

  // Cached EEPROM gains (read at preflight, updated by a verified GAINS_WRITE) and active RAM gains.
  uint8_t gainP(unsigned index) const { return index < MOTOR_COUNT ? gains[index * GAIN_BYTES] : 0; }
  uint8_t gainD(unsigned index) const { return index < MOTOR_COUNT ? gains[index * GAIN_BYTES + 1] : 0; }
  uint8_t liveGainP(unsigned index) const { return index < MOTOR_COUNT ? liveGains[index * GAIN_BYTES] : 0; }
  uint8_t liveGainD(unsigned index) const { return index < MOTOR_COUNT ? liveGains[index * GAIN_BYTES + 1] : 0; }
  void setCachedGains(unsigned index, uint8_t p, uint8_t d) {
    if (index >= MOTOR_COUNT) return;
    gains[index * GAIN_BYTES] = p;
    gains[index * GAIN_BYTES + 1] = d;
    liveGains[index * GAIN_BYTES] = p;
    liveGains[index * GAIN_BYTES + 1] = d;
  }

  // Override RAM-only live gains per joint (p==0 reverts to cached EEPROM; d==255 keeps cached EEPROM D).
  // Never touches EEPROM.
  void setLiveGains(const uint8_t* p, const uint8_t* d) {
    for (unsigned index = 0; index < MOTOR_COUNT; ++index) {
      if (p[index] == 0) {
        liveGains[index * GAIN_BYTES] = gains[index * GAIN_BYTES];
        liveGains[index * GAIN_BYTES + 1] = gains[index * GAIN_BYTES + 1];
      } else {
        liveGains[index * GAIN_BYTES] = p[index];
        liveGains[index * GAIN_BYTES + 1] = (d[index] == 0xFFu) ? gains[index * GAIN_BYTES + 1] : d[index];
      }
    }
  }
  void resetLiveGains() { memcpy(liveGains, gains, sizeof(liveGains)); }

  // Verify torque-off and a decodable position, read the EEPROM gains into the cache, copy them into RAM and require
  // the RAM readback.  Never writes EEPROM.
  bool preflight(unsigned index) {
    if (index >= MOTOR_COUNT) return false;
    const uint8_t id = MOTOR_IDS[index];
    int32_t position = 0;
    uint8_t p = 0, d = 0, liveP = 0, liveD = 0;
    // An over-range position does not block commissioning (the joint must stay zeroable); arming checks it.
    if (!writeVerified(id, TORQUE, TORQUE_OFF) || !readRegister(id, PRESENT, WORD_BYTES, position) ||
        !readGains(id, PERMANENT_GAINS, p, d) || !p) return false;
    writeGains(id, LIVE_GAINS, p, d);
    if (!readGains(id, LIVE_GAINS, liveP, liveD) || liveP != p || liveD != d) return false;
    setCachedGains(index, p, d);
    return true;
  }

  // Re-send the active live gains to every servo's RAM (one sync write, no reply). No EEPROM access.
  void applyGains() { syncWrite(LIVE_GAINS, GAIN_BYTES, liveGains); }

 private:
  ServoFeedbackStats feedbackCounters = {};
  uint32_t overrange = 0;
  uint8_t transactionStatus_ = 0;
  uint32_t negativeSigns = DEFAULT_NEGATIVE_SIGN_MASK;
  uint8_t input[RECEIVE_BUFFER_BYTES] = {};
  unsigned used = 0;
  uint32_t receivedBytes = 0;  // Every byte receive() has consumed; probe() measures one reply window with it.
  uint8_t gains[MOTOR_COUNT * GAIN_BYTES] = {};      // Cached EEPROM P, D per joint.
  uint8_t liveGains[MOTOR_COUNT * GAIN_BYTES] = {};  // Active RAM P, D per joint (defaults to EEPROM).

  // Servo register words are transmitted least-significant byte first.
  static void putWord(uint8_t* output, uint16_t value) {
    output[0] = value & BYTE_MASK;
    output[1] = value >> BYTE_BITS;
  }
  static uint16_t word(const uint8_t* data) { return uint16_t(data[0]) | (uint16_t(data[1]) << BYTE_BITS); }
  // Drop stale bytes before a new transaction; the bus has no response sequence ID.
  void drain() {
    used = 0;
    while (Serial1.available()) Serial1.read();
  }
  // Sleep briefly while waiting on the UART so lower-priority IMU/Bridge/report tasks are not starved.
  static void sleepWait(uint32_t deadline) {
#ifdef ARDUINO_ARCH_ZEPHYR
    const int32_t remaining = static_cast<int32_t>(deadline - micros());
    if (remaining <= 0) return;
    const uint32_t sleepUs = static_cast<uint32_t>(remaining) < RECEIVE_SLEEP_US
                                 ? static_cast<uint32_t>(remaining)
                                 : RECEIVE_SLEEP_US;
    k_sleep(K_USEC(sleepUs));
#else
    (void)deadline;
    delayMicroseconds(RECEIVE_POLL_US);
#endif
  }
  // Writes may return a delayed status frame. Let that bounded reply window finish
  // before sending a read on the half-duplex bus; a fixed 200 us sleep was insufficient.
  // A missing write ACK is allowed, but the following register readback is mandatory.
  void finishWriteReply() {
    const uint32_t deadline = micros() + SERVO_REPLY_US;
    while (static_cast<int32_t>(deadline - micros()) > 0) {
      drain();
      sleepWait(deadline);
    }
    drain();
  }
  // Broadcast one register value per configured motor; broadcast writes have no readback.
  void syncWrite(uint8_t address, unsigned width, const uint8_t* values) {
    uint8_t parameters[MAX_SYNC_PARAMS] = {address, static_cast<uint8_t>(width)};
    unsigned offset = ADDRESS_WIDTH_BYTES;
    for (unsigned index = 0; index < MOTOR_COUNT; ++index) {
      parameters[offset++] = MOTOR_IDS[index];
      memcpy(parameters + offset, values + index * width, width);
      offset += width;
    }
    send(BROADCAST_ID, SYNC_WRITE, parameters, offset);
  }
  // Checksum covers ID through params; flush before switching back to receive.
  void send(uint8_t id, uint8_t instruction, const uint8_t* parameters, unsigned size) {
    uint8_t packet[PACKET_OVERHEAD + MAX_SYNC_PARAMS] = {HEADER, HEADER, id, static_cast<uint8_t>(size + LENGTH_OVERHEAD), instruction};
    uint8_t checksum = packet[ID_OFFSET] + packet[LENGTH_OFFSET] + packet[STATUS_OFFSET];
    for (unsigned index = 0; index < size; ++index) {
      packet[PAYLOAD_OFFSET + index] = parameters[index];
      checksum += parameters[index];
    }
    packet[PAYLOAD_OFFSET + size] = static_cast<uint8_t>(~checksum);
    const unsigned totalBytes = size + PACKET_OVERHEAD;
    if (SERVO_DIRECTION_PIN >= 0) digitalWrite(SERVO_DIRECTION_PIN, HIGH);
    Serial1.write(packet, totalBytes);
#ifdef ARDUINO_ARCH_ZEPHYR
    if (SERVO_DIRECTION_PIN < 0) {
      const uint32_t txUs = static_cast<uint32_t>(totalBytes) * (UART_BITS_PER_BYTE * MICROSECONDS_PER_SECOND / SERVO_BAUD);
      if (txUs > TX_FLUSH_MARGIN_US) k_sleep(K_USEC(txUs - TX_FLUSH_MARGIN_US));
    }
#endif
    Serial1.flush();
    if (SERVO_DIRECTION_PIN >= 0) digitalWrite(SERVO_DIRECTION_PIN, LOW);
  }
  // Resynchronize a bounded status-frame parser; reject checksum errors.  Frames with an error status are counted and
  // rejected too, unless the caller takes the status byte.
  bool receive(uint8_t& id, uint8_t* payload, unsigned& length, uint32_t deadline,
               ServoFeedbackStats* stats = nullptr, uint8_t* status = nullptr) {
    unsigned pastDeadlineBytes = 0;
    for (;;) {
      if (!Serial1.available()) {
        if (static_cast<int32_t>(deadline - micros()) <= 0) return false;
        sleepWait(deadline);
        continue;
      }
      if (static_cast<int32_t>(deadline - micros()) <= 0 && ++pastDeadlineBytes > PAST_DEADLINE_BYTE_BUDGET) return false;
      if (used == sizeof(input)) used = 0;
      input[used++] = Serial1.read();
      ++receivedBytes;
      while (used > ID_OFFSET && (input[0] != HEADER || input[1] != HEADER || input[ID_OFFSET] > MAX_DEVICE_ID)) {
        memmove(input, input + 1, --used);
      }
      if (used < LENGTH_BASE) continue;
      const unsigned total = unsigned(input[LENGTH_OFFSET]) + LENGTH_BASE;
      if (total < PACKET_OVERHEAD || total > sizeof(input)) {
        if (stats) ++stats->lengthErrors;
        used = 0;
        continue;
      }
      if (used < total) continue;
      uint8_t checksum = 0;
      for (unsigned index = ID_OFFSET; index < total; ++index) checksum += input[index];
      used = 0;
      if (checksum != BYTE_MASK) { if (stats) ++stats->checksumErrors; continue; }
      if (input[STATUS_OFFSET] != 0) {
        if (stats) ++stats->deviceErrors;
        transactionStatus_ |= input[STATUS_OFFSET];
        if (!status) continue;
      }
      if (total - PACKET_OVERHEAD > MAX_PAYLOAD_BYTES) { if (stats) ++stats->lengthErrors; continue; }
      id = input[ID_OFFSET];
      if (status) *status = input[STATUS_OFFSET];
      length = total - PACKET_OVERHEAD;
      memcpy(payload, input + PAYLOAD_OFFSET, length);
      return true;
    }
  }
};
