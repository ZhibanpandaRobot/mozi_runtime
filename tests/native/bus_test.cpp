#include <cassert>
#include <cmath>
#include <limits>
#include <iostream>
#include <algorithm>
#include <map>
#include <set>
#include "feetech_bus.h"
#include "servo_service.h"
// Zephyr defines this before including Bridge/RPClite. The framing template
// must compile unchanged with that target-platform macro already present.
#define BITS_PER_BYTE 8
#include "../../sketch/support/patches/mozi_msgpack_frame.h"

static void response(uint8_t id, const std::vector<uint8_t>& payload, uint8_t error = 0, bool corrupt = false) {
  std::vector<uint8_t> packet = {255, 255, id, uint8_t(payload.size() + 2), error};
  packet.insert(packet.end(), payload.begin(), payload.end());
  uint8_t sum = 0;
  for (unsigned index = 2; index < packet.size(); ++index) sum += packet[index];
  packet.push_back(uint8_t(~sum) ^ uint8_t(corrupt));
  Serial1.incoming.insert(Serial1.incoming.end(), packet.begin(), packet.end());
}

static void checkChecksum(const std::vector<uint8_t>& packet) {
  assert(packet[0] == 255 && packet[1] == 255 && packet.size() == unsigned(packet[3]) + 4);
  uint8_t sum = 0;
  for (unsigned index = 2; index < packet.size(); ++index) sum += packet[index];
  assert(sum == 255);
}

static void testGoals(FeetechBus& bus) {
  float targets[MOTOR_COUNT] = {};
  uint16_t rawGoals[MOTOR_COUNT] = {};
  assert(bus.goals(targets, rawGoals));
  const auto packet = Serial1.sent;
  checkChecksum(packet);
  assert(packet.size() == 8 + 7 * MOTOR_COUNT && packet[2] == 254 && packet[4] == 0x83 && packet[5] == 0x2A && packet[6] == 6);
  for (unsigned index = 0; index < MOTOR_COUNT; ++index) {
    const unsigned offset = 7 + 7 * index;
    assert(packet[offset] == MOTOR_IDS[index]);
    assert(rawGoals[index] == (packet[offset + 1] | (uint16_t(packet[offset + 2]) << 8)));
    // Target 0 rad lands on each joint's own center (shifted for the shoulder pitch servos).
    assert(rawGoals[index] == SERVO_CENTERS[index]);
    for (unsigned byte = 3; byte < 7; ++byte) assert(packet[offset + byte] == 0);
  }
  // Position-only write: 2 bytes per servo at GOAL, time/speed registers untouched.
  uint16_t positionGoals[MOTOR_COUNT] = {};
  assert(bus.goals(targets, positionGoals, true));
  const auto positionPacket = Serial1.sent;
  checkChecksum(positionPacket);
  assert(positionPacket.size() == 8 + 3 * MOTOR_COUNT && positionPacket[2] == 254 && positionPacket[4] == 0x83 &&
         positionPacket[5] == 0x2A && positionPacket[6] == 2);
  for (unsigned index = 0; index < MOTOR_COUNT; ++index) {
    const unsigned offset = 7 + 3 * index;
    assert(positionPacket[offset] == MOTOR_IDS[index]);
    assert((positionPacket[offset + 1] | (uint16_t(positionPacket[offset + 2]) << 8)) == SERVO_CENTERS[index]);
    assert(positionGoals[index] == rawGoals[index]);
  }
  uint16_t raw = 0;
  // Expectations follow the configured joint directions instead of hard-coding them.
  const auto step = [](unsigned index, float sign) { return MOTOR_SIGNS[index] * sign > 0 ? 2112 : 1982; };
  assert(bus.encodePosition(0.1f, 1, raw) && raw == step(1, 1));
  assert(bus.encodePosition(-0.1f, 1, raw) && raw == step(1, -1));
  assert(bus.encodePosition(0.1f, 0, raw) && raw == step(0, 1));
  const bool joint0Positive = MOTOR_SIGNS[0] > 0;
  targets[0] = 100;  // Saturates at the encoder end in the joint's configured direction.
  assert(bus.goals(targets));
  assert(Serial1.sent[8] == (joint0Positive ? 255 : 0) && Serial1.sent[9] == (joint0Positive ? 15 : 0));
  targets[0] = -100;
  assert(bus.goals(targets));
  assert(Serial1.sent[8] == (joint0Positive ? 0 : 255) && Serial1.sent[9] == (joint0Positive ? 0 : 15));
  assert(bus.encodePosition(std::numeric_limits<float>::max(), 1, raw) &&
         raw == (MOTOR_SIGNS[1] > 0 ? SERVO_POSITION_MAX : 0));
  assert(!bus.encodePosition(0.0f, MOTOR_COUNT, raw));
  const auto before = Serial1.packets.size();
  targets[0] = std::numeric_limits<float>::quiet_NaN();
  assert(!bus.goals(targets) && Serial1.packets.size() == before);
  targets[0] = std::numeric_limits<float>::infinity();
  assert(!bus.goals(targets) && Serial1.packets.size() == before);
  bus.torque(1u << 2);
  checkChecksum(Serial1.sent);
  assert(Serial1.sent[5] == 0x28 && Serial1.sent[6] == 1);
  for (unsigned index = 0; index < MOTOR_COUNT; ++index) assert(Serial1.sent[8 + 2 * index] == (index == 2));
  bus.resetMid(11);
  assert((Serial1.sent == std::vector<uint8_t>{255, 255, 11, 2, 0x0B, 0xE7}));
}

static void testFeedback(FeetechBus& bus) {
  assert(FeetechBus::signedSpeed(0x8002) == -2);
  assert(FeetechBus::signedSpeed(0xFFFF) == -32767);
  Serial1.respond = [](const auto& packet) {
    checkChecksum(packet);
    assert(packet[4] == 0x82 && packet[5] == 0x38 && packet[6] == 6);
    response(MOTOR_IDS[0], {255, 7, 2, 128, 255, 255}, 0, true);
    response(MOTOR_IDS[1], {255, 7, 2, 0, 0, 0}, 1);
    // Each joint reports its own center raw, which must decode to 0 rad.
    for (unsigned index = 0; index < MOTOR_COUNT; ++index)
      response(MOTOR_IDS[index], {uint8_t(SERVO_CENTERS[index]), uint8_t(SERVO_CENTERS[index] >> 8),
                                  2, uint8_t(index == 0 ? 128 : 0), 255, 255});
  };
  float positions[MOTOR_COUNT] = {}, velocities[MOTOR_COUNT] = {}, currents[MOTOR_COUNT] = {};
  uint16_t rawPos[MOTOR_COUNT] = {}, rawSpeed[MOTOR_COUNT] = {}, rawLoad[MOTOR_COUNT] = {};
  assert(bus.feedback(positions, velocities, currents, rawPos, rawSpeed, rawLoad) == ALL_MASK);
  assert(rawPos[0] == 2047 && rawSpeed[0] == 0x8002 && rawLoad[0] == 0xffff);
  for (unsigned index = 0; index < MOTOR_COUNT; ++index) {
    assert(positions[index] == 0 && currents[index] == 0);
    const float expected = 2 * 50 * 2 * PI_VALUE / 4096 * MOTOR_SIGNS[index] * (index == 0 ? -1 : 1);
    assert(std::abs(velocities[index] - expected) < 1e-6f);
  }
  Serial1.respond = [](const auto&) {
    response(MOTOR_IDS[0], {255, 7, 0, 0, 0, 0});
    response(MOTOR_IDS[0], {255, 7, 0, 0, 0, 0});
    response(MOTOR_IDS[1], {0, 32, 0, 0, 0, 0});  // 8192: far past the encoder end, still online.
    response(MOTOR_IDS[2], {255, 7, 0, 0, 0, 0}, 2);
  };
  // An error status does not take a servo offline: its checksummed sample is used.
  assert(bus.feedback(positions, velocities, currents) == 0b111u && bus.overrangeMask() == 0b10u);
  const auto counters = bus.feedbackStats();
  assert(counters.checksumErrors == 1 && counters.deviceErrors == 2);
  assert(counters.invalidPositions == 0 && counters.duplicateIds == 2);
  assert(counters.noValidResponse == MOTOR_COUNT - 3 && counters.receiveTimeouts == 1);
  Serial1.respond = [](const auto&) {
    response(MOTOR_IDS[0], {1, 2, 3}); // Valid checksum, wrong feedback length.
    for (unsigned index = 0; index < MOTOR_COUNT; ++index)
      response(MOTOR_IDS[index], {255, 7, 0, 0, 0, 0});
  };
  assert(bus.feedback(positions, velocities, currents) == ALL_MASK);
  assert(bus.feedbackStats().lengthErrors == counters.lengthErrors + 1);
  assert(bus.feedbackStats().receiveTimeouts == counters.receiveTimeouts);
  // A servo held in overload, overcurrent, overheat or voltage error stays online for as long as it answers.
  for (const uint8_t status : {uint8_t(1), uint8_t(4), uint8_t(8), uint8_t(32), uint8_t(0x2D)}) {
    Serial1.respond = [status](const auto&) {
      for (unsigned index = 0; index < MOTOR_COUNT; ++index)
        response(MOTOR_IDS[index], {0, 7, 0, 0, 0, 0}, index == 7 ? status : 0);
    };
    for (unsigned cycle = 0; cycle < 10; ++cycle) assert(bus.feedback(positions, velocities, currents) == ALL_MASK);
    assert(std::abs(positions[7] - (1792 - SERVO_CENTERS[7]) * 2 * PI_VALUE / 4095 * MOTOR_SIGNS[7]) < 1e-5f);
  }
  // With the encoder error bit a small move is used; a jump or an out-of-range value is not.
  uint16_t encoderRaw = 1800;
  Serial1.respond = [&encoderRaw](const auto&) {
    for (unsigned index = 0; index < MOTOR_COUNT; ++index)
      response(MOTOR_IDS[index], {uint8_t(encoderRaw), uint8_t(encoderRaw >> 8), 0, 0, 0, 0}, index == 7 ? 2 : 0);
  };
  assert(bus.feedback(positions, velocities, currents) == ALL_MASK);
  const float trusted = positions[7];
  for (const uint16_t bad : {uint16_t(3000), uint16_t(4096), uint16_t(0x8005)}) {
    encoderRaw = bad;
    assert(bus.feedback(positions, velocities, currents) == (ALL_MASK & ~(1u << 7)));
    assert(positions[7] == trusted && !(bus.overrangeMask() & (1u << 7)));
  }
  const auto afterStatus = Serial1.packets.size();
  Serial1.respond = [](const auto&) {
    for (unsigned index = 0; index < MOTOR_COUNT; ++index)
      response(MOTOR_IDS[index], {255, 7, 0, 0, 0, 0});
  };
  assert(bus.feedback(positions, velocities, currents) == ALL_MASK);
  // Recovery is read-only: neither EEPROM writes nor zero/midpoint commands are sent.
  assert(Serial1.packets.size() == afterStatus + 1);
  assert(Serial1.packets.back()[4] == FeetechBus::SYNC_READ);
  // Bytes already buffered from a previous transaction cannot make an absent ID online.
  response(MOTOR_IDS[0], {255, 7, 0, 0, 0, 0});
  const auto beforeMissingRead = Serial1.packets.size();
  Serial1.respond = [](const auto&) {
    for (unsigned index = 1; index < MOTOR_COUNT; ++index)
      response(MOTOR_IDS[index], {255, 7, 0, 0, 0, 0});
  };
  assert(bus.feedback(positions, velocities, currents) == (ALL_MASK & ~1u));
  assert(Serial1.packets.size() == beforeMissingRead + 1);
  assert(Serial1.packets.back()[4] == FeetechBus::SYNC_READ);
  // Past an encoder end the joint stays online with its real angle and is flagged over-range.
  assert(FeetechBus::decodePosition(0x8005) == -5 && FeetechBus::decodePosition(4096) == 4096);
  assert(FeetechBus::decodePosition(0x8000 | 4123) == -4123 && FeetechBus::decodePosition(0x7FFF) == 32767);
  Serial1.respond = [](const auto&) {
    response(MOTOR_IDS[0], {5, 0x80, 0, 0, 0, 0});    // -5 (sign-magnitude).
    response(MOTOR_IDS[1], {0, 16, 0, 0, 0, 0});      // 4096.
    for (unsigned index = 2; index < MOTOR_COUNT; ++index)
      response(MOTOR_IDS[index], {255, 7, 0, 0, 0, 0});
  };
  assert(bus.feedback(positions, velocities, currents) == ALL_MASK);
  assert(bus.overrangeMask() == 0b11u);
  assert(std::abs(positions[0] - (-5 - SERVO_CENTERS[0]) * 2 * PI_VALUE / 4095 * MOTOR_SIGNS[0]) < 1e-5f);
  Serial1.respond = [](const auto&) {
    for (unsigned index = 0; index < MOTOR_COUNT; ++index)
      response(MOTOR_IDS[index], {255, 7, 0, 0, 0, 0});
  };
  assert(bus.feedback(positions, velocities, currents) == ALL_MASK && bus.overrangeMask() == 0);
  Serial1.respond = [](const auto&) { Serial1.incoming = {255, 255, 11, 255, 255, 255, 11, 1}; };
  int32_t value = 0;
  assert(!bus.readRegister(11, FeetechBus::PRESENT, 2, value));
}

// Emit a real MCU ABI snapshot for the Python observation test. Distinct raw
// values and reversed reply order catch joint-index and unit conversion errors.
static void exportDecodedState(FeetechBus& bus) {
  Serial1.respond = [](const auto& packet) {
    assert(packet[4] == 0x82);
    for (unsigned remaining = MOTOR_COUNT; remaining > 0; --remaining) {
      const unsigned index = remaining - 1;
      const uint16_t position = SERVO_CENTERS[index] + (index + 1) * 20;
      const uint16_t speed = (index + 1) | (index % 2 ? 0x8000 : 0);
      response(MOTOR_IDS[index], {uint8_t(position), uint8_t(position >> 8),
                                 uint8_t(speed), uint8_t(speed >> 8), 255, 255});
    }
  };
  StatePacket state = {};
  memcpy(state.magic, STATE_MAGIC, MAGIC_BYTES);
  state.version = STATE_VERSION;
  state.flags = IMU_OK | BRIDGE_OK | HARDWARE_READY;
  state.sequence = 1;
  state.sampleUs = state.imuUs = 10000;
  float currents[MOTOR_COUNT];
  state.mask = bus.feedback(state.positions, state.velocities, currents);
  assert(state.mask == ALL_MASK);
  const auto* bytes = reinterpret_cast<const uint8_t*>(&state);
  for (unsigned index = 0; index < sizeof(state); ++index)
    std::cout << unsigned(bytes[index]) << ' ';
  std::cout << '\n';
}

static void testServices(FeetechBus& bus) {
  uint8_t torque = 0;
  uint16_t goal = 0, present = 2048;
  unsigned probeReads = 0, droppedProbes = 1;
  uint32_t writeReadyUs = 0;
  std::vector<uint32_t> midSentUs;
  Serial1.respond = [&](const auto& packet) {
    checkChecksum(packet);
    if (packet[4] == FeetechBus::RESET_MID) {
      // The servo writes EEPROM and answers 2 ms late; that frame must not be left for the next sync read.
      midSentUs.push_back(fakeTime);
      const uint8_t status[] = {255, 255, packet[2], 2, 0, uint8_t(~(packet[2] + 2))};
      for (uint8_t byte : status) Serial1.later.push_back({fakeTime + 2000, byte});
      return;
    }
    if (packet[4] == 3) {
      assert(probeReads >= 2);  // First probe is lost; no write may precede contact.
      writeReadyUs = fakeTime + 1000;  // Delayed write ACK/device turnaround, beyond 200 us.
      if (packet[5] == FeetechBus::TORQUE) torque = packet[6];
      if (packet[5] == FeetechBus::GOAL) {
        goal = packet[6] | (uint16_t(packet[7]) << 8);
        assert(torque == 0);
        for (unsigned byte = 8; byte < 12; ++byte) assert(packet[byte] == 0);
      }
    } else if (packet[4] == 2) {
      if (packet[5] == FeetechBus::PRESENT) {
        ++probeReads;
        if (droppedProbes) { --droppedProbes; return; }
      }
      if (static_cast<int32_t>(fakeTime - writeReadyUs) < 0) {
        response(packet[2], {});  // Late write ACK, not the requested register value.
        return;
      }
      uint16_t value = packet[5] == FeetechBus::TORQUE ? torque :
                       packet[5] == FeetechBus::GOAL ? goal :
                       packet[5] == FeetechBus::POSITION_OFFSET ? 0 : present;
      std::vector<uint8_t> bytes = {uint8_t(value)};
      if (packet[6] == 2) bytes.push_back(value >> 8);
      response(packet[2], bytes);
    }
  };
  ServoService service;
  ServicePacket request = {};
  request.sequence = 5;
  request.operation = ZERO;
  request.index = 0;
  uint32_t held = ALL_MASK;
  ReplyPacket reply = {};
  auto start = Serial1.packets.size();
  service.start(request);
  // Only the target joint leaves the held set; other holds are not broadcast off.
  assert(!service.advance(bus, held, reply) && held == (ALL_MASK & ~1u) && torque == 0);
  for (unsigned index = start; index < Serial1.packets.size(); ++index) assert(Serial1.packets[index][4] != 0x83);
  assert(!service.advance(bus, held, reply));  // Lost first read-only probe.
  assert(!service.advance(bus, held, reply));  // Successful probe.
  assert(!service.advance(bus, held, reply));  // Verify torque-off.
  assert(!service.advance(bus, held, reply));  // First mid.
  assert(Serial1.later.empty() && Serial1.incoming.empty());  // Its late status frame was consumed before return.
  assert(midSentUs.size() == 1);
  // The settle wait still runs from the last mid's send, not from the end of its reply window.
  fakeTime = midSentUs.back() + CAL_MID_SETTLE_US - 100;
  const auto settling = Serial1.packets.size();
  assert(!service.advance(bus, held, reply) && torque == 0 && Serial1.packets.size() == settling);
  fakeTime = midSentUs.back() + CAL_MID_SETTLE_US;
  assert(!service.advance(bus, held, reply));  // Verify post-mid position.
  assert(!service.advance(bus, held, reply));  // The stored offset holds no whole turns: nothing to rewrite.
  assert(!service.advance(bus, held, reply));  // Verify goal before enabling.
  assert(service.advance(bus, held, reply) && held == ALL_MASK && torque == 1 && goal == 2048);
  assert(reply.error == 0 && reply.value == 2048 && reply.sequence == 5);
  unsigned mids = 0;
  for (unsigned index = start; index < Serial1.packets.size(); ++index) mids += Serial1.packets[index][4] == 0x0B;
  assert(mids == 1);
  service.start(request);
  assert(!service.advance(bus, held, reply));
  service.cancel();
  start = Serial1.packets.size();
  delay(200);
  assert(!service.advance(bus, held, reply) && Serial1.packets.size() == start);
  request.operation = CENTER;
  service.start(request);
  for (unsigned stage = 0; stage < 4; ++stage) assert(!service.advance(bus, held, reply));
  assert(service.advance(bus, held, reply) && reply.error == 0);
  for (unsigned index = start; index < Serial1.packets.size(); ++index) assert(Serial1.packets[index][4] != 0x0B);
  // Calibrating the next joint keeps the previous one torqued: holds accumulate.
  held = 1u;
  request.index = 1;
  start = Serial1.packets.size();
  service.start(request);
  for (unsigned stage = 0; stage < 4; ++stage) assert(!service.advance(bus, held, reply) && (held & 1u));
  assert(service.advance(bus, held, reply) && reply.error == 0 && held == 3u);
  for (unsigned index = start; index < Serial1.packets.size(); ++index) {
    const auto& packet = Serial1.packets[index];
    assert(packet[4] != 0x83);  // No broadcast torque change.
    assert(!(packet[2] == MOTOR_IDS[0] && packet[4] == FeetechBus::WRITE_REGISTER));  // Held joint untouched.
  }
  request.index = 0;
  held = ALL_MASK;
  present = 3000;
  request.operation = ZERO;
  service.start(request);
  for (unsigned stage = 0; stage < 3; ++stage) assert(!service.advance(bus, held, reply));
  midSentUs.clear();
  for (unsigned attempt = 0; attempt <= 3; ++attempt) {
    assert(!service.advance(bus, held, reply) && torque == 0);
    assert(midSentUs.size() == attempt + 1);
    delay(101);
    const bool done = service.advance(bus, held, reply);
    assert(done == (attempt == 3) && torque == 0);
    if (!done) {
      fakeTime = midSentUs.back() + 999900;
      assert(!service.advance(bus, held, reply) && midSentUs.size() == attempt + 1);
      fakeTime = midSentUs.back() + 1000000;
    }
  }
  // The failed joint is released here; the sketch then releases every other hold.
  assert(reply.error == SERVICE_ZERO_TIMEOUT && reply.value == present && held == (ALL_MASK & ~1u));
  Serial1.respond = {};
  start = Serial1.packets.size();
  service.start(request);
  assert(!service.advance(bus, held, reply));
  assert(!service.advance(bus, held, reply));
  assert(service.advance(bus, held, reply) && reply.error == SERVICE_PROBE_FAILED);
  assert(!service.busy() && held == (ALL_MASK & ~1u));
  for (unsigned index = start; index < Serial1.packets.size(); ++index) {
    assert(Serial1.packets[index][4] != FeetechBus::RESET_MID);
    assert(Serial1.packets[index][4] != FeetechBus::WRITE_REGISTER);
  }
  // An MCU fault stops a running request with an error reply naming it; with nothing running there is no reply.
  request.sequence = 9;
  request.index = 3;
  service.start(request);
  assert(!service.advance(bus, held, reply));
  reply = {};
  assert(service.abort(reply, SERVICE_ABORTED_FAULT) && !service.busy());
  assert(memcmp(reply.magic, REPLY_MAGIC, MAGIC_BYTES) == 0 && reply.sequence == 9 && reply.operation == ZERO &&
         reply.index == 3 && reply.error == SERVICE_ABORTED_FAULT);
  assert(!service.abort(reply, SERVICE_ABORTED_FAULT) && !service.advance(bus, held, reply));
}

// ZERO / CENTER retry a lost reply or readback on the next ticks (CAL_STAGE_ATTEMPTS in all); other operations and
// wrong results still fail at once.
static void testCalibrationRetries(FeetechBus& bus) {
  uint8_t torque = 1;
  uint16_t goal = 0;
  unsigned dropTorqueReads = 0, dropMidReads = 0, mids = 0;
  Serial1.respond = [&](const auto& packet) {
    if (packet[4] == FeetechBus::RESET_MID) { ++mids; return; }
    if (packet[4] == FeetechBus::WRITE_REGISTER) {
      if (packet[5] == FeetechBus::TORQUE) torque = packet[6];
      if (packet[5] == FeetechBus::GOAL) goal = packet[6] | (uint16_t(packet[7]) << 8);
      return;
    }
    if (packet[4] != FeetechBus::READ_REGISTER) return;
    if (packet[5] == FeetechBus::TORQUE && dropTorqueReads) { --dropTorqueReads; return; }
    if (packet[5] == FeetechBus::PRESENT && mids && dropMidReads) { --dropMidReads; return; }
    const uint16_t value = packet[5] == FeetechBus::TORQUE ? torque : packet[5] == FeetechBus::GOAL ? goal :
                           packet[5] == FeetechBus::POSITION_OFFSET ? 0 : 2048;
    std::vector<uint8_t> bytes = {uint8_t(value)};
    if (packet[6] == 2) bytes.push_back(value >> 8);
    response(packet[2], bytes);
  };
  static_assert(CAL_STAGE_ATTEMPTS == 3, "the counts below assume three attempts");
  ServoService service;
  ServicePacket request = {};
  request.sequence = 20;
  request.operation = CENTER;
  request.index = 2;
  uint32_t held = 0;
  ReplyPacket reply = {};
  // Two lost torque-off readbacks: the stage runs again and CENTER completes.
  service.start(request);
  assert(!service.advance(bus, held, reply) && !service.advance(bus, held, reply));  // Prepare, probe.
  dropTorqueReads = 2;
  assert(!service.advance(bus, held, reply) && !service.advance(bus, held, reply));  // Two failed torque-offs.
  assert(!service.advance(bus, held, reply) && torque == 0);  // Third attempt succeeds.
  assert(!service.advance(bus, held, reply));  // Hold center.
  assert(service.advance(bus, held, reply) && reply.error == 0 && held == 4u && torque == 1);
  // Three lost readbacks in one stage: the request fails with that stage's error.
  ++request.sequence;
  service.start(request);
  assert(!service.advance(bus, held, reply) && !service.advance(bus, held, reply));
  dropTorqueReads = 3;
  assert(!service.advance(bus, held, reply) && !service.advance(bus, held, reply));
  assert(service.advance(bus, held, reply) && reply.error == SERVICE_TORQUE_OFF_FAILED && !service.busy());
  // A lost post-mid read is read again; the mid commands are not repeated.
  ++request.sequence;
  request.operation = ZERO;
  service.start(request);
  for (unsigned stage = 0; stage < 3; ++stage) assert(!service.advance(bus, held, reply));
  mids = 0;
  assert(!service.advance(bus, held, reply));
  delay(100);
  dropMidReads = 1;
  assert(!service.advance(bus, held, reply) && dropMidReads == 0);  // Lost read, retried next tick.
  assert(!service.advance(bus, held, reply));  // Read again, within tolerance.
  assert(!service.advance(bus, held, reply));  // Offset read.
  assert(!service.advance(bus, held, reply));  // Hold center.
  assert(service.advance(bus, held, reply) && reply.error == 0 && mids == 1);
  // Other operations keep failing at once.
  ++request.sequence;
  request.operation = JOINT_RELEASE;
  service.start(request);
  assert(!service.advance(bus, held, reply));
  dropTorqueReads = 1;
  assert(service.advance(bus, held, reply) && reply.error == SERVICE_TORQUE_OFF_FAILED);
  Serial1.respond = {};
}

static void testMessagePackTags() {
  // Independent wire fixtures keep a mistyped production tag/width detectable.
  const std::vector<std::vector<uint8_t>> frames = {
    {0xC0}, {0xC2}, {0xC3}, {0x7F}, {0xE0}, {0xFF},
    {0xCC, 0}, {0xCD, 0, 0}, {0xCE, 0, 0, 0, 0}, {0xCF, 0, 0, 0, 0, 0, 0, 0, 0},
    {0xD0, 0}, {0xD1, 0, 0}, {0xD2, 0, 0, 0, 0}, {0xD3, 0, 0, 0, 0, 0, 0, 0, 0},
    {0xCA, 0, 0, 0, 0}, {0xCB, 0, 0, 0, 0, 0, 0, 0, 0},
    {0xC4, 1, 0}, {0xC5, 0, 1, 0}, {0xC6, 0, 0, 0, 1, 0},
    {0xD9, 1, 'a'}, {0xDA, 0, 1, 'a'}, {0xDB, 0, 0, 0, 1, 'a'},
    {0xC7, 1, 0, 0}, {0xC8, 0, 1, 0, 0}, {0xC9, 0, 0, 0, 1, 0, 0},
    {0xD4, 0, 0}, {0xD5, 0, 0, 0}, {0xD6, 0, 0, 0, 0, 0},
    {0xD7, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0xD8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0xDC, 0, 1, 0}, {0xDD, 0, 0, 0, 1, 0},
    {0xDE, 0, 1, 0, 0}, {0xDF, 0, 0, 0, 1, 0, 0},
    {0x81, 0, 0}, {0x91, 0}, {0xA1, 'a'},
  };
  constexpr unsigned frameLimit = 1024;
  for (const auto& frame : frames) {
    assert(moziMsgpackFrame(frame.data(), frame.size(), frameLimit) == int(frame.size()));
    for (unsigned prefix = 0; prefix < frame.size(); ++prefix)
      assert(moziMsgpackFrame(frame.data(), prefix, frameLimit) == 0);
  }
  const uint8_t invalid[] = {0xC1};
  assert(moziMsgpackFrame(invalid, sizeof(invalid), frameLimit) == -1);
  std::vector<uint8_t> deep(17, 0x91);
  deep.push_back(0);
  assert(moziMsgpackFrame(deep.data(), deep.size(), frameLimit) == -1);
}

// Fake servo register file: counts EEPROM gain writes and honours the EEPROM lock like a Feetech servo.
struct FakeGainServo {
  std::map<uint8_t, uint8_t> regs = {{0x28, 1}, {0x38, 0x00}, {0x39, 0x08}, {0x15, 32}, {0x16, 30},
                                     {0x32, 32}, {0x33, 30}, {0x37, 1}};
  unsigned eepromWrites = 0, unlocks = 0;
  bool acceptsLive = true, acceptsUnlock = true;
  void install() {
    Serial1.respond = [this](const auto& sent) {
      checkChecksum(sent);
      if (sent[4] == 0x03) {
        const uint8_t address = sent[5];
        const unsigned count = sent[3] - 3;
        if (address == 0x15) {
          ++eepromWrites;
          if (regs[0x37]) return;  // Locked EEPROM ignores the write.
        }
        if (address == 0x32 && !acceptsLive) return;
        if (address == 0x37 && sent[6] == 0) { ++unlocks; if (!acceptsUnlock) return; }
        for (unsigned byte = 0; byte < count; ++byte) regs[address + byte] = sent[6 + byte];
      }
      if (sent[4] == 0x02) {
        std::vector<uint8_t> payload;
        for (unsigned byte = 0; byte < sent[6]; ++byte) payload.push_back(regs[sent[5] + byte]);
        response(sent[2], payload);
      }
    };
  }
};

static ReplyPacket runService(FeetechBus& bus, ServoService& service, uint8_t operation, int32_t value, uint32_t& held) {
  ServicePacket request = {};
  request.sequence = 9;
  request.operation = operation;
  request.index = 0;
  request.value = value;
  ReplyPacket reply = {};
  service.start(request);
  for (unsigned tick = 0; tick < (operation == GAINS_WRITE ? 500u : operation == RESET_SERVO ? 100u : 50u); ++tick) {
    if (service.advance(bus, held, reply)) return reply;
    delay(10);
  }
  assert(false && "service did not finish");
  return reply;
}

// Preflight copies the EEPROM gains into RAM (never writes EEPROM); arming re-sends the cached pairs.
static void testGains(FeetechBus& bus) {
  for (bool acceptsLive : {true, false}) {
    FakeGainServo servo;
    servo.acceptsLive = acceptsLive;
    servo.regs[0x32] = 5;  // RAM left over from an earlier firmware.
    servo.install();
    assert(bus.preflight(0) == acceptsLive);
    assert(servo.eepromWrites == 0 && servo.regs[0x15] == 32 && servo.regs[0x16] == 30);
    if (acceptsLive) assert(servo.regs[0x32] == 32 && servo.regs[0x33] == 30 && bus.gainP(0) == 32 && bus.gainD(0) == 30);
  }
  {
    FakeGainServo servo;
    servo.regs[0x15] = 0;  // A zero EEPROM P would arm a limp joint.
    servo.install();
    assert(!bus.preflight(1));
  }
  Serial1.respond = nullptr;
  for (unsigned index = 0; index < MOTOR_COUNT; ++index) bus.setCachedGains(index, 5 + index, 20);
  bus.applyGains();
  const auto packet = Serial1.sent;
  checkChecksum(packet);
  assert(packet[2] == 254 && packet[4] == 0x83 && packet[5] == 0x32 && packet[6] == 2);
  assert(packet.size() == 8 + 3 * MOTOR_COUNT);
  for (unsigned index = 0; index < MOTOR_COUNT; ++index)
    assert(packet[7 + 3 * index] == MOTOR_IDS[index] && packet[8 + 3 * index] == 5 + index && packet[9 + 3 * index] == 20);

  ServoService service;
  uint32_t held = ALL_MASK;
  FakeGainServo servo;
  servo.install();
  // GAINS_READ: EEPROM and RAM pairs, no writes, holds untouched.
  auto start = Serial1.packets.size();
  ReplyPacket reply = runService(bus, service, GAINS_READ, 0, held);
  assert(reply.error == 0 && uint32_t(reply.value) == (32u | 30u << 8 | 32u << 16 | 30u << 24) && held == ALL_MASK);
  for (unsigned index = start; index < Serial1.packets.size(); ++index) assert(Serial1.packets[index][4] == 0x02);
  // GAINS_WRITE: one EEPROM write, relocked, RAM updated, cache updated, joint left released.
  reply = runService(bus, service, GAINS_WRITE, 5 | 12 << 8, held);
  assert(reply.error == 0 && uint32_t(reply.value) == (5u | 12u << 8 | 5u << 16 | 12u << 24));
  assert(servo.eepromWrites == 1 && servo.regs[0x37] == 1 && servo.regs[0x28] == 0 && held == (ALL_MASK & ~1u));
  assert(bus.gainP(0) == 5 && bus.gainD(0) == 12);
  // Same values again: EEPROM is not rewritten and not unlocked; RAM is still refreshed.
  servo.regs[0x32] = 32;
  const unsigned unlocks = servo.unlocks;
  reply = runService(bus, service, GAINS_WRITE, 5 | 12 << 8, held);
  assert(reply.error == 0 && servo.eepromWrites == 1 && servo.unlocks == unlocks && servo.regs[0x32] == 5);
  // A failed unlock reports an error, never writes EEPROM, and the caller's relock leaves it locked.
  FakeGainServo locked;
  locked.acceptsUnlock = false;
  locked.install();
  reply = runService(bus, service, GAINS_WRITE, 6 | 12 << 8, held);
  assert(reply.error == SERVICE_GAIN_UNLOCK_FAILED && locked.regs[0x15] == 32 && bus.gainP(0) == 5);
  service.relock(bus);
  assert(locked.regs[0x37] == 1);
  // Three transient dropped replies, or a persistently wrong RAM pair: neither replays EEPROM writes.
  for (bool recover : {true, false}) {
    FakeGainServo flaky;
    flaky.acceptsLive = recover;
    flaky.install();
    std::vector<uint32_t> reads;
    Serial1.respond = [&, inner = Serial1.respond](const auto& packet) {
      if (packet[4] == FeetechBus::READ_REGISTER && packet[5] == FeetechBus::LIVE_GAINS) {
        if (!reads.empty()) assert(fakeTime - reads.back() >= 1000000u);
        reads.push_back(fakeTime);
        if (recover && reads.size() < 4) return;
      }
      inner(packet);
    };
    reply = runService(bus, service, GAINS_WRITE, 7 | 11 << 8, held);
    assert(reads.size() == 4 && reply.error == (recover ? SERVICE_OK : SERVICE_GAIN_VERIFY_FAILED));
    assert(flaky.eepromWrites == 1 && flaky.unlocks == 1 && flaky.regs[0x37] == 1 && flaky.regs[0x28] == 0);
    Serial1.respond = nullptr;
  }
  // Request values outside the byte pair, or a zero P, are rejected before the bus.
  assert(validServiceValue(GAINS_WRITE, 5 | 12 << 8) && !validServiceValue(GAINS_WRITE, 0x10000) &&
         !validServiceValue(GAINS_WRITE, 12 << 8) && !validServiceValue(GAINS_WRITE, -1) &&
         !validServiceValue(GAINS_READ, 1) && validServiceValue(READ, 0));

  // Per-policy RAM live gains override only RAM via SYNC_WRITE, keep EEPROM D when d==255, and revert when p==0.
  for (unsigned index = 0; index < MOTOR_COUNT; ++index) bus.setCachedGains(index, 5, 20 + index);
  uint8_t liveP[MOTOR_COUNT] = {}, liveD[MOTOR_COUNT] = {};
  for (unsigned index = 0; index < MOTOR_COUNT; ++index) {
    liveP[index] = index < 12 ? 12 : 5;
    liveD[index] = 0xFF;  // keep cached EEPROM D
  }
  bus.setLiveGains(liveP, liveD);
  assert(bus.gainP(0) == 5 && bus.liveGainP(0) == 12 && bus.liveGainD(0) == 20);
  assert(bus.gainP(12) == 5 && bus.liveGainP(12) == 5 && bus.liveGainD(12) == 32);
  Serial1.respond = nullptr;
  bus.applyGains();
  const auto livePacket = Serial1.sent;
  checkChecksum(livePacket);
  assert(livePacket[4] == 0x83 && livePacket[5] == FeetechBus::LIVE_GAINS && livePacket[6] == 2);
  assert(livePacket[8] == 12 && livePacket[9] == 20);
  assert(livePacket[8 + 3 * 12] == 5 && livePacket[9 + 3 * 12] == 32);
  uint8_t zeroP[MOTOR_COUNT] = {};
  bus.setLiveGains(zeroP, liveD);
  assert(bus.liveGainP(0) == 5 && bus.liveGainD(0) == 20);

  // Signed load permille decoding + 2-byte voltage/temperature read at 0x3E.
  assert(FeetechBus::signedLoadPermille(0x0190) == 400);
  assert(FeetechBus::signedLoadPermille(0x0400 | 0x0190) == -400);
  assert(FeetechBus::signedLoadPermille(0xFFFF) == -1000);
  Serial1.respond = [](const auto& sent) {
    checkChecksum(sent);
    if (sent[4] == FeetechBus::READ_REGISTER && sent[5] == FeetechBus::PRESENT_VOLTAGE_TEMP && sent[6] == 2) {
      response(sent[2], {78, 37});  // 7.8 V, 37 deg C
    }
  };
  uint8_t deciV = 0, tempC = 0;
  assert(bus.readVoltageTemp(MOTOR_IDS[0], deciV, tempC) && deciV == 78 && tempC == 37);
  Serial1.respond = nullptr;
}

// JOINT_ENABLE holds the present position without a torque-off glitch; JOINT_RELEASE frees only its joint.
static void testJointEnableRelease(FeetechBus& bus) {
  ServoService service;
  FakeGainServo servo;
  servo.regs[0x28] = 0;                     // Starts limp.
  servo.regs[0x38] = 0x34;                  // Present position 0x0734 = 1844 (little endian).
  servo.regs[0x39] = 0x07;
  servo.install();
  const uint32_t otherHeld = 1u << 3;
  uint32_t held = otherHeld;
  const auto start = Serial1.packets.size();
  ReplyPacket reply = runService(bus, service, JOINT_ENABLE, 0, held);
  assert(reply.error == 0 && reply.value == 0x0734);
  assert(servo.regs[0x2A] == 0x34 && servo.regs[0x2B] == 0x07 && servo.regs[0x28] == 1);
  assert(held == (otherHeld | 1u));
  for (unsigned index = start; index < Serial1.packets.size(); ++index) {
    const auto& packet = Serial1.packets[index];
    assert(!(packet[4] == 0x03 && packet[5] == 0x28 && packet[6] == 0));  // Never torqued off on the way.
  }
  reply = runService(bus, service, JOINT_RELEASE, 0, held);
  assert(reply.error == 0 && reply.value == 0 && servo.regs[0x28] == 0 && held == otherHeld);
  // A servo that ignores the torque write reports the failure (the caller then releases every joint).
  servo.install();
  Serial1.respond = [&servo](const auto& sent) {
    if (sent[4] == 0x03 && sent[5] == 0x28) return;
    if (sent[4] == 0x02) {
      std::vector<uint8_t> payload;
      for (unsigned byte = 0; byte < sent[6]; ++byte) payload.push_back(servo.regs[sent[5] + byte]);
      response(sent[2], payload);
    }
  };
  servo.regs[0x28] = 0;
  reply = runService(bus, service, JOINT_ENABLE, 0, held);
  assert(reply.error == SERVICE_TORQUE_ON_FAILED && held == otherHeld);
  assert(validServiceValue(JOINT_ENABLE, 0) && !validServiceValue(JOINT_ENABLE, 1) &&
         validServiceValue(JOINT_RELEASE, 0) && !validServiceValue(JOINT_RELEASE, 1));
  // A joint past the encoder end (present -12, sign-magnitude) is still readable, but holding its present
  // position is refused before any torque or goal write.
  servo.install();
  servo.regs[0x28] = 0;
  servo.regs[0x38] = 12;
  servo.regs[0x39] = 0x80;
  held = otherHeld;
  reply = runService(bus, service, READ, 0, held);
  assert(reply.error == 0 && reply.value == -12);
  const auto beforeRefused = Serial1.packets.size();
  reply = runService(bus, service, JOINT_ENABLE, 0, held);
  assert(reply.error == SERVICE_OUT_OF_RANGE && reply.value == -12 && servo.regs[0x28] == 0);
  for (unsigned index = beforeRefused; index < Serial1.packets.size(); ++index) assert(Serial1.packets[index][4] != 0x03);
  Serial1.respond = nullptr;
}

// One servo on the bus that answers only at its own ID; writing register 0x05 changes that ID (EEPROM must be unlocked).
struct FakeIdServo {
  uint8_t id = 1;
  std::map<uint8_t, uint8_t> regs = {{0x05, 1}, {0x28, 1}, {0x37, 1}, {0x38, 0x00}, {0x39, 0x08}};
  bool otherAtTarget = false;  // Simulate a second servo already answering at the target ID.
  uint8_t target = 0;
  uint8_t torqueReadStatus = 0;  // Nonzero: answer torque readbacks with this raw error status.
  unsigned idWrites = 0;
  void install() {
    Serial1.respond = [this](const auto& sent) {
      checkChecksum(sent);
      if (otherAtTarget && sent[2] == target && sent[4] == 0x02) {
        response(target, std::vector<uint8_t>(sent[6], 0));
        return;
      }
      if (sent[2] != id) return;
      if (sent[4] == 0x03) {
        const uint8_t address = sent[5];
        if (address == 0x05) {
          if (regs[0x37]) return;  // Locked EEPROM ignores the write.
          ++idWrites;
          regs[0x05] = sent[6];
          id = sent[6];
          return;
        }
        regs[address] = sent[6];
      }
      if (sent[4] == 0x02) {
        std::vector<uint8_t> payload;
        for (unsigned byte = 0; byte < sent[6]; ++byte) payload.push_back(regs[sent[5] + byte]);
        response(id, payload, sent[5] == FeetechBus::TORQUE ? torqueReadStatus : 0);
      }
    };
  }
};

// SET_SERVO_ID: a new servo at ID 1 becomes joint 0's configured ID, EEPROM relocked, torque off.
static void testSetServoId(FeetechBus& bus) {
  ServoService service;
  const uint8_t target = MOTOR_IDS[0];
  uint32_t held = 1u | 1u << 4;
  FakeIdServo servo;
  servo.install();
  ReplyPacket reply = runService(bus, service, SET_SERVO_ID, 1, held);
  assert(reply.error == 0 && reply.value == target);
  assert(servo.id == target && servo.regs[0x05] == target && servo.regs[0x37] == 1 && servo.regs[0x28] == 0);
  assert(servo.idWrites == 1 && held == 1u << 4);
  // Rename the now-held ID 12 to ID 40. Keep monitoring ID 12 until torque-off is verified,
  // then remove it before the ID changes; an unrelated joint remains held.
  ServicePacket rename = {};
  rename.operation = SET_SERVO_ID;
  rename.index = RIGHT_SHOULDER_PITCH_INDEX;
  rename.value = target;
  servo.regs[0x28] = 1;
  held |= 1u;
  service.start(rename);
  bool renamed = false;
  for (unsigned tick = 0; tick < 50 && !renamed; ++tick) {
    renamed = service.advance(bus, held, reply);
    assert(bool(held & 1u) == bool(servo.regs[0x28]) && (held & (1u << 4)));
    delay(10);
  }
  assert(renamed && !reply.error && servo.id == 40 && held == (1u << 4));
  // Another servo already answers at the target ID: nothing is written.
  FakeIdServo second;
  second.otherAtTarget = true;
  second.target = target;
  second.install();
  reply = runService(bus, service, SET_SERVO_ID, 1, held);
  assert(reply.error == SERVICE_ID_CONFLICT && second.idWrites == 0 && second.id == 1);
  // No servo at the source ID.
  FakeIdServo absent;
  absent.id = 7;
  absent.install();
  reply = runService(bus, service, SET_SERVO_ID, 1, held);
  assert(reply.error == SERVICE_PROBE_FAILED && absent.idWrites == 0);
  // A torque-off readback rejected with a servo error status reports that raw byte as the failure detail.
  FakeIdServo torqueError;
  torqueError.torqueReadStatus = 0x22;
  torqueError.install();
  reply = runService(bus, service, SET_SERVO_ID, 1, held);
  assert(reply.error == SERVICE_TORQUE_OFF_FAILED && reply.value == 0x22 &&
         torqueError.id == 1 && torqueError.idWrites == 0);
  assert(validServiceValue(SET_SERVO_ID, 1) && validServiceValue(SET_SERVO_ID, SERVO_MAX_DEVICE_ID) &&
         !validServiceValue(SET_SERVO_ID, SERVO_MAX_DEVICE_ID + 1) && !validServiceValue(SET_SERVO_ID, -1));
  Serial1.respond = nullptr;
}

// A bus of independent servos keyed by ID; several entries may share one ID (their replies both arrive).
struct FakeScanBus {
  std::vector<std::pair<uint8_t, uint16_t>> servos;  // (bus ID, present position word).
  std::set<uint8_t> collide;  // IDs whose overlapping replies arrive as one corrupt frame instead of two frames.
  std::map<uint8_t, uint8_t> errorStatus;  // IDs whose position reads answer with this raw error status.
  unsigned idWrites = 0;
  void install() {
    Serial1.respond = [this](const auto& sent) {
      checkChecksum(sent);
      if (sent[4] == 0x03 && sent[5] == 0x05) ++idWrites;
      if (sent[4] != 0x02) return;
      std::vector<uint16_t> positions;
      for (const auto& [id, position] : servos) if (id == sent[2]) positions.push_back(position);
      if (positions.empty()) return;
      if (errorStatus.count(sent[2])) {
        response(sent[2], {uint8_t(positions[0] & 0xFF), uint8_t(positions[0] >> 8)}, errorStatus[sent[2]]);
        return;
      }
      if (positions.size() > 1 && collide.count(sent[2])) {
        response(sent[2], {uint8_t(positions[0] & 0xFF), uint8_t(positions[0] >> 8)}, 0, true);
        return;
      }
      for (const uint16_t position : positions) response(sent[2], {uint8_t(position & 0xFF), uint8_t(position >> 8)});
    };
  }
};

// SCAN_IDS walks the bus a block at a time, reports each answering ID with its position, flags shared IDs, and
// never writes; SET_SERVO_ID refuses a shared source ID.
static void testScanIds(FeetechBus& bus) {
  ServoService service;
  uint32_t held = 1u | 1u << 4;
  FakeScanBus fake;
  fake.servos = {{1, 2048}, {1, 1000}, {3, 0x8005}, {7, 100}, {7, 200}, {40, 1234}};
  fake.collide = {7};
  fake.install();
  struct Found { unsigned id; uint32_t flags; uint16_t position; };
  std::vector<Found> found;
  unsigned requests = 0;
  for (unsigned start = 0; start <= SERVO_MAX_DEVICE_ID; ++requests) {
    ReplyPacket reply = runService(bus, service, SCAN_IDS, int32_t(start), held);
    const uint32_t value = uint32_t(reply.value);
    assert(reply.error == 0 && reply.operation == SCAN_IDS);
    const unsigned id = value & SCAN_ID_MASK;
    assert(id >= start && id < start + SERVO_SCAN_BLOCK_IDS && id <= SERVO_MAX_DEVICE_ID);
    if (value & SCAN_FOUND) found.push_back({id, value & ~SCAN_ID_MASK & 0xFFFF, uint16_t(value >> SCAN_POSITION_SHIFT)});
    else assert(id == std::min<unsigned>(start + SERVO_SCAN_BLOCK_IDS - 1, SERVO_MAX_DEVICE_ID));
    start = id + 1;
  }
  assert(held == (1u | 1u << 4) && fake.idWrites == 0);
  assert(requests <= (SERVO_MAX_DEVICE_ID + SERVO_SCAN_BLOCK_IDS) / SERVO_SCAN_BLOCK_IDS + 4);
  assert(found.size() == 4);
  assert(found[0].id == 1 && (found[0].flags & SCAN_SHARED) && (found[0].flags & SCAN_POSITION) && found[0].position == 2048);
  assert(found[1].id == 3 && found[1].flags == (SCAN_FOUND | SCAN_POSITION) && found[1].position == 0x8005);
  assert(found[2].id == 7 && (found[2].flags & SCAN_SHARED) && !(found[2].flags & SCAN_POSITION));
  assert(found[3].id == 40 && found[3].flags == (SCAN_FOUND | SCAN_POSITION) && found[3].position == 1234);
  // A shared source ID is never written.
  ReplyPacket reply = runService(bus, service, SET_SERVO_ID, 1, held);
  assert(reply.error == SERVICE_ID_SHARED && fake.idWrites == 0);
  reply = runService(bus, service, SET_SERVO_ID, 7, held);
  assert(reply.error == SERVICE_ID_SHARED && fake.idWrites == 0);
  assert(validServiceValue(SCAN_IDS, 0) && validServiceValue(SCAN_IDS, SERVO_MAX_DEVICE_ID) &&
         !validServiceValue(SCAN_IDS, SERVO_MAX_DEVICE_ID + 1) && !validServiceValue(SCAN_IDS, -1));
  // A device-error scan carries the raw status byte in the high half word instead of a position.
  FakeScanBus faulty;
  faulty.servos = {{2, 100}};
  faulty.errorStatus = {{2, 0x22}};
  faulty.install();
  reply = runService(bus, service, SCAN_IDS, 2, held);
  const uint32_t faultyValue = uint32_t(reply.value);
  assert((faultyValue & SCAN_ID_MASK) == 2 && (faultyValue & SCAN_FOUND) && (faultyValue & SCAN_DEVICE_ERROR) &&
         (faultyValue & SCAN_STATUS) && !(faultyValue & SCAN_POSITION) &&
         (faultyValue >> SCAN_POSITION_SHIFT) == 0x22);
  Serial1.respond = nullptr;
}

// RESET_SERVO: one probe, the Feetech factory RESET, a settle wait and a fresh-scan requirement at the host.
static void testResetServo(FeetechBus& bus) {
  ServoService service;
  ReplyPacket reply = {};
  uint32_t held = 0;
  FakeIdServo servo;
  servo.install();
  const auto start = Serial1.packets.size();
  reply = runService(bus, service, RESET_SERVO, 1, held);
  assert(reply.error == 0 && reply.operation == RESET_SERVO && reply.value == 1 && held == 0);
  bool sentReset = false;
  for (unsigned index = start; index < Serial1.packets.size(); ++index) {
    assert(Serial1.packets[index][4] == FeetechBus::READ_REGISTER ||
           Serial1.packets[index][4] == FeetechBus::RESET_SERVO);
    if (Serial1.packets[index][4] == FeetechBus::RESET_SERVO) {
      assert(Serial1.packets[index][2] == 1);
      sentReset = true;
    }
  }
  assert(sentReset && servo.id == 1 && servo.idWrites == 0);
  // A held joint blocks the reset before any bus transaction.
  held = 1;
  const auto blocked = Serial1.packets.size();
  reply = runService(bus, service, RESET_SERVO, 1, held);
  assert(reply.error == SERVICE_RESET_BLOCKED && Serial1.packets.size() == blocked);
  held = 0;
  // Shared and missing source IDs are refused before the reset instruction is sent.
  FakeScanBus shared;
  shared.servos = {{1, 2048}, {1, 1000}};
  shared.install();
  reply = runService(bus, service, RESET_SERVO, 1, held);
  assert(reply.error == SERVICE_ID_SHARED && shared.idWrites == 0);
  shared.servos.clear();
  reply = runService(bus, service, RESET_SERVO, 1, held);
  assert(reply.error == SERVICE_PROBE_FAILED);
  assert(validServiceValue(RESET_SERVO, 0) && validServiceValue(RESET_SERVO, SERVO_MAX_DEVICE_ID) &&
         !validServiceValue(RESET_SERVO, SERVO_MAX_DEVICE_ID + 1) && !validServiceValue(RESET_SERVO, -1));
  // A READ rejected with a servo error status reports the raw byte as the failure detail.
  Serial1.respond = [](const auto& sent) {
    if (sent[4] == FeetechBus::READ_REGISTER)
      response(sent[2], {uint8_t(2048 & 0xFF), uint8_t(2048 >> 8)}, 0x12);
  };
  reply = runService(bus, service, READ, 0, held);
  assert(reply.error == SERVICE_READBACK_FAILED && reply.value == 0x12);
  Serial1.respond = nullptr;
}

// Fake servo with an encoder and a sign-magnitude position offset (EEPROM 0x1F): present = encoder - offset, and a
// locked EEPROM ignores offset writes.  `encoder` counts whole turns like a powered servo; powerCycle() loses them.
// How the real servo treats those turns inside is not documented, so the variants ZERO must cope with are switches:
//   midKeepsTurns  RESET_MID stores the counted turns in the offset (else it drops them first)
//   bootWraps      after power-up present is reduced to 0..4095 (else it is encoder - offset as it comes)
//   offsetLimit    larger offsets are stored clamped
//   wrapsTurn      present is always reduced to 0..4095
struct FakeOffsetServo {
  int32_t encoder = 2048, offset = 0, base = 0;
  bool wrapsTurn = false, midKeepsTurns = true, bootWraps = false;
  int32_t offsetLimit = 32767;
  std::map<uint8_t, uint8_t> regs = {{0x28, 1}, {0x37, 1}};
  unsigned offsetWrites = 0, mids = 0;
  static int32_t decode(uint16_t raw) { return raw & 0x8000 ? -int32_t(raw & 0x7FFF) : int32_t(raw); }
  static int32_t oneTurn(int32_t ticks) { return (ticks % 4096 + 4096) % 4096; }
  int32_t present() const { return wrapsTurn ? oneTurn(encoder - offset) : encoder - offset + base; }
  void resetMid() {
    ++mids;
    if (!midKeepsTurns) encoder = oneTurn(encoder);
    offset = encoder - 2048;
    base = 0;
  }
  void powerCycle() {
    encoder = oneTurn(encoder);
    base = bootWraps ? oneTurn(encoder - offset) - (encoder - offset) : 0;
    regs[0x28] = 0;
  }
  void install() {
    Serial1.respond = [this](const auto& sent) {
      checkChecksum(sent);
      if (sent[4] == FeetechBus::RESET_MID) { resetMid(); return; }
      if (sent[4] == FeetechBus::WRITE_REGISTER) {
        const uint8_t address = sent[5];
        const unsigned count = sent[3] - 3;
        if (address == FeetechBus::POSITION_OFFSET) {
          ++offsetWrites;
          if (!regs[0x37]) offset = std::clamp(decode(uint16_t(sent[6] | sent[7] << 8)), -offsetLimit, offsetLimit);
          return;
        }
        for (unsigned byte = 0; byte < count; ++byte) regs[address + byte] = sent[6 + byte];
        // Torque never comes on with the goal away from the present position: that would swing the joint round.
        if (address == 0x28 && regs[0x28] == 1) assert(abs(present() - int32_t(goal())) <= CAL_CENTER_TOLERANCE);
      }
      if (sent[4] == FeetechBus::READ_REGISTER) {
        // Present position is sign-magnitude like the offset (bit 15 = negative).
        const int32_t signedPresent = present();
        const uint16_t word = signedPresent < 0 ? uint16_t(SERVO_POSITION_SIGN | -signedPresent) : uint16_t(signedPresent);
        const uint16_t encoded = FeetechBus::encodeOffset(offset);
        std::vector<uint8_t> payload;
        if (sent[5] == FeetechBus::PRESENT) payload = {uint8_t(word), uint8_t(word >> 8)};
        else if (sent[5] == FeetechBus::POSITION_OFFSET) payload = {uint8_t(encoded), uint8_t(encoded >> 8)};
        else for (unsigned byte = 0; byte < sent[6]; ++byte) payload.push_back(regs[sent[5] + byte]);
        payload.resize(sent[6]);
        response(sent[2], payload);
      }
    };
  }
  uint16_t goal() { return uint16_t(regs[0x2A] | regs[0x2B] << 8); }
};

static ReplyPacket runJointService(FeetechBus& bus, ServoService& service, uint8_t operation, uint8_t index,
                                   uint32_t& held) {
  ServicePacket request = {};
  request.sequence = 11;
  request.operation = operation;
  request.index = index;
  ReplyPacket reply = {};
  service.start(request);
  for (unsigned tick = 0; tick < 500; ++tick) {
    if (service.advance(bus, held, reply)) return reply;
    delay(10);
  }
  assert(false && "service did not finish");
  return reply;
}

// A joint pushed past the encoder end (present below 0) commissions and is zeroed like any other joint.
static void testOverrangeZero(FeetechBus& bus) {
  ServoService service;
  FakeOffsetServo servo;
  servo.encoder = 100;
  servo.offset = 4223;  // Present -4123 (measured on a real right elbow).
  servo.regs[0x15] = 32; servo.regs[0x16] = 30; servo.regs[0x32] = 32; servo.regs[0x33] = 30;
  servo.install();
  assert(bus.preflight(0));
  uint32_t held = 0;
  const ReplyPacket reply = runJointService(bus, service, ZERO, 0, held);
  assert(reply.error == 0 && reply.value == CAL_HOLD_POS && held == 1u);
  assert(servo.mids == 1 && servo.offsetWrites == 0 && servo.encoder - servo.offset == CAL_HOLD_POS);
  Serial1.respond = nullptr;
}

// Shoulder pitch ZERO runs at the mechanical zero like any joint, then moves the offset so model 0 reads the
// shifted zero raw (mid at model -45 deg); every robot ends with the same SERVO_CENTERS.
static void testShiftedZero(FeetechBus& bus) {
  static_assert(SERVO_CENTERS[LEFT_SHOULDER_PITCH_INDEX] == 1535 && SERVO_CENTERS[RIGHT_SHOULDER_PITCH_INDEX] == 2559,
                "shoulder pitch model 0 sits 45 deg from the mid");
  static_assert(calZeroPosition(LEFT_SHOULDER_PITCH_INDEX) == 1536 && calZeroPosition(RIGHT_SHOULDER_PITCH_INDEX) == 2560 &&
                calZeroPosition(0) == CAL_HOLD_POS, "calibration hold positions");
  ServoService service;
  // Move the released joint after each goal write, before the final position interlock.
  // +/-33 ticks must rewrite; +/-32 may enable, including on the last allowed attempt.
  for (uint8_t index : {uint8_t(0), uint8_t(LEFT_SHOULDER_PITCH_INDEX), uint8_t(RIGHT_SHOULDER_PITCH_INDEX)}) {
    FakeOffsetServo servo;
    servo.install();
    Serial1.respond = [&servo, index, inner = Serial1.respond](const auto& sent) {
      if (sent[4] == FeetechBus::RESET_MID) assert(servo.regs[0x28] == 0);
      if (sent[4] == FeetechBus::WRITE_REGISTER && sent[5] == FeetechBus::GOAL)
        servo.encoder += (index == LEFT_SHOULDER_PITCH_INDEX ? -1 : 1) * (servo.mids < 4 ? 33 : 32);
      if (sent[4] == FeetechBus::WRITE_REGISTER && sent[5] == FeetechBus::TORQUE && sent[6])
        assert(servo.mids == 4 && abs(servo.encoder - servo.offset - calZeroPosition(index)) == 32);
      inner(sent);
    };
    uint32_t held = 0;
    const ReplyPacket reply = runJointService(bus, service, ZERO, index, held);
    assert(reply.error == 0 && held == (1u << index) && servo.mids == 4 && servo.regs[0x28] == 1);
  }
  for (const auto& [index, encoder] : {std::pair<uint8_t, int32_t>{LEFT_SHOULDER_PITCH_INDEX, 3175},
                                       std::pair<uint8_t, int32_t>{RIGHT_SHOULDER_PITCH_INDEX, 2886}}) {
    FakeOffsetServo servo;
    servo.encoder = encoder;
    servo.offset = 777;  // Whatever an earlier zero left behind.
    servo.install();
    uint32_t held = 0;
    const ReplyPacket reply = runJointService(bus, service, ZERO, index, held);
    const int32_t zero = calZeroPosition(index);
    assert(reply.error == 0 && reply.value == zero && held == (1u << index));
    assert(servo.mids == 1 && servo.offsetWrites == 1 && servo.offset == encoder - zero);
    assert(servo.encoder - servo.offset == zero && servo.goal() == zero && servo.regs[0x28] == 1 && servo.regs[0x37] == 1);
    // CENTER holds the same zero raw and never touches the mid or the offset.
    servo.regs[0x28] = 0;
    held = 0;
    const ReplyPacket center = runJointService(bus, service, CENTER, index, held);
    assert(center.error == 0 && center.value == zero && servo.goal() == zero && servo.mids == 1 &&
           servo.offsetWrites == 1 && held == (1u << index));
  }
  // Measured on a left shoulder pitch joint: encoder 3884 at the zero needs offset +2348, above the documented 2047.  A
  // servo that stores it is zeroed at once; one that clamps it gets the whole-turn equivalent -1748.
  for (const bool clamps : {false, true}) {
    FakeOffsetServo servo;
    servo.encoder = 3884;
    servo.wrapsTurn = clamps;
    if (clamps) servo.offsetLimit = SERVO_OFFSET_MAX;
    servo.install();
    uint32_t held = 0;
    const ReplyPacket reply = runJointService(bus, service, ZERO, LEFT_SHOULDER_PITCH_INDEX, held);
    assert(reply.error == 0 && reply.value == 1536 && held == (1u << LEFT_SHOULDER_PITCH_INDEX) && servo.goal() == 1536);
    assert(servo.offset == (clamps ? 2348 - 4096 : 2348) && servo.offsetWrites == (clamps ? 2 : 1) && servo.regs[0x37] == 1);
  }
  // A clamping servo that counts turns reads the equivalent one turn away until it is powered up again: the right
  // offset is stored, the joint stays released and the reply asks for the power cycle.  CENTER must not drive it.
  {
    FakeOffsetServo servo;
    servo.encoder = 3884;
    servo.offsetLimit = SERVO_OFFSET_MAX;
    servo.bootWraps = true;
    servo.install();
    uint32_t held = ALL_MASK;
    const ReplyPacket reply = runJointService(bus, service, ZERO, LEFT_SHOULDER_PITCH_INDEX, held);
    assert(reply.error == SERVICE_ZERO_POWER_CYCLE && reply.value == 1536 + 4096 && servo.offset == 2348 - 4096);
    assert(servo.regs[0x37] == 1 && servo.regs[0x28] == 0 && held == (ALL_MASK & ~(1u << LEFT_SHOULDER_PITCH_INDEX)));
    const ReplyPacket center = runJointService(bus, service, CENTER, LEFT_SHOULDER_PITCH_INDEX, held);
    assert(center.error == SERVICE_ZERO_POWER_CYCLE && servo.regs[0x28] == 0);
    servo.powerCycle();
    assert(servo.present() == 1536);
    assert(runJointService(bus, service, CENTER, LEFT_SHOULDER_PITCH_INDEX, held).error == 0 && servo.regs[0x28] == 1);
  }
  // A write the servo ignores (EEPROM stayed locked) fails verification; nothing is torqued.
  {
    FakeOffsetServo servo;
    servo.encoder = 3175;
    servo.install();
    Serial1.respond = [&servo, inner = Serial1.respond](const auto& sent) {
      if (sent[4] == FeetechBus::WRITE_REGISTER && sent[5] == FeetechBus::POSITION_OFFSET) { ++servo.offsetWrites; return; }
      inner(sent);
    };
    uint32_t held = 0;
    const ReplyPacket reply = runJointService(bus, service, ZERO, LEFT_SHOULDER_PITCH_INDEX, held);
    assert(reply.error == SERVICE_OFFSET_VERIFY_FAILED && servo.offsetWrites == 1 && servo.regs[0x28] == 0 && held == 0);
    assert(servo.regs[0x37] == 1);
  }
  // A joint pushed while its offset is being written is zeroed again after the retry interval, at its new angle.
  {
    FakeOffsetServo servo;
    servo.encoder = 3175;
    servo.install();
    Serial1.respond = [&servo, inner = Serial1.respond](const auto& sent) {
      inner(sent);
      if (sent[4] == FeetechBus::WRITE_REGISTER && sent[5] == FeetechBus::POSITION_OFFSET && servo.offsetWrites == 1) servo.encoder += 200;
    };
    uint32_t held = 0;
    const uint32_t started = fakeTime;
    const ReplyPacket reply = runJointService(bus, service, ZERO, LEFT_SHOULDER_PITCH_INDEX, held);
    assert(reply.error == 0 && servo.mids == 2 && servo.offset == 3375 - 1536 && fakeTime - started >= CAL_MID_INTERVAL_US);
  }
  // After 2^31 us of MCU uptime a ZERO must still run its first RESET_MID (it used to wait forever).
  {
    fakeTime = 0x90000000u;
    FakeOffsetServo servo;
    servo.encoder = 3175;
    servo.install();
    uint32_t held = 0;
    const ReplyPacket reply = runJointService(bus, service, ZERO, LEFT_SHOULDER_PITCH_INDEX, held);
    assert(reply.error == 0 && servo.mids == 1);
  }
  // Joints without a shift keep the plain mid sequence: no offset access.
  {
    FakeOffsetServo servo;
    servo.encoder = 2900;
    servo.install();
    uint32_t held = 0;
    const ReplyPacket reply = runJointService(bus, service, ZERO, 0, held);
    assert(reply.error == 0 && reply.value == CAL_HOLD_POS && servo.offsetWrites == 0 && servo.offset == 2900 - 2048);
  }
  Serial1.respond = nullptr;
}

// ZERO works from any shaft angle and after any number of turns, whatever the servo does with the turns it counted.
// Every run ends zeroed and held, or released with the right offset stored and a request for a power cycle; the zero
// must also survive the next power-up (an offset that contains counted turns would not).
static void testZeroAfterTurns(FeetechBus& bus) {
  ServoService service;
  unsigned immediate = 0, afterPowerCycle = 0;
  std::vector<int32_t> angles = {0, 1, 511, 512, 2047, 2048, 3583, 3584, 3585, 4094, 4095};
  for (int32_t angle = 37; angle < 4096; angle += 173) angles.push_back(angle);
  for (const uint8_t index : {uint8_t(0), uint8_t(LEFT_SHOULDER_PITCH_INDEX), uint8_t(RIGHT_SHOULDER_PITCH_INDEX)})
    for (int32_t turns = -5; turns <= 5; ++turns)
      for (const int32_t angle : angles)
        for (unsigned variant = 0; variant < 16; ++variant) {
          FakeOffsetServo servo;
          servo.encoder = angle + turns * 4096;
          servo.offset = -300;  // Whatever an earlier zero left behind.
          servo.midKeepsTurns = variant & 1;
          servo.bootWraps = variant & 2;
          servo.wrapsTurn = variant & 4;
          if (variant & 8) servo.offsetLimit = SERVO_OFFSET_MAX;
          servo.install();
          uint32_t held = 0;
          const int32_t zero = calZeroPosition(index);
          const uint32_t started = fakeTime;
          const ReplyPacket reply = runJointService(bus, service, ZERO, index, held);
          // Turns are taken out by calculation, not by zeroing again.
          assert(servo.mids == 1 && fakeTime - started < CAL_MID_INTERVAL_US);
          assert(servo.regs[0x37] == 1 && servo.offsetWrites <= 2);
          if (reply.error == 0) {
            ++immediate;
            assert(abs(servo.present() - zero) <= 1 && servo.goal() == zero && servo.regs[0x28] == 1 && held == (1u << index));
          } else {
            ++afterPowerCycle;
            assert(reply.error == SERVICE_ZERO_POWER_CYCLE && servo.regs[0x28] == 0 && held == 0);
            // Only turns the servo still counts, or a range it cannot store, may ask for a power cycle.
            assert((turns && servo.midKeepsTurns) || abs(angle - zero) > servo.offsetLimit);
          }
          servo.powerCycle();
          // A servo that neither stores the offset nor reduces the reading cannot hold this zero; it stays out of range,
          // which blocks arming.  Half a turn is stored one step short.
          if (abs(angle - zero) > servo.offsetLimit + 1 && !servo.wrapsTurn && !servo.bootWraps)
            assert(!FeetechBus::inEncoderRange(servo.present()));
          else assert(abs(servo.present() - zero) <= 1);
        }
  assert(immediate > afterPowerCycle && afterPowerCycle > 0);
  Serial1.respond = nullptr;
}

// Runtime joint directions: the host's table flips goals and feedback; shoulder pitch and unknown bits are refused.
static void testMotorSigns(FeetechBus& bus) {
  constexpr unsigned joint = 16;  // right_shoulder_roll: not locked.
  static_assert(!(SIGN_LOCKED_MASK & (1u << joint)), "test joint must be changeable");
  assert(bus.negativeSignMask() == DEFAULT_NEGATIVE_SIGN_MASK);
  assert(validNegativeSignMask(DEFAULT_NEGATIVE_SIGN_MASK) && validNegativeSignMask(DEFAULT_NEGATIVE_SIGN_MASK ^ (1u << joint)));
  assert(!validNegativeSignMask(DEFAULT_NEGATIVE_SIGN_MASK ^ (1u << LEFT_SHOULDER_PITCH_INDEX)));
  assert(!validNegativeSignMask(DEFAULT_NEGATIVE_SIGN_MASK | (1u << MOTOR_COUNT)));
  assert(!bus.setNegativeSignMask(DEFAULT_NEGATIVE_SIGN_MASK ^ (1u << RIGHT_SHOULDER_PITCH_INDEX)));
  assert(bus.negativeSignMask() == DEFAULT_NEGATIVE_SIGN_MASK);
  uint16_t before = 0, after = 0;
  assert(bus.encodePosition(0.1f, joint, before));
  assert(bus.setNegativeSignMask(DEFAULT_NEGATIVE_SIGN_MASK ^ (1u << joint)));
  assert(bus.sign(joint) == -MOTOR_SIGNS[joint]);
  assert(bus.encodePosition(0.1f, joint, after));
  assert(int32_t(before) - SERVO_CENTERS[joint] == -(int32_t(after) - SERVO_CENTERS[joint]));
  // Feedback is converted with the same table.
  Serial1.incoming.clear();
  Serial1.respond = [](const auto&) {
    for (unsigned index = 0; index < MOTOR_COUNT; ++index) {
      const uint16_t position = SERVO_CENTERS[index] + 100;
      response(MOTOR_IDS[index], {uint8_t(position), uint8_t(position >> 8), 0, 0, 0, 0});
    }
  };
  float positions[MOTOR_COUNT] = {}, velocities[MOTOR_COUNT] = {}, currents[MOTOR_COUNT] = {};
  assert(bus.feedback(positions, velocities, currents) == ALL_MASK);
  assert((positions[joint] > 0) == (MOTOR_SIGNS[joint] < 0) && (positions[0] > 0) == (MOTOR_SIGNS[0] > 0));
  Serial1.respond = nullptr;
  assert(bus.setNegativeSignMask(DEFAULT_NEGATIVE_SIGN_MASK));
}

int main() {
  FeetechBus bus;
  bus.begin();
  testGoals(bus);
  testFeedback(bus);
  exportDecodedState(bus);
  testServices(bus);
  testCalibrationRetries(bus);
  testGains(bus);
  testJointEnableRelease(bus);
  testSetServoId(bus);
  testScanIds(bus);
  testResetServo(bus);
  testOverrangeZero(bus);
  testShiftedZero(bus);
  testZeroAfterTurns(bus);
  testMotorSigns(bus);
  testMessagePackTags();
  const uint8_t message[] = {0x93, 0x02, 0xA1, 'x', 0x91, 0xC4, 0x02, 0xFF, 0xFD};
  assert(moziMsgpackFrame(message, sizeof(message), 1024) == sizeof(message));
  for (unsigned size = 0; size < sizeof(message); ++size) assert(moziMsgpackFrame(message, size, 1024) == 0);
  assert(moziMsgpackFrame(message, sizeof(message), 4) == -1);
  assert(sequenceNewer(0, 0xFFFFFFFF));
}
