#include <cassert>
#include "../../sketch/sketch.ino"

template<class Packet> static MsgPack::bin_t<uint8_t> bytes(const Packet& packet) {
  MsgPack::bin_t<uint8_t> result(sizeof(packet));
  memcpy(result.data(), &packet, sizeof(packet));
  return result;
}

int main() {
  ServoFeedbackGuard guard;
  const uint32_t missingFirst = ALL_MASK & ~1u;
  const uint32_t missingSecond = ALL_MASK & ~2u;
  assert(guard.expiredMask(0) == ALL_MASK);
  guard.update(ALL_MASK, 1000);
  guard.update(missingFirst, 11000);
  assert(!guard.missingFault(missingFirst));
  assert(guard.untilExpiry(11000) == SERVO_FEEDBACK_MAX_AGE_US - CONTROL_US);
  guard.update(ALL_MASK, 21000);
  assert(!guard.missingFault(ALL_MASK) && !guard.expiredMask(21000));
  guard.update(missingFirst, 31000);
  guard.update(missingSecond, 41000);
  assert(!guard.missingFault(missingSecond));
  guard.update(missingSecond, 51000);
  assert(!guard.missingFault(missingSecond));
  guard.update(missingSecond, 61000);
  assert(guard.missingFault(missingSecond));
  guard.update(ALL_MASK, 71000);
  const uint32_t fiveMissing = ALL_MASK & ~0x1fu;
  // Many joints missing in one read (one late servo silences the rest of the sync read) need the same confirmation.
  for (uint32_t cycle = 1; cycle <= SERVO_MISSING_CONFIRM_CYCLES; ++cycle) {
    guard.update(fiveMissing, 71000 + cycle * CONTROL_US);
    assert(guard.missingFault(fiveMissing) == (cycle == SERVO_MISSING_CONFIRM_CYCLES));
  }
  guard.update(0, 111000);
  // Read start times measured on a robot around a joints_missing fault, phase-locked early reads included: two misses
  // followed by a valid read must not expire the sample; a third miss is what faults.
  for (const bool recovers : {true, false}) {
    ServoFeedbackGuard replay;
    const uint32_t bit = 1u << 7, starts[] = {3639803343u, 3639814031u, 3639825594u, 3639834033u};
    replay.update(ALL_MASK, starts[0]);
    for (unsigned cycle = 1; cycle <= 3; ++cycle) {
      const uint32_t mask = recovers && cycle == 3 ? ALL_MASK : ALL_MASK & ~bit;
      const uint32_t end = starts[cycle] + SERVO_FEEDBACK_TIMEOUT_US + 500;
      assert(!replay.expiredMask(end));
      replay.update(mask, starts[cycle]);
      assert(replay.missingFault(mask) == (!recovers && cycle == 3));
    }
  }
  guard.update(ALL_MASK, UINT32_MAX - 1000);
  assert(!guard.expiredMask(0));
  assert(guard.expiredMask(SERVO_FEEDBACK_MAX_AGE_US) == ALL_MASK);
  assert(guard.untilExpiry(SERVO_FEEDBACK_MAX_AGE_US) == 0);
  // Calibration holds survive dropped sync reads (11 joints missing at once, or a joint missing for several cycles)
  // and are lost only when a held joint has had no valid sample for CAL_HOLD_MAX_AGE_US; unheld joints never count.
  static_assert(CAL_HOLD_MAX_AGE_US > SERVO_FEEDBACK_MAX_AGE_US, "calibration holds tolerate more than motion");
  ServoFeedbackGuard holds;
  const uint32_t heldJoints = ALL_MASK & ~1u;
  holds.update(ALL_MASK, 1000);
  holds.update(ALL_MASK & ~0x7ffu, 11000);
  assert(!holds.lostHolds(heldJoints, 17000));
  holds.update(ALL_MASK, 21000);
  for (uint32_t cycle = 31000; cycle < 21000 + CAL_HOLD_MAX_AGE_US; cycle += CONTROL_US) {
    holds.update(ALL_MASK & ~3u, cycle);
    assert(!holds.lostHolds(heldJoints, cycle + 6000));
  }
  assert(holds.expiredMask(21000 + CAL_HOLD_MAX_AGE_US) == 3u);  // Motion would have faulted long ago.
  assert(holds.lostHolds(heldJoints, 21000 + CAL_HOLD_MAX_AGE_US) == 2u);
  assert(!holds.lostHolds(0, 21000 + CAL_HOLD_MAX_AGE_US));
  ServoFeedbackDiagnostic history = {};
  history.count = UINT32_MAX;
  recordServoFeedback(history, {UINT32_MAX, 1, 2, ALL_MASK});
  assert(history.count == SERVO_FEEDBACK_HISTORY_SIZE);
  assert(history.cycles[SERVO_FEEDBACK_HISTORY_SIZE - 1].sequence == UINT32_MAX);
  recordServoFeedback(history, {0, 3, 4, 0});
  assert(history.count == SERVO_FEEDBACK_HISTORY_SIZE + 1 && history.cycles[0].sequence == 0);
  // Device terminology is an ABI-preserving rename, not a new wire protocol.
  static_assert(TIMED_TARGET == 2 && POLICY == TIMED_TARGET, "timed target ABI");
  static_assert(MAINTENANCE == 4 && CALIBRATE == MAINTENANCE, "maintenance ABI");
  static_assert(TIMED_TARGET_APPLY_DELAY_US == POLICY_APPLY_DELAY_US, "delay compatibility");
  static_assert(TIMED_TARGET_LATE_TOLERANCE_US == POLICY_LATE_TOLERANCE_US, "tolerance compatibility");
  // Enabling FIFO must retain the configured UART bits and clear RX errors.
  USART_TypeDef uart = {USART_CR1_UE | 0x40U, 0};
  enableUartFifo(&uart);
  assert(uart.CR1 == (USART_CR1_UE | USART_CR1_FIFOEN | 0x40U));
  assert(uart.ICR == (USART_ICR_ORECF | USART_ICR_FECF | USART_ICR_NECF | USART_ICR_PECF));
  uint32_t traceDuration = 5000;
  receiveTrace(bytes(traceDuration));
  assert(atomic_get(&traceGeneration) == 1 && atomic_get(&traceDeadlineMs) > 0);
  traceDuration = TRACE_MAX_MS + 1;
  receiveTrace(bytes(traceDuration));
  assert(atomic_get(&traceGeneration) == 1);
  traceDuration = 0;
  receiveTrace(bytes(traceDuration));
  assert(atomic_get(&traceGeneration) == 2 && atomic_get(&traceDeadlineMs) == 0);
  CommandPacket next = {};
  memcpy(next.magic, "MZC1", 4);
  next.kp = 400;
  next.sequence = 1;
  receiveCommand(bytes(next));
  assert(!commandSeen && atomic_get(&invalid) == 1);
  assert(rejectedCount == 1 && rejectionReasons == REJECT_PACKET);
  memcpy(next.magic, "MZC2", 4);
  receiveCommand(bytes(next));
  assert(commandSeen && command.mode == DISARM);
  atomic_set(&bridgeReady, 1);
  next.sequence = 2;
  next.mode = CALIBRATE;
  next.sampleUs = micros();
  receiveCommand(bytes(next));
  assert(command.mode == CALIBRATE);
  const int before = atomic_get(&invalid);
  receiveCommand(bytes(next));
  assert(atomic_get(&invalid) == before + 1);
  assert(rejectionReasons == REJECT_SEQUENCE && rejectedSequence == 2);
  next.sequence = 3;
  fakeTime += SERVICE_STALE_US + 1;
  receiveCommand(bytes(next));
  assert(command.sequence == 2);
  assert(rejectionReasons == REJECT_SAMPLE_AGE && rejectedSequence == 3);
  next.mode = DISARM;
  receiveCommand(bytes(next));
  assert(command.sequence == 3 && command.mode == DISARM);
  atomic_clear(&bridgeReady);
  next.sequence = 4;
  next.mode = ARM;
  next.sampleUs = micros();
  receiveCommand(bytes(next));
  assert(command.sequence == 3 && rejectionReasons == REJECT_BRIDGE);
  assert(rejectedCount == 4);
  atomic_set(&bridgeReady, 1);
  ServicePacket operation = {};
  memcpy(operation.magic, "MZV1", 4);
  operation.sequence = 1;
  receiveService(bytes(operation));
  assert(!servicePending);
  memcpy(operation.magic, "MZV2", 4);
  receiveService(bytes(operation));
  assert(servicePending && serviceActive && service.sequence == 1);
  servicePending = false;
  operation.sequence = 2;
  receiveService(bytes(operation));
  assert(!servicePending && service.sequence == 1);
  // Only GAINS_WRITE may carry a value, and only a nonzero-P byte pair.
  serviceActive = false;
  operation.operation = GAINS_WRITE;
  operation.value = 0x10005;
  receiveService(bytes(operation));
  assert(!servicePending);
  operation.operation = READ;
  operation.value = 5;
  receiveService(bytes(operation));
  assert(!servicePending);
  operation.operation = GAINS_WRITE;
  operation.value = 5 | 20 << 8;
  receiveService(bytes(operation));
  assert(servicePending && service.operation == GAINS_WRITE && service.value == (5 | 20 << 8));
  servicePending = false;
  serviceActive = false;
  operation.operation = LAST_OPERATION + 1;
  operation.value = 0;
  operation.sequence = 3;
  receiveService(bytes(operation));
  assert(!servicePending);
  serviceActive = true;

  // Stale echoed samples never renew the lease, even while new sequences arrive.
  next.mode = ARM;
  next.sequence = 10;
  next.sampleUs = micros();
  receiveCommand(bytes(next));
  const uint32_t acceptedAt = hostReceivedUs;
  fakeTime += HOST_STALE_US + 1;
  next.sequence = 11;
  receiveCommand(bytes(next));
  assert(rejectionReasons == REJECT_SAMPLE_AGE && hostReceivedUs == acceptedAt);
  next.sampleUs = micros();
  receiveCommand(bytes(next));
  assert(command.sequence == 11 && hostReceivedUs > acceptedAt);

  // Backpressure retries read the newest snapshot, not the old failed packet.
  uint32_t lastState = 0;
  bool policyCycle = true;
  snapshot.sequence = 1;
  Bridge.sendOk = false;
  reportState(lastState, policyCycle);
  assert(lastState == 0 && !policyCycle);
  snapshot.sequence = 2;
  snapshot.sampleUs = micros();
  Bridge.sendOk = true;
  reportState(lastState, policyCycle);
  assert(lastState == 2);
  StatePacket sentState;
  memcpy(&sentState, Bridge.sent.back().data(), sizeof(sentState));
  assert(sentState.sampleUs == snapshot.sampleUs && sentState.sequence == 2);
  const auto sentCount = Bridge.sent.size();
  reportState(lastState, policyCycle);
  assert(Bridge.sent.size() == sentCount);
  // The policy-state flag travels with the snapshot it describes (report task holds back secondary traffic).
  snapshotPolicyCycle = true;
  reportState(lastState, policyCycle);
  assert(policyCycle && Bridge.sent.size() == sentCount);
  snapshotPolicyCycle = false;
  Bridge.sent.clear();
  // Fixed-latency pipeline: due at sampleUs + POLICY_APPLY_DELAY_US; late arrival (beyond tolerance) drops.
  CommandPacket timed = {};
  timed.sampleUs = 1000000;
  const uint32_t due = timed.sampleUs + POLICY_APPLY_DELAY_US;
  assert(targetDue(timed, due - 20000, due - 1) == TargetDue::NotYet);
  assert(targetDue(timed, due - 20000, due) == TargetDue::Apply);
  assert(targetDue(timed, due - 20000, due + 5000) == TargetDue::Apply);   // arrived in time, bus was busy
  assert(targetDue(timed, due + POLICY_LATE_TOLERANCE_US, due + 2000) == TargetDue::Apply);
  assert(targetDue(timed, due + POLICY_LATE_TOLERANCE_US + 1, due + 2000) == TargetDue::Drop);
  timed.sampleUs = 0xFFFFFFFFu - 10000;                                    // micros() wraparound
  assert(targetDue(timed, timed.sampleUs + 1000, timed.sampleUs + POLICY_APPLY_DELAY_US) == TargetDue::Apply);
  // Queue: POLICY commands 20 ms apart; the second arrives after its due time and is dropped.
  auto queuePolicy = [](unsigned sequence, uint32_t sampleUs, uint32_t arrivedUs) {
    CommandPacket queued = {};
    queued.mode = POLICY;
    queued.sequence = sequence;
    queued.sampleUs = sampleUs;
    const unsigned slot = (targetQueueHead + targetQueueCount++) % TIMED_TARGET_QUEUE;
    targetQueue[slot] = queued;
    targetQueueAt[slot] = arrivedUs;
  };
  const uint32_t t0 = 2000000, d = POLICY_APPLY_DELAY_US;
  targetQueueHead = targetQueueCount = 0;
  queuePolicy(10, t0, t0 + 20000);
  CommandPacket taken = {};
  int32_t untilNext = 0;
  assert(!takeDueTarget(t0 + d - 1, taken, untilNext, nullptr) && untilNext == 1 && targetQueueCount == 1);
  assert(takeDueTarget(t0 + d, taken, untilNext, nullptr) && taken.sequence == 10 && targetQueueCount == 0);
  // Sequence 11 arrives beyond the late tolerance (dropped); 12 is not due yet when the queue is checked.
  const uint32_t late = POLICY_LATE_TOLERANCE_US + 1000, check = t0 + 20000 + d + late + 1000, wait = 13000;
  const uint32_t sample12 = check - d + wait;
  queuePolicy(11, t0 + 20000, t0 + 20000 + d + late);
  queuePolicy(12, sample12, check);
  assert(!takeDueTarget(check, taken, untilNext, nullptr) && targetQueueCount == 1);
  assert(untilNext == static_cast<int32_t>(wait));
  assert(takeDueTarget(sample12 + d, taken, untilNext, nullptr) && taken.sequence == 12);
  assert(targetQueueCount == 0 && untilNext == INT32_MAX);

  // Real receive path: overflow evicts the oldest target; switching mode clears the queue.
  next.mode = TIMED_TARGET;
  next.sampleUs = micros();
  for (unsigned sequence = 20; sequence < 20 + TIMED_TARGET_QUEUE + 1; ++sequence) {
    next.sequence = sequence;
    receiveCommand(bytes(next));
  }
  assert(targetQueueCount == TIMED_TARGET_QUEUE);
  assert(targetQueue[targetQueueHead].sequence == 21);
  next.sequence++;
  next.mode = ARM;
  receiveCommand(bytes(next));
  assert(targetQueueCount == 0);

  // Per-policy RAM live gains callback: validates magic/size/sequence and allows restart reset after HOST_STALE_US.
  LiveGainsPacket lg = {};
  memcpy(lg.magic, "BAD!", MAGIC_BYTES);
  lg.sequence = 1;
  receiveLiveGains(bytes(lg));
  assert(!liveGainsPending);
  memcpy(lg.magic, LIVE_GAINS_MAGIC, MAGIC_BYTES);
  for (unsigned i = 0; i < MOTOR_COUNT; ++i) { lg.p[i] = i < 12 ? 12 : 5; lg.d[i] = 255; }
  receiveLiveGains(bytes(lg));
  assert(liveGainsPending && liveGainsSequence == 1 && liveGainsPacket.p[0] == 12 && liveGainsPacket.p[12] == 5);
  liveGainsPending = false;
  receiveLiveGains(bytes(lg));  // duplicate sequence rejected within HOST_STALE_US
  assert(!liveGainsPending);
  fakeTime += HOST_STALE_US + 1;
  receiveLiveGains(bytes(lg));  // accepted after host restart gap
  assert(liveGainsPending && liveGainsSequence == 1);
}
