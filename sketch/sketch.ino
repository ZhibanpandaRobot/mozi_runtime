#include <Arduino_RouterBridge.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/atomic.h>
#include <math.h>
#include <stdint.h>
#include "protocol.h"
#include "diagnostic.h"
#include "qmi8658.h"
#include "feetech_bus.h"
#include "servo_service.h"
#include "servo_feedback_guard.h"
#include "uart_fifo.h"
#include "latency_capture.h"

#ifdef UPDATE_THREAD_PRIORITY
static_assert(CONTROL_PRIORITY > UPDATE_THREAD_PRIORITY, "Bridge update thread must preempt the control task");
#endif

// Each snapshot/transaction has its own lock; hardware I/O remains with its owning task.
static struct k_mutex commandMutex, imuMutex, stateMutex, serviceMutex;
static struct k_sem reportReady, commandReady;
K_THREAD_STACK_DEFINE(controlStack, THREAD_STACK_BYTES);
K_THREAD_STACK_DEFINE(imuStack, THREAD_STACK_BYTES);
K_THREAD_STACK_DEFINE(bridgeStack, THREAD_STACK_BYTES);
K_THREAD_STACK_DEFINE(reportStack, THREAD_STACK_BYTES);
static struct k_thread controlThread, imuThread, bridgeThread, reportThread;
static atomic_t bridgeReady = ATOMIC_INIT(0), invalid = ATOMIC_INIT(0), drops = ATOMIC_INIT(0);
static atomic_t bridgeReconnects = ATOMIC_INIT(0);
static uint32_t rejectedCount = 0, rejectedSequence = 0, rejectionReasons = 0;
static DiagnosticPacket diagnosticSnapshot = {};
static ServoFeedbackDiagnostic servoDiagnosticSnapshot = {};
static TelemetryPacket telemetrySnapshot = {};
static uint32_t telemetryVersion = 0;
static CommandPacket command = {};
static uint32_t hostReceivedUs = 0;
static LiveGainsPacket liveGainsPacket = {};
static uint32_t liveGainsSequence = 0, liveGainsAtUs = 0;
static bool liveGainsSeen = false, liveGainsPending = false;
static uint32_t motorSignsMask = 0;  // Guarded by commandMutex; applied by the control task while torque is off.
static bool motorSignsPending = false;
constexpr uint32_t TELEMETRY_REPORT_US = 1000000;  // Hardware telemetry (MZH2) publish period.
constexpr uint32_t VOLT_TEMP_POLL_US = 100000;  // One servo voltage/temperature read per this period (round robin).
// Timed targets waiting for their due time.  With TIMED_TARGET_APPLY_DELAY_US = 0 a target is due on arrival,
// so the queue rarely holds more than one; it is kept for a nonzero delay.  Oldest first; guarded by commandMutex.
constexpr unsigned TIMED_TARGET_QUEUE = 4;
static CommandPacket targetQueue[TIMED_TARGET_QUEUE];
static uint32_t targetQueueAt[TIMED_TARGET_QUEUE];
static unsigned targetQueueHead = 0, targetQueueCount = 0;
static bool commandSeen = false;
static ServicePacket service = {};
static bool servicePending = false, serviceActive = false, replyPending = false;
static ReplyPacket reply = {};
static ImuSample imuSnapshot;
static StatePacket snapshot = {};
// The snapshot is a phase-locked policy state (guarded by stateMutex).  Linux receives a UART burst only once
// the line goes idle, so any packet sent right behind this state delays the policy's input by that packet's
// transmit time (measured: latency batches added ~1.8 ms to ~37% of policy states).  The report
// task therefore sends secondary traffic only after the other states.
static bool snapshotPolicyCycle = false;
static FeetechBus bus;
// One first-policy snapshot per opt-in session; no I/O from the control task.
static atomic_t traceGeneration = ATOMIC_INIT(0), traceDeadlineMs = ATOMIC_INIT(0);
static TracePacket traceSnapshot = {};
static bool tracePending = false;
constexpr uint32_t TRACE_MAX_MS = 300000;
constexpr uint32_t TRACE_RETRY_US = 100000;  // Limit extra traffic under backpressure.

// Start or cancel a bounded diagnostic trace session without doing I/O in the callback.
static void receiveTrace(MsgPack::bin_t<uint8_t> bytes) {
  if (bytes.size() != sizeof(uint32_t)) return;
  uint32_t durationMs = 0;
  memcpy(&durationMs, bytes.data(), sizeof(durationMs));
  if (durationMs > TRACE_MAX_MS) return;
  k_mutex_lock(&stateMutex, K_FOREVER);
  tracePending = false;
  k_mutex_unlock(&stateMutex);
  atomic_set(&traceDeadlineMs, durationMs ? millis() + durationMs : 0);
  atomic_inc(&traceGeneration);
}


// Validate ABI, sequence and echoed-sample lease before replacing the command.
static void receiveCommand(MsgPack::bin_t<uint8_t> bytes) {
  const uint32_t callbackUs = micros();
  CommandPacket next = {};
  bool valid = bytes.size() == sizeof(next);
  if (valid) {
    memcpy(&next, bytes.data(), sizeof(next));
    valid = memcmp(next.magic, COMMAND_MAGIC, MAGIC_BYTES) == 0 && next.mode <= MAINTENANCE && !next.reserved &&
            (next.kp == GAIN_PROFILE_WALK || next.kp == GAIN_PROFILE_DEFAULT);
    for (unsigned index = 0; index < MOTOR_COUNT; ++index) valid = valid && isfinite(next.targets[index]);
  }
  k_mutex_lock(&commandMutex, K_FOREVER);
  uint32_t rejected = valid ? 0u : REJECT_PACKET;
  const uint32_t now = micros();
  const bool restart = next.mode == DISARM && now - hostReceivedUs > HOST_STALE_US;
  if (valid && commandSeen && !restart && !sequenceNewer(next.sequence, command.sequence)) { valid = false; rejected = REJECT_SEQUENCE; }
  if (valid && next.mode != DISARM && !atomic_get(&bridgeReady)) { valid = false; rejected = REJECT_BRIDGE; }
  if (valid && next.mode != DISARM && now - next.sampleUs >
      (next.mode == MAINTENANCE ? SERVICE_STALE_US : HOST_STALE_US)) { valid = false; rejected = REJECT_SAMPLE_AGE; }
  if (valid) {
    command = next;
    hostReceivedUs = now;
    commandSeen = true;
    if (next.mode == TIMED_TARGET) {
      if (targetQueueCount == TIMED_TARGET_QUEUE) {
        captureLatency(LAT_OVERFLOW, targetQueue[targetQueueHead], targetQueueAt[targetQueueHead], now, 0, targetQueueCount);
        targetQueueHead = (targetQueueHead + 1) % TIMED_TARGET_QUEUE; --targetQueueCount;
      }
      const unsigned slot = (targetQueueHead + targetQueueCount++) % TIMED_TARGET_QUEUE;
      targetQueue[slot] = next;
      targetQueueAt[slot] = now;
      captureLatency(LAT_RECEIVED, next, now, now, callbackUs, targetQueueCount);
    } else {
      for (unsigned i = 0; i < targetQueueCount; ++i) {
        const unsigned slot = (targetQueueHead + i) % TIMED_TARGET_QUEUE;
        captureLatency(LAT_CANCELLED, targetQueue[slot], targetQueueAt[slot], now, 0, targetQueueCount, next.mode);
      }
      targetQueueCount = 0;      // any other mode cancels pending timed targets
    }
  } else {
    atomic_inc(&invalid);
    ++rejectedCount;
    rejectedSequence = next.sequence;
    rejectionReasons = rejected;
    if (next.mode == TIMED_TARGET) captureLatency(LAT_REJECTED, next, now, now, 0, targetQueueCount, rejected);
  }
  k_mutex_unlock(&commandMutex);
  // Wake the control task: policy goals go out now instead of at the next 10 ms cycle.
  if (valid) k_sem_give(&commandReady);
}

// Fixed-latency device-target pipeline: when may a timed target drive the servos?
static TargetDue targetDue(const CommandPacket& next, uint32_t receivedUs, uint32_t now) {
  const uint32_t due = next.sampleUs + TIMED_TARGET_APPLY_DELAY_US;
  // Judge lateness by arrival, not by when the bus-owning task gets to look at it.
  if (static_cast<int32_t>(receivedUs - due) > static_cast<int32_t>(TIMED_TARGET_LATE_TOLERANCE_US)) return TargetDue::Drop;
  return static_cast<int32_t>(now - due) >= 0 ? TargetDue::Apply : TargetDue::NotYet;
}

// Pop every queued timed target that is due or late; `out` = the newest due one.
// Returns whether `out` was set; `untilNext` = microseconds until the oldest remaining command is due.
static bool takeDueTarget(uint32_t now, CommandPacket& out, int32_t& untilNext, uint32_t* receivedOut) {
  uint32_t chosenReceived = 0;
  bool found = false;
  untilNext = INT32_MAX;
  k_mutex_lock(&commandMutex, K_FOREVER);
  while (targetQueueCount) {
    const CommandPacket& front = targetQueue[targetQueueHead];
    const TargetDue due = targetDue(front, targetQueueAt[targetQueueHead], now);
    if (due == TargetDue::NotYet) {
      untilNext = static_cast<int32_t>(front.sampleUs + TIMED_TARGET_APPLY_DELAY_US - now);
      break;
    }
    if (due == TargetDue::Apply) {
      if (found) captureLatency(LAT_SUPERSEDED, out, chosenReceived, now, 0, targetQueueCount);
      out = front; chosenReceived = targetQueueAt[targetQueueHead]; found = true;
      if (receivedOut) *receivedOut = chosenReceived;
    } else captureLatency(LAT_LATE, front, targetQueueAt[targetQueueHead], now, 0, targetQueueCount);
    targetQueueHead = (targetQueueHead + 1) % TIMED_TARGET_QUEUE;
    --targetQueueCount;
  }
  k_mutex_unlock(&commandMutex);
  return found;
}

// Queue at most one operation; the bus-owning task performs all hardware I/O.
static void receiveService(MsgPack::bin_t<uint8_t> bytes) {
  ServicePacket next = {};
  bool valid = bytes.size() == sizeof(next);
  if (valid) {
    memcpy(&next, bytes.data(), sizeof(next));
    valid = memcmp(next.magic, SERVICE_MAGIC, MAGIC_BYTES) == 0 && next.operation <= LAST_OPERATION &&
            next.index < MOTOR_COUNT && !next.reserved && validServiceValue(next.operation, next.value) &&
            atomic_get(&bridgeReady);
  }
  k_mutex_lock(&serviceMutex, K_FOREVER);
  if (valid && !serviceActive && !replyPending && (!service.sequence || sequenceNewer(next.sequence, service.sequence))) {
    service = next;
    servicePending = true;
    serviceActive = true;
  } else atomic_inc(&invalid);
  k_mutex_unlock(&serviceMutex);
}

// Queue RAM-only per-joint P/D gain overrides (p=0 reverts to EEPROM; d=255 keeps EEPROM D; never writes EEPROM).
static void receiveLiveGains(MsgPack::bin_t<uint8_t> bytes) {
  LiveGainsPacket next = {};
  bool valid = bytes.size() == sizeof(next) && atomic_get(&bridgeReady);
  if (valid) {
    memcpy(&next, bytes.data(), sizeof(next));
    valid = memcmp(next.magic, LIVE_GAINS_MAGIC, MAGIC_BYTES) == 0;
  }
  k_mutex_lock(&commandMutex, K_FOREVER);
  const uint32_t now = micros();
  const bool restart = now - liveGainsAtUs > HOST_STALE_US;
  if (valid && (!liveGainsSeen || restart || sequenceNewer(next.sequence, liveGainsSequence))) {
    liveGainsPacket = next;
    liveGainsSequence = next.sequence;
    liveGainsAtUs = now;
    liveGainsSeen = true;
    liveGainsPending = true;
  } else {
    atomic_inc(&invalid);
  }
  k_mutex_unlock(&commandMutex);
}

// Queue the host's joint direction table; an invalid mask (unknown joint, flipped shoulder pitch) is counted and dropped.
static void receiveMotorSigns(MsgPack::bin_t<uint8_t> bytes) {
  MotorSignsPacket next = {};
  bool valid = bytes.size() == sizeof(next) && atomic_get(&bridgeReady);
  if (valid) {
    memcpy(&next, bytes.data(), sizeof(next));
    valid = memcmp(next.magic, MOTOR_SIGNS_MAGIC, MAGIC_BYTES) == 0 && validNegativeSignMask(next.negativeSigns);
  }
  k_mutex_lock(&commandMutex, K_FOREVER);
  if (valid) {
    motorSignsMask = next.negativeSigns;
    motorSignsPending = true;
  } else {
    atomic_inc(&invalid);
  }
  k_mutex_unlock(&commandMutex);
}

// Poll QMI8658 independently so servo or Bridge delays cannot stop sampling.
static void imuTask(void*, void*, void*) {
  Qmi8658 sensor;
  ImuSample sample;
  bool ready = false;
  uint32_t retry = 0, deadline = micros();
  unsigned failures = 0;
  ImuSample history[IMU_AVERAGE_SAMPLES];
  unsigned historyHead = 0, historyCount = 0;
  for (;;) {
    if (!ready && static_cast<int32_t>(micros() - retry) >= 0) {
      ready = sensor.begin();
      retry = micros() + IMU_RETRY_US;
      failures = 0;
    }
    ImuSample published;
    if (ready && sensor.sample(sample)) {
      failures = 0;
      // Mean of the newest IMU_AVERAGE_SAMPLES valid reads; timestamp = newest read completion.
      history[historyHead] = sample;
      historyHead = (historyHead + 1) % IMU_AVERAGE_SAMPLES;
      if (historyCount < IMU_AVERAGE_SAMPLES) ++historyCount;
      published = sample;
      for (unsigned axis = 0; axis < SPATIAL_AXES; ++axis) {
        float acc = 0, gyr = 0;
        for (unsigned i = 0; i < historyCount; ++i) { acc += history[i].acceleration[axis]; gyr += history[i].gyro[axis]; }
        published.acceleration[axis] = acc / historyCount;
        published.gyro[axis] = gyr / historyCount;
      }
    } else {
      sample.valid = false;
      published = sample;
      historyCount = historyHead = 0;
      if (++failures >= IMU_FAILURE_LIMIT) ready = false;
    }
    k_mutex_lock(&imuMutex, K_FOREVER);
    imuSnapshot = published;
    k_mutex_unlock(&imuMutex);
    deadline += IMU_US;
    if (static_cast<int32_t>(deadline - micros()) <= 0) deadline = micros() + IMU_US;
    const int32_t remaining = static_cast<int32_t>(deadline - micros());
    if (remaining > 0) k_sleep(K_USEC(remaining));
  }
}

// Exclusive servo bus owner: preflight, watchdog, calibration and motion output.
static void controlTask(void*, void*, void*) {
  bus.begin();
  // Serial1 serves the servo bus, not the RouterBridge UART. Enable its
  // hardware RX FIFO before any transactions, as on the reference board.
  enableUartFifo(reinterpret_cast<USART_TypeDef*>(
      DT_REG_ADDR(DT_PHANDLE_BY_IDX(DT_PATH(zephyr_user), serials, 0))));
  bus.torque(0);
  StatePacket state = {};
  float appliedTargets[MOTOR_COUNT] = {}, reservedCurrents[MOTOR_COUNT];  // Telemetry echo; bus API scratch.
  ServoFeedbackDiagnostic servoHistory = {}, servoFaultHistory = {};
  memcpy(servoHistory.magic, SERVO_DIAGNOSTIC_MAGIC, MAGIC_BYTES);
  memcpy(state.magic, STATE_MAGIC, MAGIC_BYTES);
  state.version = STATE_VERSION;
  uint32_t deadline = micros(), heldMask = 0;
  uint32_t tracedGeneration = 0;
  ServoService calibration;
  ServoFeedbackGuard feedbackGuard;
  bool enabled = false, calibrating = false, fault = false, commissioned = false;
  bool goalWritten = false;
  uint32_t lastGoalSequence = 0, lastFullGoalUs = 0;
  // Phase lock (FEEDBACK_EARLY_US): grid time and published sampleUs of the last few cycles, so an applied
  // policy command can be matched to the cycle whose state it was computed from.
  constexpr unsigned PHASE_HISTORY = 4;
  uint32_t phaseGrid[PHASE_HISTORY] = {}, phaseSample[PHASE_HISTORY] = {};
  unsigned phaseHead = 0;
  bool phaseLocked = false;
  uint32_t phaseAnchorGrid = 0, phaseAnchorAtUs = 0;
  const auto anchorPhase = [&](const CommandPacket& applied) {
    for (unsigned i = 0; i < PHASE_HISTORY; ++i) {
      if (phaseGrid[i] && phaseSample[i] == applied.sampleUs) {
        phaseAnchorGrid = phaseGrid[i];
        phaseAnchorAtUs = micros();
        phaseLocked = true;
        return;
      }
    }
  };
  // The host's joint direction table is active (cleared with the bridge, so a new host must send its own).
  bool signsSet = false;
  DiagnosticPacket diagnostic = {};
  memcpy(diagnostic.magic, DIAGNOSTIC_MAGIC, MAGIC_BYTES);
  TelemetryPacket telemetry = {};
  memcpy(telemetry.magic, TELEMETRY_MAGIC, MAGIC_BYTES);
  int16_t cycleLoad[MOTOR_COUNT] = {};
  int16_t peakLoad[MOTOR_COUNT] = {};
  uint32_t lastVoltTempUs = 0, lastTelemetryPublishUs = 0;
  unsigned voltTempIndex = 0;
  uint32_t commissionedMask = 0;
  unsigned commissionIndex = 0;
  // `active` drives the servos. Other commands take effect at once; timed targets wait in targetQueue.
  CommandPacket active = {};
  uint32_t activeReceived = 0;
  for (;;) {
    const uint32_t cycleGrid = deadline;  // This cycle's 10 ms grid point (it may have started FEEDBACK_EARLY_US early).
    bool skipOverrunCheck = false;
    bool liveGainsChanged = false;
    bool signsChanged = false;
    bool newServoStatus = false;
    bool preflightAdvanced = false;
    CommandPacket current, latest;
    uint32_t received;
    bool seen;
    k_mutex_lock(&commandMutex, K_FOREVER);
    latest = command;
    received = hostReceivedUs;
    seen = commandSeen;
    diagnostic.rejectedCount = rejectedCount;
    diagnostic.rejectedSequence = rejectedSequence;
    diagnostic.rejectionReasons = rejectionReasons;
    k_mutex_unlock(&commandMutex);
    if (latest.mode != TIMED_TARGET) {
      active = latest;
      activeReceived = received;
    } else {
      CommandPacket due;
      int32_t untilNext;
      if (takeDueTarget(micros(), due, untilNext, &activeReceived)) active = due;
    }
    current = active;
    ImuSample imu;
    k_mutex_lock(&imuMutex, K_FOREVER);
    imu = imuSnapshot;
    k_mutex_unlock(&imuMutex);
    const uint32_t now = micros();
    const bool wasFault = fault;
    uint32_t faultReasons = 0;
    uint32_t faultMask = state.mask;
    const bool bridge = atomic_get(&bridgeReady);
    const bool imuValid = imu.valid && now - imu.timestamp <= IMU_STALE_US;
    const bool fresh = seen && now - received <= (current.mode == MAINTENANCE ? SERVICE_STALE_US : HOST_STALE_US);
    const bool serviceMode = current.mode == MAINTENANCE && bridge && fresh;
    const bool wantsMotion = current.mode >= ARM && current.mode <= HOLD;
    const uint32_t generation = atomic_get(&traceGeneration);
    const uint32_t traceUntil = atomic_get(&traceDeadlineMs);
    const bool tracing = generation != tracedGeneration && traceUntil &&
                         static_cast<int32_t>(traceUntil - millis()) > 0 && current.mode == TIMED_TARGET;
    // Never issue another goal once any last valid servo sample has aged out.
    if (enabled && feedbackGuard.expiredMask(now)) {
      fault = true;
      faultReasons |= DIAG_JOINTS_MISSING;
      faultMask = ALL_MASK & ~feedbackGuard.expiredMask(now);
    }
    // A joint pushed past an encoder end stays online (visible, zeroable) but must never be driven.
    if (enabled && state.overrange) {
      fault = true;
      faultReasons |= DIAG_JOINT_RANGE;
      faultMask = ALL_MASK & ~state.overrange;
    }
    TracePacket trace = {};
    bool traceGoalSent = false;
    if (tracing) {
      memcpy(trace.magic, TRACE_MAGIC, MAGIC_BYTES);
      trace.commandSequence = current.sequence;
      trace.receivedUs = received;
      memcpy(trace.targets, current.targets, sizeof(trace.targets));
    }
    if (!commissioned && !enabled && !calibrating && current.mode == DISARM && state.sequence > 0) {
      for (unsigned offset = 0; offset < MOTOR_COUNT; ++offset) {
        const unsigned idx = (commissionIndex + offset) % MOTOR_COUNT;
        if ((commissionedMask & (1u << idx)) || !(state.mask & (1u << idx))) continue;
        skipOverrunCheck = true;
        if (bus.preflight(idx)) {
          commissionedMask |= (1u << idx);
          preflightAdvanced = true;
        }
        break;
      }
      commissionIndex = MOTOR_COUNT;
      for (unsigned idx = 0; idx < MOTOR_COUNT; ++idx) {
        if (!(commissionedMask & (1u << idx))) { commissionIndex = idx; break; }
      }
      if (commissionedMask == ALL_MASK) commissioned = true;
    }
    if (!bridge) {
      bus.resetLiveGains();
      k_mutex_lock(&commandMutex, K_FOREVER);
      liveGainsPending = false;
      motorSignsPending = false;
      k_mutex_unlock(&commandMutex);
      if (signsSet || bus.negativeSignMask() != DEFAULT_NEGATIVE_SIGN_MASK) signsChanged = true;
      bus.setNegativeSignMask(DEFAULT_NEGATIVE_SIGN_MASK);
      signsSet = false;
    } else if (!calibrating && commissioned) {
      bool applyLive = false;
      LiveGainsPacket nextLive = {};
      k_mutex_lock(&commandMutex, K_FOREVER);
      if (liveGainsPending) {
        nextLive = liveGainsPacket;
        liveGainsPending = false;
        applyLive = true;
      }
      k_mutex_unlock(&commandMutex);
      if (applyLive) {
        bus.setLiveGains(nextLive.p, nextLive.d);
        bus.applyGains();
        liveGainsChanged = true;
      }
    }
    // Directions change only with every servo torque-off, so no goal is ever converted with a mixed table.
    if (bridge && !enabled && !calibrating && !heldMask) {
      uint32_t nextSigns = 0;
      bool applySigns = false;
      k_mutex_lock(&commandMutex, K_FOREVER);
      if (motorSignsPending) {
        nextSigns = motorSignsMask;
        motorSignsPending = false;
        applySigns = true;
      }
      k_mutex_unlock(&commandMutex);
      if (applySigns && bus.setNegativeSignMask(nextSigns)) {
        signsSet = true;
        signsChanged = true;
      }
    }
    if (seen && current.mode == DISARM) fault = false;
    if (!bridge || !fresh || (!imuValid && wantsMotion)) {
      if (enabled || calibrating) {
        fault = true;
        if (!bridge) faultReasons |= DIAG_BRIDGE_LOST;
        if (!fresh) faultReasons |= DIAG_HOST_WATCHDOG;
        if (!imuValid && wantsMotion) faultReasons |= DIAG_IMU_STALE;
      }
    }
    if ((!serviceMode && calibrating) || (current.mode == DISARM) || !fresh || !bridge || fault) {
      bus.torque(0);
      heldMask = 0;
      enabled = false;
      goalWritten = false;
      calibrating = false;
      calibration.relock(bus);
      // A request the MCU fault stopped while the host still waits gets an error reply instead of a reply timeout.
      ReplyPacket aborted;
      if (fault && fresh && bridge && current.mode == MAINTENANCE &&
          calibration.abort(aborted, SERVICE_ABORTED_FAULT)) {
        k_mutex_lock(&serviceMutex, K_FOREVER);
        reply = aborted;
        replyPending = true;
        serviceActive = false;
        k_mutex_unlock(&serviceMutex);
      }
      calibration.cancel();
    }
    if (serviceMode && !fault) {
      if (!calibrating) { bus.torque(0); heldMask = 0; enabled = false; goalWritten = false; }
      calibrating = true;
      ServicePacket operation;
      bool pending;
      k_mutex_lock(&serviceMutex, K_FOREVER);
      pending = servicePending;
      operation = service;
      servicePending = false;
      k_mutex_unlock(&serviceMutex);
      if (pending && !calibration.busy()) calibration.start(operation);
      ReplyPacket result = {};
      if (calibration.advance(bus, heldMask, result)) {
        k_mutex_lock(&commandMutex, K_FOREVER);
        const bool stillActive = command.mode == MAINTENANCE && micros() - hostReceivedUs <= SERVICE_STALE_US;
        k_mutex_unlock(&commandMutex);
        if (result.error) calibration.relock(bus);
        // An ID write (even a failed one past the write stage) can move a servo between joints: preflight every
        // joint again at the next disarm so the renamed or newly answering servo gets its EEPROM gains checked.
        if (result.operation == SET_SERVO_ID) { commissionedMask = 0; commissioned = false; commissionIndex = 0; }
        if (result.error || !stillActive || !atomic_get(&bridgeReady)) {
          bus.torque(0); heldMask = 0;
          if (!result.error) result.error = SERVICE_HOST_LOST;
        }
        k_mutex_lock(&serviceMutex, K_FOREVER);
        reply = result;
        replyPending = true;
        serviceActive = false;
        k_mutex_unlock(&serviceMutex);
      }
    } else if (wantsMotion && bridge && fresh && imuValid && !fault) {
      if (!enabled) {
        if (!commissioned) { fault = true; faultReasons |= DIAG_PREFLIGHT; }
        if (!signsSet) { fault = true; faultReasons |= DIAG_MOTOR_SIGNS; }
        k_mutex_lock(&commandMutex, K_FOREVER);
        current = command;
        received = hostReceivedUs;
        const bool stillActive = current.mode >= ARM && current.mode <= HOLD && micros() - hostReceivedUs <= HOST_STALE_US;
        k_mutex_unlock(&commandMutex);
        // A timed target waits for its due time; anything else (normally ARM) takes effect now.
        if (current.mode != TIMED_TARGET) active = current;
        else if (active.mode >= ARM && active.mode <= HOLD) current = active;
        if (!stillActive || !atomic_get(&bridgeReady)) { fault = true; faultReasons |= DIAG_ARM_CANCELLED; }
        if (state.mask != ALL_MASK || feedbackGuard.expiredMask(micros())) {
          fault = true; faultReasons |= DIAG_JOINTS_MISSING;
          faultMask = state.mask & ~feedbackGuard.expiredMask(micros());
        }
        if (state.overrange) {
          fault = true; faultReasons |= DIAG_JOINT_RANGE;
          faultMask = ALL_MASK & ~state.overrange;
        }
      }
      if (!fault) {
        const bool tracePolicy = tracing && current.mode == TIMED_TARGET;
        if (tracePolicy) {
          trace.commandSequence = current.sequence;
          trace.receivedUs = received;
          memcpy(trace.targets, current.targets, sizeof(trace.targets));
        }
        // Skip redundant sync-writes when this sequence was already written mid-cycle.  New targets go out
        // position-only; arming and the periodic refresh send the full goal so a browned-out servo recovers.
        // While timed targets stream, the refresh is done right after a mid-cycle position write (bus idle);
        // here it is only a fallback, so it never delays a feedback read (a policy state by ~1.5 ms).
        const uint32_t refreshUs = enabled && current.mode == TIMED_TARGET ? 2 * GOAL_REFRESH_US : GOAL_REFRESH_US;
        const bool fullGoal = !enabled || !goalWritten || (micros() - lastFullGoalUs >= refreshUs);
        const bool needGoalWrite = fullGoal || current.sequence != lastGoalSequence || tracePolicy;
        if (needGoalWrite) {
          const uint32_t goalStarted = micros();
          const bool goalOk = bus.goals(current.targets, tracePolicy ? trace.goals : nullptr, !fullGoal);
          if (current.mode == TIMED_TARGET) captureLatency(goalOk ? LAT_GOAL : LAT_GOAL_FAILED, current, activeReceived, micros(), goalStarted);
          if (!goalOk) { fault = true; faultReasons |= DIAG_INVALID_GOAL; }
          else {
            goalWritten = true;
            lastGoalSequence = current.sequence;
            if (fullGoal) lastFullGoalUs = goalStarted;
            if (current.mode == TIMED_TARGET) anchorPhase(current);
            if (tracePolicy) { traceGoalSent = true; trace.goalUs = micros(); }
            if (!enabled) {
              bus.applyGains();
              bus.torque(ALL_MASK);
            }
            enabled = true;
            memcpy(appliedTargets, current.targets, sizeof(appliedTargets));
          }
        }
      }
    }
    const uint32_t feedbackStarted = micros();
    state.mask = bus.feedback(state.positions, state.velocities, reservedCurrents,
                              traceGoalSent ? trace.positions : nullptr,
                              traceGoalSent ? trace.speeds : nullptr,
                              traceGoalSent ? trace.loads : nullptr,
                              cycleLoad);
    state.overrange = bus.overrangeMask();
    const uint32_t feedbackElapsed = micros() - feedbackStarted;
    for (unsigned index = 0; index < MOTOR_COUNT; ++index) {
      if (!(state.mask & (1u << index))) continue;
      const int32_t curAbs = cycleLoad[index] < 0 ? -int32_t(cycleLoad[index]) : int32_t(cycleLoad[index]);
      const int32_t peakAbs = peakLoad[index] < 0 ? -int32_t(peakLoad[index]) : int32_t(peakLoad[index]);
      if (curAbs >= peakAbs) peakLoad[index] = cycleLoad[index];
    }
    const uint8_t* servoStatus = bus.feedbackStatus();
    for (unsigned index = 0; index < MOTOR_COUNT; ++index) {
      const uint8_t status = servoStatus[index];
      if (!status) continue;
      if (status & ~telemetry.statusSeen[index]) newServoStatus = true;
      telemetry.statusRecent[index] |= status;
      telemetry.statusSeen[index] |= status;
      if (telemetry.statusCount[index] < UINT16_MAX) ++telemetry.statusCount[index];
    }
    // Idle-only low-frequency voltage (0x3E) & temperature (0x3F) poll: 1 online servo every 100 ms.
    if (!enabled && !calibrating && current.mode == DISARM && state.mask != 0 &&
        static_cast<uint32_t>(micros() - lastVoltTempUs) >= VOLT_TEMP_POLL_US) {
      lastVoltTempUs = micros();
      for (unsigned step = 0; step < MOTOR_COUNT; ++step) {
        const unsigned idx = (voltTempIndex + step) % MOTOR_COUNT;
        if (!(state.mask & (1u << idx))) continue;
        uint8_t deciV = 0, tempC = 0;
        skipOverrunCheck = true;
        if (bus.readVoltageTemp(MOTOR_IDS[idx], deciV, tempC)) {
          telemetry.voltageDeciV[idx] = deciV;
          telemetry.tempC[idx] = tempC;
        }
        voltTempIndex = (idx + 1) % MOTOR_COUNT;
        break;
      }
    }
    const uint32_t expiredBeforeFeedback = enabled ? feedbackGuard.expiredMask(micros()) : 0;
    feedbackGuard.update(state.mask, feedbackStarted);
    recordServoFeedback(servoHistory, {state.sequence + 1, feedbackStarted, feedbackElapsed, state.mask});
    servoHistory.counters = bus.feedbackStats();
    if (current.mode == TIMED_TARGET) captureLatency(LAT_FEEDBACK, current, activeReceived, micros(), feedbackStarted);
    if (traceGoalSent) {
      trace.mask = state.mask;
      trace.feedbackUs = micros();
      k_mutex_lock(&stateMutex, K_FOREVER);
      traceSnapshot = trace;
      tracePending = true;
      k_mutex_unlock(&stateMutex);
      tracedGeneration = generation;
    }
    if ((enabled && (expiredBeforeFeedback || feedbackGuard.missingFault(state.mask) || feedbackGuard.expiredMask(micros()))) ||
        feedbackGuard.lostHolds(heldMask, micros())) {
      fault = true;
      faultReasons |= DIAG_JOINTS_MISSING;
      faultMask = state.mask & ~expiredBeforeFeedback & ~feedbackGuard.expiredMask(micros());
    }
    if (fault && !wasFault) {
      latchFault(diagnostic, faultReasons, now, current.sequence, faultMask, now - received, now - imu.timestamp);
      servoHistory.faultCount = diagnostic.faultCount;
      servoFaultHistory = servoHistory;
    }
    if (fault) { bus.torque(0); heldMask = 0; enabled = false; goalWritten = false; }
    if (!enabled) feedbackGuard.resetMissing();
    if (!calibrating) {
      k_mutex_lock(&serviceMutex, K_FOREVER);
      servicePending = false;
      serviceActive = false;
      if (current.mode == DISARM) { service.sequence = 0; replyPending = false; }
      k_mutex_unlock(&serviceMutex);
    }
    // Publish the newest IMU sample (taken after the servo transactions), not the one read at cycle start
    // for the safety checks: ~5.5 ms fresher.  Keep the start-of-cycle sample if the newest is invalid.
    // Stamp state.sampleUs AFTER reading imuSnapshot so sampleUs >= imuUs and never underflows on Linux.
    {
      ImuSample latest;
      k_mutex_lock(&imuMutex, K_FOREVER);
      latest = imuSnapshot;
      k_mutex_unlock(&imuMutex);
      if (latest.valid) imu = latest;
    }
    state.sampleUs = micros();
    phaseGrid[phaseHead] = cycleGrid;
    phaseSample[phaseHead] = state.sampleUs;
    phaseHead = (phaseHead + 1) % PHASE_HISTORY;
    // Even offsets from the anchor are the cycles whose states the 50 Hz policy consumes.
    const bool policyCycle = phaseLocked && FEEDBACK_EARLY_US &&
                             !(((cycleGrid - phaseAnchorGrid + CONTROL_US / 2) / CONTROL_US) & 1);
    // IMU_OK describes the published sample; safety decisions above still use the start-of-cycle check.
    const bool publishedImuValid = imu.valid && state.sampleUs - imu.timestamp <= IMU_STALE_US;
    state.imuUs = imu.timestamp;
    state.commandSequence = current.sequence;
    state.flags = (publishedImuValid ? IMU_OK : 0) | ((enabled || heldMask) ? ENABLED : 0) |
                  (bridge ? BRIDGE_OK : 0) | (calibrating ? CALIBRATING : 0) | (fault ? FAULT : 0) |
                  (commissioned && signsSet ? HARDWARE_READY : 0) |
                  ((enabled && state.mask != ALL_MASK && !fault) ? FEEDBACK_DEGRADED : 0);
    state.reserved = 0;
    if (state.flags & FEEDBACK_DEGRADED) {
      const uint32_t age = SERVO_FEEDBACK_MAX_AGE_US - feedbackGuard.untilExpiry(state.sampleUs);
      state.reserved = (age + MICROSECONDS_PER_MILLISECOND - 1) / MICROSECONDS_PER_MILLISECOND;
    }
    memcpy(state.acceleration, imu.acceleration, sizeof(state.acceleration));
    memcpy(state.gyro, imu.gyro, sizeof(state.gyro));
    ++state.sequence;
    state.invalid = atomic_get(&invalid);
    state.drops = atomic_get(&drops);
    const bool periodicTelemetry = (lastTelemetryPublishUs == 0) ||
                                   (static_cast<uint32_t>(state.sampleUs - lastTelemetryPublishUs) >= TELEMETRY_REPORT_US);
    const bool publishTelemetry = periodicTelemetry || liveGainsChanged || signsChanged ||
                                  newServoStatus || (preflightAdvanced && commissioned);
    if (publishTelemetry) {
      if (periodicTelemetry) lastTelemetryPublishUs = state.sampleUs;
      telemetry.commissioned = commissioned ? 1 : 0;
      telemetry.signsSet = signsSet ? 1 : 0;
      telemetry.negativeSigns = bus.negativeSignMask();
      for (unsigned index = 0; index < MOTOR_COUNT; ++index) {
        telemetry.eepromP[index] = bus.gainP(index);
        telemetry.eepromD[index] = bus.gainD(index);
        telemetry.liveP[index] = bus.liveGainP(index);
        telemetry.liveD[index] = bus.liveGainD(index);
        telemetry.loadPermille[index] = peakLoad[index];
        if (periodicTelemetry) peakLoad[index] = 0;
      }
      memcpy(telemetry.targets, appliedTargets, sizeof(telemetry.targets));
    }
    k_mutex_lock(&stateMutex, K_FOREVER);
    snapshot = state;
    snapshotPolicyCycle = policyCycle;
    diagnostic.commissionIndex = commissionIndex;
    diagnostic.bridgeReconnects = atomic_get(&bridgeReconnects);
    diagnosticSnapshot = diagnostic;
    servoDiagnosticSnapshot = diagnostic.faultCount ? servoFaultHistory : servoHistory;
    if (publishTelemetry) {
      telemetrySnapshot = telemetry;
      ++telemetryVersion;
      if (periodicTelemetry) memset(telemetry.statusRecent, 0, sizeof(telemetry.statusRecent));
    }
    k_mutex_unlock(&stateMutex);
    if (k_sem_count_get(&reportReady)) atomic_inc(&drops);
    k_sem_give(&reportReady);
    deadline += CONTROL_US;
    const uint32_t end = micros();
    if (static_cast<int32_t>(deadline - end) <= 0) {
      if (!skipOverrunCheck) ++state.overruns;
      deadline = end + CONTROL_US;
    }
    // Phase-locked reads: the cycle between two policy cycles starts early so its feedback read is off the bus
    // before the next policy command arrives.  Policy cycles (even offsets from the anchor) stay on the grid.
    if (!enabled || fault || active.mode != TIMED_TARGET || end - phaseAnchorAtUs > FEEDBACK_PHASE_HOLD_US)
      phaseLocked = false;
    uint32_t wake = deadline;
    if (phaseLocked && FEEDBACK_EARLY_US) {
      const uint32_t offset = (deadline - phaseAnchorGrid + CONTROL_US / 2) / CONTROL_US;
      if (offset & 1) wake = deadline - FEEDBACK_EARLY_US;
    }
    // Until the next full cycle: write each eligible queued target at its due time (goal
    // write only; the full cycle keeps all safety checks, feedback reads and fault handling).  Only while
    // already enabled in timed-target mode without fault; arming, maintenance and disarm use the full cycle.
    for (;;) {
      const uint32_t now = micros();
      int32_t wait = static_cast<int32_t>(wake - now);
      if (wait <= 0) break;
      if (enabled) {
        const uint32_t untilExpiry = feedbackGuard.untilExpiry(now);
        if (!untilExpiry) break;
        if (untilExpiry < static_cast<uint32_t>(wait)) wait = untilExpiry;
      }
      if (enabled && !fault && active.mode == TIMED_TARGET && atomic_get(&bridgeReady)) {
        CommandPacket due;
        int32_t untilNext;
        if (takeDueTarget(now, due, untilNext, &activeReceived)) {
          const uint32_t goalStarted = micros();
          const bool goalOk = bus.goals(due.targets, nullptr, true);
          captureLatency(goalOk ? LAT_GOAL : LAT_GOAL_FAILED, due, activeReceived, micros(), goalStarted);
          // Defensive only: receiveCommand rejects non-finite targets, the sole goals() failure.  If it
          // ever failed, this target is already dequeued and the full cycle rewrites the previous goal
          // without latching a fault.
          if (!goalOk) { goalWritten = false; break; }
          active = due;
          goalWritten = true;
          lastGoalSequence = due.sequence;
          memcpy(appliedTargets, due.targets, sizeof(appliedTargets));
          anchorPhase(due);
          // Periodic full write right after the latency-critical position write: the bus is idle until the
          // next cycle, so the refresh never delays a policy command or a feedback read.
          if (micros() - lastFullGoalUs >= GOAL_REFRESH_US && bus.goals(due.targets)) lastFullGoalUs = micros();
          continue;
        }
        if (untilNext < wait) wait = untilNext;
      }
      if (wait > 0) k_sem_take(&commandReady, K_USEC(wait));   // a new command, a due time or the next cycle
    }
  }
}

// State timestamps renew the host control lease: send the latest state before IMU/log traffic.
static void reportState(uint32_t& lastState, bool& policyCycle) {
  StatePacket state;
  k_mutex_lock(&stateMutex, K_FOREVER);
  state = snapshot;
  policyCycle = snapshotPolicyCycle;
  k_mutex_unlock(&stateMutex);
  if (state.sequence == lastState) return;
  MsgPack::bin_t<uint8_t> bytes;
  bytes.resize(sizeof(state));
  memcpy(bytes.data(), &state, sizeof(state));
  if (Bridge.tryNotify("mozi_state", bytes)) lastState = state.sequence;
  else atomic_inc(&drops);
}

// tryNotify comes from the paired Bridge/RPClite preparation, not upstream
// notify (which returns void). A successful send is not a host acknowledgement.
// Publish snapshots outside real-time locks; coalesce samples under backpressure.
static void reportTask(void*, void*, void*) {
  uint32_t lastState = 0;
  uint32_t lastDiagnosticUs = 0, lastTraceUs = 0;
  uint32_t lastDiagFaultCount = 0, lastDiagRejectedCount = 0;
  uint32_t lastTelemetryVersion = 0;
  bool servoDiagPending = false;
  for (;;) {
    k_sem_take(&reportReady, K_FOREVER);
    if (!atomic_get(&bridgeReady)) continue;
    bool policyCycle = false;
    reportState(lastState, policyCycle);
    // The IMU sample rides on every state packet (imuUs, acceleration, gyro): no separate mozi_imu message.
    ReplyPacket result;
    bool pending;
    k_mutex_lock(&serviceMutex, K_FOREVER);
    pending = replyPending;
    result = reply;
    k_mutex_unlock(&serviceMutex);
    if (pending) {
      MsgPack::bin_t<uint8_t> response;
      response.resize(sizeof(result));
      memcpy(response.data(), &result, sizeof(result));
      if (Bridge.tryNotify("mozi_reply", response)) {
        k_mutex_lock(&serviceMutex, K_FOREVER);
        if (reply.sequence == result.sequence) replyPending = false;
        k_mutex_unlock(&serviceMutex);
      } else atomic_inc(&drops);
    }
    // Keep the line idle right behind a policy state; trace, latency, diagnostics and telemetry follow the next one.
    if (policyCycle) continue;
    TracePacket trace;
    bool traceAvailable;
    k_mutex_lock(&stateMutex, K_FOREVER);
    traceAvailable = tracePending;
    trace = traceSnapshot;
    k_mutex_unlock(&stateMutex);
    if (traceAvailable && micros() - lastTraceUs >= TRACE_RETRY_US) {
      lastTraceUs = micros();
      MsgPack::bin_t<uint8_t> payload;
      payload.resize(sizeof(trace));
      memcpy(payload.data(), &trace, sizeof(trace));
      if (Bridge.tryNotify("mozi_trace", payload)) {
        k_mutex_lock(&stateMutex, K_FOREVER);
        if (traceSnapshot.commandSequence == trace.commandSequence) tracePending = false;
        k_mutex_unlock(&stateMutex);
      }
    }
    reportLatency();
    // Existing feedback/replies take priority. Repeat latched evidence after recovery,
    // throttle routine polls while enabled, and split the two diagnostic packets across cycles.
    if (servoDiagPending) {
      servoDiagPending = false;
      ServoFeedbackDiagnostic servoDiagnostic;
      k_mutex_lock(&stateMutex, K_FOREVER);
      servoDiagnostic = servoDiagnosticSnapshot;
      k_mutex_unlock(&stateMutex);
      MsgPack::bin_t<uint8_t> servoPayload;
      servoPayload.resize(sizeof(servoDiagnostic));
      memcpy(servoPayload.data(), &servoDiagnostic, sizeof(servoDiagnostic));
      if (!Bridge.tryNotify("mozi_servo_diagnostic", servoPayload)) atomic_inc(&drops);
    } else {
      DiagnosticPacket diagnostic;
      TelemetryPacket telemetry;
      uint32_t currentTelVersion = 0;
      bool enabledNow = false;
      k_mutex_lock(&stateMutex, K_FOREVER);
      enabledNow = (snapshot.flags & ENABLED) != 0;
      diagnostic = diagnosticSnapshot;
      telemetry = telemetrySnapshot;
      currentTelVersion = telemetryVersion;
      k_mutex_unlock(&stateMutex);
      const uint32_t diagIntervalUs = enabledNow ? DIAGNOSTIC_REPORT_ENABLED_US : DIAGNOSTIC_REPORT_US;
      const uint32_t nowUs = micros();
      const bool diagChanged = diagnostic.faultCount != lastDiagFaultCount ||
                               diagnostic.rejectedCount != lastDiagRejectedCount;
      if (diagChanged || nowUs - lastDiagnosticUs >= diagIntervalUs) {
        lastDiagnosticUs = nowUs;
        lastDiagFaultCount = diagnostic.faultCount;
        lastDiagRejectedCount = diagnostic.rejectedCount;
        MsgPack::bin_t<uint8_t> payload;
        payload.resize(sizeof(diagnostic));
        memcpy(payload.data(), &diagnostic, sizeof(diagnostic));
        if (!Bridge.tryNotify("mozi_diagnostic", payload)) atomic_inc(&drops);
        servoDiagPending = true;
      } else if (currentTelVersion != lastTelemetryVersion &&
                 memcmp(telemetry.magic, TELEMETRY_MAGIC, MAGIC_BYTES) == 0) {
        MsgPack::bin_t<uint8_t> telPayload;
        telPayload.resize(sizeof(telemetry));
        memcpy(telPayload.data(), &telemetry, sizeof(telemetry));
        if (Bridge.tryNotify("mozi_telemetry", telPayload)) lastTelemetryVersion = currentTelVersion;
        else atomic_inc(&drops);
      }
    }
  }
}

// Reconnect with bounded backoff; clearing bridgeReady makes the MCU disarm.
// The two-argument begin and invalidate are required mozi library extensions.
static void bridgeTask(void*, void*, void*) {
  uint32_t backoff = BRIDGE_RETRY_MIN_MS;
  for (;;) {
    atomic_clear(&bridgeReady);
    atomic_inc(&bridgeReconnects);
    bool ready = Bridge.begin(BRIDGE_BAUD, true);
    if (ready) ready = Bridge.provide("mozi_command", receiveCommand) && Bridge.provide("mozi_service", receiveService) && Bridge.provide("mozi_trace_config", receiveTrace) && Bridge.provide("mozi_latency_config", receiveLatency) && Bridge.provide("mozi_live_gains", receiveLiveGains) && Bridge.provide("mozi_motor_signs", receiveMotorSigns);
    if (ready) {
      atomic_set(&bridgeReady, 1);
      backoff = BRIDGE_RETRY_MIN_MS;
      for (;;) {
        k_msleep(BRIDGE_PROBE_MS);
        MsgPack::str_t version;
        if (!Bridge.getRouterVersion(version)) break;
      }
    }
    atomic_clear(&bridgeReady);
    Bridge.invalidate();
    k_msleep(backoff);
    backoff = backoff < BRIDGE_RETRY_MAX_MS ? backoff * RETRY_MULTIPLIER : BRIDGE_RETRY_MAX_MS;
  }
}

// Initialize locks before tasks; enable UART FIFO before Bridge traffic starts.
void setup() {
  k_mutex_init(&commandMutex);
  k_mutex_init(&imuMutex);
  k_mutex_init(&stateMutex);
  k_mutex_init(&serviceMutex);
  k_sem_init(&reportReady, 0, 1);
  k_sem_init(&commandReady, 0, 1);
  k_thread_create(&controlThread, controlStack, K_THREAD_STACK_SIZEOF(controlStack), controlTask,
                  nullptr, nullptr, nullptr, CONTROL_PRIORITY, 0, K_NO_WAIT);
  k_thread_create(&imuThread, imuStack, K_THREAD_STACK_SIZEOF(imuStack), imuTask,
                  nullptr, nullptr, nullptr, IMU_PRIORITY, 0, K_NO_WAIT);
  ARDUINO_ROUTER_SERIAL.begin(BRIDGE_BAUD);
  enableUartFifo(reinterpret_cast<USART_TypeDef*>(DT_REG_ADDR(ARDUINO_ROUTER_PHANDLE)));
  k_thread_create(&bridgeThread, bridgeStack, K_THREAD_STACK_SIZEOF(bridgeStack), bridgeTask,
                  nullptr, nullptr, nullptr, BRIDGE_PRIORITY, 0, K_NO_WAIT);
  k_thread_create(&reportThread, reportStack, K_THREAD_STACK_SIZEOF(reportStack), reportTask,
                  nullptr, nullptr, nullptr, REPORT_PRIORITY, 0, K_NO_WAIT);
  asm volatile("nop" ::: "memory");
}

// Work is performed by the Zephyr tasks; the Arduino loop only yields the CPU.
void loop() { delay(IDLE_SLEEP_MS); }
