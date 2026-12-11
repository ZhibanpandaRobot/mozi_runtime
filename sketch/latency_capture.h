#pragma once

// Producers only copy one small struct with interrupts masked (a few microseconds; the report task copies at
// most LATENCY_BATCH_MAX events the same way), so no event is lost to lock contention.  Bridge I/O is report-task
// only. No allocation, blocking locks, serialization or retries in control paths.
// A try-lock mutex lost ~1.5% of events once batches went out right after the
// between-state, ~1 ms before the command arrives.
#include <zephyr/irq.h>
static atomic_t latencyDeadlineMs = ATOMIC_INIT(0), latencyLost = ATOMIC_INIT(0);
static atomic_t latencySequence = ATOMIC_INIT(0);
static LatencyEvent latencyRing[LATENCY_RING_SIZE];
static unsigned latencyHead = 0, latencyCount = 0;
static uint32_t latencyToken = 0, latencyLastReport = 0;
static bool latencyStatusPending = false;
static bool latencyWasActive = false;

static bool latencyActive() {
  const uint32_t until = atomic_get(&latencyDeadlineMs);
  return until && static_cast<int32_t>(until - millis()) > 0;
}

static void captureLatency(uint32_t code, const CommandPacket& cmd, uint32_t received,
                           uint32_t at, uint32_t aux = 0, uint32_t depth = 0, uint32_t detail = 0) {
  if (!latencyActive()) return;
  const unsigned key = irq_lock();
  if (!latencyActive()) { irq_unlock(key); return; }
  atomic_inc(&latencySequence);
  const uint32_t sequence = atomic_get(&latencySequence);
  if (latencyCount == LATENCY_RING_SIZE) atomic_inc(&latencyLost);
  else {
    latencyRing[(latencyHead + latencyCount++) % LATENCY_RING_SIZE] = {
      sequence, cmd.sequence, cmd.sampleUs, received, cmd.sampleUs + TIMED_TARGET_APPLY_DELAY_US,
      at, aux, code, depth, detail
    };
  }
  irq_unlock(key);
}

static void receiveLatency(MsgPack::bin_t<uint8_t> bytes) {
  LatencyConfig cfg = {};
  if (bytes.size() != sizeof(cfg)) return;
  memcpy(&cfg, bytes.data(), sizeof(cfg));
  if (memcmp(cfg.magic, LATENCY_MAGIC, MAGIC_BYTES) || !cfg.token || cfg.durationMs > LATENCY_MAX_MS) return;
  // Configuration runs on the Bridge thread.
  const unsigned key = irq_lock();
  // A stop for a previous session cannot disable a new recording. Keep pending
  // events on stop/expiry so the report task can drain and acknowledge them.
  if (!cfg.durationMs) {
    if (cfg.token == latencyToken) { atomic_set(&latencyDeadlineMs, 0); latencyStatusPending = true; }
  } else {
    atomic_set(&latencyDeadlineMs, 0);
    latencyHead = latencyCount = 0;
    latencyToken = cfg.token;
    atomic_set(&latencyLost, 0); atomic_set(&latencySequence, 0);
    latencyStatusPending = true; latencyWasActive = true;
    atomic_set(&latencyDeadlineMs, millis() + cfg.durationMs);
  }
  irq_unlock(key);
}

static void reportLatency() {
  if (micros() - latencyLastReport < LATENCY_REPORT_US) return;
  LatencyHeader header = {};
  LatencyEvent events[LATENCY_BATCH_MAX];
  unsigned key = irq_lock();
  if (latencyWasActive && !latencyActive()) {
    latencyStatusPending = true; latencyWasActive = false; atomic_set(&latencyDeadlineMs, 0);
  }
  if (!latencyToken || (!latencyCount && !latencyStatusPending)) { irq_unlock(key); return; }
  memcpy(header.magic, LATENCY_MAGIC, MAGIC_BYTES);
  header.token = latencyToken; header.count = latencyCount < LATENCY_BATCH_MAX ? latencyCount : LATENCY_BATCH_MAX;
  header.dropped = atomic_get(&latencyLost); header.emittedUs = micros(); header.flags = latencyActive() ? LATENCY_FLAG_ACTIVE : 0;
  if (!(header.flags & LATENCY_FLAG_ACTIVE) && header.count == latencyCount) header.flags |= LATENCY_FLAG_DRAINED; // stopped and final batch
  for (unsigned i = 0; i < header.count; ++i) events[i] = latencyRing[(latencyHead + i) % LATENCY_RING_SIZE];
  irq_unlock(key);
  latencyLastReport = micros();
  MsgPack::bin_t<uint8_t> bytes(sizeof(header) + header.count * sizeof(LatencyEvent));
  memcpy(bytes.data(), &header, sizeof(header));
  if (header.count) memcpy(bytes.data() + sizeof(header), events, header.count * sizeof(LatencyEvent));
  if (!Bridge.tryNotify("mozi_latency", bytes)) return;
  key = irq_lock(); // a retry after a new session or a concurrent change may duplicate; event_sequence deduplicates
  if (latencyToken == header.token && (!header.count ||
      (latencyCount && latencyRing[latencyHead].eventSequence == events[0].eventSequence))) {
    latencyHead = (latencyHead + header.count) % LATENCY_RING_SIZE;
    latencyCount -= header.count;
    latencyStatusPending = false;
  }
  irq_unlock(key);
}
