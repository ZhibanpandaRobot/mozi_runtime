#include <cassert>
#include "../../sketch/sketch.ino"

template<class T> static MsgPack::bin_t<uint8_t> bytes(const T& value) {
  MsgPack::bin_t<uint8_t> result(sizeof(value)); memcpy(result.data(), &value, sizeof(value)); return result;
}
int main() {
  LatencyConfig cfg = {{'M','Z','L','1'}, 71, 3000};
  receiveLatency(bytes(cfg));
  assert(latencyActive() && latencyToken == 71);
  CommandPacket cmd = {}; cmd.mode = POLICY; cmd.sequence = 9; cmd.sampleUs = micros();
  captureLatency(LAT_RECEIVED,cmd,10,11,9);
  assert(latencyCount == 1 && latencyRing[latencyHead].commandSequence == 9);
  // Backpressure retains ordered events, successful sends remove only that batch.
  fakeTime += LATENCY_REPORT_US; Bridge.sendOk = false; reportLatency();
  assert(latencyCount == 1);
  fakeTime += LATENCY_REPORT_US; Bridge.sendOk = true; reportLatency();
  assert(latencyCount == 0);
  LatencyHeader header = {}; memcpy(&header,Bridge.sent.back().data(),sizeof(header));
  assert(header.token == 71 && header.count == 1 && header.flags == 1);
  for (unsigned i=0; i<LATENCY_RING_SIZE+3; ++i) captureLatency(LAT_GOAL,cmd,10,12,11);
  assert(latencyCount == LATENCY_RING_SIZE && atomic_get(&latencyLost) == 3);
  // New sessions clear the diagnostic ring, never the control command or queue.
  command.sequence = 42; cfg.token = 72; receiveLatency(bytes(cfg));
  assert(!latencyCount && command.sequence == 42 && atomic_get(&latencyLost) == 0);
  cfg.token = 71; cfg.durationMs = 0; receiveLatency(bytes(cfg)); assert(latencyActive());
  cfg.token = 72; receiveLatency(bytes(cfg)); assert(!latencyActive());
  fakeTime += LATENCY_REPORT_US; reportLatency();
  memcpy(&header,Bridge.sent.back().data(),sizeof(header)); assert(header.flags == 2 && header.count == 0);
  cfg.durationMs = 3000; receiveLatency(bytes(cfg));
  // A late command has an explicit terminal reason; due commands coalesced in
  // the same tick are superseded, not mislabeled as late arrivals.
  targetQueueHead = 0; targetQueueCount = 3;
  const uint32_t t = micros();
  for (unsigned i=0;i<3;++i) { targetQueue[i] = cmd; targetQueue[i].sequence = 100+i; targetQueue[i].sampleUs=t; targetQueueAt[i]=t+10; }
  targetQueueAt[0] = t+POLICY_APPLY_DELAY_US+POLICY_LATE_TOLERANCE_US+1;
  CommandPacket chosen = {}; int32_t wait; uint32_t at;
  assert(takeDueTarget(t+POLICY_APPLY_DELAY_US+10000,chosen,wait,&at));
  assert(chosen.sequence == 102 && at == t+10 && targetQueueCount == 0);
  assert(latencyCount == 2 && latencyRing[latencyHead].code == LAT_LATE);
  assert(latencyRing[(latencyHead+1)%LATENCY_RING_SIZE].code == LAT_SUPERSEDED);
  // Rejections and queue cancellation are recorded without changing admission.
  atomic_set(&bridgeReady,1);
  cmd.sequence=1000; cmd.kp=GAIN_PROFILE_WALK; cmd.sampleUs=micros(); memcpy(cmd.magic,"MZC2",4);
  receiveCommand(bytes(cmd)); assert(targetQueueCount==1);
  receiveCommand(bytes(cmd)); assert(rejectionReasons==REJECT_SEQUENCE);
  cmd.sequence++; cmd.mode=DISARM; receiveCommand(bytes(cmd)); assert(targetQueueCount==0);
  bool reject=false,cancel=false;
  for (unsigned i=0;i<latencyCount;++i) { const auto& e=latencyRing[(latencyHead+i)%LATENCY_RING_SIZE]; reject|=e.code==LAT_REJECTED;cancel|=e.code==LAT_CANCELLED; }
  assert(reject && cancel);
  // Expiry reports a final acknowledgement even if the ring is empty.
  cfg.token=73;cfg.durationMs=1;receiveLatency(bytes(cfg));
  fakeTime+=LATENCY_REPORT_US;reportLatency();
  memcpy(&header,Bridge.sent.back().data(),sizeof(header));
  assert(header.token==73 && header.flags==2 && header.count==0);
}
