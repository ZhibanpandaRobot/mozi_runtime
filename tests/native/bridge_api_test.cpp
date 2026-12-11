#include <cassert>
#include "Arduino_RouterBridge.h"
#include "protocol.h"

// Use actual prepared Bridge/RPClite/MsgPack code; only OS/UART are fake.
// No Router responds: retries must time out without creating more workers.
int main() {
  MsgPack::bin_t<uint8_t> payload(sizeof(StatePacket), 0);
  assert(!Bridge.tryNotify("mozi_state", payload));
  assert(!Bridge.begin(BRIDGE_BAUD, true));
  assert(fakeThreadCreations == 1);
  assert(RpcDecoderManager::getInstance().getDecodersCount() == 1);
  Bridge.invalidate();
  assert(!Bridge.begin(BRIDGE_BAUD, true));
  assert(fakeThreadCreations == 1);
  assert(RpcDecoderManager::getInstance().getDecodersCount() == 1);
  assert(Bridge.tryNotify("mozi_state", payload));
  assert(RouterSerial.sent.size() > payload.size());
  assert(RouterSerial.sent.size() <= BRIDGE_RPC_BUFFER_SIZE);
  MsgPack::str_t version;
  assert(!Bridge.getRouterVersion(version));
}
