#pragma once
#include "Arduino.h"
#include <string>
#ifdef MOZI_REAL_BRIDGE_TEST
#include <bridge.h>
inline BridgeClass Bridge(RouterSerial);
#else
// This mock models the prepared mozi extension, NOT the stock Arduino API.
// Actual upstream header compatibility is tested separately.
namespace MsgPack {
template<class Type> using bin_t = std::vector<Type>;
using str_t = std::string;
}
struct MockBridge {
  bool sendOk = true;
  std::vector<std::vector<uint8_t>> sent;
  bool begin(unsigned, bool) { return true; }
  template<class Callback> bool provide(const char*, Callback) { return true; }
  template<class Payload> bool tryNotify(const char*, Payload& payload) {
    if (sendOk) sent.emplace_back(payload.begin(), payload.end());
    return sendOk;
  }
  bool getRouterVersion(std::string&) { return true; }
  void invalidate() {}
};
inline MockBridge Bridge;
#endif
#define ARDUINO_ROUTER_SERIAL RouterSerial
#define ARDUINO_ROUTER_PHANDLE 0
#define DT_REG_ADDR(value) 0
#define DT_PATH(value) 0
#define DT_PHANDLE_BY_IDX(node, property, index) 0
