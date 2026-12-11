#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <vector>
struct MockWire {
  uint8_t device = 0;
  unsigned clock = 0;
  std::vector<uint8_t> sent;
  std::deque<uint8_t> incoming;
  std::function<int(uint8_t, const std::vector<uint8_t>&)> transmit;
  std::function<std::vector<uint8_t>(uint8_t, uint8_t)> request;
  void begin() {}
  void setClock(unsigned value) { clock = value; }
  void beginTransmission(uint8_t value) { device = value; sent.clear(); }
  void write(uint8_t value) { sent.push_back(value); }
  int endTransmission(bool = true) { return transmit ? transmit(device, sent) : 0; }
  uint8_t requestFrom(uint8_t value, uint8_t size) {
    const auto data = request ? request(value, size) : std::vector<uint8_t>(size, 0);
    incoming.assign(data.begin(), data.end());
    return static_cast<uint8_t>(incoming.size());
  }
  int read() {
    if (incoming.empty()) return -1;
    const uint8_t value = incoming.front();
    incoming.pop_front();
    return value;
  }
};
inline MockWire Wire;
