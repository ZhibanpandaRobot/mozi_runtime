#pragma once
#include <cstdint>
#include <deque>
#include <vector>
#include <cstring>
#include <functional>
#define HIGH 1
#define LOW 0
#define OUTPUT 1
inline uint32_t fakeTime = 0;
inline uint32_t micros() { return ++fakeTime; }
inline void delay(unsigned duration) { fakeTime += duration * 1000; }
inline void delayMicroseconds(unsigned duration) { fakeTime += duration; }
inline void pinMode(int, int) {}
inline void digitalWrite(int, int) {}
struct MockSerial {
  std::vector<uint8_t> sent;
  std::deque<uint8_t> incoming;
  std::vector<std::vector<uint8_t>> packets;
  std::function<void(const std::vector<uint8_t>&)> respond;
  // Bytes that reach the receiver only at a fake time, like a servo's delayed status frame.
  std::deque<std::pair<uint32_t, uint8_t>> later;
  void begin(unsigned) {}
  int available() {
    while (!later.empty() && static_cast<int32_t>(fakeTime - later.front().first) >= 0) {
      incoming.push_back(later.front().second);
      later.pop_front();
    }
    return incoming.size();
  }
  int read() { auto value = incoming.front(); incoming.pop_front(); return value; }
  void write(const uint8_t* bytes, unsigned size) {
    sent.assign(bytes, bytes + size);
    packets.push_back(sent);
    if (respond) respond(sent);
  }
  void flush() {}
#ifdef MOZI_REAL_BRIDGE_TEST
  explicit operator bool() const { return true; }
  void setTimeout(unsigned) {}
  size_t readBytes(uint8_t* buffer, size_t size) {
    size_t count = 0;
    while (count < size && !incoming.empty()) buffer[count++] = read();
    return count;
  }
#endif
};
inline MockSerial Serial1, RouterSerial;
#ifdef MOZI_REAL_BRIDGE_TEST
using Stream = MockSerial;
using HardwareSerial = MockSerial;
#endif

inline uint32_t millis() { return micros() / 1000; }
