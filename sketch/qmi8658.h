#pragma once
#include <Arduino.h>
#include <Wire.h>
#include "mozi_config.h"

struct ImuSample {
  uint32_t timestamp = 0;
  bool valid = false;
  // Policy sensor frame, not body frame: acceleration in g, angular rate in rad/s.
  float acceleration[SPATIAL_AXES] = {}, gyro[SPATIAL_AXES] = {};
};

// Single-owner I2C driver. Initialization/retries run only in the IMU thread.
class Qmi8658 {
 public:
  static constexpr uint8_t I2C_ADDRESSES[] = {0x6A, 0x6B};
  static constexpr uint8_t WHO_AM_I = 0x00, CHIP_ID = 0x05;
  static constexpr uint8_t CTRL1 = 0x02, CTRL2 = 0x03, CTRL3 = 0x04;
  static constexpr uint8_t CTRL5 = 0x06, CTRL7 = 0x08;
  static constexpr uint8_t ACC_X_LOW = 0x35;
  static constexpr uint8_t RESET = 0x60, RESET_COMMAND = 0xB0;
  static constexpr uint8_t RESET_RESULT = 0x4D, RESET_OK = 0x80;
  static constexpr uint8_t AUTO_INCREMENT = 0x40;
  static constexpr uint8_t ACC_PROFILE = 0x04;   // +/-2 g, ODR code 4.
  static constexpr uint8_t GYRO_PROFILE = 0x64;  // +/-1024 degrees/s, ODR code 4.
  static constexpr uint8_t LPF_CONFIG = QMI_LPF_CONFIG;  // CTRL5, see mozi_config.h
  static constexpr uint8_t SENSORS_DISABLED = 0x00, SENSORS_ENABLED = 0x03;
  static constexpr uint32_t I2C_CLOCK_HZ = 400000;
  static constexpr unsigned POWER_SETTLE_MS = 20, PROBE_SETTLE_MS = 10;
  static constexpr unsigned RESET_SETTLE_MS = 20, SENSOR_SETTLE_MS = 250;
  static constexpr unsigned VECTOR_BYTES = SPATIAL_AXES * WORD_BYTES;
  static constexpr uint8_t SAMPLE_BYTES = 2 * VECTOR_BYTES;
  static constexpr uint8_t CONFIG_BYTES = CTRL7 - CTRL1 + 1;
  static constexpr float ACC_COUNTS_PER_G = 16384.0f;
  static constexpr float GYRO_COUNTS_PER_DEGREE_S = 32.0f;
  static constexpr float DEGREES_PER_HALF_TURN = 180.0f;

  // Reset even after MCU-only restart; admit samples only after configuration readback.
  bool begin() {
    ready = false;
    address = 0;
    Wire.begin();
    Wire.setClock(I2C_CLOCK_HZ);
    delay(POWER_SETTLE_MS);
    for (uint8_t candidate : I2C_ADDRESSES) {
      address = candidate;
      uint8_t identity = 0;
      if (read(WHO_AM_I, &identity, 1) && identity == CHIP_ID) break;
      address = 0;
    }
    if (!address) return false;
    delay(PROBE_SETTLE_MS);
    if (!write(RESET, RESET_COMMAND)) return false;
    delay(RESET_SETTLE_MS);
    uint8_t resetResult = 0;
    if (!read(RESET_RESULT, &resetResult, 1) || resetResult != RESET_OK) return false;
    if (!write(CTRL7, SENSORS_DISABLED) || !write(CTRL1, AUTO_INCREMENT) ||
        !write(CTRL2, ACC_PROFILE) || !write(CTRL3, GYRO_PROFILE) ||
        !write(CTRL5, LPF_CONFIG) || !write(CTRL7, SENSORS_ENABLED)) return false;
    delay(SENSOR_SETTLE_MS);
    uint8_t config[CONFIG_BYTES];
    if (!read(CTRL1, config, CONFIG_BYTES) || config[CTRL1 - CTRL1] != AUTO_INCREMENT ||
        config[CTRL2 - CTRL1] != ACC_PROFILE || config[CTRL3 - CTRL1] != GYRO_PROFILE ||
        config[CTRL5 - CTRL1] != LPF_CONFIG || config[CTRL7 - CTRL1] != SENSORS_ENABLED) return false;
    ready = true;
    return true;
  }

  // Burst-read all six axes. No fresh timestamp or partial vector on I2C failure.
  // Timestamp means host read completion, not a sensor data-ready/FIFO timestamp.
  bool sample(ImuSample& output) {
    output.valid = false;
    uint8_t data[SAMPLE_BYTES];
    if (!ready || !read(ACC_X_LOW, data, SAMPLE_BYTES)) return false;
    for (unsigned axis = 0; axis < SPATIAL_AXES; ++axis) {
      const unsigned offset = QMI_TO_POLICY_AXIS[axis] * WORD_BYTES;
      // Scale before negation so -32768 cannot overflow an int16_t intermediate.
      output.acceleration[axis] = QMI_TO_POLICY_SIGN[axis] *
          (signedWord(data + offset) / ACC_COUNTS_PER_G);
      output.gyro[axis] = QMI_TO_POLICY_SIGN[axis] *
          (signedWord(data + VECTOR_BYTES + offset) / GYRO_COUNTS_PER_DEGREE_S) * PI_VALUE / DEGREES_PER_HALF_TURN;
    }
    output.timestamp = micros();
    output.valid = true;
    return true;
  }

 private:
  uint8_t address = 0;
  bool ready = false;

  // Decode the sensor's little-endian signed 16-bit sample.
  static int16_t signedWord(const uint8_t* data) {
    return static_cast<int16_t>(uint16_t(data[0]) | (uint16_t(data[1]) << BYTE_BITS));
  }
  // Configuration writes and burst reads are confined to the IMU-owning task.
  bool write(uint8_t reg, uint8_t value) {
    Wire.beginTransmission(address);
    Wire.write(reg);
    Wire.write(value);
    return Wire.endTransmission() == 0;
  }
  bool read(uint8_t reg, uint8_t* data, uint8_t size) {
    Wire.beginTransmission(address);
    Wire.write(reg);
    if (Wire.endTransmission(false) != 0 || Wire.requestFrom(address, size) != size) return false;
    for (unsigned index = 0; index < size; ++index) {
      const int value = Wire.read();
      if (value < 0) return false;
      data[index] = static_cast<uint8_t>(value);
    }
    return true;
  }
};
