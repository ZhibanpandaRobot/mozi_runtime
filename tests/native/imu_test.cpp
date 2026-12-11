#include <cassert>
#include <cmath>
#include <map>
#include <iostream>
#include "qmi8658.h"

// Independent register/scale fixtures: changing driver constants must not change expectations.
struct SensorFixture {
  uint8_t address = 0x6A, reg = 0, identity = 0x05, resetResult = 0x80;
  int failRegister = -1, corruptRegister = -1;
  bool shortRead = false;
  std::map<uint8_t, uint8_t> registers;
  std::vector<std::vector<uint8_t>> writes;
  std::vector<uint8_t> sample = {0x00, 0x40, 0x00, 0xE0, 0x00, 0x80,
                                0x80, 0x16, 0xC0, 0xF4, 0x00, 0x80};

  SensorFixture() {
    Wire = MockWire{};
    Wire.transmit = [this](uint8_t device, const std::vector<uint8_t>& data) {
      assert(!data.empty());
      if (device != address || data[0] == failRegister) return 1;
      reg = data[0];
      if (data.size() == 2) {
        registers[reg] = data[1];
        writes.push_back(data);
      }
      return 0;
    };
    Wire.request = [this](uint8_t device, uint8_t size) {
      assert(device == address);
      std::vector<uint8_t> data;
      for (unsigned index = 0; index < size; ++index) {
        const uint8_t current = reg + index;
        uint8_t value = registers[current];
        if (current == 0x00) value = identity;
        if (current == 0x4D) value = resetResult;
        if (reg == 0x35) value = sample[index];
        if (current == corruptRegister) value ^= 1;
        data.push_back(value);
      }
      if (shortRead) data.pop_back();
      return data;
    };
  }
};

static void checkInitializationAndUnits(uint8_t address) {
  SensorFixture fixture;
  fixture.address = address;
  Qmi8658 sensor;
  ImuSample output;
  assert(!sensor.sample(output) && !output.valid);
  assert(sensor.begin());
  assert(Wire.clock == 400000);
  const std::vector<std::vector<uint8_t>> expected = {
    {0x60, 0xB0}, {0x08, 0x00}, {0x02, 0x40}, {0x03, 0x04},
    {0x04, 0x64}, {0x06, QMI_LPF_CONFIG}, {0x08, 0x03}
  };
  assert(fixture.writes == expected);
  assert(sensor.sample(output) && output.valid);
  // Chip-axis magnitudes of the fixture sample, before the policy-axis sign (QMI_TO_POLICY_SIGN) is applied.
  const float acceleration[] = {1.0f, -0.5f, -2.0f};
  const float gyro[] = {3.141592653589793f, -1.570796326794897f, -17.87217154042193f};
  for (unsigned axis = 0; axis < 3; ++axis) {
    assert(std::abs(output.acceleration[axis] - QMI_TO_POLICY_SIGN[axis] * acceleration[axis]) < 1e-6f);
    assert(std::abs(output.gyro[axis] - QMI_TO_POLICY_SIGN[axis] * gyro[axis]) < 2e-6f);
  }
  const auto stamp = output.timestamp;
  fixture.shortRead = true;
  assert(!sensor.sample(output) && !output.valid && output.timestamp == stamp);
  assert(output.acceleration[0] == QMI_TO_POLICY_SIGN[0] * acceleration[0]);
  fixture.shortRead = false;
  fixture.failRegister = 0x35;
  assert(!sensor.sample(output) && !output.valid && output.timestamp == stamp);
  fixture.failRegister = -1;
  assert(sensor.sample(output) && output.valid && output.timestamp > stamp);
  // Failed reinitialization cannot leave a previously ready sensor enabled.
  fixture.identity = 0;
  assert(!sensor.begin());
  assert(!sensor.sample(output) && !output.valid);
}

int main() {
  checkInitializationAndUnits(0x6A);
  checkInitializationAndUnits(0x6B);
  // Six-face fixtures encode +/-1 g independently of the driver's constants.
  for (unsigned faceAxis = 0; faceAxis < 3; ++faceAxis) {
    for (uint8_t highByte : {0x40, 0xC0}) {
      SensorFixture fixture;
      fixture.sample.assign(12, 0);
      fixture.sample[faceAxis * 2 + 1] = highByte;
      Qmi8658 sensor;
      ImuSample output;
      assert(sensor.begin() && sensor.sample(output));
      float squaredNorm = 0;
      // Expected policy-axis sign per face follows the configured mapping (sketch/mozi_config.h QMI_TO_POLICY_SIGN).
      const float expectedSigns[] = {float(QMI_TO_POLICY_SIGN[0]), float(QMI_TO_POLICY_SIGN[1]), float(QMI_TO_POLICY_SIGN[2])};
      for (unsigned axis = 0; axis < 3; ++axis) {
        const float expected = axis == faceAxis ? expectedSigns[axis] * (highByte == 0x40 ? 1.0f : -1.0f) : 0.0f;
        assert(output.acceleration[axis] == expected);
        assert(output.gyro[axis] == 0.0f);
        squaredNorm += output.acceleration[axis] * output.acceleration[axis];
      }
      assert(squaredNorm == 1.0f);
      // Feed actual driver output into the Python wire/fusion regression test.
      std::cout << output.acceleration[0] << ' ' << output.acceleration[1] << ' '
                << output.acceleration[2] << '\n';
    }
  }
  for (int reg : {0x60, 0x4D, 0x08, 0x02, 0x03, 0x04, 0x06}) {
    SensorFixture fixture;
    fixture.failRegister = reg;
    Qmi8658 sensor;
    assert(!sensor.begin());
    ImuSample output;
    assert(!sensor.sample(output) && !output.valid);
  }
  for (int reg : {0x02, 0x03, 0x04, 0x06, 0x08}) {
    SensorFixture fixture;
    fixture.corruptRegister = reg;
    Qmi8658 sensor;
    assert(!sensor.begin());
  }
  SensorFixture fixture;
  fixture.resetResult = 0;
  Qmi8658 sensor;
  assert(!sensor.begin());
  fixture.resetResult = 0x80;
  fixture.shortRead = true;
  assert(!sensor.begin());
}
