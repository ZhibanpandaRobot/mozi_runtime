#include <iostream>
#include "protocol.h"
#include "diagnostic.h"

int main() {
  for (auto id : MOTOR_IDS) std::cout << unsigned(id) << ' ';
  std::cout << '\n';
  for (auto sign : MOTOR_SIGNS) std::cout << sign << ' ';
  std::cout << '\n';
  std::cout << HOST_STALE_US << ' ' << IMU_STALE_US << ' ' << SERVICE_STALE_US << '\n';
  std::cout << GAIN_PROFILE_DEFAULT << ' ' << GAIN_PROFILE_WALK << '\n';
  std::cout << sizeof(CommandPacket) << ' ' << sizeof(StatePacket) << ' '
            << sizeof(ServicePacket) << ' ' << sizeof(ReplyPacket) << ' ' << sizeof(ImuPacket) << '\n';
  DiagnosticPacket diagnostic = {};
  memcpy(diagnostic.magic, DIAGNOSTIC_MAGIC, MAGIC_BYTES);
  latchFault(diagnostic, DIAG_BRIDGE_LOST | DIAG_HOST_WATCHDOG | DIAG_IMU_STALE |
             DIAG_PREFLIGHT | DIAG_ARM_CANCELLED | DIAG_JOINTS_MISSING | DIAG_INVALID_GOAL | DIAG_JOINT_RANGE | DIAG_MOTOR_SIGNS,
             123, 456, ALL_MASK, 789, 987);
  diagnostic.rejectedCount = 9;
  diagnostic.rejectedSequence = 654;
  diagnostic.rejectionReasons = REJECT_PACKET | REJECT_SEQUENCE | REJECT_BRIDGE | REJECT_SAMPLE_AGE;
  diagnostic.commissionIndex = MOTOR_COUNT;
  diagnostic.bridgeReconnects = 2;
  const auto* data = reinterpret_cast<const unsigned char*>(&diagnostic);
  for (unsigned index = 0; index < sizeof(diagnostic); ++index) std::cout << unsigned(data[index]) << ' ';
  std::cout << '\n';
  std::cout << SERVO_CENTER_POS << ' ' << SERVO_POSITION_MAX << ' ' << SERVO_POSITION_STEPS << '\n';
  std::cout << unsigned(SERVO_LIVE_KP) << '\n';
  for (auto center : SERVO_CENTERS) std::cout << center << ' ';
  std::cout << '\n';
  std::cout << unsigned(QMI_LPF_CONFIG) << '\n';
  std::cout << POLICY_APPLY_DELAY_US << '\n';
  std::cout << DEFAULT_NEGATIVE_SIGN_MASK << ' ' << SIGN_LOCKED_MASK << ' ' << sizeof(TelemetryPacket) << ' '
            << sizeof(MotorSignsPacket) << '\n';
  std::cout << sizeof(LatencyConfig) << ' ' << sizeof(LatencyHeader) << ' ' << sizeof(LatencyEvent)
            << ' ' << LATENCY_BATCH_MAX << ' ' << LATENCY_MAX_MS << '\n';
}
