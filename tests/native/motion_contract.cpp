#include <iostream>
#include "feetech_bus.h"
#include "protocol.h"

// Consume the actual Python wire packet and return the actual servo sync-write bytes.
int main() {
  CommandPacket command = {};
  std::cin.read(reinterpret_cast<char*>(&command), sizeof(command));
  if (std::cin.gcount() != sizeof(command)) return 1;
  FeetechBus bus;
  if (!bus.goals(command.targets)) return 2;
  std::cout.write(reinterpret_cast<const char*>(Serial1.sent.data()), Serial1.sent.size());
}
