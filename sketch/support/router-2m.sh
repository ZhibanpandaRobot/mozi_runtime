#!/bin/bash
set -euo pipefail
# Back up the active unit before changing only its serial rate, not board hooks.
target=/etc/systemd/system/arduino-router.service.d/90-mozi-baud.conf
if [ -n "${SUDO_USER:-}" ]; then
  user_home=$(getent passwd "$SUDO_USER" | cut -d: -f6)
else
  user_home="$HOME"
fi
backup_dir="${user_home:-/tmp}/mozi-backup"
mkdir -p "$backup_dir" /etc/systemd/system/arduino-router.service.d
if [ -f "$target" ]; then
  cp -p "$target" "$backup_dir/router-override-$(date +%Y%m%d-%H%M%S).conf"
fi
systemctl cat arduino-router > "$backup_dir/router-before-$(date +%Y%m%d-%H%M%S).txt"
python3 - "$target" <<'EOF'
import pathlib
import re
import subprocess
import sys

# Must match BRIDGE_BAUD in sketch/mozi_config.h; this is not the servo UART.
BRIDGE_BAUD = 2_000_000

unit = subprocess.check_output(["systemctl", "cat", "arduino-router"], text=True)
commands = []
section = ""
for line in unit.splitlines():
    line = line.strip()
    if line.startswith("["):
        section = line
    if section != "[Service]" or not line.startswith("ExecStart="):
        continue
    command = line.split("=", 1)[1].strip()
    if not command:
        commands.clear()
    else:
        commands.append(command)
if len(commands) != 1 or commands[0].endswith("\\") or not commands[0].startswith("/usr/bin/arduino-router "):
    raise SystemExit("Unrecognized router unit; refusing to replace board-specific boot hooks")
command, count = re.subn(r"--serial-baudrate(?:=|\s+)\d+(?=\s|$)", f"--serial-baudrate {BRIDGE_BAUD}", commands[0])
if count != 1:
    raise SystemExit("Expected one explicit serial baud rate; inspect the router unit manually")
pathlib.Path(sys.argv[1]).write_text("[Service]\nExecStart=\nExecStart=" + command + "\n")
EOF
systemctl daemon-reload
systemctl restart arduino-router
systemctl show arduino-router -p ExecStart
