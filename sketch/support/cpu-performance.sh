#!/bin/bash
set -euo pipefail
# Pin the UNO Q Linux CPU clock at its maximum (cpufreq "performance" governor) at every boot.
# All four cores share one cpufreq policy; under the default schedutil governor they drop to ~614 MHz
# between 50 Hz policy ticks, which made every host stage of the control chain ~1.7x slower
# (p50 10.4 -> 12.7 ms with single-thread inference).  Required by
# DEFAULT_INFERENCE_THREADS = "1" in python/main.py.
#   install:   sudo bash sketch/support/cpu-performance.sh
#   uninstall: sudo bash sketch/support/cpu-performance.sh --uninstall   (restores the saved governor)
unit=mozi-cpu-performance.service
target=/etc/systemd/system/$unit
if [ -n "${SUDO_USER:-}" ]; then
  user_home=$(getent passwd "$SUDO_USER" | cut -d: -f6)
else
  user_home="$HOME"
fi
backup_dir="${user_home:-/tmp}/mozi-backup"
saved="$backup_dir/cpufreq-governor-before.txt"
policies=(/sys/devices/system/cpu/cpufreq/policy*)
[ -e "${policies[0]}/scaling_governor" ] || { echo "No cpufreq policies found; nothing to do" >&2; exit 1; }

if [ "${1:-}" = "--uninstall" ]; then
  systemctl disable --now "$unit" 2>/dev/null || true
  rm -f "$target"
  systemctl daemon-reload
  governor=$(cat "$saved" 2>/dev/null || echo schedutil)
  for policy in "${policies[@]}"; do echo "$governor" > "$policy/scaling_governor"; done
  echo "Removed $unit; governor restored to $governor"
  exit 0
fi

grep -qw performance "${policies[0]}/scaling_available_governors" || {
  echo "performance governor not available" >&2; exit 1; }
mkdir -p "$backup_dir"
# Keep the first observed governor; a re-run must not record "performance" as the original.
[ -f "$saved" ] || cat "${policies[0]}/scaling_governor" > "$saved"
cat > "$target" <<'EOF'
[Unit]
Description=mozi: pin cpufreq governor to performance (low-latency control chain)
After=sysinit.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/sh -c 'for p in /sys/devices/system/cpu/cpufreq/policy*; do echo performance > "$p/scaling_governor"; done'

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now "$unit"
for policy in "${policies[@]}"; do
  echo "$(basename "$policy"): $(cat "$policy/scaling_governor") $(cat "$policy/scaling_cur_freq") kHz"
done
