#!/bin/bash
set -euo pipefail
# Give the app's state -> command threads real-time priority.  The app container has no capabilities, so a host
# service does it: python/mozi/rt_threads.py names the threads (mozi-bridge-rx, mozi-bridge-cb, mozi-policy50,
# mozi-sender) and the service sets SCHED_FIFO on every thread with one of those names, rescanning every 5 s so
# app restarts are covered (Python takes ~30 s to start).  The slowest uplinks coincided with
# these threads being preempted (wake p90 0.91 vs 0.32 ms, inference preemption p90 0.92 vs 0.17 ms).
# SCHED_FIFO 30: above every SCHED_OTHER task, below arduino-router (40, sketch/support/router-rt.sh) so the
# relay they depend on is never delayed by them.  The kernel RT throttle (sched_rt_runtime_us, 95% by default)
# still leaves CPU time for normal tasks if a thread ever spins.
#   install:   sudo bash sketch/support/python-rt.sh
#   uninstall: sudo bash sketch/support/python-rt.sh --uninstall   (threads return to SCHED_OTHER)
service=/etc/systemd/system/mozi-python-rt.service
helper=/usr/local/sbin/mozi-python-rt
PYTHON_RT_PRIORITY=30
SCAN_PERIOD_S=5
NAMES='mozi-bridge-rx|mozi-bridge-cb|mozi-policy50|mozi-sender'

each_thread() {  # each_thread <command...>: run "<command> <tid>" for every named thread
  local comm name tid
  for comm in /proc/[0-9]*/task/[0-9]*/comm; do
    read -r name 2>/dev/null < "$comm" || continue
    [[ $name =~ ^($NAMES)$ ]] || continue
    tid=${comm%/comm}; "$@" "${tid##*/}"
  done
}

if [ "${1:-}" = "--uninstall" ]; then
  systemctl disable --now mozi-python-rt.service 2>/dev/null || true
  rm -f "$service" "$helper"
  systemctl daemon-reload
  each_thread chrt -o -p 0 || true
  echo "Removed $service"
else
  rt_runtime=$(cat /proc/sys/kernel/sched_rt_runtime_us)
  if [ "$rt_runtime" = "-1" ]; then
    echo "RT throttling is disabled (sched_rt_runtime_us = -1); refusing to add unthrottled RT threads" >&2
    exit 1
  fi
  cat > "$helper" <<EOF
#!/bin/bash
# Installed by mozi sketch/support/python-rt.sh: SCHED_FIFO $PYTHON_RT_PRIORITY for the named mozi app threads.
# Two-level scan (python processes first, then their threads): ~200 process names instead of every thread.
while :; do
  for pcomm in /proc/[0-9]*/comm; do
    read -r pname 2>/dev/null < "\$pcomm" || continue
    [[ \$pname == python* ]] || continue
    for comm in \${pcomm%/comm}/task/[0-9]*/comm; do
      read -r name 2>/dev/null < "\$comm" || continue
      [[ \$name =~ ^($NAMES)\$ ]] || continue
      task=\${comm%/comm}
      read -r stat 2>/dev/null < "\$task/stat" || continue
      fields=(\${stat##*) })   # after the ") " ending the name: stat field 40 rt_priority = index 37, 41 policy = 38
      [ "\${fields[38]:-}" = 1 ] && [ "\${fields[37]:-}" = $PYTHON_RT_PRIORITY ] && continue
      chrt -f -p $PYTHON_RT_PRIORITY "\${task##*/}" && echo "\$name \${task##*/} -> SCHED_FIFO $PYTHON_RT_PRIORITY"
    done
  done
  sleep $SCAN_PERIOD_S
done
EOF
  chmod 755 "$helper"
  cat > "$service" <<EOF
[Unit]
Description=mozi: real-time priority for the app's control threads
After=docker.service

[Service]
ExecStart=$helper
Restart=always
Nice=10
CPUAffinity=0 1

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
  systemctl enable mozi-python-rt.service
  systemctl restart mozi-python-rt.service
  sleep 3
fi
show() { echo "$(cat "/proc/$1/comm") $1 $(chrt -p "$1" | sed -n 's/.*policy: //p;s/.*priority: //p' | tr '\n' ' ')"; }
each_thread show
