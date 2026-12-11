#!/bin/bash
set -euo pipefail
# Run arduino-router (the Linux <-> MCU msgpack-RPC relay every state packet and command passes through) with
# real-time priority, so ordinary processes cannot delay it.  Uplink jitter was the largest
# single contributor to the slowest 1% of commands (+2.7 ms over the median).
# SCHED_FIFO 40: above every SCHED_OTHER task, below the kernel IRQ threads and watchdogd (FIFO 50).  Go
# runtime threads inherit the policy.  The kernel RT throttle (sched_rt_runtime_us, 95% by default) still
# leaves CPU time for normal tasks if the router ever spins.
# Restarting the router drops every Bridge connection: stop running apps first, start them afterwards.
#   install:   sudo bash sketch/support/router-rt.sh
#   uninstall: sudo bash sketch/support/router-rt.sh --uninstall
target=/etc/systemd/system/arduino-router.service.d/91-mozi-rt.conf
ROUTER_RT_PRIORITY=40

if [ "${1:-}" = "--uninstall" ]; then
  rm -f "$target"
  systemctl daemon-reload
  systemctl restart arduino-router
  echo "Removed $target"
else
  rt_runtime=$(cat /proc/sys/kernel/sched_rt_runtime_us)
  if [ "$rt_runtime" = "-1" ]; then
    echo "RT throttling is disabled (sched_rt_runtime_us = -1); refusing to add an unthrottled RT relay" >&2
    exit 1
  fi
  mkdir -p "$(dirname "$target")"
  printf '[Service]\nCPUSchedulingPolicy=fifo\nCPUSchedulingPriority=%s\n' "$ROUTER_RT_PRIORITY" > "$target"
  systemctl daemon-reload
  systemctl restart arduino-router
fi
systemctl show arduino-router -p CPUSchedulingPolicy -p CPUSchedulingPriority
pid=$(systemctl show arduino-router -p MainPID --value)
ps -L -o cls=,rtprio= -p "$pid" | sort | uniq -c
