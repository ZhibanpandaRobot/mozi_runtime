"""Kernel names for the threads on the state -> command path, so the host can give them real-time priority.

The app container has no capabilities, so it cannot raise its own priority; sketch/support/python-rt.sh runs a
host service that sets SCHED_FIFO on every thread carrying one of these names.  Python 3.13 does not copy
threading names to the kernel, and Bridge.* threads belong to the Arduino library, so the names are written to
/proc/self/task/<tid>/comm (allowed for any thread of the own process; at most 15 characters)."""

import os
import threading

# Python thread name -> kernel thread name.
RT_THREAD_NAMES = {
    "Bridge.read_loop": "mozi-bridge-rx",      # router socket recv + msgpack unpack
    "Bridge.dispatch_loop": "mozi-bridge-cb",  # state packet callback: decode, admit, policy trigger
    "mozi-policy50": "mozi-policy50",          # observation, inference, command
    "mozi-sender": "mozi-sender",              # command packet send to the router
}
_SCHED_NAMES = {getattr(os, name): name[6:].lower() for name in ("SCHED_OTHER", "SCHED_FIFO", "SCHED_RR",
                                                                  "SCHED_BATCH", "SCHED_IDLE") if hasattr(os, name)}


def thread_schedstat():
    """(on-CPU s, run-queue wait s) of the calling thread from /proc/thread-self/schedstat (CONFIG_SCHED_INFO), or
    None.  Latency-capture probe (~20 µs): wall - on-CPU - run-queue wait is time spent sleeping (GIL, locks, I/O),
    run-queue wait is time runnable but preempted.  Interrupt time is not on any task, so it shows up as on-CPU
    (or as a wall gap without IRQ time accounting)."""
    try:
        with open("/proc/thread-self/schedstat", "rb") as handle:
            run_ns, wait_ns, _ = handle.read().split()
    except (OSError, ValueError):
        return None
    return int(run_ns) / 1e9, int(wait_ns) / 1e9


def _comm_path(native_id):
    return f"/proc/self/task/{native_id}/comm"


def name_threads():
    """Write the kernel name of every live latency-critical thread (idempotent, best effort).  Returns
    {kernel name: {"tid", "policy", "priority"}} so a capture records whether the host service has applied."""
    result = {}
    for thread in threading.enumerate():
        comm = RT_THREAD_NAMES.get(thread.name)
        native_id = thread.native_id
        if comm is None or native_id is None:
            continue
        try:
            with open(_comm_path(native_id), "r+") as handle:
                if handle.read().strip() != comm:
                    handle.seek(0)
                    handle.write(comm)
        except OSError:
            continue
        entry = {"tid": native_id, "policy": None, "priority": None}
        try:
            entry["policy"] = _SCHED_NAMES.get(os.sched_getscheduler(native_id), "unknown")
            entry["priority"] = os.sched_getparam(native_id).sched_priority
        except (AttributeError, OSError):
            pass
        result[comm] = entry
    return result
