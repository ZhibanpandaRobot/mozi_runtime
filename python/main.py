"""mozi Arduino App Lab entry point: the control process.

Bridge, Runtime, the 50 Hz policy thread and the sender run here.  The browser UI / HTTP API runs in a separate
process (webui.py, started below) that reaches Runtime through mozi.rpc, so web traffic never holds this
process's GIL."""

import gc
import os
import sys
import threading
import traceback

# Reduce CPython GIL thread-handoff latency (default 5 ms -> 0.5 ms) and set the ORT
# thread count before loading policies or starting workers.
DEFAULT_SWITCH_INTERVAL_S = "0.0005"  # Environment default for MOZI_SWITCH_INTERVAL_S, s.
# A/B with the performance governor (walk, 60 s latency captures): 1 thread p99 16.8 /
# max 21.6 ms vs 2 threads p99 19.9 / max 24.4 ms for +0.2 ms median.  With 2 threads every run waits
# for the global-pool worker, which busy-spins (~27% of a core) and is itself preempted.  The single
# thread needs a fixed CPU clock: under schedutil the cores drop to ~614 MHz between ticks (p50 12.7 ms),
# so install sketch/support/cpu-performance.sh on the board.
DEFAULT_INFERENCE_THREADS = "1"  # Environment default for MOZI_INFERENCE_THREADS.
sys.setswitchinterval(float(os.environ.get("MOZI_SWITCH_INTERVAL_S", DEFAULT_SWITCH_INTERVAL_S)))
os.environ.setdefault("MOZI_INFERENCE_THREADS", DEFAULT_INFERENCE_THREADS)
os.environ.setdefault("MOZI_GLOBAL_THREAD_POOL", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def _pin_cpus(cores: set[int]) -> None:
    """Best-effort CPU affinity split on 4-core UNO Q (CPU 0-1: IRQ/IO/Web, CPU 2-3: 50Hz RT)."""
    if os.environ.get("MOZI_CPU_ISOLATION", "1") == "0":
        return
    try:
        if (os.cpu_count() or 0) >= 4 and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, cores)
    except OSError:
        pass


# Keep imports, Bridge, OpenBLAS and WebUI/uvicorn threads on CPU 0-1; only bracket
# load_policies() on CPU 2-3 so ORT's global intra-op worker inherits CPU 2-3.
_pin_cpus({0, 1})

from arduino.app_utils import App, Bridge

from mozi.constants import WEB_PORT, WORKER_JOIN_TIMEOUT_S
from mozi.runtime import Runtime
from mozi.diagnostics import Diagnostics
from mozi.policy import default_policy_root, load_policies
from mozi.rpc import RpcServer, socket_path as rpc_socket_path
from mozi.webproc import WebProcess

diagnostics = Diagnostics()
diagnostics.start(os.environ.get("MOZI_LOG_PATH", "logs/mozi-runtime.jsonl"))
diagnostics.emit("process_start", **diagnostics.identity, entrypoint=os.path.abspath(__file__),
                 pid=os.getpid(), web_port=WEB_PORT, python_version=sys.version,
                 switch_interval_s=sys.getswitchinterval())
try:
    # Load and self-test every policy bundle before the control loop exists; a broken
    # bundle is reported in the status page instead of preventing the app from starting.
    policy_root = default_policy_root()
    _pin_cpus({2, 3})
    try:
        policies, policy_errors = load_policies(policy_root)
    finally:
        _pin_cpus({0, 1})
    diagnostics.emit("policies_loaded", level="WARNING" if policy_errors else "INFO", root=str(policy_root),
                     policies=sorted(policies), errors=policy_errors)
    runtime = Runtime(Bridge, diagnostics=diagnostics, policies=policies, policy_errors=policy_errors,
                      gyro_calibration_path=os.environ.get("MOZI_GYRO_CALIBRATION_PATH", "logs/gyro-calibration.json"),
                      accel_calibration_path=os.environ.get("MOZI_ACCEL_CALIBRATION_PATH", "logs/accel-calibration.json"),
                      motor_signs_path=os.environ.get("MOZI_MOTOR_SIGNS_PATH", "logs/motor-signs.json"),
                      policy_root=policy_root)
except Exception:
    diagnostics.emit("runtime_start_failed", level="ERROR", traceback=traceback.format_exc())
    diagnostics.close()
    raise
for name, handler in (("mozi_state", runtime.receive), ("mozi_imu", runtime.receive_imu),
                      ("mozi_reply", runtime.receive_reply), ("mozi_diagnostic", runtime.receive_diagnostic),
                      ("mozi_trace", runtime.receive_trace), ("mozi_latency", runtime.receive_latency),
                      ("mozi_servo_diagnostic", runtime.receive_servo_diagnostic),
                      ("mozi_telemetry", runtime.receive_telemetry)):
    diagnostics.emit("bridge_registration_begin", method=name)
    try:
        Bridge.provide(name, handler)
    except Exception:
        diagnostics.emit("bridge_registration_failed", level="ERROR", method=name, traceback=traceback.format_exc())
        diagnostics.close()
        raise
    diagnostics.emit("bridge_registration_returned", method=name)


def _rpc_error(event, exc, **fields):
    diagnostics.emit(event, level="WARNING", error=f"{type(exc).__name__}: {exc}", **fields)


# The web process (webui.py) maps each HTTP endpoint onto one of these; argument validation and every safety
# check stay in Runtime, exactly as when the endpoints ran in this process.
RPC_HANDLERS = {
    "status_payload": runtime.status_payload,
    "diagnostic_report": runtime.diagnostic_report,
    "set_mode": runtime.set_mode,
    "command": runtime.command,
    "heartbeat": runtime.heartbeat,
    "service": runtime.service,
    "scan_servos": runtime.scan_servos,
    "joint_test": runtime.joint_test,
    "joint_test_status": runtime.joint_test_status,
    "set_motor_sign": runtime.set_motor_sign,
    "motor_signs_status": runtime.motor_signs_status,
    "configure_capture": runtime.configure_capture,
    "calibrate_gyro": runtime.calibrate_gyro,
    "calibrate_accel": runtime.calibrate_accel,
    "capture_download_path": lambda: runtime.capture.download_path(),
    "reload_policies": runtime.reload_policies,
    "delete_policy": runtime.delete_policy,
}
# Move all permanent startup modules, routes, and 18 policy bundles out of Gen-2 GC
# (cuts full Gen-2 GC pause while disarmed from ~66.2 ms -> 0.033 ms).
gc.collect()
gc.freeze()
worker = threading.Thread(target=runtime.run, name="mozi-policy50", daemon=True)
worker.start()
# Main thread, RPC threads and the web process (inherits the mask) on CPU 0-1; CPU 2-3 stay with
# mozi-policy50 + ORT.
_pin_cpus({0, 1})
rpc_server = RpcServer(rpc_socket_path(), RPC_HANDLERS, on_error=_rpc_error).start()
web = WebProcess(rpc_server.path, WEB_PORT, emit=diagnostics.emit).start()
diagnostics.emit("http_start_requested", port=WEB_PORT, web_pid=web.process.pid)
try:
    App.run()
finally:
    try:
        web.stop()
        rpc_server.close()
        runtime.stop()
        worker.join(timeout=WORKER_JOIN_TIMEOUT_S)
    finally:
        diagnostics.emit("process_stop")
        diagnostics.close()
