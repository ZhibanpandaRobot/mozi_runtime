"""Start and supervise the web process (python/webui.py) from the control process.

The web server lives in its own interpreter so its CPU bursts never hold the control loop's GIL (walk,
60 s latency captures: page open p99 11.77 / max 15.44 ms, every page closed p99 10.32 / max 12.47 ms, same
p50).  If it exits it is restarted after a growing delay; the robot's safety never depends on it (the runtime's
command lease and the MCU host watchdog stop motion without any web input).
"""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from mozi import rpc

WEB_SCRIPT = Path(__file__).resolve().parents[1] / "webui.py"
RESTART_DELAY_S = 1.0  # First restart delay after the web process exits.
RESTART_DELAY_MAX_S = 30.0  # Doubling stops here.
STABLE_RUN_S = 60.0  # A process that ran this long resets the restart delay.
STOP_TIMEOUT_S = 5.0  # SIGTERM -> SIGKILL grace (the web server's own shutdown is bounded at ~4.5 s).
POLL_S = 0.5


class WebProcess:
    """Run `python webui.py` with the RPC socket path in its environment, restarting it if it exits."""

    def __init__(self, socket_path, port, emit=None, command=None):
        self.socket_path = socket_path
        self.port = port
        self.emit = emit or (lambda *args, **kwargs: None)
        self.command = command or [sys.executable, str(WEB_SCRIPT)]
        self.process = None
        self.starts = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._supervise, name="mozi-web-sup", daemon=True)

    def start(self):
        self._spawn()
        self._thread.start()
        return self

    def _spawn(self):
        env = {**os.environ, rpc.SOCKET_ENV: self.socket_path, "MOZI_WEB_PORT": str(self.port)}
        self.process = subprocess.Popen(self.command, env=env, cwd=str(WEB_SCRIPT.parent), close_fds=True)
        self.started_at = time.monotonic()
        self.starts += 1
        self.emit("web_process_started", pid=self.process.pid, starts=self.starts)

    def _supervise(self):
        delay = RESTART_DELAY_S
        while not self._stop.is_set():
            code = self.process.poll()
            if code is None:
                self._stop.wait(POLL_S)
                continue
            ran_s = time.monotonic() - self.started_at
            if ran_s >= STABLE_RUN_S:
                delay = RESTART_DELAY_S
            self.emit("web_process_exited", level="ERROR", pid=self.process.pid, returncode=code,
                      ran_s=round(ran_s, 1), restart_in_s=delay)
            if self._stop.wait(delay):
                return
            delay = min(delay * 2, RESTART_DELAY_MAX_S)
            try:
                self._spawn()
            except OSError as exc:
                self.emit("web_process_start_failed", level="ERROR", error=str(exc))

    def stop(self, timeout=STOP_TIMEOUT_S):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=POLL_S * 2)
        process = self.process
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=timeout)
