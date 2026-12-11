"""Opt-in, bounded chain capture. Producers never format JSON or access the disk."""

from datetime import datetime, timezone
import json
import os
import pickle
from pathlib import Path
import queue
import struct
import subprocess
import sys
import threading
import time
import uuid

CAPTURE_VERSION = "mozi-capture-v1"
CAPTURE_DIRECTORY = "logs/captures"
CAPTURE_DEFAULT_SECONDS = 60
CAPTURE_MAX_SECONDS = 300
CAPTURE_MAX_BYTES = 32 * 1024 * 1024
CAPTURE_QUEUE_SIZE = 512
CAPTURE_RETAIN_FILES = 3
CAPTURE_POLL_S = 0.1  # Writer wake-up without a kick (no control ticks): batch of at most ~40 records.
CAPTURE_JOIN_S = 2.0
CAPTURE_CHILD_EXIT_S = 10.0
CAPTURE_MCU_DRAIN_S = 1.0  # Bounded tail drain after stop/expiry; never wait on control threads.
NANOSECONDS_PER_MICROSECOND = 1000
WRITER_SCRIPT = Path(__file__).with_name("capture_writer.py")
FRAME = struct.Struct("<I")
# Independent caps, not changes to sensor/control/inference rates. Policy records
# always contain the actual observation, even if that IMU sample was not captured.
CAPTURE_PROFILES = {
    # Zero means every event, not a nominal 50 Hz cap that loses jittery steps.
    # Keep raw sensors sparse; per-packet scalar timing and MCU batches are unsampled.
    "latency": {"imu": 10, "policy": 0, "command": 0, "feedback": 25},
    "balanced": {"imu": 25, "policy": 50, "command": 50, "feedback": 25},
    "full": {"imu": 200, "policy": 50, "command": 50, "feedback": 100},
    # Every policy step and command (observation, action, timing), sparse raw sensor streams.
    "lite": {"imu": 10, "policy": 50, "command": 50, "feedback": 10},
    # Open-loop frequency-response tests (TRAJ_hf_*): every feedback packet (~100 Hz), policy step and command.
    # The cap is a minimum spacing of 1/rate since the last kept record, so a 100 Hz cap drops every jittery-early
    # 10 ms packet (full ends up near 50 Hz); 125 Hz keeps them.
    "sweep": {"imu": 200, "policy": 125, "command": 125, "feedback": 125},
}


class Capture:
    """Single-session recorder with bounded storage and observable loss/overhead.

    Runtime serializes producer calls with its lock. The recorder lock only guards
    small counters/state transitions: the writer never holds it during disk I/O.
    JSON formatting and file writes run in a child process (capture_writer.py).
    Queue overflow drops recording data, never blocks or rejects a control command.
    """

    def __init__(self, clock=time.monotonic, directory=CAPTURE_DIRECTORY):
        """Initialize an idle recorder with bounded in-memory buffering."""
        self.clock = clock
        # Absolute: the web process (cwd python/, see webproc.py) serves download_path() for this process.
        self.directory = Path(directory).resolve()
        self.lock = threading.Lock()
        self.enabled = False
        self.worker = None
        self.session_id = None
        self.state = "idle"
        self.error = ""
        self.reason = ""
        self.profile = "balanced"
        self.started_at = self.deadline = 0.0
        self.path = None
        self.next_at = {}
        self.counts = {}
        self.drops = self.skipped = self.written = self.bytes_written = 0
        self.writer_cpu_s = self.writer_wall_s = self.child_cpu_s = 0.0
        self.limit_reached = False
        self.enqueue_max_us = 0.0
        self.queue = queue.Queue(maxsize=CAPTURE_QUEUE_SIZE)
        # The writer drains the queue in one batch per kick (the control loop kicks after each sent command),
        # so its pickling holds the GIL in the idle part of the cycle, not once per record as records arrive.
        self.kick_event = threading.Event()
        self.mcu_acknowledged = self.mcu_drained = False
        self.mcu_dropped = 0
        self.mcu_drain_until = 0.0
        self.on_stop = None  # Optional diagnostic stop notification; writer thread only.

    def start(self, metadata, *, profile="balanced", duration_s=CAPTURE_DEFAULT_SECONDS):
        """Validate/arm memory state; file creation and retention run in the worker."""
        if profile not in CAPTURE_PROFILES:
            raise ValueError("Unknown capture profile")
        if (isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)) or
                not 0 < duration_s <= CAPTURE_MAX_SECONDS):
            raise ValueError(f"Capture duration must be >0 and <= {CAPTURE_MAX_SECONDS} seconds")
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise ValueError("Capture is recording or draining; stop and wait before restarting")
            self.session_id = uuid.uuid4().hex
            self.profile = profile
            self.started_at = self.clock()
            self.deadline = self.started_at + duration_s
            self.next_at = {}
            self.counts = {}
            self.drops = self.skipped = self.written = self.bytes_written = 0
            self.writer_cpu_s = self.writer_wall_s = self.child_cpu_s = 0.0
            self.limit_reached = False
            self.enqueue_max_us = 0.0
            self.error = self.reason = ""
            self.path = self.directory / f"mozi-capture-{self.session_id}.jsonl"
            self.queue = queue.Queue(maxsize=CAPTURE_QUEUE_SIZE)
            self.mcu_acknowledged = self.mcu_drained = False
            self.mcu_dropped = 0
            self.on_stop = None
            header = {"type": "metadata", "capture_version": CAPTURE_VERSION,
                      "session_id": self.session_id, "time": datetime.now(timezone.utc).isoformat(),
                      "monotonic_s": self.started_at, "duration_s": duration_s,
                      "profile": profile, "rates_hz": CAPTURE_PROFILES[profile], **metadata}
            self.enabled = True
            self.state = "recording"
            self.worker = threading.Thread(target=self._write, args=(header,),
                                           name="mozi-capture", daemon=True)
            self.worker.start()
        return self.snapshot()

    def wants(self, stream):
        """Cheap disabled fast path; sample before building vectors or quaternions."""
        if not self.enabled:
            return False
        now = self.clock()
        with self.lock:
            if not self.enabled:
                return False
            if now >= self.deadline:
                self._stop_locked("duration_limit")
                return False
            rate = CAPTURE_PROFILES[self.profile][stream]
            if rate == 0:
                return True
            if now < self.next_at.get(stream, -float("inf")):
                self.skipped += 1
                return False
            self.next_at[stream] = now + 1.0 / rate
            return True

    @property
    def latency_enabled(self):
        return self.enabled and self.profile == "latency"

    @property
    def latency_receiving(self):
        return self.profile == "latency" and (self.enabled or self.state == "draining_mcu")

    def note_latency_status(self, dropped, drained):
        with self.lock:
            self.mcu_acknowledged = True
            self.mcu_dropped = dropped
            self.mcu_drained = drained
            if drained and self.state == "draining_mcu":
                self.state = "draining"

    def submit(self, stream, fields, *, expected_session_id=None):
        """Enqueue immutable snapshots only. No JSON, printing, flushing or waits."""
        if not self.enabled and not (stream == "mcu_latency" and self.latency_receiving):
            return
        started = time.perf_counter_ns()
        with self.lock:
            if expected_session_id is not None and self.session_id != expected_session_id:
                return
            if not self.enabled and not (stream == "mcu_latency" and self.latency_receiving):
                return
            # Timing profile retains actions and targets, but omits large repeated
            # observations. Other profiles retain their exact replay contract.
            if self.profile == "latency":
                if stream == "policy":
                    fields = {k: v for k, v in fields.items() if k != "observation"}
                elif stream == "command" and fields.get("policy"):
                    fields = {**fields, "policy": {k: v for k, v in fields["policy"].items()
                                                   if k not in ("observation", "raw_action")}}
            record = {"type": stream, "session_id": self.session_id,
                      "monotonic_s": self.clock(), **fields}
            try:
                self.queue.put_nowait(record)
                self.counts[stream] = self.counts.get(stream, 0) + 1
            except queue.Full:
                self.drops += 1
            self.enqueue_max_us = max(self.enqueue_max_us, (time.perf_counter_ns() - started) / NANOSECONDS_PER_MICROSECOND)

    def kick(self):
        """Control loop, after a command went out: write what is queued now (cheap no-op when not recording)."""
        if self.enabled:
            self.kick_event.set()

    def _stop_locked(self, reason):
        """Stop accepting records; caller holds the recorder lock."""
        self.enabled = False
        self.reason = reason
        self.state = "draining"
        if self.profile == "latency" and not self.mcu_drained and reason != "byte_limit":
            self.state = "draining_mcu"
            self.mcu_drain_until = time.monotonic() + CAPTURE_MCU_DRAIN_S

    def stop(self):
        """Stop admitting records immediately; allow background drain without join."""
        with self.lock:
            if self.enabled:
                self._stop_locked("user")
        return self.snapshot()

    def snapshot(self):
        """Return capture progress and loss counters under the recorder lock."""
        with self.lock:
            return {"enabled": self.enabled, "state": self.state, "session_id": self.session_id,
                    "profile": self.profile, "rates_hz": CAPTURE_PROFILES[self.profile],
                    "remaining_s": max(0.0, self.deadline - self.clock()) if self.enabled else 0.0,
                    "queued": self.queue.qsize(), "queue_capacity": CAPTURE_QUEUE_SIZE,
                    "accepted": dict(self.counts), "dropped": self.drops,
                    "sampled_out": self.skipped, "written": self.written, "bytes": self.bytes_written,
                    "writer_cpu_s": self.writer_cpu_s, "writer_wall_s": self.writer_wall_s,
                    "writer_process_cpu_s": self.child_cpu_s, "writer_mode": "subprocess",
                    "enqueue_max_us": self.enqueue_max_us, "reason": self.reason, "error": self.error,
                    "download_ready": self.state == "complete",
                    "latency_firmware_acknowledged": self.mcu_acknowledged,
                    "latency_mcu_drained": self.mcu_drained, "latency_mcu_dropped": self.mcu_dropped}

    def download_path(self):
        """Expose only the completed, fixed-path session, never an arbitrary URL path."""
        with self.lock:
            if self.state != "complete":
                raise ValueError("Stop capture and wait for the writer to finish before downloading")
            return self.path

    def _write(self, header):
        """Forward records to the writer child process; byte/time caps stop capture, not robot operation.

        JSON formatting and disk I/O run in a separate process (capture_writer.py), so this thread only
        pickles each record (C, binary floats, no formatting) and writes it to a pipe: the control loop no longer
        competes with the recorder for the GIL.  Pipe writes block only this thread, never producers.
        """
        wall_start, cpu_start = time.monotonic(), time.thread_time()
        try:
            if os.environ.get("MOZI_CPU_ISOLATION", "1") != "0" and (os.cpu_count() or 0) >= 4 and hasattr(os, "sched_setaffinity"):
                os.sched_setaffinity(0, {0, 1})
        except OSError:
            pass
        child = reader = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            previous = sorted(self.directory.glob("mozi-capture-*.jsonl"), key=lambda p: p.stat().st_mtime)
            # Only recorder-owned files are eligible. Keep at most 3 including this run.
            for path in previous[:max(0, len(previous) - CAPTURE_RETAIN_FILES + 1)]:
                path.unlink()
            child = subprocess.Popen([sys.executable, str(WRITER_SCRIPT), str(self.path), str(CAPTURE_MAX_BYTES)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, close_fds=True)
            final = {}
            reader = threading.Thread(target=self._read_status, args=(child.stdout, final),
                                      name="mozi-capture-status", daemon=True)
            reader.start()
            pipe = child.stdin

            def frame(record):
                """One serialized, length-prefixed record for the isolated writer process (b"" if unpicklable)."""
                try:
                    body = pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL)
                except (pickle.PicklingError, TypeError, AttributeError) as exc:
                    with self.lock:
                        self.drops += 1
                        self.error = f"Record serialization failed: {exc}"
                    return b""
                return FRAME.pack(len(body)) + body

            def send(record):
                pipe.write(frame(record))

            send(header)
            stop_notified = False
            while True:
                with self.lock:
                    if self.enabled and self.clock() >= self.deadline:
                        self._stop_locked("duration_limit")
                    if self.limit_reached:
                        if self.enabled:
                            self._stop_locked("byte_limit")
                        # At the byte cap drop the remaining queue, retaining counters.
                        self.drops += self.queue.qsize()
                        while not self.queue.empty():
                            self.queue.get_nowait()
                    if self.state == "draining_mcu" and time.monotonic() >= self.mcu_drain_until:
                        self.state = "draining"
                    notify_stop = self.on_stop if not self.enabled and not stop_notified else None
                    if not self.enabled:
                        stop_notified = True
                    done = not self.enabled and self.state != "draining_mcu" and self.queue.empty()
                if notify_stop is not None:
                    try:
                        notify_stop()
                    except Exception as exc:
                        with self.lock:
                            self.error = f"MCU diagnostic stop notification failed: {exc}"
                if done:
                    break
                # While recording, wait for the control loop's kick (or the poll period); write at once when
                # stopping or when the queue is half full.
                if self.enabled and self.queue.qsize() < CAPTURE_QUEUE_SIZE // 2:
                    self.kick_event.wait(CAPTURE_POLL_S)
                self.kick_event.clear()
                batch = []
                while True:
                    try:
                        batch.append(frame(self.queue.get_nowait()))
                    except queue.Empty:
                        break
                if not batch:
                    continue
                pipe.write(b"".join(batch))
                with self.lock:
                    self.writer_cpu_s = time.thread_time() - cpu_start
                    self.writer_wall_s = time.monotonic() - wall_start
            # Final counters are also embedded in the artifact, not just the UI.
            send({"type": "capture_end", "session_id": self.session_id, **self.snapshot()})
            pipe.close()
            child.wait(timeout=CAPTURE_CHILD_EXIT_S)
            reader.join(timeout=CAPTURE_JOIN_S)
            with self.lock:
                if child.returncode != 0 or not final.get("done"):
                    raise RuntimeError(final.get("error") or f"capture writer exited with {child.returncode}")
                self.state = "complete"
        except Exception as exc:
            if child is not None and child.poll() is None:
                child.kill()
            with self.lock:
                self.error = str(exc)
                self.reason = "writer_error"
                self.state = "failed"
                self.drops += self.queue.qsize()
                while not self.queue.empty():
                    self.queue.get_nowait()
        finally:
            with self.lock:
                self.enabled = False
                self.writer_cpu_s = time.thread_time() - cpu_start
                self.writer_wall_s = time.monotonic() - wall_start

    def _read_status(self, stream, final):
        """Mirror the child's progress lines into the snapshot counters (blocking reads release the GIL)."""
        for line in stream:
            try:
                status = json.loads(line)
            except ValueError:
                continue
            with self.lock:
                self.written = status.get("written", self.written)
                self.bytes_written = status.get("bytes", self.bytes_written)
                self.child_cpu_s = status.get("cpu_s", self.child_cpu_s)
                if status.get("error"):
                    self.error = status["error"]
                if status.get("limit"):
                    self.limit_reached = True
                if status.get("done"):
                    final.update(status)

    def close(self):
        """Stop recording and wait a bounded time for the background worker."""
        self.stop()
        if self.worker:
            self.worker.join(timeout=CAPTURE_JOIN_S)
