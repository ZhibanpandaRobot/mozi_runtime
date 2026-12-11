"""Bounded event history and asynchronous JSONL output, never disk I/O in control."""

from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import queue
import threading
import time
import uuid

from mozi.capture import Capture, CAPTURE_DIRECTORY

EVENT_HISTORY_SIZE = 200
# Keep about 2.5 seconds at 50 Hz; freeze a separate copy before torque-off.
COMMAND_HISTORY_SIZE = 128
MCU_FAULT_HISTORY_SIZE = 16
LOG_QUEUE_SIZE = 512
LOG_FILE_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 3
LOG_POLL_S = 0.1
LOG_JOIN_S = 2.0
SUMMARY_PERIOD_S = 1.0
DIAGNOSTICS_VERSION = "mozi-chain-v5"


def _json_default(obj):
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


class Diagnostics:
    """Store recent evidence even when no output worker is configured (e.g. tests)."""

    def __init__(self, clock=time.monotonic, capture_directory=CAPTURE_DIRECTORY):
        """Create bounded diagnostics and identify the code and model in use."""
        self.clock = clock
        self.capture = Capture(clock, capture_directory)
        self.run_id = uuid.uuid4().hex
        self.lock = threading.Lock()
        self.events = deque(maxlen=EVENT_HISTORY_SIZE)
        self.queue = queue.Queue(maxsize=LOG_QUEUE_SIZE)
        self.last_emit = {}
        self.sequence = 0
        self.dropped = 0
        self.stop_event = threading.Event()
        self.worker = None
        source = Path(__file__).resolve().parent
        files = [source / name for name in ("runtime.py", "wire.py", "diagnostics.py", "capture.py", "imu.py",
                                            "constants.py", "inputs.py", "moves/walk.py", "policy/actor.py",
                                            "policy/bundle.py", "policy/player.py", "policy/spec.py", "policy/velocity.py",
                                            "policy/graph_opt.py", "policy/walk_numpy.py")]
        walk_dir = source / "models/walk"
        walk_model = walk_dir / "walk.onnx"
        if not walk_model.is_file():
            walk_model = walk_dir / "policy.onnx"
        self.identity = {
            "diagnostics_version": DIAGNOSTICS_VERSION,
            "source_dir": str(source),
            "source_sha256": hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest(),
            "model_sha256": hashlib.sha256(walk_model.read_bytes()).hexdigest(),
        }

    def emit(self, event, *, level="INFO", interval=0.0, **fields):
        """Nonblocking enqueue; repetitive events may be throttled by name."""
        now = self.clock()
        with self.lock:
            if interval and now - self.last_emit.get(event, -float("inf")) < interval:
                return
            self.last_emit[event] = now
            self.sequence += 1
            record = {"time": datetime.now(timezone.utc).isoformat(), "monotonic_s": now,
                      "run_id": self.run_id, "event_id": self.sequence,
                      "level": level, "event": event, **fields}
            self.events.append(record)
            try:
                self.queue.put_nowait(record)
            except queue.Full:
                self.dropped += 1
        self.capture.submit("event", record)

    def snapshot(self, include_events=True):
        """Return bounded history; callers must not mutate individual records."""
        with self.lock:
            return {**self.identity, "run_id": self.run_id, "log_drops": self.dropped,
                    **({"events": list(self.events)} if include_events else {})}

    def start(self, path=None):
        """Write stdout/stderr-compatible JSON lines; optionally retain rotated files."""
        if self.worker:
            return
        handlers = [logging.StreamHandler()]
        if path:
            try:
                destination = Path(path).expanduser().resolve()
                destination.parent.mkdir(parents=True, exist_ok=True)
                handlers.append(RotatingFileHandler(destination, maxBytes=LOG_FILE_BYTES,
                                                    backupCount=LOG_BACKUP_COUNT, encoding="utf-8"))
                self.emit("logging_ready", file=str(destination))
            except OSError as exc:
                self.emit("log_file_unavailable", level="WARNING", error=str(exc))

        def write():
            """Drain diagnostic events away from control and close the handlers."""
            try:
                if os.environ.get("MOZI_CPU_ISOLATION", "1") != "0" and (os.cpu_count() or 0) >= 4 and hasattr(os, "sched_setaffinity"):
                    os.sched_setaffinity(0, {0, 1})
            except OSError:
                pass
            try:
                while not self.stop_event.is_set() or not self.queue.empty():
                    try:
                        event = self.queue.get(timeout=LOG_POLL_S)
                    except queue.Empty:
                        continue
                    try:
                        message = json.dumps(event, ensure_ascii=False, allow_nan=False, default=_json_default)
                    except (TypeError, ValueError) as exc:
                        message = json.dumps({"event": "log_serialization_failed", "level": "ERROR",
                                              "run_id": self.run_id, "event_id": event["event_id"],
                                              "original_event": event["event"], "error": str(exc)})
                    record = logging.LogRecord("mozi", getattr(logging, event["level"], logging.INFO),
                                               "", 0, message, (), None)
                    for handler in handlers:
                        handler.handle(record)
            finally:
                for handler in handlers:
                    handler.close()

        self.worker = threading.Thread(target=write, name="mozi-log", daemon=True)
        self.worker.start()

    def close(self):
        """Bound shutdown waiting even if an output destination is stalled."""
        self.capture.close()
        self.stop_event.set()
        if self.worker:
            self.worker.join(timeout=LOG_JOIN_S)
