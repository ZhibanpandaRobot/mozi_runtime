"""Capture writer child process: frames from stdin -> JSONL file; status lines on stdout.

Runs as `python capture_writer.py PATH MAX_BYTES` outside the control process, so JSON formatting (float repr)
and disk I/O never hold the runtime's GIL.  Standard library only, no mozi imports (fast start, no side effects).
Input: repeated [uint32 little-endian length][pickled record dict] from the runtime's own pipe; EOF ends it.
(numpy is imported only if a record contains numpy values; JSON then behaves exactly like the old in-process writer.)
Output (stdout, one JSON object per line): progress {"written", "bytes", "errors", "error", "limit", "cpu_s"}
at most every STATUS_PERIOD_S and a final line with "done": true.
The file is created exclusively ("x"); once MAX_BYTES would be exceeded nothing more is written and "limit"
is reported, the remaining input is still consumed so the parent never blocks.
"""
import json
import pickle
import os
import struct
import sys
import time

STATUS_PERIOD_S = 0.2
WRITER_NICE_INCREMENT = 10  # os.nice() step: recording yields CPU to everything else on the board.
HEADER = struct.Struct("<I")
WRITE_BUFFER_BYTES = 65536


def _json_default(obj):
    """Serialize compact array('f') or numpy arrays in the writer process without eager host boxing."""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def read_exact(stream, size):
    """Read one complete framed payload or return None at end of input."""
    chunk = stream.read(size)
    if not chunk:
        return None
    if len(chunk) == size:
        return chunk
    data = bytearray(chunk)
    while len(data) < size:
        more = stream.read(size - len(data))
        if not more:
            return None
        data += more
    return bytes(data)


def main(path, max_bytes):
    """Write framed capture records to bounded JSONL outside the control process."""
    try:
        os.nice(WRITER_NICE_INCREMENT)
    except OSError:
        pass
    source, report = sys.stdin.buffer, sys.stdout
    state = {"written": 0, "bytes": 0, "errors": 0, "error": "", "limit": False}
    last = 0.0

    def status(done=False):
        """Report writer progress to the parent process."""
        report.write(json.dumps({**state, "cpu_s": time.process_time(), "done": done}) + "\n")
        report.flush()

    try:
        output = open(path, "xb", buffering=WRITE_BUFFER_BYTES)
    except OSError as exc:
        state["error"] = f"open failed: {exc}"
        status(done=True)
        return 1
    with output:
        while True:
            head = read_exact(source, HEADER.size)
            if head is None:
                break
            body = read_exact(source, HEADER.unpack(head)[0])
            if body is None:
                break
            if state["limit"]:
                continue
            try:
                raw = (json.dumps(pickle.loads(body), ensure_ascii=False, allow_nan=False,
                                  separators=(",", ":"), default=_json_default) + "\n").encode("utf-8")
            except (TypeError, ValueError, EOFError, pickle.UnpicklingError, ImportError) as exc:
                state["errors"] += 1
                state["error"] = f"Record serialization failed: {exc}"
                continue
            size = len(raw)
            if state["bytes"] + size > max_bytes:
                state["limit"] = True
                output.flush()
                status()
                continue
            output.write(raw)
            state["bytes"] += size
            state["written"] += 1
            now = time.monotonic()
            if now - last >= STATUS_PERIOD_S:
                last = now
                output.flush()
                status()
        output.flush()
    status(done=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2])))
