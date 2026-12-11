"""Local RPC between the control process and the web process over a Unix stream socket.

The control process (Bridge, Runtime, policy, sender) and the web server (uvicorn, FastAPI, Socket.IO) run in
separate interpreters so HTTP parsing, routing and JSON formatting never hold the control loop's GIL.  Each
web request becomes one call here: the control side only runs the Runtime method and pickles its result.

Frames are [uint32 little-endian length][pickle].  A request is (method, args, kwargs); a reply is
(True, result) or (False, exception).  Only the processes of this app can reach the socket (0600 in a
private 0700 directory) and both ends are the same code, so pickle is the wire format, as for the capture
writer.  Standard library only.
"""

import os
import pickle
import queue
import socket
import struct
import tempfile
import threading

HEADER = struct.Struct("<I")
MAX_FRAME_BYTES = 64 * 1024 * 1024  # Sanity bound on one frame; the largest reply (diagnostics) is ~100 KB.
CONNECT_TIMEOUT_S = 2.0
CALL_TIMEOUT_S = 15.0  # Longer than any Runtime call (policy reload, servo service waits stay below 10 s).
SOCKET_ENV = "MOZI_RPC_SOCKET"
PICKLE_PROTOCOL = pickle.HIGHEST_PROTOCOL


class RpcUnavailable(ConnectionError):
    """The control process could not be reached or dropped the connection mid-call."""


def socket_path():
    """New socket path in a private directory (the directory is removed by RpcServer.close)."""
    return os.path.join(tempfile.mkdtemp(prefix="mozi-rpc-"), "control.sock")


def _recv_exact(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise EOFError("peer closed the connection")
        data += chunk
    return bytes(data)


def send_frame(sock, obj):
    body = pickle.dumps(obj, protocol=PICKLE_PROTOCOL)
    sock.sendall(HEADER.pack(len(body)) + body)


def recv_frame(sock):
    (size,) = HEADER.unpack(_recv_exact(sock, HEADER.size))
    if size > MAX_FRAME_BYTES:
        raise ValueError(f"RPC frame of {size} bytes exceeds the {MAX_FRAME_BYTES} byte limit")
    return pickle.loads(_recv_exact(sock, size))


def _picklable_error(exc):
    """The exception itself when it survives pickling (built-in types do), else a RuntimeError with its text."""
    try:
        pickle.loads(pickle.dumps(exc, protocol=PICKLE_PROTOCOL))
        return exc
    except Exception:
        return RuntimeError(f"{type(exc).__name__}: {exc}")


class RpcServer:
    """Serve {name: callable} on a Unix socket; one daemon thread per connection.

    Threads are ordinary SCHED_OTHER threads (their kernel names are not in rt_threads.RT_THREAD_NAMES), so the
    work they do in the control process runs below the real-time state -> command threads."""

    def __init__(self, path, handlers, on_error=None):
        self.path = path
        self.handlers = dict(handlers)
        self.on_error = on_error
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        directory = os.path.dirname(path)
        os.chmod(directory, 0o700)
        self._sock.bind(path)
        os.chmod(path, 0o600)
        self._sock.listen(16)
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._accept_loop, name="mozi-rpc", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _accept_loop(self):
        while not self._closed.is_set():
            try:
                conn, _ = self._sock.accept()
            except OSError:
                if self._closed.is_set():
                    return
                continue
            threading.Thread(target=self._serve, args=(conn,), name="mozi-rpc-conn", daemon=True).start()

    def _serve(self, conn):
        with conn:
            while True:
                try:
                    name, args, kwargs = recv_frame(conn)
                except (EOFError, OSError):
                    return
                except Exception as exc:  # Malformed frame: report and drop the connection.
                    self._report("rpc_bad_frame", exc)
                    return
                handler = self.handlers.get(name)
                try:
                    if handler is None:
                        raise LookupError(f"unknown RPC method {name!r}")
                    reply = (True, handler(*args, **kwargs))
                except Exception as exc:
                    reply = (False, _picklable_error(exc))
                try:
                    send_frame(conn, reply)
                except (OSError, pickle.PicklingError, TypeError, AttributeError) as exc:
                    self._report("rpc_reply_failed", exc, method=name)
                    return

    def _report(self, event, exc, **fields):
        if self.on_error is not None:
            try:
                self.on_error(event, exc, **fields)
            except Exception:
                pass

    def close(self):
        self._closed.set()
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._sock.close()
        for path in (self.path, os.path.dirname(self.path)):
            try:
                (os.rmdir if path != self.path else os.unlink)(path)
            except OSError:
                pass


class RpcClient:
    """Thread-safe client: a pool of persistent connections, one in use per concurrent call."""

    def __init__(self, path, timeout=CALL_TIMEOUT_S):
        self.path = path
        self.timeout = timeout
        self._idle = queue.LifoQueue()

    def _connect(self):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(CONNECT_TIMEOUT_S)
        try:
            sock.connect(self.path)
        except OSError as exc:
            sock.close()
            raise RpcUnavailable(f"control process unreachable: {exc}") from exc
        sock.settimeout(self.timeout)
        return sock

    def call(self, name, /, *args, **kwargs):
        """Run handler `name` in the control process; re-raise its exception here.  RpcUnavailable on transport
        failure (the call may or may not have run)."""
        try:
            sock = self._idle.get_nowait()
        except queue.Empty:
            sock = self._connect()
        try:
            send_frame(sock, (name, args, kwargs))
            ok, value = recv_frame(sock)
        except (OSError, EOFError) as exc:
            sock.close()
            raise RpcUnavailable(f"control process call {name!r} failed: {exc}") from exc
        self._idle.put(sock)
        if ok:
            return value
        raise value

    def close(self):
        while True:
            try:
                self._idle.get_nowait().close()
            except queue.Empty:
                return
