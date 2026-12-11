"""Control/web process split: mozi.rpc, Runtime.status_payload, webui.py routes and the web process supervisor."""

import importlib
import json
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from mozi import rpc
from mozi.runtime import join_status_json
from mozi.webproc import WebProcess
from test_runtime import ready_runtime, finish_ramp

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def server_factory(tmp_path):
    servers = []

    def make(handlers, **kwargs):
        directory = tmp_path / f"rpc{len(servers)}"
        directory.mkdir()
        server = rpc.RpcServer(str(directory / "control.sock"), handlers, **kwargs).start()
        servers.append(server)
        return server

    yield make
    for server in servers:
        server.close()


class _Unpicklable:
    def __reduce__(self):
        raise TypeError("not picklable")


def test_rpc_round_trip_errors_and_concurrency(server_factory):
    errors = []
    server = server_factory({
        "add": lambda a, b=0: a + b,
        "fail": lambda: (_ for _ in ()).throw(ValueError("bad velocity")),
        "weird": lambda: _Unpicklable(),
        "slow": lambda value: (time.sleep(0.05), value)[1],
    }, on_error=lambda event, exc, **fields: errors.append(event))
    client = rpc.RpcClient(server.path)
    assert client.call("add", 2, b=3) == 5
    with pytest.raises(ValueError, match="bad velocity"):
        client.call("fail")
    with pytest.raises(LookupError):
        client.call("missing")
    with pytest.raises(rpc.RpcUnavailable):
        client.call("weird")
    assert errors == ["rpc_reply_failed"]
    assert client.call("add", 1) == 1  # A dropped connection is replaced on the next call.

    results = []
    threads = [threading.Thread(target=lambda i=i: results.append(client.call("slow", i))) for i in range(8)]
    started = time.monotonic()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results) == list(range(8))
    assert time.monotonic() - started < 0.05 * 8 / 2  # Calls run in parallel, one connection each.


def test_rpc_unreachable_control_process(tmp_path):
    with pytest.raises(rpc.RpcUnavailable):
        rpc.RpcClient(str(tmp_path / "absent.sock")).call("anything")


def test_rpc_socket_is_private_and_removed(server_factory):
    import os
    import stat
    server = server_factory({})
    assert stat.S_IMODE(os.stat(server.path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(os.path.dirname(server.path)).st_mode) == 0o700
    server.close()
    assert not os.path.exists(server.path)


def test_status_payload_sends_static_fragment_once():
    runtime, clock = ready_runtime((0, -1, 0))
    dynamic, version, static_json = runtime.status_payload()
    assert version is not None and static_json
    assert json.loads(join_status_json(dynamic, static_json)) == runtime.status()
    again, same_version, omitted = runtime.status_payload(static_version=version)
    assert same_version == version and omitted is None
    assert json.loads(join_status_json(again, static_json)) == runtime.status()
    motion, motion_version, motion_static = runtime.status_payload(motion_only=True)
    assert motion == {"mode": "disarmed"} and motion_version is None and motion_static is None


@pytest.fixture
def web_app(monkeypatch, server_factory):
    """webui.py's routes on a plain FastAPI app, forwarding over a real RPC socket to a test Runtime."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    runtime, clock = ready_runtime((0, -1, 0))
    server = server_factory({
        "status_payload": runtime.status_payload, "diagnostic_report": runtime.diagnostic_report,
        "set_mode": runtime.set_mode, "command": runtime.command, "heartbeat": runtime.heartbeat,
        "joint_test_status": runtime.joint_test_status, "configure_capture": runtime.configure_capture,
        "capture_download_path": lambda: runtime.capture.download_path(),
        "joint_test": runtime.joint_test,
        "scan_servos": runtime.scan_servos,
    })
    app_utils = types.ModuleType("arduino.app_utils")
    app_utils.App = types.SimpleNamespace(run=lambda: None)
    web_ui = types.ModuleType("arduino.app_bricks.web_ui")
    web_ui.WebUI = object
    for name, module in (("arduino", types.ModuleType("arduino")), ("arduino.app_utils", app_utils),
                         ("arduino.app_bricks", types.ModuleType("arduino.app_bricks")),
                         ("arduino.app_bricks.web_ui", web_ui)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv(rpc.SOCKET_ENV, server.path)
    monkeypatch.syspath_prepend(str(ROOT / "python"))
    monkeypatch.delitem(sys.modules, "webui", raising=False)
    webui = importlib.import_module("webui")
    app = FastAPI()
    for method, path, handler in webui.ROUTES:
        app.add_api_route(path, handler, methods=[method])
    with TestClient(app) as client:
        yield client, runtime, clock, webui
    webui.rpc.close()


def test_web_routes_forward_to_runtime(web_app):
    client, runtime, clock, webui = web_app
    response = client.get("/api/status")
    assert response.status_code == 200
    assert response.json() == runtime.status()
    assert webui._static_status[0] is not None
    assert client.get("/api/status").json() == runtime.status()  # Served from the cached static fragment.
    assert client.get("/api/status/motion").json() == {"mode": "disarmed"}
    assert client.get("/api/diagnostics").status_code == 200

    assert client.post("/api/command", json={"vx": 0.5}).status_code == 400  # Movement is not enabled.
    assert client.post("/api/command", json={"vx": "fast"}).status_code == 400
    assert client.post("/api/mode", json={}).status_code == 400
    assert client.post("/api/mode", json={"mode": "flying"}).status_code == 400
    assert client.post("/api/cal/heartbeat", json={}).status_code == 409
    assert client.post("/api/servo/scan", json={}).status_code == 400  # Scanning needs calibration mode.
    assert client.get("/api/capture/download").status_code == 409

    finish_ramp(runtime, clock)
    assert runtime.mode == "neutral"
    response = client.post("/api/command", json={"vx": 0.5, "vy": 0.0, "vtheta": -0.25})
    assert response.status_code == 200
    assert runtime.velocity == {"vx": 0.5, "vy": 0.0, "vtheta": -0.25}
    assert client.post("/api/mode", json={"mode": "disarmed"}).json()["mode"] == "disarmed"
    assert runtime.mode == "disarmed"


def test_web_routes_report_lost_control_process(web_app, monkeypatch):
    client, _, _, webui = web_app
    monkeypatch.setattr(webui, "rpc", rpc.RpcClient("/nonexistent/control.sock"))
    assert client.get("/api/status").status_code == 503
    assert client.post("/api/command", json={}).status_code == 503


def test_web_process_supervisor_restarts_and_stops(tmp_path):
    events = []
    script = tmp_path / "child.py"
    script.write_text("import os, sys, time\n"
                      f"open({str(tmp_path / 'starts')!r}, 'a').write(os.environ['{rpc.SOCKET_ENV}'] + '\\n')\n"
                      "sys.exit(3) if len(open(" + repr(str(tmp_path / "starts")) + ").readlines()) == 1 "
                      "else time.sleep(60)\n")
    import mozi.webproc as webproc
    original = webproc.RESTART_DELAY_S
    webproc.RESTART_DELAY_S = 0.05
    try:
        web = WebProcess("/tmp/x.sock", 1024, emit=lambda event, **fields: events.append((event, fields)),
                         command=[sys.executable, str(script)]).start()
        deadline = time.monotonic() + 10
        starts = tmp_path / "starts"
        while time.monotonic() < deadline and (not starts.exists() or len(starts.read_text().splitlines()) < 2):
            time.sleep(0.02)
        assert web.starts == 2
        exited = [fields for event, fields in events if event == "web_process_exited"]
        assert exited and exited[0]["returncode"] == 3
        web.stop(timeout=5)
        assert web.process.poll() is not None
        assert (tmp_path / "starts").read_text().splitlines() == ["/tmp/x.sock"] * 2
    finally:
        webproc.RESTART_DELAY_S = original


def test_body_with_a_name_field_is_forwarded(web_app):
    """joint_test bodies carry "name"; it must not collide with the RPC method name (was a plain-text 500)."""
    client, runtime, _, _ = web_app
    response = client.post("/api/joint-test", json={"action": "start", "name": "head"})
    # Reaches Runtime.joint_test, which refuses outside neutral mode: a JSON 400, not a TypeError 500.
    assert response.status_code == 400, response.text
    assert response.json()["detail"]
    assert runtime.joint_test_active is None
