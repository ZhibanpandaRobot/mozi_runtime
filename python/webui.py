"""mozi web process: the browser UI and HTTP API, in an interpreter of its own.

Started and supervised by main.py (the control process).  Every endpoint forwards to the control process over
mozi.rpc; uvicorn, FastAPI routing, Socket.IO and JSON formatting run here, so their CPU bursts (the 80 ms motion
heartbeat, status polls) never hold the control loop's GIL.  Imports nothing from the control side but mozi.rpc
(no numpy, no policies), so it starts quickly and can be restarted on its own.

Environment: MOZI_RPC_SOCKET (control socket path, required), MOZI_WEB_PORT (default 1024).
"""

import json
import os
import sys
import threading
import time
from http import HTTPStatus

from arduino.app_utils import App
from arduino.app_bricks.web_ui import WebUI
from fastapi import HTTPException
from fastapi.responses import FileResponse, Response

from mozi.rpc import SOCKET_ENV, RpcClient, RpcUnavailable

DEFAULT_WEB_PORT = 1024  # Must match app.yaml "ports" and mozi.constants.WEB_PORT.
PARENT_POLL_S = 1.0  # How often the orphan check runs; a dead control process means no robot to serve.

rpc = RpcClient(os.environ[SOCKET_ENV])
_static_status = (None, None)  # (version, JSON fragment) last received from the control process


def _json_default(obj):
    """array('f') / numpy values in diagnostic reports, as in mozi.diagnostics."""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _call(name, /, *args, errors=(TypeError, ValueError), status=HTTPStatus.BAD_REQUEST, **kwargs):
    # Positional-only: request bodies such as joint_test {"name": ...} are forwarded as keyword arguments.
    """RPC into the control process; `errors` become HTTP `status`, a lost control process becomes 503."""
    try:
        return rpc.call(name, *args, **kwargs)
    except RpcUnavailable as exc:
        raise HTTPException(HTTPStatus.SERVICE_UNAVAILABLE, str(exc)) from exc
    except errors as exc:
        raise HTTPException(status, str(exc)) from exc


def _join(dynamic_dict, static_json):
    dyn_json = json.dumps(dynamic_dict, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return f"{dyn_json[:-1]},{static_json}}}" if static_json is not None else dyn_json


def status_full() -> Response:
    """Dynamic fields from the control process; the static fragment is cached here by version."""
    global _static_status
    version, cached = _static_status
    dynamic_dict, new_version, static_json = _call("status_payload", static_version=version)
    if static_json is None:
        static_json = cached
    elif new_version is not None:
        _static_status = (new_version, static_json)
    return Response(content=_join(dynamic_dict, static_json), media_type="application/json")


def status_motion() -> Response:
    dynamic_dict, _, _ = _call("status_payload", motion_only=True)
    return Response(content=_join(dynamic_dict, None), media_type="application/json")


def diagnostics_report() -> Response:
    body = json.dumps(_call("diagnostic_report"), ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"), default=_json_default)
    return Response(content=body, media_type="application/json")


def mode(body: dict):
    """Translate browser mode requests into the guarded runtime state machine."""
    if not isinstance(body, dict) or "mode" not in body:
        raise HTTPException(HTTPStatus.BAD_REQUEST, "'mode' is required")
    return _call("set_mode", body["mode"], body.get("policy"), errors=(KeyError, TypeError, ValueError))


def command(body: dict):
    """Accept normalized velocity and move toggles; runtime owns validation."""
    return _call("command", **body)


def heartbeat(body: dict):
    """Renew only an already active calibration session."""
    return _call("heartbeat", errors=(ValueError,), status=HTTPStatus.CONFLICT)


def service(body: dict):
    """Queue a joint operation; completion is reported through the status API."""
    return _call("service", **body)


def servo_scan(body: dict):
    """Start a read-only scan of every bus ID; results are reported through the status API (servo_scan)."""
    return _call("scan_servos")


def joint_test(body: dict):
    """Neutral-mode single-joint direction test; runtime owns validation."""
    return _call("joint_test", **body)


def joint_test_status():
    return _call("joint_test_status")


def motor_signs(body: dict):
    """Per-robot joint direction: body {"name": joint, "sign": 1 | -1} or {"reset": true}; disarmed only."""
    if not isinstance(body, dict) or set(body) - {"name", "sign", "reset"}:
        raise HTTPException(HTTPStatus.BAD_REQUEST, "only 'name', 'sign' and 'reset' are accepted")
    return _call("set_motor_sign", **body)


def motor_signs_status():
    return _call("motor_signs_status")


def capture(body: dict):
    """Arm or stop chain recording; never changes mode, torque or policy state."""
    return _call("configure_capture", **body)


def gyro_calibration(body: dict):
    """Start or cancel stationary gyro calibration under runtime safety checks."""
    return _call("calibrate_gyro", **body)


def accel_calibration(body: dict):
    """Multi-orientation accelerometer calibration: body {"action": start | capture | undo | solve | cancel}."""
    return _call("calibrate_accel", **body)


def capture_download():
    """Serve only the finished session the recorder owns, never a caller-supplied path."""
    path = _call("capture_download_path", errors=(ValueError,), status=HTTPStatus.CONFLICT)
    return FileResponse(path, media_type="application/x-ndjson", filename=path.name)


def policies_reload(body: dict | None = None):
    """Hot-reload policy bundles from models/ without restarting the container (disarmed only)."""
    return _call("reload_policies", errors=(ValueError, OSError), status=HTTPStatus.CONFLICT)


def policies_delete(body: dict):
    """Delete one policy bundle folder and hot-reload (disarmed only)."""
    if not isinstance(body, dict) or "name" not in body:
        raise HTTPException(HTTPStatus.BAD_REQUEST, "'name' is required")
    return _call("delete_policy", body["name"], errors=(KeyError, TypeError, ValueError, OSError))


ROUTES = (
    ("GET", "/api/status", status_full),
    ("GET", "/api/status/motion", status_motion),
    ("GET", "/api/diagnostics", diagnostics_report),
    ("POST", "/api/mode", mode),
    ("POST", "/api/command", command),
    ("POST", "/api/cal/heartbeat", heartbeat),
    ("POST", "/api/servo", service),
    ("POST", "/api/servo/scan", servo_scan),
    ("POST", "/api/capture", capture),
    ("POST", "/api/imu/calibrate", gyro_calibration),
    ("POST", "/api/imu/accel-calibrate", accel_calibration),
    ("POST", "/api/joint-test", joint_test),
    ("GET", "/api/joint-test", joint_test_status),
    ("POST", "/api/motor-signs", motor_signs),
    ("GET", "/api/motor-signs", motor_signs_status),
    ("GET", "/api/capture/download", capture_download),
    ("POST", "/api/policies/reload", policies_reload),
    ("POST", "/api/policies/delete", policies_delete),
)


def _exit_when_orphaned(parent):
    """The control process owns this one; exit as soon as it is gone (no robot left to serve)."""
    while os.getppid() == parent:
        time.sleep(PARENT_POLL_S)
    os._exit(0)


def main():
    threading.Thread(target=_exit_when_orphaned, args=(os.getppid(),), name="mozi-web-parent", daemon=True).start()
    ui = WebUI(port=int(os.environ.get("MOZI_WEB_PORT", DEFAULT_WEB_PORT)), cors_origins="")
    for method, path, handler in ROUTES:
        ui.expose_api(method, path, handler)
    App.run()


if __name__ == "__main__":
    sys.exit(main())
