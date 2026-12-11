"""UNO Q transport, controller-state queries and policy registration checks."""

from __future__ import annotations

import getpass
import http.client
import json
import os
from pathlib import Path
import pty
import select
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from mozi.policy.spec import sha256_file as file_sha256

SSH_KEY_PATH = Path.home() / ".ssh" / "id_ed25519"
SSH_PUB_PATH = Path.home() / ".ssh" / "id_ed25519.pub"
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _warn(msg: str) -> None:
    print(f"[WARN] {msg}", file=sys.stderr, flush=True)


def _die(msg: str, code: int = 1) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr, flush=True)
    raise SystemExit(code)


def _ssh_base(user: str, ip: str, *, batch: bool = True) -> list[str]:
    cmd = [
        "ssh",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=6",
    ]
    if batch:
        ctl_dir = Path(tempfile.gettempdir()) / f"mozi_ssh_{os.getuid()}"
        try:
            ctl_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            cmd += [
                "-o", "BatchMode=yes",
                "-o", "ControlMaster=auto",
                "-o", "ControlPersist=60",
                "-o", f"ControlPath={ctl_dir}/%C",
            ]
        except OSError:
            cmd += ["-o", "BatchMode=yes"]
    if SSH_KEY_PATH.is_file():
        cmd += ["-i", str(SSH_KEY_PATH)]
    cmd.append(f"{user}@{ip}")
    return cmd


def _ssh_run(
    user: str,
    ip: str,
    remote_cmd: str,
    *,
    capture: bool = True,
    check: bool = True,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [*_ssh_base(user, ip, batch=True), remote_cmd],
        text=True,
        capture_output=capture,
        check=check,
    )


def _ensure_local_ssh_key() -> str:
    if not SSH_PUB_PATH.is_file():
        SSH_KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(SSH_KEY_PATH.parent, 0o700)
        print(f"  生成本机 SSH 密钥: {SSH_KEY_PATH}")
        subprocess.run(
            [
                "ssh-keygen",
                "-t",
                "ed25519",
                "-N",
                "",
                "-C",
                f"{os.environ.get('USER', 'mozi')}@mozi-deploy",
                "-f",
                str(SSH_KEY_PATH),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    return SSH_PUB_PATH.read_text(encoding="utf-8").strip()


def _install_pubkey_with_password(user: str, ip: str, password: str, pubkey: str) -> None:
    remote_cmd = (
        "mkdir -p ~/.ssh && chmod 700 ~/.ssh && "
        f"grep -qxF {shlex.quote(pubkey)} ~/.ssh/authorized_keys 2>/dev/null || "
        f"printf '%s\\n' {shlex.quote(pubkey)} >> ~/.ssh/authorized_keys && "
        "chmod 600 ~/.ssh/authorized_keys && echo MOZI_PUBKEY_OK"
    )
    pid, fd = pty.fork()
    if pid == 0:
        os.execvp(
            "ssh",
            [
                "ssh",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                "PreferredAuthentications=password,keyboard-interactive",
                "-o",
                "PubkeyAuthentication=no",
                "-o",
                "NumberOfPasswordPrompts=1",
                "-o",
                "ConnectTimeout=8",
                f"{user}@{ip}",
                remote_cmd,
            ],
        )

    buf = b""
    sent_pw = False
    exited = False
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        ready, _, _ = select.select([fd], [], [], 0.2)
        if ready:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            low = buf.lower()
            if (b"password:" in low or b"passphrase" in low) and not sent_pw:
                os.write(fd, (password + "\n").encode("utf-8"))
                sent_pw = True
        else:
            wpid, _ = os.waitpid(pid, os.WNOHANG)
            if wpid != 0:
                exited = True
                break
    if not exited:
        wpid, _ = os.waitpid(pid, os.WNOHANG)
        if wpid == 0:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass
    os.close(fd)
    text = buf.decode("utf-8", errors="replace")
    if "MOZI_PUBKEY_OK" not in text:
        _die(
            f"安装公钥到 {user}@{ip} 失败（请检查 IP、用户名和密码是否正确）。\n"
            f"远端返回：{text.strip()}"
        )


def ensure_ssh_access(user: str, ip: str, password: str) -> str:
    """Verify passwordless SSH; if needed, install local pubkey using `password`."""
    probe = _ssh_run(user, ip, "hostname", capture=True, check=False)
    if probe.returncode == 0:
        host = probe.stdout.strip() or ip
        print(f"  SSH 免密连接正常：{user}@{ip}（主机名：{host}）")
        return host

    pw = password or os.environ.get("MOZI_BOARD_PASSWORD", "")
    if not pw:
        if sys.stdin.isatty():
            pw = getpass.getpass(f"请输入 {user}@{ip} 的 SSH 密码（将自动配置免密公钥）: ")
        else:
            _die(
                f"无法免密连接 {user}@{ip}，且未配置 BOARD_PASSWORD / --password / MOZI_BOARD_PASSWORD。"
            )

    pubkey = _ensure_local_ssh_key()
    print(f"  正在将本机公钥安装到 {user}@{ip} ...")
    _install_pubkey_with_password(user, ip, pw, pubkey)

    verify = _ssh_run(user, ip, "hostname", capture=True, check=False)
    if verify.returncode != 0:
        _die(f"公钥写入后仍无法免密登录 {user}@{ip}: {verify.stderr.strip()}")
    host = verify.stdout.strip() or ip
    print(f"  公钥配置完成，免密验证通过：{user}@{ip}（主机名：{host}）")
    return host


def _http_json(ip: str, port: int, method: str, path: str, body: bytes | None = None,
               timeout: float = 3.0) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection(ip, port, timeout=timeout)
    try:
        conn.connect()
        if conn.sock is not None:
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def fetch_board_status(ip: str, port: int, timeout: float = 3.0) -> dict | None:
    try:
        status, raw = _http_json(ip, port, "GET", "/api/status", timeout=timeout)
        if status == 200:
            return json.loads(raw.decode("utf-8"))
    except (OSError, http.client.HTTPException, TimeoutError, json.JSONDecodeError):
        return None
    return None


def _shell_path(path: str) -> str:
    """Quote a remote POSIX path while expanding a leading `~/` against remote `$HOME`."""
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        return f'"$HOME"/{shlex.quote(path[2:])}'
    return shlex.quote(path)


def upload_bundles_atomically(
    user: str,
    ip: str,
    app_dir: str,
    stage_root: Path,
    bundles: list[tuple[str, Path]],
    expected: dict,
) -> None:
    """Stream policy folders over SSH via tar and swap each bundle atomically on the board."""
    remote_policies = f"{app_dir.rstrip('/')}/python/mozi/models"
    names = [name for name, _ in bundles]
    quoted_names = " ".join(shlex.quote(n) for n in names)
    checks = []
    for name, bundle in bundles:
        for path in sorted(bundle.rglob("*")):
            if path.is_file():
                digest = expected[name].onnx_sha256 if path == bundle / "policy.onnx" else file_sha256(path)
                checks.append(f"{digest}  ./{name}/{path.relative_to(bundle)}\n")
    manifest = "".join(checks)
    remote_script = (
        f"set -e; "
        f"DEST={_shell_path(remote_policies)}; "
        f"mkdir -p \"$DEST\"; "
        f"TMP=$(mktemp -d \"$DEST/.deploy_staging.XXXXXX\"); "
        f"trap 'rm -rf \"$TMP\"' EXIT; "
        f"tar -xf - -C \"$TMP\"; "
        f"(cd \"$TMP\" && printf '%s' {shlex.quote(manifest)} | sha256sum -c --status -); "
        f"for name in {quoted_names}; do test -f \"$TMP/$name/policy.json\" || test -f \"$TMP/$name/policy_contract.json\"; done; "
        f"mkdir \"$TMP/.old\"; "
        f"exec 9<\"$DEST\"; flock -x 9; "
        f"for name in {quoted_names}; do "
        f"  if test -e \"$DEST/$name\"; then mv \"$DEST/$name\" \"$TMP/.old/$name\"; fi; "
        f"  if ! mv \"$TMP/$name\" \"$DEST/$name\"; then "
        f"    if test -e \"$TMP/.old/$name\"; then mv \"$TMP/.old/$name\" \"$DEST/$name\"; fi; exit 1; "
        f"  fi; "
        f"done; "
        f"echo MOZI_UPLOAD_OK"
    )

    tar_proc = subprocess.Popen(
        ["tar", "-C", str(stage_root), "-cf", "-", "--", *names],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    ssh_proc = subprocess.Popen(
        [*_ssh_base(user, ip, batch=True), remote_script],
        stdin=tar_proc.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert tar_proc.stdout is not None
    tar_proc.stdout.close()
    ssh_out, ssh_err = ssh_proc.communicate()
    tar_err = tar_proc.stderr.read().decode("utf-8", errors="replace") if tar_proc.stderr else ""
    tar_rc = tar_proc.wait()

    if tar_rc != 0 or ssh_proc.returncode != 0 or "MOZI_UPLOAD_OK" not in ssh_out:
        _die(
            f"上传策略包到板端失败 (tar_rc={tar_rc}, ssh_rc={ssh_proc.returncode})：\n"
            f"{tar_err.strip()}\n{ssh_err.strip()}\n{ssh_out.strip()}"
        )
    print(f"  已原子上传 {len(names)} 个策略包到 {user}@{ip}:{remote_policies}/ ({', '.join(names)})")


def try_hot_reload_policies(ip: str, port: int, timeout: float = 25.0) -> dict | None:
    """Ask a running board to hot-reload policies via HTTP without restarting the container."""
    try:
        status, raw = _http_json(ip, port, "POST", "/api/policies/reload", body=b"{}", timeout=timeout)
        if status == 200:
            return json.loads(raw.decode("utf-8"))
        if status in (404, 405):
            return None
        try:
            detail = json.loads(raw.decode("utf-8")).get("detail")
        except Exception:
            detail = f"HTTP {status}"
        _warn(f"热重载接口返回 HTTP {status}（{detail}），将回退到容器重启模式。")
        return None
    except (OSError, http.client.HTTPException, TimeoutError, json.JSONDecodeError):
        return None


def restart_and_verify(
    user: str,
    ip: str,
    port: int,
    app_id: str,
    app_dir: str,
    expected_names: list[str],
    *,
    prev_run_id: str | None,
    can_hot_reload: bool,
    timeout_s: float,
) -> dict:
    if can_hot_reload:
        t0 = time.monotonic()
        print(f"  尝试通过 POST http://{ip}:{port}/api/policies/reload 零重启热重载策略...")
        reloaded = try_hot_reload_policies(ip, port, timeout=min(25.0, timeout_s))
        if reloaded is not None:
            st = fetch_board_status(ip, port, timeout=3.0)
            if st is not None:
                dt = time.monotonic() - t0
                print(f"  热重载成功（耗时 {dt:.1f}s，容器与网页零中断，STM32 保持运行）！")
                return st

    container = f"{Path(app_dir.rstrip('/')).name}-main-1"
    # Fast & safe path: when the Python container is already running, restarting ONLY the
    # container reloads policies in ~5s without reflashing the STM32 via OpenOCD and avoids
    # the `arduino-app-cli app restart` race ("[ERROR] app is running").
    # Fallback: if the app is stopped, start it via `arduino-app-cli app start` (waiting for
    # any lingering stop state to clear first).
    remote_restart = (
        f"set -e; "
        f"CID=$(docker ps -q --filter {shlex.quote(f'name=^/{container}$')} --filter status=running); "
        f"if [ -n \"$CID\" ]; then "
        f"  echo 'MOZI_RESTART_MODE=docker'; "
        f"  docker restart -t 3 {shlex.quote(container)} >/dev/null; "
        f"else "
        f"  echo 'MOZI_RESTART_MODE=app-cli'; "
        f"  if arduino-app-cli app ps 2>/dev/null | grep -Fq {shlex.quote(app_id)}; then "
        f"    arduino-app-cli app stop {shlex.quote(app_id)} || true; "
        f"    for _ in 1 2 3 4 5 6 7 8 9 10; do "
        f"      arduino-app-cli app ps 2>/dev/null | grep -Fq {shlex.quote(app_id)} || break; "
        f"      sleep 1; "
        f"    done; "
        f"  fi; "
        f"  arduino-app-cli app start {shlex.quote(app_id)}; "
        f"fi"
    )
    print(f"  正在重载板端运行服务（优先仅重启容器 {container}，不重复刷写 MCU）...")
    res = _ssh_run(user, ip, remote_restart, capture=True, check=False)
    if res.returncode != 0:
        _die(f"重启板端应用失败：\n{res.stdout.strip()}\n{res.stderr.strip()}")
    if "MOZI_RESTART_MODE=docker" in res.stdout:
        print(f"  已热重启容器 {container}（STM32 保持运行），等待策略自检完成...")
    else:
        print(f"  已通过 arduino-app-cli 启动 {app_id}，等待 Web 服务与策略自检完成...")

    deadline = time.monotonic() + timeout_s
    last_status: dict | None = None
    ready_since: float | None = None
    time.sleep(1.5)
    while time.monotonic() < deadline:
        st = fetch_board_status(ip, port, timeout=2.5)
        if st is not None:
            cur_run_id = st.get("diagnostics", {}).get("run_id")
            if prev_run_id and cur_run_id == prev_run_id:
                time.sleep(0.8)
                continue
            last_status = st
            loaded = {p["name"] for p in st.get("policies", [])}
            errors = st.get("policy_errors", {})
            if all((n in loaded or n in errors) for n in expected_names):
                # Give MCU feedback up to 3s to settle right after process boot so health readout is accurate.
                if st.get("hardware_ready") and st.get("imu_ready"):
                    return st
                if ready_since is None:
                    ready_since = time.monotonic()
                elif time.monotonic() - ready_since >= 3.0:
                    return st
        time.sleep(0.8)

    if last_status is not None:
        return last_status
    _die(f"等待板端 http://{ip}:{port}/api/status 就绪超时（>{timeout_s:.0f}s），请用 `ssh {user}@{ip} 'docker logs --tail 60 {container}'` 查看日志。")
