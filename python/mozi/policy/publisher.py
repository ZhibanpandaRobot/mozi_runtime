"""Package a validated actor, publish it to the UNO Q and verify its registration."""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

from mozi.constants import WEB_PORT
from mozi.policy.bundle import load_bundle
from mozi.policy.pack import import_policy, load_bundle_cached
from mozi.policy.transport import (_die, _warn, ensure_ssh_access, fetch_board_status,
                                   restart_and_verify, upload_bundles_atomically)
from mozi.policy.spec import MOZI_SUPERMIMIC, sha256_file as file_sha256

BOARD_IP = os.getenv("MOZI_BOARD_HOST") or os.getenv("MOZI_BOARD_IP")
BOARD_USER = "arduino"
BOARD_PASSWORD = ""
BOARD_APP_DIR = "ArduinoApps/mozi_runtime"
BOARD_APP_ID = "user:mozi_runtime"
MOTIONS: list[str] = []
LOOP_MODE = False
REQUIRE_DISARMED_BEFORE_RESTART = True
RESTART_WAIT_TIMEOUT_S = 35.0
RUNTIME_ROOT = Path(os.getenv("MOZI_RUNTIME_DIR", Path(__file__).resolve().parents[3])).expanduser().resolve()
MOZI_RL_ROOT = Path(os.getenv("MOZI_RL_DIR", RUNTIME_ROOT.parent / "mozi_rl")).expanduser().resolve()
RUNS_ROOT = MOZI_RL_ROOT / "rl" / "runs"


def _step(msg: str) -> None:
    print(f"\n==> {msg}", flush=True)


_TIMESTAMP_DIR_RE = re.compile(r"^(\d{8}_\d{6})(?:_(\d+))?$")


def _run_order(path: Path) -> tuple[str, int]:
    match = _TIMESTAMP_DIR_RE.fullmatch(path.name)
    return (match[1], int(match[2] or 0)) if match else (path.name, 0)


def _looks_like_run(path: Path) -> bool:
    markers = ("status.json", "policy.onnx", "policy_contract.json", "policy.json")
    return any((path / name).is_file() for name in markers)


@dataclass(frozen=True)
class ModelCheck:
    role: str
    onnx_sha256: str
    report_sha256: str | None = None


def _motion_release(root: Path, strict: bool):
    if str(MOZI_RL_ROOT) not in sys.path:
        sys.path.insert(0, str(MOZI_RL_ROOT))
    try:
        from rl.tasks.supermimic.release import verified_release
    except ModuleNotFoundError as exc:
        raise ValueError("SuperMimic deployment requires mozi_rl alongside mozi_runtime or MOZI_RL_DIR") from exc
    return verified_release(root, strict=strict)


_VERIFY_CACHE: dict[tuple[str, bool, tuple], object] = {}


def _source_stat_sig(source: Path) -> tuple:
    root = source.parent if source.is_file() else source
    entries = []
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_file():
                st = child.stat()
                entries.append((child.name, st.st_size, st.st_mtime_ns))
    return tuple(entries)


def _verify(source: Path, *, strict: bool):
    resolved = source.resolve()
    sig = _source_stat_sig(resolved)
    cache_key = (str(resolved), strict, sig)
    if cache_key in _VERIFY_CACHE:
        return _VERIFY_CACHE[cache_key]
    res = _verify_uncached(source, strict=strict)
    _VERIFY_CACHE[cache_key] = res
    return res


def _verify_uncached(source: Path, *, strict: bool):
    root = source.parent if source.is_file() else source
    if (root / "status.json").is_file():
        status = json.loads((root / "status.json").read_bytes())
        old_contract = root / "policy_contract.json"
        if "status" in status and status.get("task") == "velocity" and status["status"] != "trained_candidate":
            raise ValueError(f"Velocity export has training status {status['status']!r}")
        if "status" in status and not source.is_file() and old_contract.is_file() and not (root / "policy.json").exists():
            contract = json.loads(old_contract.read_bytes())
            if contract.get("task") != "velocity" and contract.get("contract_version") in (None, MOZI_SUPERMIMIC):
                return _motion_release(root, strict)
    actor = load_bundle_cached(source)
    if actor.role == "playback":
        metadata = actor.session.get_modelmeta().custom_metadata_map
        if actor.spec.source == MOZI_SUPERMIMIC or metadata.get("contract_version") == MOZI_SUPERMIMIC:
            release = _motion_release(root, strict)
            if file_sha256(actor.spec.onnx_path) != release.onnx_sha256:
                raise ValueError("Selected motion weights differ from the evaluated export")
            return release
        if strict:
            raise ValueError("This playback family has no strict evaluation adapter")
        return ModelCheck(actor.role, file_sha256(actor.spec.onnx_path))
    digest = file_sha256(actor.path)
    if not strict:
        return ModelCheck(actor.role, digest)
    report_file = root / "velocity_sim2sim_report.json"
    if not report_file.is_file():
        raise ValueError("Run sim2sim.py with --report next to the velocity model before using --strict")
    raw = report_file.read_bytes()
    report = json.loads(raw)
    if not (isinstance(report, dict) and report.get("schema") == "mozi.velocity-replay/v1" and report.get("onnx_sha256") == digest
            and isinstance(report.get("recipe"), str) and type(report.get("completed_steps")) is int
            and type(report.get("requested_steps")) is int and report["requested_steps"] > 0
            and report.get("completed_steps") == report["requested_steps"] and report.get("fell") is False
            and (actor.recipe is None or report.get("recipe") == actor.recipe)):
        raise ValueError("Velocity replay is incomplete, fell, or refers to a different model or recipe")
    return ModelCheck(actor.role, digest, hashlib.sha256(raw).hexdigest())


def _require_release(path: Path, *, strict: bool = True):
    try:
        return _verify(path, strict=strict)
    except (OSError, ValueError) as exc:
        _die(f"{path} 不可发布：{exc}")


def _latest_release(motion_dir: Path, *, strict: bool = True) -> Path | None:
    candidates = sorted(
        (child for child in motion_dir.iterdir() if not child.name.startswith(".") and child.is_dir()
         and (_TIMESTAMP_DIR_RE.fullmatch(child.name) or _looks_like_run(child))),
        key=_run_order,
        reverse=True,
    )
    if _looks_like_run(motion_dir):
        candidates.append(motion_dir)  # Older, flat run layout.
    for candidate in candidates:
        try:
            _verify(candidate, strict=strict)
        except (OSError, ValueError) as exc:
            _warn(f"跳过 {candidate}：{exc}")
            continue
        return candidate.resolve()
    return None


def discover_all_latest_runs() -> list[tuple[str, Path]]:
    """Return the most recent verified release of each motion, including the legacy flat layout."""
    found = []
    if RUNS_ROOT.is_dir():
        for motion in sorted(path for path in RUNS_ROOT.iterdir() if path.is_dir() and not path.name.startswith(".")):
            run = _latest_release(motion)
            if run is not None:
                found.append((motion.name, run))
    return found


_GENERIC_PARENT_NAMES = {"runs", "policies", "models", "tmp", "export", "exports", "output", "outputs"}


def _derive_base_name(run_dir: Path) -> str:
    resolved = run_dir.resolve()
    if resolved.parent.parent == RUNS_ROOT.resolve():
        return resolved.parent.name
    if _TIMESTAMP_DIR_RE.fullmatch(resolved.name) and resolved.parent.name.lower() not in _GENERIC_PARENT_NAMES:
        return resolved.parent.name
    return resolved.name


_ALIAS_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _resolve_target(item: str, *, strict: bool) -> tuple[str, Path]:
    local = Path(item).expanduser()
    if local.is_file():
        path = local.resolve()
        _verify(path, strict=strict)
        if path.name == "policy.json":
            name = json.loads(path.read_bytes()).get("name") or _derive_base_name(path.parent)
        else:
            name = _derive_base_name(path.parent)
        return name, path
    named_motion = local.name == item and (RUNS_ROOT / local).is_dir()
    path = ((RUNS_ROOT / local) if named_motion or not local.is_dir() else local).resolve()
    if not path.is_dir():
        raise ValueError(f"找不到训练目录 {item!r}")
    if not named_motion and (_looks_like_run(path) or _TIMESTAMP_DIR_RE.fullmatch(path.name)):
        _verify(path, strict=strict)
        return _derive_base_name(path), path
    run = _latest_release(path, strict=strict)
    if run is None:
        raise ValueError(f"{item!r} 暂无符合当前发布条件的训练版本")
    return path.name, run


def resolve_targets(requested: list[str], *, strict: bool = True) -> list[tuple[str, Path]]:
    """Resolve names and pinned runs. Unattended discovery uses fully passing versions."""
    if not requested:
        targets = discover_all_latest_runs()
        if not targets:
            _die(f"在 {RUNS_ROOT} 下未找到任何可部署的模型（训练须完成，且同一 ONNX 须通过完整压测）。")
        return targets

    resolved: list[tuple[str, Path]] = []
    for raw_item in requested:
        try:
            name, path = _resolve_target(raw_item, strict=strict)
        except (OSError, ValueError) as exc:
            if strict or len(requested) == 1:
                _die(f"{raw_item} 未入选：{exc}")
            _warn(f"跳过请求 {raw_item}：{exc}")
            continue
        if not _ALIAS_RE.fullmatch(name) or name.startswith("."):
            _die(f"非法策略名 {name!r}")
        resolved.append((name, path))
    if not resolved:
        _die(f"点名的 {len(requested)} 个动作均无可用版本。")
    return resolved


def inspect_run_summary(run_dir: Path) -> str:
    """Return a concise one-line summary of recipe, delay and gains."""
    parts: list[str] = []
    d_lo = d_hi = d_nom = None
    kp_l = kp_o = None
    rname = None
    frames = None

    mf_path = run_dir / "manifest.json"
    if mf_path.is_file():
        try:
            mf = json.loads(mf_path.read_text(encoding="utf-8"))
            rec = mf.get("recipe", {})
            rname = rec.get("name")
            d_lo = rec.get("delay_min_lag")
            d_hi = rec.get("delay_max_lag")
            d_nom = rec.get("delay_nominal_lag")
            kp_l = rec.get("kp_fw_legs")
            kp_o = rec.get("kp_fw_others")
            frames = mf.get("motion_frames")
        except Exception:
            pass

    motor_path = run_dir / "motor.json"
    if motor_path.is_file():
        try:
            motor = json.loads(motor_path.read_text(encoding="utf-8"))
            if motor.get("delay_min_lag") is not None:
                d_lo = motor["delay_min_lag"]
            if motor.get("delay_max_lag") is not None:
                d_hi = motor["delay_max_lag"]
            if motor.get("delay_nominal_lag") is not None:
                d_nom = motor["delay_nominal_lag"]
            if kp_l is None:
                kp_l = motor.get("kp_fw_legs")
            if kp_o is None:
                kp_o = motor.get("kp_fw_others")
        except Exception:
            pass

    if frames:
        parts.append(f"{frames}帧({(frames - 1) * 0.02:.2f}s)")
    if rname:
        parts.append(f"recipe={rname}")
    if d_lo is not None and d_hi is not None:
        delay_str = f"delay={int(d_lo) * 4}..{int(d_hi) * 4}ms"
        if d_nom is not None:
            delay_str += f"(nom {int(d_nom) * 4}ms)"
        parts.append(delay_str)
    if kp_l is not None and kp_o is not None:
        parts.append(f"Kp(腿={kp_l:g},臂头={kp_o:g})")

    return " | ".join(parts)


def _print_release(name: str, run_dir: Path, release) -> None:
    if isinstance(release, ModelCheck):
        print(f"  - {name} <- {run_dir} | role={release.role} | sha256={release.onnx_sha256}")
        return
    label = "试机候选" if release.warnings else "全项通过"
    print(f"  - {name:<24s} <- {run_dir}")
    print(f"    [{label}] stress={release.passed_scenarios}/{release.scenario_count}"
          f" | iter={release.iteration} | sha256={release.onnx_sha256}")
    if summary := inspect_run_summary(run_dir.parent if run_dir.is_file() else run_dir):
        print(f"    {summary}")
    for warning in release.warnings:
        print(f"    [WARN] {warning}")


def import_bundles_locally(
    planned: list[tuple[str, Path]],
    *,
    dest_root: Path,
    loop: bool,
    expected: dict | None = None,
    strict: bool = True,
    legacy_runtime: bool = False,
) -> list[tuple[str, Path]]:
    dest_root.mkdir(parents=True, exist_ok=True)
    imported = []
    for bundle_name, run_dir in planned:
        if not _ALIAS_RE.fullmatch(bundle_name) or bundle_name.startswith("."):
            _die(f"非法策略名 {bundle_name!r}")
        release = _require_release(run_dir, strict=strict)
        if expected is not None and release != expected[bundle_name]:
            _die(f"{bundle_name} 的发布版本在预检后已变化，请重试")
        with tempfile.TemporaryDirectory(prefix=".release-", dir=dest_root) as temporary:
            scratch = Path(temporary)
            bundle = import_policy(run_dir, scratch, name=bundle_name, loop=loop)
            spec = json.loads((bundle / "policy.json").read_text())
            if (spec["onnx"]["sha256"] != release.onnx_sha256
                    or file_sha256(bundle / "policy.onnx") != release.onnx_sha256
                    or _require_release(run_dir, strict=strict) != release):
                _die(f"{bundle_name} 打包后的 ONNX 或验收记录与预检不一致，请重试")
            if legacy_runtime:
                if spec["role"] == "velocity":
                    contract = dict(spec["training_contract"], onnx_sha256=release.onnx_sha256)
                    (bundle / "policy_contract.json").write_text(json.dumps(contract, indent=2) + "\n")
                    (bundle / "policy.json").unlink()
                else:
                    spec.pop("role")
                    spec["schema"] = "mozi.policy/v1"
                    (bundle / "policy.json").write_text(json.dumps(spec, indent=2) + "\n")
                load_bundle(bundle)
            receipt = {"run": (run_dir.parent if run_dir.is_file() else run_dir).name, **asdict(release)}
            if isinstance(release, ModelCheck):
                receipt["evaluation_mode"] = "velocity_replay" if release.report_sha256 else "model_self_test"
            else:
                receipt.update(evaluation_mode="strict" if strict else "trial", passed_scenarios=release.passed_scenarios)
            (bundle / "release.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
            target = dest_root / bundle_name
            # A concurrent publisher may also be saving to the shared local runtime.
            lock = os.open(dest_root, os.O_RDONLY)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX)
                backup = scratch / ".previous-bundle"
                if target.exists():
                    target.rename(backup)
                try:
                    bundle.rename(target)
                except OSError:
                    if backup.exists():
                        backup.rename(target)
                    raise
            finally:
                os.close(lock)
            imported.append((bundle_name, target))
    return imported


def cmd_list(ip: str, port: int, *, requested: list[str] | None = None, strict: bool = True,
             include_board: bool = True) -> None:
    print("=== 本地可部署模型 ===")
    runs = resolve_targets(requested, strict=strict) if requested else discover_all_latest_runs()
    if not runs:
        print("  (空)")
    for name, path in runs:
        _print_release(name, path, _require_release(path, strict=strict))

    if not include_board:
        return
    print(f"\n=== 板端当前运行状态（http://{ip}:{port}）===")
    st = fetch_board_status(ip, port, timeout=3.0)
    if st is None:
        print("  Web 接口暂不可达（可先检查板端是否在线或应用是否已启动）")
        return
    print(
        f"  mode={st.get('mode')} | healthy={st.get('healthy')} | "
        f"hardware_ready={st.get('hardware_ready')} | imu_ready={st.get('imu_ready')}"
    )
    print("  已加载策略：")
    for p in st.get("policies", []):
        g_err = p.get("golden_error")
        g_str = f"{g_err:.2e}" if isinstance(g_err, (int, float)) else "n/a"
        print(
            f"    - {p['name']:<26s} task={p.get('task'):<10s} "
            f"obs={p.get('observation_dim')} -> {len(p.get('joints', []))}DoF "
            f"cyclic={p.get('cyclic')} golden_err={g_str}"
        )
    if st.get("policy_errors"):
        print(f"  加载失败：{st['policy_errors']}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Validate and deploy MOZI ONNX policies to an Arduino UNO Q",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "motions",
        nargs="*",
        help="policy.json、导出目录、动作名或 motion/timestamp（直接替换本地与板端同名策略；省略则使用脚本顶部 MOTIONS 配置）",
    )
    p.add_argument("--host", "--ip", dest="ip", default=BOARD_IP, help="UNO Q host or MOZI_BOARD_HOST")
    p.add_argument("--user", default=BOARD_USER, help=f"目标 SSH 用户名（默认：{BOARD_USER}）")
    p.add_argument("--password", default=BOARD_PASSWORD, help="SSH 密码（已免密可留空；也可设环境变量 MOZI_BOARD_PASSWORD）")
    p.add_argument("--port", type=int, default=WEB_PORT, help=f"板端网页端口（默认：{WEB_PORT}）")
    p.add_argument("--app-dir", default=BOARD_APP_DIR, help=f"板端应用目录（默认：{BOARD_APP_DIR}）")
    p.add_argument("--app-id", default=BOARD_APP_ID, help=f"Arduino App ID（默认：{BOARD_APP_ID}）")
    p.add_argument(
        "--runtime-dir",
        type=Path,
        default=RUNTIME_ROOT,
        help=f"本地 mozi_runtime 仓库目录（默认：{RUNTIME_ROOT}，也可用环境变量 MOZI_RUNTIME_DIR）",
    )
    p.add_argument(
        "--loop",
        action=argparse.BooleanOptionalAction,
        default=LOOP_MODE,
        help="是否以连续循环模式导入（默认单次安全模式，传 --loop 开启循环）",
    )
    p.add_argument(
        "--force-restart",
        action="store_true",
        help="即使板端当前未卸力也强制重启（谨慎使用）",
    )
    p.add_argument("--legacy-runtime", action="store_true", help="Package for the older UNO Q policy reader")
    p.add_argument("--no-restart", action="store_true", help="只打包并上传，不自动重启板端应用")
    p.add_argument("--dry-run", action="store_true", help="仅在本地验证训练、压测和模型哈希，并在临时目录打包自检")
    p.add_argument("--strict", action="store_true", help="要求所选版本的所有压测场景通过（不点名动作时默认启用）")
    p.add_argument("--list", action="store_true", help="列出本地最新模型与板端当前已加载策略后退出")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.dry_run and not args.list and not args.ip:
        _die("Specify the UNO Q with --host or MOZI_BOARD_HOST")
    strict = args.strict or not args.motions
    if args.list:
        cmd_list(args.ip, args.port, requested=args.motions, strict=strict, include_board=bool(args.ip) and not args.dry_run)
        return

    requested = list(args.motions) if args.motions else list(MOTIONS)
    mode = "压测全项通过" if strict else "点名试机"
    _step(f"1/5 解析待部署模型（{mode}）")
    targets = resolve_targets(requested, strict=strict)

    planned: list[tuple[str, Path]] = []
    expected: dict = {}
    for target_name, run_dir in targets:
        if not _ALIAS_RE.fullmatch(target_name) or target_name.startswith("."):
            _die(f"非法策略名 {target_name!r}")
        if target_name in expected:
            _die(f"存在重名目标策略 {target_name!r}，请分批部署。")
        release = expected[target_name] = _require_release(run_dir, strict=strict)
        planned.append((target_name, run_dir))
        _print_release(target_name, run_dir, release)
    if requested:
        print(f"  已选 {len(planned)}/{len(requested)} 个请求。")

    runtime_root = args.runtime_dir.expanduser().resolve()
    local_policy_root = runtime_root / "python" / "mozi" / "models"
    stage_ctx = (
        tempfile.TemporaryDirectory(prefix="mozi_deploy_")
        if args.dry_run
        else contextlib.nullcontext(local_policy_root)
    )
    with stage_ctx as stage_dir:
        stage_root = Path(stage_dir)
        _step("2/5 本地打包并执行 golden.npz 数值自检")
        bundles = import_bundles_locally(
            planned,
            dest_root=stage_root,
            loop=bool(args.loop),
            expected=expected,
            strict=strict,
            legacy_runtime=args.legacy_runtime,
        )
        if args.dry_run:
            print(f"\n[DRY-RUN] 已打包 {len(bundles)} 个策略，权重哈希和 golden 自检通过。")
            return

        _step(f"3/5 检查目标板端 SSH 连接（{args.user}@{args.ip}）")
        ensure_ssh_access(args.user, args.ip, args.password)

        # Check board safety state before doing anything destructive.
        pre_status = fetch_board_status(args.ip, args.port, timeout=3.0)
        prev_run_id = None
        if pre_status is not None:
            cur_mode = pre_status.get("mode")
            prev_run_id = pre_status.get("diagnostics", {}).get("run_id")
            print(
                f"  板端当前状态：mode={cur_mode}, healthy={pre_status.get('healthy')}, "
                f"hardware_ready={pre_status.get('hardware_ready')}, "
                f"已有策略={len(pre_status.get('policies', []))} 个"
            )
            if (
                REQUIRE_DISARMED_BEFORE_RESTART
                and not args.no_restart
                and not args.force_restart
                and cur_mode not in ("disarmed", None)
            ):
                _die(
                    f"板端当前处于 {cur_mode!r} 模式（非卸力状态），为安全起见拒绝自动重启！\n"
                    f"请先在网页 http://{args.ip}:{args.port} 点击「立即卸力 / Esc」，或加 --force-restart 强制执行。"
                )
        else:
            _warn(f"当前无法访问 http://{args.ip}:{args.port}/api/status（可能应用尚未启动，部署后将尝试重启）。")

        _step("4/5 上传策略包到板端（原子替换本地与板端同名策略）")
        upload_bundles_atomically(args.user, args.ip, args.app_dir, stage_root, bundles, expected)

    if args.no_restart:
        print("\n已完成上传（--no-restart），请稍后手动重启板端应用生效。")
        return

    _step("5/5 热重载板端策略并校验加载结果")
    expected_names = [name for name, _ in bundles]
    can_hot_reload = (
        pre_status is not None
        and pre_status.get("mode") == "disarmed"
        and not args.force_restart
    )
    post = restart_and_verify(
        args.user,
        args.ip,
        args.port,
        args.app_id,
        args.app_dir,
        expected_names,
        prev_run_id=prev_run_id,
        can_hot_reload=can_hot_reload,
        timeout_s=RESTART_WAIT_TIMEOUT_S,
    )

    loaded_map = {p["name"]: p for p in post.get("policies", [])}
    errors = post.get("policy_errors", {})
    failed = False
    for name in expected_names:
        if name in loaded_map:
            p = loaded_map[name]
            g_err = p.get("golden_error")
            g_str = f"{g_err:.2e}" if isinstance(g_err, (int, float)) else "n/a"
            act = p.get("actuator") or {}
            if act.get("kp_fw_legs") is not None and act.get("kp_fw_others") is not None:
                kp_str = f"Kp(腿={act['kp_fw_legs']:g},臂头={act['kp_fw_others']:g})"
            elif act.get("kp_fw") is not None:
                kp_str = f"Kp={act['kp_fw']:g}"
            else:
                kp_str = "Kp=未声明"
            print(
                f"  [OK]   {name:<24s} | {p.get('observation_dim')} -> {len(p.get('joints', []))}DoF | "
                f"role={p.get('role', 'playback')} | "
                f"{kp_str} | cyclic={p.get('cyclic')} | golden_err={g_str}"
            )
        else:
            failed = True
            print(f"  [FAIL] {name:<24s} | 错误: {errors.get(name, '未出现在板端策略列表')}", file=sys.stderr)

    online_cnt = bin(int(post.get("mask", 0))).count("1")
    total_cnt = len(post.get("ids", [])) or 19
    v_min = post.get("battery_min_v")
    t_max = post.get("servo_max_temp_c")
    env_str = ""
    if v_min is not None or t_max is not None:
        env_str = f" | 电源={v_min:.1f}V 最高温={t_max}°C" if (v_min is not None and t_max is not None) else ""
    print(
        f"\n板端健康总览：mode={post.get('mode')} | 舵机在线 {online_cnt}/{total_cnt} | "
        f"hardware_ready={post.get('hardware_ready')} | imu_ready={post.get('imu_ready')}{env_str}"
    )
    if errors:
        _warn(f"板端存在策略加载错误：{errors}")
    if failed:
        raise SystemExit(2)

    print(f"\n部署成功！请打开网页：http://{args.ip}:{args.port}")
    print("上机前提示：")
    if post.get("auto_policy_ram_gains"):
        print("  1. 板端已开启「按策略自动切换舵机 RAM 增益」（进入播放自动写入腿/臂头 P 增益，卸力自动恢复 EEPROM，不写 EEPROM）。")
    else:
        print("  1. 在「03 中位与标零」核对分体增益：腿部 10–15 / 20–25 为 P=12，臂+头 30–32 / 40–42 / 50 为 P=5。")
    print("  2. 先吊装空载单次试跑并准备物理急停（Esc 随时卸力），确认无异常再有保护绳落地。")
