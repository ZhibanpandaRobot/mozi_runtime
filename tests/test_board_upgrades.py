import math
"""Unit tests for board-side upgrades: MZH2 telemetry, MZG1 RAM gains, playback health summary,
gyro drift warning, per-ID bus drop counters, split-gain spec enrichment, and policy hot-reload/delete.
"""

from dataclasses import replace
import json

import pytest

from mozi import wire
from mozi.constants import (
    GYRO_DRIFT_STATIONARY_S,
    GYRO_DRIFT_WARN_RAD_S,
    LEG_JOINTS,
    MOTOR_SIGN,
    MOTOR_TO_ID,
    PLAY_FALL_ABORT_S,
)
from mozi.policy import load_bundle
from mozi.policy.spec import load_document, parse_spec
from policy_fixtures import make_mimic_export
from test_runtime import finish_ramp, force_body_gravity, ready_runtime
from test_wire import state_packet


def _state_with_imu(
    *,
    sequence=1,
    sample_us=10000,
    imu_us=10000,
    flags=37,
    reserved=0,
    mask=wire.ALL_MASK,
    acc=(0.0, -1.0, 0.0),
    gyro=(0.0, 0.0, 0.0),
):
    return wire.STATE.pack(
        b"MZS3",
        3,
        flags,
        reserved,
        sequence,
        sample_us,
        imu_us,
        0,
        mask,
        0,
        0,
        0,
        0,
        *acc,
        *gyro,
        *([0.0] * (2 * wire.COUNT)),
    )


def _telemetry_packet(
    *,
    commissioned=True,
    eeprom_p=None,
    eeprom_d=None,
    live_p=None,
    live_d=None,
    volt_deci_v=None,
    temp_c=None,
    load_permille=None,
    targets_rad=None,
    signs_set=True,
    negative_signs=None,
    status_recent=None,
    status_seen=None,
    status_count=None,
):
    n = wire.COUNT
    if negative_signs is None:
        negative_signs = wire.negative_sign_mask([int(MOTOR_SIGN[name]) for name in MOTOR_TO_ID])
    ep = eeprom_p or [12 if name in LEG_JOINTS else 5 for name in MOTOR_TO_ID]
    ed = eeprom_d or [20] * n
    lp = live_p or list(ep)
    ld = live_d or list(ed)
    vv = volt_deci_v or [78] * n
    tc = temp_c or [35] * n
    load = load_permille or [0] * n
    targets = targets_rad or [0.0] * n
    return wire.TELEMETRY.pack(
        wire.TELEMETRY_MAGIC,
        1 if commissioned else 0,
        1 if signs_set else 0,
        *ep,
        *ed,
        *lp,
        *ld,
        *vv,
        *tc,
        *load,
        *targets,
        negative_signs,
        *(status_recent or [0] * n),
        *(status_seen or [0] * n),
        *(status_count or [0] * n),
    )


def test_wire_telemetry_and_live_gains_roundtrip():
    payload = _telemetry_packet(
        commissioned=True,
        volt_deci_v=[78, 71] + [79] * (wire.COUNT - 2),
        temp_c=[34, 66] + [36] * (wire.COUNT - 2),
        load_permille=[-450, 225] + [0] * (wire.COUNT - 2),
        targets_rad=[0.5, -0.25] + [0.0] * (wire.COUNT - 2),
    )
    assert len(payload) == wire.TELEMETRY.size == 314
    tel = wire.decode_telemetry(payload)
    assert tel["commissioned"] is True
    assert tel["voltage_v"][0] == 7.8 and tel["voltage_v"][1] == 7.1
    assert tel["temp_c"][0] == 34 and tel["temp_c"][1] == 66
    assert tel["load_pct"][0] == -45.0 and tel["load_pct"][1] == 22.5
    assert tel["targets_rad"][:2] == (0.5, -0.25)
    with pytest.raises(ValueError, match="targets"):
        wire.decode_telemetry(_telemetry_packet(targets_rad=[math.nan] + [0.0] * (wire.COUNT - 1)))
    with pytest.raises(ValueError, match="load range"):
        wire.decode_telemetry(_telemetry_packet(load_permille=[1001] + [0] * (wire.COUNT - 1)))

    lg = wire.encode_live_gains(7, [12 if name in LEG_JOINTS else 5 for name in MOTOR_TO_ID])
    assert len(lg) == 46
    magic, seq, *vals = wire.LIVE_GAINS.unpack(lg)
    assert magic == b"MZG1" and seq == 7
    p_vals = vals[: wire.COUNT]
    d_vals = vals[wire.COUNT :]
    assert p_vals[0] == 12 and p_vals[12] == 5 and all(d == 255 for d in d_vals)


def test_servo_error_status_is_reported_and_never_disarms():
    runtime, _ = ready_runtime((0, -1, 0))
    assert runtime.status()["servo_errors"] == []
    index = list(MOTOR_TO_ID.values()).index(21)
    recent, seen, count = [0] * wire.COUNT, [0] * wire.COUNT, [0] * wire.COUNT
    recent[index], seen[index], count[index] = 32, 32 | 8 | 16, 25
    runtime.receive_telemetry(_telemetry_packet(status_recent=recent, status_seen=seen, status_count=count))
    status = runtime.status()
    assert status["servo_errors"] == [
        {"id": 21, "recent": ["overload"], "seen": ["overcurrent", "bit4", "overload"], "count": 25}]
    assert not status["fault"] and "joints_offline" not in status["health_blockers"]
    events = [event for event in runtime.diagnostics.snapshot()["events"] if event["event"] == "servo_error_status"]
    assert len(events) == 1 and events[0]["servo_errors"] == status["servo_errors"]


def test_boot_telemetry_populates_gains_voltage_temp_and_load():
    runtime, _ = ready_runtime((0, -1, 0))
    # Even before commissioned==True, online servos with eeprom_p > 0 populate servo_gains.
    ep = [12, 12, 0] + [5] * (wire.COUNT - 3)
    runtime.receive_telemetry(
        _telemetry_packet(
            commissioned=False,
            eeprom_p=ep,
            live_p=ep,
            volt_deci_v=[79, 71, 0] + [78] * (wire.COUNT - 3),
            temp_c=[35, 67, 0] + [36] * (wire.COUNT - 3),
            load_permille=[310, -520, 0] + [0] * (wire.COUNT - 3),
        )
    )
    st = runtime.status()
    assert st["servo_gains"][0]["known"] is True and st["servo_gains"][0]["eeprom_p"] == 12
    assert st["servo_gains"][2]["known"] is False
    assert st["battery_min_v"] == 7.1
    assert st["servo_max_temp_c"] == 67
    assert st["servo_max_load_pct"] == 52.0
    assert st["telemetry_age_ms"] == 0.0


def test_split_gain_import_and_legacy_motor_json_enrichment(tmp_path):
    src = tmp_path / "src_run"
    make_mimic_export(src, frames=4)
    (src / "motor.json").write_text(
        json.dumps(
            {
                "motor": "hd1910M",
                "kp_fw_legs": 12.4,
                "kp_fw_others": 5.0,
                "kp_fw": 5.0,
                "delay_min_ms": 12.0,
                "delay_max_ms": 32.0,
                "delay_nominal_ms": 16.0,
            }
        ),
        encoding="utf-8",
    )
    # Write a legacy policy.json that only recorded scalar kp_fw=5.0, and verify parse_spec enriches it from motor.json.
    doc = load_document(src)
    doc["actuator"] = {"motor": "hd1910M", "kp_fw": 5.0}
    spec = parse_spec(src, doc)
    assert spec.actuator["kp_fw_legs"] == 12.4
    assert spec.actuator["kp_fw_others"] == 5.0
    assert spec.actuator["delay_min_ms"] == 12.0
    assert spec.actuator["delay_max_ms"] == 32.0
    assert spec.actuator["delay_nominal_ms"] == 16.0

    # Also verify SuperMimic CSV kp_fw_per_joint format parses cleanly without JSONDecodeError.
    from mozi.policy.spec import import_supermimic
    from test_supermimic_policy import ACTION_JOINTS, make_supermimic_export

    sm_dir = tmp_path / "sm_split_csv"
    kp_csv = ",".join("12.4" if j in LEG_JOINTS else "5.0" for j in ACTION_JOINTS)
    make_supermimic_export(
        sm_dir,
        frames=4,
        contract_overrides={
            "firmware_kp": "5.0",
            "kp_fw_legs": "12.4",
            "kp_fw_others": "5.0",
            "kp_fw_per_joint": kp_csv,
        },
    )
    contract = json.loads((sm_dir / "policy_contract.json").read_text(encoding="utf-8"))
    translated = import_supermimic(sm_dir, contract)
    assert translated["actuator"]["kp_fw_legs"] == 12.4
    assert translated["actuator"]["kp_fw_others"] == 5.0
    assert translated["actuator"]["kp_fw_per_joint"]["left_knee"] == 12.4
    assert translated["actuator"]["kp_fw_per_joint"]["head"] == 5.0


def test_auto_ram_gains_sync_on_play_and_revert_on_disarm(tmp_path):
    src = tmp_path / "src_run"
    make_mimic_export(src, frames=4)
    bundle = load_bundle(src)
    bundle.spec = replace(bundle.spec, actuator={"motor": "hd1910M", "kp_fw_legs": 12.4, "kp_fw_others": 5.0})

    runtime, clock = ready_runtime((0, -1, 0))
    runtime.policies = {bundle.name: bundle}
    finish_ramp(runtime, clock)

    runtime.set_mode("play", bundle.name)
    gain_msgs = [payload for topic, payload in runtime.bridge.sent if topic == "mozi_live_gains"]
    assert len(gain_msgs) == 1
    magic, seq, *vals = wire.LIVE_GAINS.unpack(gain_msgs[-1])
    assert magic == b"MZG1" and seq == 1
    p_vals = vals[: wire.COUNT]
    for idx, name in enumerate(MOTOR_TO_ID):
        assert p_vals[idx] == (12 if name in LEG_JOINTS else 5)
    assert runtime.status()["live_gains_active"] is True

    # Disarming reverts RAM gains to EEPROM (all P = 0).
    runtime.set_mode("disarmed")
    gain_msgs = [payload for topic, payload in runtime.bridge.sent if topic == "mozi_live_gains"]
    assert len(gain_msgs) == 2
    _, seq2, *vals2 = wire.LIVE_GAINS.unpack(gain_msgs[-1])
    assert seq2 == 2 and all(v == 0 for v in vals2[: wire.COUNT])
    assert runtime.status()["live_gains_active"] is False

    # Per-joint P-only BAM RAM profile (e.g. hip_roll P=20, hip_pitch/knee P=16, ankle/yaw P=14, arm/head P=8; D untouched=255).
    kp_map = {name: (20.0 if "hip_roll" in name else 14.0 if name in LEG_JOINTS else 8.0) for name in MOTOR_TO_ID}
    bundle.spec = replace(bundle.spec, actuator={"motor": "hd1910M", "kp_fw_per_joint": kp_map})
    finish_ramp(runtime, clock)
    runtime.set_mode("play", bundle.name)
    gain_msgs = [payload for topic, payload in runtime.bridge.sent if topic == "mozi_live_gains"]
    assert len(gain_msgs) == 3
    magic3, seq3, *vals3 = wire.LIVE_GAINS.unpack(gain_msgs[-1])
    assert magic3 == b"MZG1" and seq3 == 3
    p_vals3 = vals3[: wire.COUNT]
    d_vals3 = vals3[wire.COUNT :]
    for idx, name in enumerate(MOTOR_TO_ID):
        assert p_vals3[idx] == int(kp_map[name])
        assert d_vals3[idx] == 255


def test_playback_health_summary_and_missing_drop_counters(tmp_path):
    src = tmp_path / "src_run"
    make_mimic_export(src, frames=4)
    bundle = load_bundle(src)

    runtime, clock = ready_runtime((0, -1, 0))
    runtime.policies = {bundle.name: bundle}
    finish_ramp(runtime, clock)
    runtime.set_mode("play", bundle.name)
    clock.now += bundle.spec.ramp_s + bundle.spec.settle_s
    runtime.received_at = runtime.imu_received_at = clock.now
    runtime.tick()

    # Inject one degraded missing-joint feedback packet (index 1 = ID 11) and one peak load telemetry packet during play.
    runtime.receive(
        _state_with_imu(
            sequence=999,
            sample_us=500000,
            imu_us=500000,
            flags=wire.IMU_OK | wire.BRIDGE_OK | wire.HARDWARE_READY | wire.ENABLED | wire.FEEDBACK_DEGRADED,
            reserved=10,
            mask=wire.ALL_MASK & ~(1 << 1),
        )
    )
    runtime.receive_telemetry(_telemetry_packet(load_permille=[0, -640] + [0] * (wire.COUNT - 2)))
    assert runtime.status()["servo_missing_counts"][1] == 1

    # Sustain attitude violation past PLAY_FALL_ABORT_S -> safe hold + "fail" verdict summary.
    force_body_gravity(runtime, [0.0, 0.85, -0.52])
    runtime.tick()
    clock.now += PLAY_FALL_ABORT_S + 0.05
    runtime.received_at = runtime.imu_received_at = clock.now
    runtime.tick()

    assert runtime.mode == "hold"
    last = runtime.status()["last_playback"]
    assert last["reason"] == "attitude_limit"
    summary = last["summary"]
    assert summary["verdict"] == "fail"
    assert summary["max_tilt_deg"] > 45.0
    assert summary["max_load_pct"] == 64.0 and summary["max_load_joint"] == list(MOTOR_TO_ID)[1]
    assert summary["offline_ticks"][str(list(MOTOR_TO_ID.values())[1])] == 1
    assert len(summary["top_lag_joints"]) == 3


@pytest.mark.imu_from_state
def test_stationary_gyro_drift_warning():
    runtime, clock = ready_runtime((0, -1, 0))
    seq = 100
    t_us = 1_000_000
    drift = GYRO_DRIFT_WARN_RAD_S + 0.01
    steps = int(GYRO_DRIFT_STATIONARY_S / 0.05) + 5
    for _ in range(steps):
        clock.now += 0.05
        t_us += 50_000
        seq += 1
        runtime.receive(
            _state_with_imu(
                sequence=seq,
                sample_us=t_us,
                imu_us=t_us,
                flags=wire.IMU_OK | wire.BRIDGE_OK | wire.HARDWARE_READY,
                acc=(0.0, -1.0, 0.0),
                gyro=(drift, 0.0, 0.0),
            )
        )
    warn = runtime.status()["gyro_drift_warning"]
    assert warn["drifting"] is True and warn["norm_rad_s"] >= GYRO_DRIFT_WARN_RAD_S


def test_policy_hot_reload_and_delete(tmp_path):
    policy_root = tmp_path / "policies"
    policy_root.mkdir()
    runtime, clock = ready_runtime((0, -1, 0))
    runtime.policy_root = policy_root

    # Reload while empty.
    res0 = runtime.reload_policies()
    assert res0["policies"] == [] and res0["policy_errors"] == {}

    # Add a bundle on disk and hot-reload without restarting Runtime.
    make_mimic_export(policy_root / "kick_v1", frames=4)
    res1 = runtime.reload_policies()
    assert [p["name"] for p in res1["policies"]] == ["kick_v1"]

    # Refused while armed.
    finish_ramp(runtime, clock)
    with pytest.raises(ValueError, match="Disarm"):
        runtime.reload_policies()
    with pytest.raises(ValueError, match="Disarm"):
        runtime.delete_policy("kick_v1")

    # Disarm -> path traversal rejected -> legitimate delete succeeds.
    runtime.set_mode("disarmed")
    with pytest.raises(ValueError, match="Invalid policy name"):
        runtime.delete_policy("../escape")
    res2 = runtime.delete_policy("kick_v1")
    assert res2["policies"] == [] and not (policy_root / "kick_v1").exists()
