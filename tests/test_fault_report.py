"""Plain-language report for web-exported diagnostics (mozi.capture_analysis.fault_report)."""
import json
from pathlib import Path
import re

from mozi import constants, wire
from mozi.capture_analysis import fault_report

ROOT = Path(__file__).resolve().parents[1]
JOINTS = list(constants.MOTOR_TO_ID)
IDS = list(constants.MOTOR_TO_ID.values())


def export(**overrides):
    """A status-only export of a robot disarmed in walk by an MCU fault."""
    data = {
        "exported_at": "2026-12-03T03:37:16.451Z", "name": "mozi", "servo_model": "Feetech 1910",
        "joints": JOINTS, "ids": IDS, "mode": "disarmed",
        "fault": "Safety fault: mcu_fault",
        "fault_details": {"blockers": ["mcu_fault"], "mode": "walk", "policy_steps": 920,
                          "mcu_command_sequence": 1001, "offline_ids": []},
        "mcu_diagnostic": {"fault_count": 1, "fault_command_sequence": 1000, "fault_names": ["joints_missing"],
                           "fault_offline_ids": [24, 25], "fault_host_age_us": 15000, "fault_imu_age_us": 200,
                           "rejected_count": 0, "rejection_names": [], "bridge_reconnects": 0},
        "servo_missing_counts": [0] * len(IDS),
        "servo_voltages_v": [8.1] * len(IDS), "servo_temps_c": [30] * len(IDS),
        "battery_low_warn_v": 7.2, "servo_temp_warn_c": 65,
    }
    data.update(overrides)
    return data


def titles(findings, level=None):
    return [f["title"] for f in findings if level is None or f["level"] == level]


def text(findings):
    return "\n".join(line for f in findings for line in [f["title"], *f["details"], *f["checks"]])


def test_thresholds_match_firmware_and_host():
    config = (ROOT / "sketch" / "mozi_config.h").read_text()

    def firmware(name):
        return int(re.search(rf"constexpr \w+ {name} = (\d+);", config).group(1))

    assert fault_report.SERVO_MISSING_CONFIRM_CYCLES == firmware("SERVO_MISSING_CONFIRM_CYCLES")
    assert fault_report.SERVO_FEEDBACK_MAX_AGE_MS * 1000 == firmware("SERVO_FEEDBACK_MAX_AGE_US")
    assert fault_report.SERVO_FEEDBACK_MAX_AGE_MS == round(constants.SERVO_FEEDBACK_MAX_AGE_S * 1000)
    assert fault_report.HOST_STALE_MS * 1000 == firmware("HOST_STALE_US")
    assert fault_report.IMU_STALE_MS * 1000 == firmware("IMU_STALE_US")


def test_every_mcu_fault_reason_has_an_explanation():
    report = fault_report.Report("en")
    joints = fault_report.Joints(export(), report)
    for name in wire.MCU_FAULT_REASONS.values():
        title, details, checks = fault_report.explain_mcu_fault(name, {"fault_offline_ids": [24]}, {}, report, joints)
        assert name in title and details and checks


def test_ankle_pair_dropout_points_at_the_knee_to_ankle_cable():
    counts = [0] * len(IDS)
    counts[IDS.index(24)], counts[IDS.index(25)] = 5667, 5671
    findings = fault_report.analyze(export(servo_missing_counts=counts), "en")
    assert titles(findings, "fault") == ["Servo feedback lost (joints_missing)"]
    report = text(findings)
    assert "between ID 23 right_knee and ID 24 right_ankle_pitch" in report
    assert "always drop together" in report
    assert "match the IDs of this disarm" in report
    assert "status-only export" in report


def test_many_limbs_at_once_points_at_power_or_bus():
    diagnostic = {**export()["mcu_diagnostic"], "fault_offline_ids": [10, 11, 20, 21, 30, 40]}
    findings = fault_report.analyze(export(mcu_diagnostic=diagnostic), "en")
    assert "whole bus or the power supply" in text(findings)


def test_stale_mcu_latch_is_flagged():
    diagnostic = {**export()["mcu_diagnostic"], "fault_command_sequence": 10}
    findings = fault_report.analyze(export(mcu_diagnostic=diagnostic), "en")
    assert "may be from an earlier fault" in text(findings)


def test_host_blockers_and_other_faults():
    findings = fault_report.analyze(export(
        fault="Safety fault: joints_offline, attitude_limit",
        fault_details={"blockers": ["joints_offline", "attitude_limit"], "mode": "play", "offline_ids": [14]}), "en")
    report = text(findings)
    assert "Host safety check failed" in titles(findings, "fault")
    assert "ID 14 left_ankle_pitch" in report and "fall limit" in report

    runaway = fault_report.analyze(export(fault="Policy runaway guard: raw (max |raw| 4.00 rad at knee)"), "en")
    assert titles(runaway, "fault") == ["Policy runaway guard"]
    restarted = fault_report.analyze(export(fault="MCU stream restarted"), "en")
    assert "brownout" in text(restarted)
    healthy = fault_report.analyze(export(fault="", fault_details={}, mode="hold"), "en")
    assert titles(healthy, "fault") == []


def test_servo_error_status_is_not_blamed_on_the_cable():
    errors = [{"id": 21, "recent": [], "seen": ["overload"], "count": 25}]
    findings = fault_report.analyze(export(fault="", fault_details={}, mode="hold", servo_errors=errors), "en")
    assert titles(findings, "warn") == ["Servos reported an error status (does not disarm)"]
    assert "ID 21 right_hip_roll answered with an error status: overload, 25 frames" in text(findings)
    # Firmware without the status bytes counted such replies as missing.
    old = {"counters": {"no_valid_response": 26, "checksum_errors": 1, "device_errors": 25}}
    assert "counted them as missing" in text(fault_report.analyze(export(servo_diagnostic=old), "en"))


def test_low_voltage_and_heat_are_reported():
    voltages, temps = [8.1] * len(IDS), [30] * len(IDS)
    voltages[3], temps[5] = 6.9, 70
    findings = fault_report.analyze(export(servo_voltages_v=voltages, servo_temps_c=temps), "en")
    assert any(title.startswith("Low voltage") for title in titles(findings))
    assert "Servos running hot" in titles(findings)


def test_cli_prints_chinese_report(tmp_path, capsys):
    path = tmp_path / "mozi-diagnostics.json"
    path.write_text(json.dumps(export()), encoding="utf-8")
    fault_report.main([str(path)])
    out = capsys.readouterr().out
    assert "卸力原因：舵机反馈丢失（joints_missing）" in out
    assert "ID 23 right_knee（右膝） → ID 24 right_ankle_pitch（右踝俯仰）" in out
    fault_report.main([str(path), "--json", "--lang", "en"])
    assert json.loads(capsys.readouterr().out)[0]["level"] == "fault"
