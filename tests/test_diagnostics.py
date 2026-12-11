"""Exercise fault evidence and bounded logging without robot hardware."""

import json
from dataclasses import replace

import pytest

from mozi import diagnostics, wire
from mozi.diagnostics import Diagnostics
from test_runtime import Clock, ready_runtime, finish_ramp
from test_wire import state_packet


def events(runtime):
    return runtime.diagnostics.snapshot()["events"]


def test_watchdog_timing_and_fault_context_survive_ring_rollover():
    runtime, clock = ready_runtime()
    runtime._send(wire.ARM)
    first = runtime.command_history[-1]
    clock.now += 0.12
    runtime.receive(state_packet(sequence=2, sample_us=20000))
    runtime._send(wire.ARM)
    record = runtime.command_history[-1]
    assert record["send_gap_ms"] == pytest.approx(120)
    assert record["feedback_age_ms"] == pytest.approx(0)
    assert record["send_duration_ms"] == pytest.approx(0)
    arrival = runtime.feedback_history[-1]
    assert arrival["sample_interval_ms"] == pytest.approx(10)
    assert arrival["arrival_excess_ms"] == pytest.approx(110)
    runtime.receive_diagnostic(wire.DIAGNOSTIC.pack(
        wire.DIAGNOSTIC_MAGIC, 1, 200000, first["sequence"], wire.ALL_MASK,
        2, 150973, 2168, 7, record["sequence"], 8, 19, 1))
    context = runtime.mcu_fault_contexts[-1]
    assert context["command"] == first
    assert record in context["recent_commands"]
    assert arrival in context["recent_feedback"]
    for index in range(diagnostics.COMMAND_HISTORY_SIZE + 1):
        runtime.receive(state_packet(sequence=index + 3, sample_us=30000 + index * 10000))
        runtime._send(wire.DISARM)
    assert first not in runtime.command_history
    assert first in context["recent_commands"]
    assert arrival in context["recent_feedback"]
    assert len(runtime.feedback_history) == diagnostics.COMMAND_HISTORY_SIZE


def test_feedback_timing_handles_mcu_timestamp_wrap():
    runtime, clock = ready_runtime()
    runtime.receive(state_packet(sequence=2, sample_us=0xFFFFF000))
    clock.now += 0.01
    runtime.receive(state_packet(sequence=3, sample_us=(0xFFFFF000 + 10000) & 0xFFFFFFFF))
    assert runtime.feedback_history[-1]["sample_interval_ms"] == pytest.approx(10)
    assert runtime.feedback_history[-1]["arrival_excess_ms"] == pytest.approx(0)


def test_history_queue_and_rate_limit_are_bounded():
    clock = Clock()
    logger = Diagnostics(clock)
    for index in range(diagnostics.LOG_QUEUE_SIZE + 5):
        logger.emit("sample", value=index)
    snapshot = logger.snapshot()
    assert len(snapshot["events"]) == diagnostics.EVENT_HISTORY_SIZE
    assert snapshot["log_drops"] == 5
    assert logger.queue.qsize() == diagnostics.LOG_QUEUE_SIZE
    assert all(event["run_id"] == snapshot["run_id"] for event in snapshot["events"])
    assert snapshot["events"][-1]["event_id"] == diagnostics.LOG_QUEUE_SIZE + 5
    logger.emit("limited", interval=1)
    sequence = logger.sequence
    logger.emit("limited", interval=1)
    assert logger.sequence == sequence
    clock.now += 1
    logger.emit("limited", interval=1)
    assert logger.sequence == sequence + 1
    assert "events" not in logger.snapshot(include_events=False)


def test_async_output_survives_nonserializable_event(tmp_path):
    logger = Diagnostics()
    logger.emit("bad_sample", value=float("nan"))
    logger.emit("after_bad_sample", value=42)
    path = tmp_path / "logs" / "runtime.jsonl"
    logger.start(path)
    logger.close()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert records[0]["event"] == "log_serialization_failed"
    assert records[0]["original_event"] == "bad_sample"
    assert records[1]["event"] == "after_bad_sample"
    assert not logger.worker.is_alive()


def test_unwritable_log_falls_back_to_stderr(tmp_path, capsys):
    parent = tmp_path / "not_a_directory"
    parent.write_text("occupied")
    logger = Diagnostics()
    logger.start(parent / "runtime.jsonl")
    logger.emit("still_logging")
    logger.close()
    records = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert [record["event"] for record in records] == ["log_file_unavailable", "still_logging"]


def test_log_rotation_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "LOG_FILE_BYTES", 600)
    monkeypatch.setattr(diagnostics, "LOG_BACKUP_COUNT", 2)
    logger = Diagnostics()
    for index in range(20):
        logger.emit("rotate", index=index)
    path = tmp_path / "runtime.jsonl"
    logger.start(path)
    logger.close()
    assert len(list(tmp_path.glob("runtime.jsonl*"))) == 3
    assert json.loads(path.read_text().splitlines()[-1])["event"] == "logging_ready"


def test_walk_chain_and_fault_evidence_survive_feedback_recovery():
    runtime, clock = ready_runtime((0, -1, 0))
    finish_ramp(runtime, clock)
    runtime.set_mode("walk")
    runtime.tick()
    runtime.tick()
    names = [event["event"] for event in events(runtime)]
    for name in ("mode_request", "mode_accepted", "policy_inference_begin",
                 "policy_inference_end", "policy_action_committed", "command_submitted"):
        assert name in names
    assert names.index("policy_inference_begin") < names.index("policy_action_committed")
    assert "events" not in runtime.status()["diagnostics"]
    assert runtime.diagnostic_report()["diagnostics"]["events"] == events(runtime)
    clock.now += 1
    runtime.tick()
    fault = runtime.status()["fault_details"]
    assert "feedback_stale" in fault["blockers"]
    assert fault["mode"] == "walk"
    assert fault["sent_command_sequence"] > 0
    assert "events" not in fault
    assert "fault_events" not in runtime.status()
    assert runtime.diagnostic_report()["fault_events"][-1]["event"] == "safety_fault"
    runtime.received_at = runtime.imu_received_at = clock.now
    runtime.feedback = replace(runtime.feedback, flags=wire.BRIDGE_OK | wire.IMU_OK | wire.HARDWARE_READY)
    runtime.tick()
    assert runtime.status()["fault_details"] == fault
    assert runtime.mode == "disarmed"
    for index in range(diagnostics.EVENT_HISTORY_SIZE):
        runtime.diagnostics.emit("after_recovery", index=index)
    assert runtime.diagnostic_report()["fault_events"][-1]["event"] == "safety_fault"
    assert not any(event["event"] == "safety_fault" for event in events(runtime))


def test_mcu_diagnostics_optional_latched_and_validated():
    runtime, clock = ready_runtime()
    assert runtime.status()["mcu_diagnostic"] is None
    values = [1, 100, 22, wire.ALL_MASK, 2, 160000, 5000, 3, 23, 8, 19, 1]
    payload = wire.DIAGNOSTIC.pack(wire.DIAGNOSTIC_MAGIC, *values)
    runtime.receive_diagnostic(payload)
    assert runtime.mcu_diagnostic["fault_names"] == ["host_watchdog"]
    assert runtime.mcu_diagnostic["rejection_names"] == ["echoed_sample_expired"]
    count = len(events(runtime))
    clock.now += 1
    runtime.receive_diagnostic(payload)
    assert len(events(runtime)) == count
    assert runtime.status()["mcu_diagnostic_age_ms"] == 0
    runtime.receive_diagnostic(b"invalid")
    assert events(runtime)[-1]["event"] == "mcu_diagnostic_invalid"
    assert runtime.mcu_diagnostic["fault_command_sequence"] == 22
    with pytest.raises(ValueError, match="magic"):
        wire.decode_diagnostic(b"BAD!" + payload[4:])


def test_rejections_and_transport_failure_have_evidence():
    runtime, _ = ready_runtime()
    with pytest.raises(ValueError):
        runtime.set_mode("walk")
    assert events(runtime)[-1]["event"] == "mode_rejected"
    runtime.receive(b"bad")
    runtime.receive_imu(b"bad")
    assert [event["event"] for event in events(runtime)[-2:]] == ["feedback_invalid", "imu_invalid"]

    def fail_notify(*args):
        raise OSError("bridge disconnected")

    runtime.bridge.notify = fail_notify
    with pytest.raises(OSError):
        runtime.tick()
    failure = events(runtime)[-1]
    assert failure["event"] == "command_send_failed"
    assert failure["error"] == "bridge disconnected"
    assert "feedback_age_ms" in failure


def test_delayed_mcu_fault_correlates_frozen_wire_command_and_policy():
    runtime, clock = ready_runtime((0, -1, 0))
    finish_ramp(runtime, clock)
    runtime.set_mode("walk")
    runtime.tick()
    runtime.tick()
    command = runtime.command_history[-1]
    packed = wire.COMMAND.unpack(runtime.bridge.sent[-1][1])
    assert command["targets_rad"] == list(packed[wire.COMMAND_HEADER_FIELDS:])
    assert command["sample_us"] == packed[2]
    assert len(command["policy"]["observation"]) == 63
    assert len(command["policy"]["raw_action"]) == 18
    assert command["policy"]["policy_steps"] == 1
    runtime.feedback = replace(runtime.feedback, flags=runtime.feedback.flags | wire.FAULT)
    runtime.tick()
    assert runtime.mode == "disarmed"
    for _ in range(diagnostics.COMMAND_HISTORY_SIZE + 1):
        runtime._send(wire.DISARM)
    assert len(runtime.command_history) == diagnostics.COMMAND_HISTORY_SIZE
    assert command not in runtime.command_history
    assert command in runtime.fault_command_history
    payload = wire.DIAGNOSTIC.pack(wire.DIAGNOSTIC_MAGIC, 1, 100, command["sequence"], wire.ALL_MASK,
                                   64, 919, 1693, 0, 0, 0, 19, 1)
    runtime.receive_diagnostic(payload)
    context = runtime.diagnostic_report()["mcu_fault_contexts"][-1]
    assert context["command"] == command
    assert context["diagnostic"]["fault_names"] == ["invalid_goal"]
    assert events(runtime)[-1]["event"] == "mcu_fault_context"
    runtime.receive_diagnostic(payload)
    assert len(runtime.mcu_fault_contexts) == 1
    assert not {"command_history", "fault_command_history", "mcu_fault_contexts"} & runtime.status().keys()


def test_target_capture_does_not_clip_or_add_motion_gates():
    runtime, _ = ready_runtime()
    first_joint = next(iter(runtime.targets))
    runtime.targets[first_joint] = 4.0
    runtime._send(wire.POLICY)
    assert runtime.command_history[-1]["targets_rad"][0] == 4.0
    assert wire.COMMAND.unpack(runtime.bridge.sent[-1][1])[wire.COMMAND_HEADER_FIELDS] == 4.0
    assert runtime.command_history[-1]["policy"] is None
    assert runtime.command_history[-1]["kp"] == runtime.kp


def test_command_joint_order_is_explicit():
    runtime, _ = ready_runtime()
    original_order = list(runtime.targets)
    runtime.targets = {name: index / 10 for index, name in reversed(list(enumerate(original_order)))}
    runtime._send(wire.POLICY)
    assert runtime.command_history[-1]["targets_rad"] == pytest.approx([index / 10 for index in range(len(original_order))])


def test_fault_mask_reports_historical_joint_and_unknown_sequence_stays_unknown():
    runtime, _ = ready_runtime()
    runtime.tick()
    # Recorded hardware mask: bit 8 is right hip pitch (now ID 20), not servo ID 8.
    payload = wire.DIAGNOSTIC.pack(wire.DIAGNOSTIC_MAGIC, 2, 42406392, 1590, 524031,
                                   32, 13336, 2247, 0, 0, 0, 19, 1)
    runtime.receive_diagnostic(payload)
    assert runtime.mcu_diagnostic["fault_offline_ids"] == [20]
    context = runtime.mcu_fault_contexts[-1]
    assert context["command"] is None
    assert context["diagnostic"]["fault_names"] == ["joints_missing"]
    assert runtime.status()["mask"] == wire.ALL_MASK
