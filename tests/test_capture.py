"""Opt-in recording must stay off by default and never block or alter control."""

import json
import queue

import pytest

from mozi.capture import Capture, CAPTURE_MAX_SECONDS, CAPTURE_PROFILES
from mozi.constants import OBSERVATION_DOF_ORDER
from mozi.diagnostics import Diagnostics
from mozi.runtime import Runtime
from test_runtime import Bridge, Clock
from test_wire import state_packet


class ManualClock(Clock):
    def advance(self, seconds):
        self.now += seconds


def recording_runtime(directory):
    """Keep every recorded session inside the test directory, never the repo logs."""
    clock = ManualClock()
    runtime = Runtime(Bridge(), clock, diagnostics=Diagnostics(clock, capture_directory=directory))
    runtime.receive(state_packet())
    return runtime


def drain(capture):
    """Wait for the writer thread without a timed sleep in the test body."""
    capture.worker.join(timeout=5.0)
    assert not capture.worker.is_alive()


def test_recording_is_off_until_requested(tmp_path):
    capture = Capture(ManualClock(), tmp_path)
    snapshot = capture.snapshot()
    assert not snapshot["enabled"] and snapshot["state"] == "idle"
    assert snapshot["session_id"] is None and not snapshot["download_ready"]
    # Producers call these on every sample; neither may raise or record while idle.
    assert not capture.wants("imu")
    capture.submit("imu", {"sample_us": 1})
    assert capture.snapshot()["accepted"] == {}
    with pytest.raises(ValueError, match="Stop capture"):
        capture.download_path()
    assert not list(tmp_path.glob("*.jsonl"))


def test_capture_directory_is_absolute_for_the_web_process(tmp_path, monkeypatch):
    # The web process runs with cwd python/ and serves the path this (control) process returns; a relative
    # logs/captures path made /api/capture/download answer 500.
    monkeypatch.chdir(tmp_path)
    capture = Capture(ManualClock(), "logs/captures")
    assert capture.directory == tmp_path / "logs" / "captures"


@pytest.mark.parametrize("duration", [0, -1, CAPTURE_MAX_SECONDS + 1, True, "60", None])
def test_invalid_duration_and_profile_are_rejected(tmp_path, duration):
    capture = Capture(ManualClock(), tmp_path)
    with pytest.raises(ValueError):
        capture.start({}, duration_s=duration)
    with pytest.raises(ValueError, match="profile"):
        capture.start({}, profile="everything")
    assert not capture.enabled


def test_session_writes_metadata_records_and_counters(tmp_path):
    clock = ManualClock()
    capture = Capture(clock, tmp_path)
    capture.start({"run_id": "abc"}, profile="full", duration_s=30)
    assert capture.snapshot()["state"] == "recording"
    assert capture.wants("policy")
    capture.submit("policy", {"observation": [0.0, 1.0], "raw_action": [0.5]})
    capture.stop()
    drain(capture)
    snapshot = capture.snapshot()
    assert snapshot["state"] == "complete" and snapshot["reason"] == "user"
    assert snapshot["download_ready"] and not snapshot["error"]
    records = [json.loads(line) for line in capture.download_path().read_text().splitlines()]
    assert records[0]["type"] == "metadata" and records[0]["run_id"] == "abc"
    assert records[0]["rates_hz"] == CAPTURE_PROFILES["full"]
    assert records[1]["type"] == "policy" and records[1]["raw_action"] == [0.5]
    assert records[1]["session_id"] == snapshot["session_id"]
    assert records[-1]["type"] == "capture_end" and records[-1]["accepted"]["policy"] == 1


def test_rate_limit_samples_without_dropping_submitted_records(tmp_path):
    clock = ManualClock()
    capture = Capture(clock, tmp_path)
    capture.start({}, profile="balanced", duration_s=30)
    period = 1.0 / CAPTURE_PROFILES["balanced"]["imu"]
    assert capture.wants("imu")
    clock.advance(period / 2)
    assert not capture.wants("imu")
    clock.advance(period)
    assert capture.wants("imu")
    assert capture.snapshot()["sampled_out"] == 1
    capture.stop()
    drain(capture)


def test_duration_limit_stops_admitting_without_an_error(tmp_path):
    clock = ManualClock()
    capture = Capture(clock, tmp_path)
    capture.start({}, duration_s=10)
    clock.advance(11)
    assert not capture.wants("imu")
    assert capture.snapshot()["reason"] == "duration_limit"
    drain(capture)
    assert capture.snapshot()["state"] == "complete"


def test_a_full_queue_drops_instead_of_blocking(tmp_path):
    """Arm the producer path with no writer, so nothing can drain the bounded queue."""
    capture = Capture(ManualClock(), tmp_path)
    capture.enabled = True
    capture.session_id = "test"
    capture.queue = queue.Queue(maxsize=1)
    capture.queue.put_nowait({"type": "imu"})
    capture.submit("imu", {"overflow": True})
    snapshot = capture.snapshot()
    assert snapshot["dropped"] == 1 and "imu" not in snapshot["accepted"]


def test_restarting_before_the_writer_finishes_is_refused(tmp_path):
    capture = Capture(ManualClock(), tmp_path)
    capture.start({}, duration_s=30)
    with pytest.raises(ValueError, match="stop and wait"):
        capture.start({}, duration_s=30)
    capture.stop()
    drain(capture)
    capture.start({}, duration_s=30)
    capture.stop()
    drain(capture)


def test_retention_keeps_only_recorder_owned_files(tmp_path):
    clock = ManualClock()
    unrelated = tmp_path / "operator-notes.jsonl"
    tmp_path.mkdir(parents=True, exist_ok=True)
    unrelated.write_text("keep me\n")
    sessions = []
    for _ in range(4):
        capture = Capture(clock, tmp_path)
        capture.start({}, duration_s=30)
        capture.stop()
        drain(capture)
        sessions.append(capture.path)
    assert unrelated.exists(), "retention must not touch files the recorder does not own"
    assert len(list(tmp_path.glob("mozi-capture-*.jsonl"))) == 3
    # Retention runs before the current file is created, so this session always survives.
    assert sessions[-1].exists()
    assert sum(not path.exists() for path in sessions) == 1


def test_runtime_capture_is_off_until_requested(tmp_path):
    runtime = recording_runtime(tmp_path)
    assert runtime.status()["capture"]["enabled"] is False
    for _ in range(3):
        runtime.tick()
    assert runtime.capture.snapshot()["accepted"] == {}
    assert not list(tmp_path.glob("*.jsonl"))


def test_configure_capture_validates_input_and_keeps_control_state(tmp_path):
    runtime = recording_runtime(tmp_path)
    for bad in [1, "true", None, 0]:
        with pytest.raises(ValueError, match="boolean"):
            runtime.configure_capture(bad)
    with pytest.raises(ValueError, match="profile"):
        runtime.configure_capture(True, profile="everything")
    assert not runtime.capture.enabled
    before = runtime.status()
    snapshot = runtime.configure_capture(True, profile="balanced", duration_s=5)
    assert snapshot["enabled"] and snapshot["profile"] == "balanced"
    after = runtime.status()
    for key in ("mode", "kp", "targets", "policy_steps", "fault", "health_blockers"):
        assert before[key] == after[key], key
    runtime.configure_capture(False)
    drain(runtime.capture)


def test_capture_metadata_describes_the_replay_contract(tmp_path):
    runtime = recording_runtime(tmp_path)
    runtime.configure_capture(True, duration_s=5)
    runtime.tick()
    runtime.configure_capture(False)
    drain(runtime.capture)
    records = [json.loads(line) for line in runtime.capture.download_path().read_text().splitlines()]
    metadata = records[0]
    assert metadata["observation_dof_order"] == OBSERVATION_DOF_ORDER
    assert metadata["joints"] == runtime.status()["joints"]
    assert metadata["action_scale"] == 1.0
    assert metadata["units"]["gyro"] == "rad/s"
    assert metadata["policy_gyro_frame"] == "policy_sensor"
    assert metadata["policy_gyro_filter"] == "none"
    assert metadata["servo_model"] == "Feetech 1910"
    assert metadata["imu_model"] == "QMI8658"
    assert metadata["servo_gain_mode"] == "eeprom"
    assert metadata["current_feedback_available"] is False
    assert metadata["software_current_protection_available"] is False
    assert metadata["imu_mount_quaternion_role"] == "virtual_policy_sensor_to_body"
    assert metadata["model_sha256"] and metadata["imu_mount_quaternion"]
    assert metadata["fusion_method"] == runtime.status()["fusion_method"]
    assert metadata["initial_state"]["mode"] == "disarmed"
    # One tick with no motion still records the command it actually sent.
    assert any(record["type"] == "command" for record in records[1:])


def test_first_mcu_transaction_capture_is_opt_in(tmp_path):
    from mozi import wire
    runtime = recording_runtime(tmp_path)
    n = wire.COUNT
    packet = wire.TRACE.pack(b"MZT1", 42, 100, 110, 120, 1,
                             *([0.5] * n), *range(4 * n))
    runtime.receive_trace(packet)
    assert not runtime.capture.snapshot()["accepted"]
    runtime.configure_capture(True, duration_s=5)
    assert runtime.bridge.sent[-1] == ("mozi_trace_config", wire.TRACE_CONFIG.pack(5000))
    runtime.receive_trace(packet)
    runtime.configure_capture(False)
    assert runtime.bridge.sent[-1] == ("mozi_trace_config", wire.TRACE_CONFIG.pack(0))
    drain(runtime.capture)
    records = [json.loads(line) for line in runtime.capture.download_path().read_text().splitlines()]
    trace = next(item for item in records if item["type"] == "mcu_trace")
    assert trace["command_sequence"] == 42 and trace["mask"] == 1
    assert trace["goal_raw"] == list(range(n))


def test_writer_runs_in_a_child_process_and_keeps_record_order(tmp_path):
    """JSON formatting/disk I/O happen in capture_writer.py; the file content is unchanged JSONL."""
    capture = Capture(ManualClock(), tmp_path)
    capture.start({"run_id": "child"}, profile="lite", duration_s=30)
    for index in range(200):
        capture.submit("policy", {"index": index, "observation": [0.1 * index] * 63})
    capture.stop()
    drain(capture)
    snapshot = capture.snapshot()
    assert snapshot["state"] == "complete" and snapshot["writer_mode"] == "subprocess"
    assert snapshot["written"] == 202 and snapshot["dropped"] == 0
    records = [json.loads(line) for line in capture.download_path().read_text().splitlines()]
    assert [r["index"] for r in records[1:-1]] == list(range(200))
    assert records[0]["rates_hz"] == CAPTURE_PROFILES["lite"]


def test_non_builtin_values_fall_back_to_json(tmp_path):
    import numpy as np
    capture = Capture(ManualClock(), tmp_path)
    capture.start({}, duration_s=30)
    capture.submit("imu", {"value": np.float64(0.25)})
    capture.stop()
    drain(capture)
    records = [json.loads(line) for line in capture.download_path().read_text().splitlines()]
    assert records[1]["value"] == 0.25 and capture.snapshot()["state"] == "complete"


def test_byte_limit_in_the_child_stops_capture(tmp_path, monkeypatch):
    import mozi.capture as module
    monkeypatch.setattr(module, "CAPTURE_MAX_BYTES", 4000)
    capture = Capture(ManualClock(), tmp_path)
    capture.start({}, duration_s=30)
    for index in range(100):
        capture.submit("policy", {"index": index, "observation": [0.5] * 63})
    drain(capture)
    snapshot = capture.snapshot()
    assert snapshot["reason"] == "byte_limit" and snapshot["state"] == "complete"
    assert capture.path.stat().st_size <= 4000


@pytest.mark.parametrize("profile, kept_at_least, kept_at_most", [("sweep", 199, 200), ("full", 90, 140)])
def test_sweep_profile_keeps_every_jittery_10ms_feedback_packet(tmp_path, profile, kept_at_least, kept_at_most):
    clock = ManualClock()
    capture = Capture(clock, tmp_path)
    capture.start({}, profile=profile, duration_s=30)
    kept = 0
    for k in range(200):                       # 100 Hz feedback, alternately 0.5 ms early / late
        clock.advance(0.0095 if k % 2 else 0.0105)
        kept += capture.wants("feedback")
    assert kept_at_least <= kept <= kept_at_most
    capture.stop()
    drain(capture)
