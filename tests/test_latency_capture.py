"""Latency capture must expose stage/loss evidence without changing robot control."""
import json
import threading

import pytest

from mozi import wire
from mozi.capture_analysis import latency
from mozi.diagnostics import Diagnostics
from mozi.capture import Capture
from test_capture import ManualClock
from test_capture import recording_runtime, drain
from test_runtime import ready_runtime, finish_ramp


def batch(token, events=(), dropped=0, flags=1, emitted=1000):
    return wire.LATENCY_HEADER.pack(b"MZL1",token,len(events),dropped,emitted,flags) + b"".join(
        wire.LATENCY_EVENT.pack(*e) for e in events)


def test_latency_decoder_validates_framing_and_exact_wrapping_timestamps():
    event = (1,42,0xfffffff0,5,29,33,31,2,0,0)
    decoded = wire.decode_latency(batch(7,[event]))
    assert decoded["events"][0]["sample_us"] == 0xfffffff0
    assert decoded["events"][0]["event"] == "goal_written"
    assert not decoded["drained"]
    for bad in [b"",batch(0),batch(7)[:-1],b"BAD!"+batch(7)[4:],
                batch(7,flags=3),batch(7,flags=4),batch(7,[event[:-3]+(99,0,0)]),
                batch(7,[event]*9)]:
        with pytest.raises(ValueError): wire.decode_latency(bad)


def test_latency_profile_records_each_policy_and_drains_mcu_tail(tmp_path):
    runtime = recording_runtime(tmp_path)
    before = runtime.status()
    runtime.configure_capture(True,profile="latency",duration_s=5)
    token = runtime.latency_token
    assert runtime.bridge.sent[-1] == ("mozi_latency_config",wire.LATENCY_CONFIG.pack(b"MZL1",token,5000))
    assert not runtime.status()["capture"]["latency"]["firmware_acknowledged"]
    for index in range(5):
        # Even same-time events are retained; no 20ms minimum-spacing thinning.
        assert runtime.capture.wants("policy")
        runtime.capture.submit("policy",dict(policy_steps=index,observation=[0]*63,raw_action=[.1]*18))
    runtime.receive_latency(batch(token+1))
    assert not runtime.capture.snapshot()["latency_firmware_acknowledged"]
    runtime.receive_latency(batch(token))
    assert runtime.capture.snapshot()["latency_firmware_acknowledged"]
    runtime.configure_capture(False)
    assert not runtime.capture.enabled and runtime.capture.state == "draining_mcu"
    runtime.receive_latency(batch(token,[(1,42,100,110,145,150,149,2,0,0)],dropped=3,flags=2,emitted=2000))
    drain(runtime.capture)
    after = runtime.status()
    for key in ("mode","kp","targets","policy_steps","fault"):
        assert before[key] == after[key]
    records=[json.loads(l) for l in runtime.capture.path.read_text().splitlines()]
    policies=[r for r in records if r["type"]=="policy"]
    assert len(policies)==5 and all("observation" not in r and "raw_action" in r for r in policies)
    assert records[-1]["latency_mcu_drained"] and records[-1]["latency_mcu_dropped"]==3


def test_old_firmware_is_visible_and_capture_does_not_wait_forever(tmp_path,monkeypatch):
    import mozi.capture as capture_module
    monkeypatch.setattr(capture_module,"CAPTURE_MCU_DRAIN_S",.01)
    runtime=recording_runtime(tmp_path)
    runtime.configure_capture(True,profile="latency",duration_s=5)
    runtime.configure_capture(False)
    drain(runtime.capture)
    end=json.loads(runtime.capture.path.read_text().splitlines()[-1])
    assert not end["latency_mcu_drained"] and not end["latency_firmware_acknowledged"]


def test_expiry_notifies_mcu_from_writer_not_control_producer(tmp_path):
    clock=ManualClock();capture=Capture(clock,tmp_path)
    capture.start({},profile="latency",duration_s=1)
    calls=[]
    def stopped():
        calls.append(threading.current_thread().name)
        capture.note_latency_status(0,True)
    capture.on_stop=stopped
    clock.advance(2)
    assert not capture.wants("policy")
    drain(capture)
    assert calls==["mozi-capture"]
    assert capture.snapshot()["latency_mcu_drained"]


def test_latency_separates_inference_from_commit_lock_wait(tmp_path):
    runtime,clock=ready_runtime((0,-1,0))
    runtime.capture.directory=tmp_path
    finish_ramp(runtime,clock)
    runtime.set_mode("walk");runtime.tick()
    runtime.configure_capture(True,profile="latency",duration_s=5)
    pending={"wait":False}
    class DelayedLock:
        def __init__(self): self.lock=threading.RLock()
        def __enter__(self):
            self.lock.acquire()
            if pending["wait"]:clock.now+=.013;pending["wait"]=False
            return self
        def __exit__(self,*args): self.lock.release()
    runtime.lock=DelayedLock()
    infer=runtime.moves["walk"].infer
    def delayed_infer(inputs):
        action=infer(inputs);clock.now+=.007;pending["wait"]=True;return action
    runtime.moves["walk"].infer=delayed_infer
    runtime.tick()
    runtime.configure_capture(False)
    runtime.receive_latency(batch(runtime.latency_token,flags=2));drain(runtime.capture)
    records=[json.loads(l) for l in runtime.capture.path.read_text().splitlines()]
    p=next(r for r in records if r["type"]=="policy")
    assert p["inference_wall_ms"]==pytest.approx(7)
    assert p["post_inference_lock_wait_ms"]==pytest.approx(13)
    assert p["commit_mutex_wait_ms"]==pytest.approx(13)
    assert p["commit_rx_drain_ms"]==pytest.approx(0)
    assert p["duration_ms"]==pytest.approx(20)
    assert any(r["type"]=="command" and "send_finished_monotonic_s" in r for r in records)


def test_status_experiment_records_both_views_with_fresh_control_state(tmp_path):
    runtime, clock = ready_runtime((0, -1, 0))
    runtime.capture.directory = tmp_path
    finish_ramp(runtime, clock)
    runtime.set_mode("walk")
    runtime.tick()
    runtime.configure_capture(True, profile="latency", duration_s=5)
    full = json.loads(runtime.status_json())
    motion = json.loads(runtime.status_json(motion_only=True))
    for key in ("mode", "healthy", "walk_ready", "walk_blockers", "feedback_age_ms"):
        assert full[key] == motion[key]
    assert motion["capture"]["enabled"]
    assert "diagnostics" not in motion
    runtime.set_mode("disarmed")
    assert json.loads(runtime.status_json(motion_only=True)) == {"mode": "disarmed"}
    runtime.configure_capture(False)
    runtime.receive_latency(batch(runtime.latency_token, flags=2))
    drain(runtime.capture)
    records = [json.loads(line) for line in runtime.capture.path.read_text().splitlines()]
    assert records[0]["walk_inference"]["sha256"] == runtime.default_walk.bundle.model_sha256
    views = latency.analyze(records)["status_ab"]
    assert views["full"]["modes"] == {"walk": 1}
    assert views["motion"]["modes"] == {"walk": 1, "disarmed": 1}
    for r in records:
        if r.get("stage") == "http_status":
            times = [r[f"{phase}_monotonic_s"] for phase in ("started", "lock_requested", "lock_acquired",
                     "lock_released", "serialized_started", "ended")]
            assert times == sorted(times)


def test_analyzer_joins_wraparound_and_surfaces_recording_loss():
    event=wire.decode_latency(batch(7,[(1,42,0xfffffff0,5,29,33,31,2,0,0)]))["events"][0]
    records=[dict(type="metadata",profile="latency"),
        dict(type="command",sequence=42,motion_generation=14,send_duration_ms=1,monotonic_s=1000,policy=None),
        dict(type="mcu_latency",token=7,dropped=2,events=[event]),
        dict(type="mcu_latency",token=7,dropped=2,events=[event]),
        dict(type="capture_end",dropped=0,latency_mcu_drained=True)]
    r=latency.analyze(records,14)
    assert r["mcu_ms"]["source_to_first_goal_ms"]["p50"]==.049
    assert r["mcu_ms"]["goal_write_ms"]["p50"]==.002
    assert r["duplicate_events"]==1 and r["mcu_recording_dropped"]==2
    assert any("recording loss" in s for s in r["warnings"])
