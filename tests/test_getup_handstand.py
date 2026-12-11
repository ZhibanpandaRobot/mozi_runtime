"""Get-up bundles (lifecycle start_pose "current") and handstand safety (min_gravity_z, unwrap_joints)."""

import copy
import json
import math

import numpy as np
import pytest

from mozi.constants import NEUTRAL_POSE, PLAY_FALL_ABORT_S
from mozi.policy import PolicyError, load_bundle
from mozi.policy.player import FULL_TURN_RAD, UNWRAP_THRESHOLD_RAD, PolicyPlayer
from mozi.policy.spec import MIN_GRAVITY_Z_OFF, parse_spec
from policy_fixtures import JOINTS, make_mimic_export
from test_runtime import finish_ramp, force_body_gravity, ready_runtime

UNWRAP = ["left_shoulder_pitch", "right_shoulder_pitch"]


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    directory = tmp_path_factory.mktemp("base") / "base"
    make_mimic_export(directory, frames=4)
    return load_bundle(directory)


def variant(base, tmp_path, name, lifecycle=None, safety=None):
    """Same weights and reference as ``base`` with a modified lifecycle / safety section."""
    directory = tmp_path / name
    directory.mkdir()
    for path in base.spec.root.iterdir():
        if path.is_file():
            (directory / path.name).write_bytes(path.read_bytes())
    document = copy.deepcopy(base.spec.document)
    document["name"] = name
    document["lifecycle"].update(lifecycle or {})
    document["safety"] = safety if safety is not None else document["safety"]
    (directory / "policy.json").write_text(json.dumps(document), encoding="utf-8")
    return load_bundle(directory)


def test_spec_accepts_getup_and_handstand_fields(base, tmp_path):
    getup = variant(base, tmp_path, "getup", lifecycle={"start_pose": "current"}, safety={"fall_gravity_z": 0.95})
    assert getup.spec.start_pose == "current" and getup.spec.min_gravity_z == MIN_GRAVITY_Z_OFF
    hand = variant(base, tmp_path, "hand", safety={"fall_gravity_z": 1.0, "min_gravity_z": 0.7, "unwrap_joints": UNWRAP})
    assert hand.spec.fall_gravity_z == 1.0 and hand.spec.min_gravity_z == 0.7
    assert [JOINTS[i] for i in hand.spec.unwrap_idx] == UNWRAP
    summary = hand.summary()
    assert summary["min_gravity_z"] == 0.7 and summary["unwrap_joints"] == UNWRAP


@pytest.mark.parametrize("safety, message", [
    ({"fall_gravity_z": 0.5, "min_gravity_z": 0.5}, "min_gravity_z"),
    ({"fall_gravity_z": 0.5, "min_gravity_z": -1.5}, "min_gravity_z"),
    ({"fall_gravity_z": 1.5}, "fall_gravity_z"),
    ({"fall_gravity_z": 0.5, "unwrap_joints": ["tail"]}, "unwrap_joints"),
    ({"fall_gravity_z": 0.5, "unwrap_joints": UNWRAP + UNWRAP[:1]}, "unwrap_joints"),
    ({"fall_gravity_z": 0.5, "extra": 1}, "unknown"),
])
def test_spec_rejects_invalid_safety(base, safety, message):
    document = copy.deepcopy(base.spec.document)
    document["safety"] = safety
    with pytest.raises(PolicyError, match=message):
        parse_spec(base.spec.root, document)


def test_getup_player_holds_the_measured_pose(base, tmp_path):
    getup = variant(base, tmp_path, "getup", lifecycle={"start_pose": "current"})
    measured = {name: value + 0.3 for name, value in NEUTRAL_POSE.items()}
    player = PolicyPlayer(getup, measured, NEUTRAL_POSE, 0.0)
    assert player.start_targets == pytest.approx(measured)


def test_home_beyond_action_limits_ramps_to_the_limit(base):
    player = PolicyPlayer(base, dict(NEUTRAL_POSE), NEUTRAL_POSE, 0.0)
    start = np.array([player.start_targets[j] for j in JOINTS])
    assert np.all(start >= base.spec.action_low - 1e-9) and np.all(start <= base.spec.action_high + 1e-9)


def test_unwrap_joints_shift_measured_positions_by_one_turn(base, tmp_path):
    hand = variant(base, tmp_path, "hand", safety={"fall_gravity_z": 1.0, "min_gravity_z": 0.7, "unwrap_joints": UNWRAP})
    player = PolicyPlayer(hand, dict(NEUTRAL_POSE), NEUTRAL_POSE, 0.0)
    term = next(t for t in hand.spec.terms if t.name == "joint_pos")
    near_end = UNWRAP_THRESHOLD_RAD + 1.0
    positions = np.zeros(len(JOINTS), dtype=np.float32)
    index = JOINTS.index(UNWRAP[0])
    other = JOINTS.index("left_elbow")
    positions[index] = positions[other] = near_end
    value = player._term(term, {}, pos_arr=positions)
    raw = np.asarray(value) / np.broadcast_to(term.scale, np.shape(value))
    assert raw[index] + hand.spec.home[index] == pytest.approx(near_end - FULL_TURN_RAD, abs=1e-5)
    assert raw[other] + hand.spec.home[other] == pytest.approx(near_end, abs=1e-5)  # not listed: untouched


def test_runtime_starts_getup_straight_from_disarmed(base, tmp_path):
    getup = variant(base, tmp_path, "getup", lifecycle={"start_pose": "current"}, safety={"fall_gravity_z": 0.95})
    runtime, clock = ready_runtime((0, -1, 0))
    runtime.policies = {base.name: base, getup.name: getup}
    with pytest.raises(ValueError, match="Enter neutral first"):
        runtime.set_mode("play", base.name)            # a normal bundle still needs neutral
    assert runtime._play_blockers(getup) == []
    runtime.set_mode("play", getup.name)
    assert runtime.mode == "play" and runtime.player.spec.start_pose == "current"
    assert runtime.player.start_targets == pytest.approx({**NEUTRAL_POSE, **runtime.player.initial})


def test_runtime_waits_below_min_gravity_without_aborting(base, tmp_path):
    hand = variant(base, tmp_path, "hand", lifecycle={"settle_s": 0.0},
                   safety={"fall_gravity_z": 1.0, "min_gravity_z": 0.7, "unwrap_joints": UNWRAP})
    runtime, clock = ready_runtime((0, -1, 0))
    runtime.policies = {hand.name: hand}
    finish_ramp(runtime, clock)
    runtime.set_mode("play", hand.name)
    clock.now += hand.spec.ramp_s + hand.spec.settle_s
    force_body_gravity(runtime, [0.0, 0.0, -1.0])     # upright: below the handstand window
    for _ in range(int(math.ceil(PLAY_FALL_ABORT_S / 0.02)) + 10):
        clock.now += 0.02
        runtime.received_at = runtime.imu_received_at = clock.now
        runtime.tick()
    assert runtime.mode == "play" and runtime.player.inference_count == 0
    force_body_gravity(runtime, [0.0, 0.0, 0.9])      # inverted: inside the window, inference resumes
    clock.now += 0.02
    runtime.received_at = runtime.imu_received_at = clock.now
    runtime.tick()
    assert runtime.mode == "play" and runtime.player.inference_count == 1
