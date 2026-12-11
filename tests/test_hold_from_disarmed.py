"""Hold straight from disarmed (enable at the measured pose) when all joints are online and within limits."""
import math
from dataclasses import replace

import pytest

from mozi import wire
from mozi.constants import MOTOR_TO_ID
from test_runtime import finish_ramp, ready_runtime

NAMES = tuple(MOTOR_TO_ID)


def set_positions(runtime, **deg):
    pos = list(runtime.feedback.positions)
    for name, value in deg.items():
        pos[NAMES.index(name)] = math.radians(value)
    runtime.feedback = replace(runtime.feedback, positions=tuple(pos))


def test_hold_from_disarmed_enables_at_measured_pose():
    runtime, clock = ready_runtime((0, -1, 0))
    set_positions(runtime, right_knee=40, left_shoulder_pitch=-185)   # shoulder190 range
    runtime.set_mode("hold")
    assert runtime.mode == "hold"
    assert runtime.targets == dict(zip(NAMES, runtime.feedback.positions))
    assert runtime._finish_tick_mode_locked() == wire.HOLD


def test_hold_from_disarmed_refuses_joint_beyond_limit():
    runtime, clock = ready_runtime((0, -1, 0))
    set_positions(runtime, right_hip_roll=60)          # soft +25, hard +30, tolerance 3
    with pytest.raises(ValueError, match="right_hip_roll"):
        runtime.set_mode("hold")
    assert runtime.mode == "disarmed"


def test_hold_from_disarmed_refuses_offline_joint():
    runtime, clock = ready_runtime((0, -1, 0))
    runtime.feedback = replace(runtime.feedback, mask=wire.ALL_MASK ^ 1)
    with pytest.raises(ValueError, match="joints_offline"):
        runtime.set_mode("hold")


def test_walk_after_hold_from_disarmed_needs_neutral():
    runtime, clock = ready_runtime((0, -1, 0))
    runtime.set_mode("hold")
    with pytest.raises(ValueError, match="enter neutral"):
        runtime.set_mode("walk")
    runtime.set_mode("neutral")
    assert not runtime.hold_from_disarmed
