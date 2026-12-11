"""Motion admission preserves each feedback and freshness boundary."""

from types import SimpleNamespace

import pytest

from mozi import wire
from mozi.constants import FEEDBACK_TIMEOUT_S, IMU_TIMEOUT_S
from mozi.health import health_blockers


READY_FLAGS = wire.BRIDGE_OK | wire.IMU_OK | wire.HARDWARE_READY


def test_missing_feedback_reports_only_no_feedback():
    assert health_blockers(None, 0, 0, False, 100) == ["no_feedback"]


def test_degraded_single_joint_is_only_tolerated_during_running_and_before_age_limit():
    flags = READY_FLAGS | wire.ENABLED | wire.FEEDBACK_DEGRADED
    feedback = SimpleNamespace(mask=wire.ALL_MASK ^ 1, flags=flags, degraded_age_ms=12)
    assert health_blockers(feedback, 1, 1, True, 1) == ["joints_offline"]
    assert health_blockers(feedback, 1, 1, True, 1, running=True) == []
    feedback.degraded_age_ms = 30
    assert "joints_offline" in health_blockers(feedback, 1, 1, True, 1, running=True)
    feedback.degraded_age_ms = 12
    assert "joints_offline" in health_blockers(feedback, 1, 1, True, 1.019, running=True)
    feedback.mask = wire.ALL_MASK ^ 0x0f
    assert health_blockers(feedback, 1, 1, True, 1, running=True) == []
    feedback.mask = wire.ALL_MASK ^ 0x1f
    assert "joints_offline" in health_blockers(feedback, 1, 1, True, 1, running=True)
    feedback.mask = wire.ALL_MASK ^ 1
    feedback.flags |= wire.FAULT
    assert "mcu_fault" in health_blockers(feedback, 1, 1, True, 1, running=True)


def test_freshness_deadlines_are_inclusive():
    feedback = SimpleNamespace(mask=wire.ALL_MASK, flags=READY_FLAGS)
    assert health_blockers(feedback, -FEEDBACK_TIMEOUT_S, -IMU_TIMEOUT_S, True, 0) == []
    assert health_blockers(feedback, -FEEDBACK_TIMEOUT_S - 1, -IMU_TIMEOUT_S - 1, True, 0) == [
        "feedback_stale", "imu_stale"
    ]


@pytest.mark.parametrize(("flags", "reason"), [
    (READY_FLAGS & ~wire.BRIDGE_OK, "bridge_not_ready"),
    (READY_FLAGS & ~wire.IMU_OK, "imu_not_ready"),
    (READY_FLAGS | wire.FAULT, "mcu_fault"),
    (READY_FLAGS & ~wire.HARDWARE_READY, "preflight_incomplete"),
])
def test_hardware_flags_block_admission_independently(flags, reason):
    feedback = SimpleNamespace(mask=wire.ALL_MASK, flags=flags)
    assert health_blockers(feedback, 0, 0, True, 0) == [reason]


def test_all_blockers_keep_their_reported_order():
    feedback = SimpleNamespace(mask=0, flags=wire.FAULT)
    assert health_blockers(feedback, -FEEDBACK_TIMEOUT_S - 1, -IMU_TIMEOUT_S - 1, False, 0) == [
        "feedback_stale", "joints_offline", "bridge_not_ready", "imu_not_ready", "mcu_fault",
        "preflight_incomplete", "imu_stale", "fusion_initializing",
    ]


def test_out_of_range_joint_is_online_but_blocks_motion():
    feedback = SimpleNamespace(mask=wire.ALL_MASK, flags=READY_FLAGS, overrange=1 << 17)
    assert health_blockers(feedback, 0, 0, True, 0) == ["joints_out_of_range"]
    feedback.overrange = 0
    assert health_blockers(feedback, 0, 0, True, 0) == []
