"""Business-side motion admission checks for the latest device feedback."""

from mozi import wire
from mozi.constants import (FEEDBACK_TIMEOUT_S, IMU_TIMEOUT_S, SERVO_FEEDBACK_MAX_AGE_S,
                            MILLISECONDS_PER_SECOND, SERVO_MISSING_JOINTS_FAULT_COUNT)


_HEALTHY_REQUIRED_FLAGS = wire.BRIDGE_OK | wire.IMU_OK | wire.HARDWARE_READY
_HEALTHY_CHECK_MASK = _HEALTHY_REQUIRED_FLAGS | wire.FAULT


def health_blockers(feedback, received_at, imu_received_at, fusion_ready, now, *, running=False):
    """Return admission failures in their existing order without modifying state.

    Host monotonic receive times determine freshness; device flags and the
    per-sample joint mask describe the latest reported hardware state.
    """
    if not feedback:
        return ["no_feedback"]
    overrange = getattr(feedback, "overrange", 0)
    if (fusion_ready and feedback.mask == wire.ALL_MASK and not overrange
            and (feedback.flags & _HEALTHY_CHECK_MASK) == _HEALTHY_REQUIRED_FLAGS
            and now - received_at <= FEEDBACK_TIMEOUT_S
            and now - imu_received_at <= IMU_TIMEOUT_S):
        return []
    degraded_age = getattr(feedback, "degraded_age_ms", 0)
    degraded_usable = (running and feedback.flags & wire.FEEDBACK_DEGRADED and
                       feedback.flags & wire.ENABLED and not feedback.flags & (wire.FAULT | wire.CALIBRATING) and
                       not feedback.mask & ~wire.ALL_MASK and
                       0 < (wire.ALL_MASK & ~feedback.mask).bit_count() < SERVO_MISSING_JOINTS_FAULT_COUNT and
                       degraded_age > 0 and 0 <= now - received_at and
                       degraded_age / MILLISECONDS_PER_SECOND + now - received_at
                       < SERVO_FEEDBACK_MAX_AGE_S)
    checks = (
        (now - received_at <= FEEDBACK_TIMEOUT_S, "feedback_stale"),
        (feedback.mask == wire.ALL_MASK or degraded_usable, "joints_offline"),
        # Past an encoder end: still online and zeroable, but never armed (the MCU faults it too).
        (not overrange, "joints_out_of_range"),
        (feedback.flags & wire.BRIDGE_OK, "bridge_not_ready"),
        (feedback.flags & wire.IMU_OK, "imu_not_ready"),
        (not feedback.flags & wire.FAULT, "mcu_fault"),
        (feedback.flags & wire.HARDWARE_READY, "preflight_incomplete"),
        (now - imu_received_at <= IMU_TIMEOUT_S, "imu_stale"),
        (fusion_ready, "fusion_initializing"),
    )
    return [reason for passed, reason in checks if not passed]
