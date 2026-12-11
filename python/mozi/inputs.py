# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 Marc Duclusaud

from dataclasses import dataclass, field

from mozi.constants import (
    VX_MAX, VX_MAX_BACKWARD, VY_MAX, VTHETA_MAX_STATIONARY, VTHETA_MAX_MOVING,
    NORMALIZED_COMMAND_LIMIT, TRANSLATION_EPSILON,
)


@dataclass(slots=True)
class UserInput:
    """Human or agent control state for one scheduler iteration."""

    active_moves: set[str] = field(default_factory=set)
    velocity: dict[str, float] = field(default_factory=lambda: {"vx": 0.0, "vy": 0.0, "vtheta": 0.0})


def scale_velocity(velocity: dict[str, float], command_limits=None) -> dict[str, float]:
    """Map a normalized velocity command in [-1, 1] per axis to physical limits.

    Applied centrally (in the scheduler) so the limits are identical for every input
    source — keyboard, gamepad, or agent. Forward and backward have different caps, and
    rotation gets a wider range when turning in place (vx = vy = 0) than while translating.
    """
    lim = NORMALIZED_COMMAND_LIMIT
    rvx = velocity.get("vx", 0.0)
    rvy = velocity.get("vy", 0.0)
    rvt = velocity.get("vtheta", 0.0)
    vx = -lim if rvx < -lim else (lim if rvx > lim else rvx)
    vy = -lim if rvy < -lim else (lim if rvy > lim else rvy)
    vtheta = -lim if rvt < -lim else (lim if rvt > lim else rvt)

    if command_limits is not None:
        scaled = {}
        for axis, value in (("vx", vx), ("vy", vy), ("vtheta", vtheta)):
            low, high = command_limits[axis]
            scaled[axis] = abs(value) * (high if value >= 0 else low)
        return scaled

    moving = abs(vx) > TRANSLATION_EPSILON or abs(vy) > TRANSLATION_EPSILON
    vtheta_max = VTHETA_MAX_MOVING if moving else VTHETA_MAX_STATIONARY
    vx_max = VX_MAX if vx >= 0.0 else VX_MAX_BACKWARD

    return {"vx": vx * vx_max, "vy": vy * VY_MAX, "vtheta": vtheta * vtheta_max}
