# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 Marc Duclusaud

from dataclasses import dataclass, field

from mozi.inputs import UserInput


@dataclass(slots=True)
class RobotState:
    """Hardware sensor readings for one scheduler iteration."""

    time_s: float = 0.0

    # IMU data
    acc: list[float] = field(default_factory=list) # accelerometer readings in g (ax, ay, az)
    gyro: list[float] = field(default_factory=list) # source policy sensor-frame angular velocity, rad/s (unfiltered)
    quat: list[float] = field(default_factory=list) # IMU orientation as a quaternion (w, x, y, z)
    body_quat: list[float] = field(default_factory=list) # body frame orientation as a quaternion (w, x, y, z)
    projected_gravity: list[float] = field(default_factory=list) # gravity vector projected in body frame

    # Motor states
    motor_positions: dict[str, float] = field(default_factory=dict)
    motor_velocities: dict[str, float] = field(default_factory=dict)



@dataclass(slots=True)
class Observation:
    """Full observation passed through the move pipeline each tick."""

    robot_state: RobotState = field(default_factory=RobotState)
    user_input: UserInput = field(default_factory=UserInput)
