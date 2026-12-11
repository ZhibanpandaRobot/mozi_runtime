# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 Marc Duclusaud

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, auto

from mozi.observer import Observation
from mozi.constants import NEUTRAL_POSE


class MoveState(Enum):
    """Lifecycle stages advanced by the motion scheduler on successive ticks."""
    INACTIVE = auto()
    STARTING = auto()
    ACTIVE = auto()
    STOPPING = auto()


@dataclass(slots=True)
class MotorCommand:
    """
    Final motor command built by the scheduler pipeline.

    Initialized with the neutral pose.
    """

    target_angles: dict[str, float] = field(default_factory=lambda: dict(NEUTRAL_POSE))


class Move(ABC):
    """Base class for all motion behaviors."""

    def __init__(self) -> None:
        """Start inactive until the scheduler requests this motion."""
        self.state: MoveState = MoveState.INACTIVE

    def preload(self) -> None:
        """Called before the control loop starts. Override to load heavy resources."""

    def abort(self) -> None:
        """Stop without generating a transition command after torque-off."""
        self.state = MoveState.INACTIVE

    def on_start(self, obs: Observation, command: MotorCommand) -> None:
        """Called each tick while state is STARTING.
        Must set self.state = MoveState.ACTIVE when the transition is done."""
        self.state = MoveState.ACTIVE

    @abstractmethod
    def step(self, obs: Observation, command: MotorCommand) -> None:
        """Called each tick while state is ACTIVE."""

    def on_stop(self, obs: Observation, command: MotorCommand) -> None:
        """Called each tick while state is STOPPING.
        Must set self.state = MoveState.INACTIVE when the transition is done."""
        self.state = MoveState.INACTIVE
