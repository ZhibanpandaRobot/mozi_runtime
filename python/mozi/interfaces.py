# SPDX-License-Identifier: GPL-3.0-only
# Copyright 2026 Marc Duclusaud

from typing import Protocol


class ControllerProtocol(Protocol):
    """Policy-facing capability; hardware access belongs exclusively to the MCU."""

    def sync_write_kp(self, ids: list[int], gains: list[int]) -> None:
        """Request a source policy profile without writing physical servo gains."""
        ...
