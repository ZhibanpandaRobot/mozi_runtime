#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Validate and publish an ONNX policy to the physical MOZI robot."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from mozi.policy.publisher import main


if __name__ == "__main__":
    main()
