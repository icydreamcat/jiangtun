"""Locations of external training data and optional test checkpoints."""

import os
from pathlib import Path

_DEFAULT_RUNS = Path(__file__).resolve().parents[2] / "output" / "research" / "jiangtun-runs"
RUNS_DIR = Path(os.environ.get("JIANGTUN_RUNS_DIR") or _DEFAULT_RUNS).expanduser()
