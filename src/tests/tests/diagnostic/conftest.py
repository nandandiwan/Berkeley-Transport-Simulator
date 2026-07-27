"""Add the device_sims package directory to sys.path for diagnostic scripts."""
from __future__ import annotations

import sys
from pathlib import Path

_DEVICE_SIMS_DIR = Path(__file__).resolve().parents[2]
if str(_DEVICE_SIMS_DIR) not in sys.path:
    sys.path.insert(0, str(_DEVICE_SIMS_DIR))
