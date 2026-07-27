#!/usr/bin/env python3
"""1D effective-mass PN equilibrium reference (no FEM)."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

_SIM = Path(__file__).resolve().parent
_SRC = _SIM.parents[1]
sys.path.insert(0, str(_SRC / "simulations"))
import _paths  # noqa: F401, E402

if __name__ == "__main__":
    runpy.run_path(str(_SIM / "silicon_pn_eq_bitexact_1d.py"), run_name="__main__")
