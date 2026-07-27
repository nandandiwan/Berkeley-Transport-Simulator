#!/usr/bin/env python3
"""2D effective-mass PN junction with FEM Poisson + NEGF.

Requires ``negf_env`` (dolfinx)::

    PYTHONPATH=src negf_env/bin/python simulations/em_2d/run.py
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

_SIM = Path(__file__).resolve().parent
_SRC = _SIM.parents[1]
sys.path.insert(0, str(_SRC / "simulations"))
import _paths  # noqa: F401, E402

if __name__ == "__main__":
    runpy.run_path(str(_SIM / "test_pn_fem.py"), run_name="__main__")
