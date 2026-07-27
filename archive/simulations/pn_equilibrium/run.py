#!/usr/bin/env python3
"""PN junction equilibrium SCF (QATK tight-binding data).

Requires ``negf_env`` (dolfinx)::

    PYTHONPATH=src negf_env/bin/python simulations/pn_equilibrium/run.py \\
        --n-workers 16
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
    runpy.run_path(str(_SIM / "silicon_pn_equilibrium.py"), run_name="__main__")
