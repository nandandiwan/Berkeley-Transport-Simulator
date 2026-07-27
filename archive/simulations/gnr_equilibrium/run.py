#!/usr/bin/env python3
"""Armchair-GNR PN-junction equilibrium SCF (single-pi-orbital QATK TB data).

    PYTHONPATH=src ~/.conda/envs/negf_env/bin/python \\
        simulations/gnr_equilibrium/run.py [--sigma qatk|sancho_rubio]

--sigma sancho_rubio builds the lead self-energy from Berkeley's own Sancho-Rubio
surface Green's function, leaving the bare TB Hamiltonian as the only QATK input.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

_SIM = Path(__file__).resolve().parent
_SRC = _SIM.parents[1]
sys.path.insert(0, str(_SRC / "simulations"))
sys.path.insert(0, str(_SIM))
import _paths  # noqa: F401, E402

if __name__ == "__main__":
    runpy.run_path(str(_SIM / "gnr_equilibrium.py"), run_name="__main__")
