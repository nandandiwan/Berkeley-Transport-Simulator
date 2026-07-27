#!/usr/bin/env python3
"""PN junction finite-bias NEGF+Poisson (QATK TB data).

::

    PYTHONPATH=src ~/.conda/envs/negf_env/bin/python simulations/pn_bias/run.py \\
        --vbias 0.1 --n-workers 16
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
    runpy.run_path(str(_SIM / "silicon_pn_bias.py"), run_name="__main__")
