"""Bootstrap ``sys.path`` for Berkeley Transport Simulator simulations.

Adds ``src``, ``src/negf``, and ``src/poisson`` so legacy flat imports
(``from negf_si import ...``, ``from poisson_si import ...``) keep working.
"""
from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]
for sub in ("", "negf", "poisson"):
    p = str(_SRC / sub) if sub else str(_SRC)
    if p not in sys.path:
        sys.path.insert(0, p)

DATA_DIR = _SRC / "data" / "TB_pn_junction_2e19"
PLOTS_DIR = Path(__file__).resolve().parent / "plots"
