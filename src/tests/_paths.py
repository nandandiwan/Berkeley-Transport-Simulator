"""Bootstrap ``sys.path`` for Berkeley Transport Simulator tests/diagnostics."""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
for sub in ("", "negf", "poisson"):
    p = str(SRC / sub) if sub else str(SRC)
    if p not in sys.path:
        sys.path.insert(0, p)

ROOT = SRC
DATA_DIR = SRC / "data" / "TB_pn_junction_2e19"
DIAG_PLOTS = SRC / "tests" / "diagnostics" / "plots"
DIAG_REFS = SRC / "tests" / "diagnostics" / "references"
