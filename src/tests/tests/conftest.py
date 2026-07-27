"""Add the device_sims package and diagnostic-script directories to sys.path.

Tests live in ``device_sims/tests/`` and import library modules by their
short name (``si_scf``, ``poisson_fem``, ...).  A few unit tests also
import small helpers from one-off diagnostic scripts in
``tests/diagnostic/`` (``pn_junction_band_demo``, ``inspect_lead_model``,
``contour_density_smoke``).  Inserting both directories on ``sys.path``
makes those imports work regardless of the working directory pytest is
invoked from.
"""
from __future__ import annotations

import sys
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
_DEVICE_SIMS_DIR = _TESTS_DIR.parent
_DIAGNOSTIC_DIR = _TESTS_DIR / "diagnostic"

for _path in (_DEVICE_SIMS_DIR, _DIAGNOSTIC_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
