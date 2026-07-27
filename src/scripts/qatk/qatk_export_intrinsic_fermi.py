# -*- coding: utf-8 -*-
"""Write intrinsic-device Fermi level into ``DFT_data/TB_pn_junction_0/metadata.json``.

Uses the QATK lead-electrode absolute reference (same as doped 2e19 runs),
**not** the bare-H mid-gap, so Berkeley's Ozaki contour matches QATK's.

Run after ``qatk_export_device_Hk.py`` on ``Device_Silicon_alpha_100_0.hdf5``::

    python qatk_scripts/qatk_export_intrinsic_fermi.py
"""
from __future__ import absolute_import

import json
import os
import sys

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(_SCRIPT_DIR), "DFT_data", "TB_pn_junction_0")
# Shared absolute reference from QATK lead calculation (see 2e19 metadata).
QATK_EF_EV = 0.5786711605941421


def main():
    meta_path = os.path.join(OUT, "metadata.json")
    meta = {}
    if os.path.isfile(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
    H_path = os.path.join(OUT, "H_bare_kstack.npy")
    gap = None
    if os.path.isfile(H_path):
        from scipy.linalg import eigh
        H = np.load(H_path)[0]
        S = np.load(os.path.join(OUT, "S_bare_kstack.npy"))[0]
        ev = np.sort(eigh(H, S, eigvals_only=True).real)
        occ, unocc = ev[ev <= 0.0], ev[ev > 0.0]
        if occ.size and unocc.size:
            gap = float(unocc[0] - occ[-1])
    meta["fermi_level_eV"] = float(QATK_EF_EV)
    meta["fermi_level_note"] = (
        "QATK lead electrode absolute reference for Ozaki contour; "
        "not bare-H mid-gap")
    meta["concentration_cm3"] = 0.0
    meta["intrinsic"] = True
    if gap is not None:
        meta["bare_gamma_gap_eV"] = gap
    os.makedirs(OUT, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("Wrote %s" % meta_path)
    print("  fermi_level_eV = %.9f (QATK reference)" % QATK_EF_EV)
    if gap is not None:
        print("  bare_gamma_gap_eV = %.6f" % gap)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
