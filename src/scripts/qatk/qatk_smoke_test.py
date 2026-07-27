# -*- coding: utf-8 -*-
"""Smoke-test for the QATK API spellings used in qatk_PN_junction_kgrid_only.py.

Loads the cached DeviceConfiguration and tries one call each of:

* calculateHamiltonianAndOverlap(device, kpoint=[kx, ky, 0])
* calculateSelfEnergy(device, energy, contribution, kpoint=[kx, ky, 0])

at k=(0,0,0) and at k=(0.25,0.25,0). Prints shapes / dtypes; does not save.
"""
import os
import sys
import traceback

import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HDF5_PATH = os.path.join(_SCRIPT_DIR, "Device_Silicon_alpha_100_results.hdf5")

print(f"Loading {HDF5_PATH} ...", flush=True)
device = nlread(HDF5_PATH, DeviceConfiguration)[-1]
print("  loaded.", flush=True)


def _to_eV(M):
    if hasattr(M, "inUnitsOf"):
        return np.array(M.inUnitsOf(eV))
    return np.array(M)


for kpt in ([0.0, 0.0, 0.0], [0.25, 0.25, 0.0]):
    print(f"\n=== k = {kpt} ===", flush=True)
    print("calculateHamiltonianAndOverlap(device, kpoint=k):", flush=True)
    try:
        H, S = calculateHamiltonianAndOverlap(device, kpoint=kpt)
        H = _to_eV(H)
        S = _to_eV(S)
        print(f"  H shape={H.shape} dtype={H.dtype}  "
              f"S shape={S.shape} dtype={S.dtype}", flush=True)
    except Exception:
        traceback.print_exc()

    print("calculateSelfEnergy(device, E=Ef, contribution=Left, kpoint=k):",
          flush=True)
    try:
        ef_eV = 0.5786711605941421
        sig = calculateSelfEnergy(
            device_configuration=device,
            energy=ef_eV * eV,
            contribution=Left,
            kpoint=kpt,
            eta=1e-6 * Hartree,
        )
        sig = _to_eV(sig)
        print(f"  Sigma_L shape={sig.shape} dtype={sig.dtype}", flush=True)
    except Exception:
        traceback.print_exc()

print("\nSmoke test complete.", flush=True)
