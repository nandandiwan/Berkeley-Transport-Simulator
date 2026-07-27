# -*- coding: utf-8 -*-
"""Time 50 calculateSelfEnergy calls at one k to estimate full-run cost."""
import os
import time

import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HDF5_PATH = os.path.join(_SCRIPT_DIR, "Device_Silicon_alpha_100_results.hdf5")


def _master_print(msg):
    if processIsMaster():
        print(msg, flush=True)


_master_print(f"Loading {HDF5_PATH} ...")
device = nlread(HDF5_PATH, DeviceConfiguration)[-1]
_master_print("  loaded.")

ef_eV = 0.5786711605941421
n_E = 50
energies = np.linspace(ef_eV - 4.0, ef_eV + 4.0, n_E) * eV
kpt = [0.25, 0.25, 0.0]

_master_print(f"Timing {n_E} Sigma_L calls at k={kpt}")
t0 = time.time()
for i, e in enumerate(energies):
    sig = calculateSelfEnergy(
        device_configuration=device, energy=e, contribution=Left,
        kpoint=kpt, eta=1e-6 * Hartree)
elapsed = time.time() - t0
_master_print(f"  Sigma_L only: {elapsed:.2f} s for {n_E} calls "
              f"({elapsed / n_E * 1000.0:.1f} ms/call)")

t0 = time.time()
for i, e in enumerate(energies):
    sig_L = calculateSelfEnergy(
        device_configuration=device, energy=e, contribution=Left,
        kpoint=kpt, eta=1e-6 * Hartree)
    sig_R = calculateSelfEnergy(
        device_configuration=device, energy=e, contribution=Right,
        kpoint=kpt, eta=1e-6 * Hartree)
elapsed_LR = time.time() - t0
_master_print(f"  Sigma_L+R   : {elapsed_LR:.2f} s for {n_E} calls each "
              f"({elapsed_LR / n_E * 1000.0:.1f} ms/(L+R) pair)")

# Extrapolate to full job (16 k-points x 401 energies x L+R)
n_total = 16 * 401
extrap = elapsed_LR / n_E * n_total
_master_print(
    f"\nExtrapolated full job (16 k-points x 401 energies, L+R per energy): "
    f"{extrap:.0f} s = {extrap/60:.1f} min")
