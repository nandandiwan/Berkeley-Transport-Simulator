# -*- coding: utf-8 -*-
"""Test calculateDensityMatrix on a loaded device, see if it bypasses SCF."""
from __future__ import absolute_import
import os
import sys
import time

import numpy as np
from NanoLanguage import *


def main():
    hdf5 = ("/home/nandan_diwan/Desktop/NEGF_project/"
            "Berkeley-Transport-Simulator/src/qatk_scripts/"
            "Device_Silicon_alpha_100_2e19.hdf5")
    if processIsMaster():
        print("Loading device + calculator from HDF5...")
    devices = nlread(hdf5, DeviceConfiguration)
    device = devices[-1]
    if device.calculator() is None:
        calcs = nlread(hdf5, DeviceSemiEmpiricalCalculator)
        if not calcs:
            calcs = nlread(hdf5, DeviceLCAOCalculator)
        device.setCalculator(calcs[-1], initial_state=device)
    if processIsMaster():
        print("  attached calculator: %s" % type(device.calculator()).__name__)
        print("  contour params: %s" %
              type(device.calculator().contourParameters()).__name__
              if hasattr(device.calculator(), 'contourParameters') else 'unknown')

    # See what calculateDensityMatrix returns without forcing update
    if processIsMaster():
        print("\nCalling calculateDensityMatrix at gamma...")
    t0 = time.time()
    try:
        dm = calculateDensityMatrix(device, kpoint=(0.0, 0.0, 0.0))
        if processIsMaster():
            print("  returned shape: %s in %.1f s" %
                  (np.asarray(dm).shape, time.time() - t0))
            print("  trace of DM:", np.trace(np.asarray(dm)))
    except Exception as exc:
        if processIsMaster():
            print("  FAILED: %s" % exc)

    # Check if MullikenPopulation matches by direct extraction
    if processIsMaster():
        print("\nMullikenPopulation directly...")
    t0 = time.time()
    mulliken = MullikenPopulation(device)
    charges = mulliken.atoms(spin=Spin.Sum)
    charges = np.asarray(charges, dtype=float)
    if processIsMaster():
        print("  in %.1f s; first/last/mean: %.6f / %.6f / %.6f"
              % (time.time() - t0, charges[0], charges[-1], charges.mean()))
        print("  total electrons:", charges.sum())

    # Inspect contourParameters of loaded calculator
    if processIsMaster():
        cp = device.calculator().contourParameters() if hasattr(
            device.calculator(), 'contourParameters') else None
        print("\nLoaded contour parameters:")
        print("  type:", type(cp).__name__ if cp is not None else "(none)")
        if cp is not None:
            print("  equilibrium contour:", type(cp.equilibriumContour()).__name__)
            print("  method:", type(cp.method()).__name__)
            try:
                print("  num poles:", cp.equilibriumContour().numberOfPoles())
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main() or 0)
