#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Probe calculateGreenFunctionComponent (QATK G·Γ·G† per lead).

Run::

    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \\
        scripts/qatk/qatk_inspect_green_component.py \\
        --reference-dir tests/diagnostics/intrinsic_qatk
"""
from __future__ import absolute_import

import argparse
import os
import sys

import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from qatk_pn_ozaki_scf import _build_calculator, _build_device  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference-dir", required=True)
    args = p.parse_args()

    ref = os.path.abspath(args.reference_dir)
    kpts = np.load(os.path.join(ref, "kpoints_xy.npy"))
    kpt = tuple(float(x) for x in kpts[0])
    cE = np.load(os.path.join(ref, "qatk_sigma_contour_E.npy"))
    z = complex(cE[0])
    e_real = float(z.real) * eV
    eta = max(float(z.imag), 1e-15) * eV

    phi_path = os.path.join(ref, "phi_qatk_atom_V.npy")
    phi = np.load(phi_path) if os.path.isfile(phi_path) else np.zeros(104)

    print("calculateGreenFunctionComponent:")
    print(type(calculateGreenFunctionComponent).__name__)
    print(calculateGreenFunctionComponent.__doc__)
    print()

    device = _build_device(0.0)
    shifts = [(i, -float(phi[i]) * eV) for i in range(phi.shape[0])]
    device.centralRegion().setExternalPotential(AtomicShift(shifts))
    device.setCalculator(_build_calculator(ozaki_poles=64, max_steps=0, tol=1e-5))
    device.update()

    se = RecursionSelfEnergy(tolerance=1e-13, maximum_iteration=400)

    for side in (Left, Right):
        try:
            Gc = calculateGreenFunctionComponent(
                device, energy=e_real, kpoint=kpt, contribution=side,
                eta=eta, self_energy_calculator=se)
            arr = np.asarray(Gc.toArray(), dtype=np.complex128)
            print("  %s: shape=%s  max|.|=%.3e" % (
                side, arr.shape, float(np.max(np.abs(arr)))))
        except Exception as exc:
            print("  %s: FAILED: %s" % (side, exc))

    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
