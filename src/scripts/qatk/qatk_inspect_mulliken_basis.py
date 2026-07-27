# -*- coding: utf-8 -*-
"""Inspect what basis QATK's MullikenPopulation actually uses for
its per-orbital outputs.

Hypothesis: QATK's MullikenPopulation.orbitals() returns values in a
partially-symmetrized (shell-projected) basis or applies a rotation
relative to QATK's calculateHamiltonianAndOverlap() basis. Berkeley's
H_dev_k (exported from calculateHamiltonianAndOverlap) might be in a
different orbital order than what MullikenPopulation reports.

We probe:
  1. The orbital labels of the basis set: print configuration.basisSet()
     to see orbital names.
  2. The shells / shell decomposition.
  3. MullikenPopulation.shells(): per-shell (s, p, d, s*) count.
  4. MullikenPopulation.atoms() x basis: confirm decomposition.
  5. Direct density matrix dump: get Hermitian P for one atom and
     compute (P S)_diag manually with the exported H/S basis - that
     tells us if there is a basis mismatch.
"""
from __future__ import absolute_import

import os
import sys

import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HDF5_PATH = os.path.join(_SCRIPT_DIR, "Device_Silicon_alpha_100_results.hdf5")
DATA_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR),
                        "DFT_data", "TB_pn_junction_2e19")


def _master_print(msg):
    if processIsMaster():
        print(msg, flush=True)


def main():
    _master_print("Loading converged DeviceConfiguration from %s" % HDF5_PATH)
    device = nlread(HDF5_PATH, DeviceConfiguration)[-1]
    _master_print("  loaded\n")

    # ---- 1. What is the basis set?
    _master_print("=== Basis set inspection ===")
    try:
        bs = device.basisSet()
        _master_print("  basisSet() type: %s" % type(bs).__name__)
        _master_print("  basisSet() repr: %s" % repr(bs)[:300])
    except Exception as exc:
        _master_print("  basisSet() failed: %s" % exc)

    try:
        elements = device.elements()
        _master_print("  unique elements:")
        for el in set(elements):
            _master_print("    %s" % el)
    except Exception as exc:
        _master_print("  elements() failed: %s" % exc)

    # ---- 2. Public methods of MullikenPopulation
    mulliken = MullikenPopulation(device)
    _master_print("\n=== MullikenPopulation public methods ===")
    for n in sorted(dir(mulliken)):
        if not n.startswith("_"):
            _master_print("  %s" % n)

    # ---- 3. Per-shell decomposition
    _master_print("\n=== shells(spin=Spin.Sum) ===")
    try:
        sh = np.asarray(mulliken.shells(spin=Spin.Sum), dtype=float)
        _master_print("  shape : %s" % (sh.shape,))
        _master_print("  values atoms 0..3:")
        for a in range(min(4, sh.shape[0])):
            _master_print("    a=%d : %s" % (a, sh[a]))
    except Exception as exc:
        _master_print("  shells() failed: %s" % exc)

    # ---- 4. Shell labels
    _master_print("\n=== Calculator hamiltonian parametrization ===")
    try:
        calc = device.calculator()
        hp = calc.hamiltonianParametrization()
        _master_print("  HP type: %s" % type(hp).__name__)
        for nm in ["basisSet", "orbitals", "shells", "elementParameters"]:
            try:
                val = getattr(hp, nm)
                if callable(val):
                    val = val()
                _master_print("  %s: %s" % (nm, repr(val)[:300]))
            except Exception as exc:
                _master_print("  %s failed: %s" % (nm, exc))
    except Exception as exc:
        _master_print("  could not get calculator parametrization: %s" % exc)

    # ---- 5. Try to extract the converged density matrix
    _master_print("\n=== density matrix probe ===")
    for nm in ["calculateDensityMatrix",
               "densityMatrix",
               "calculateEquilibriumDensityMatrix",
               "calculate_density_matrix"]:
        try:
            fn = globals().get(nm) or getattr(__import__("NanoLanguage"), nm)
        except Exception:
            fn = None
        _master_print("  %-30s : %s" % (nm, "present" if fn else "absent"))

    # ---- 6. Mulliken per-orbital with explicit basis check
    _master_print("\n=== orbitals(spin=Spin.Sum) summary ===")
    try:
        orb = np.asarray(mulliken.orbitals(spin=Spin.Sum), dtype=float)
        _master_print("  shape : %s" % (orb.shape,))
        _master_print("  atom 0 orbital values: %s" % orb[0])
        _master_print("  atom 7 orbital values: %s" % orb[7])
    except Exception as exc:
        _master_print("  orbitals() failed: %s" % exc)


if __name__ == "__main__":
    main()
