# -*- coding: utf-8 -*-
"""Discover QATK functions for computing the equilibrium density matrix
of a DeviceConfiguration without running its full SCF loop.

We're looking for functions / methods analogous to ``calculateSelfEnergy``
but for the density matrix, plus any way to inject a custom AtomicShift
without QATK iterating Hartree on top of it.
"""
from __future__ import absolute_import

import sys

import numpy as np
from NanoLanguage import *


def _print_module_attrs(mod_name, filt=None):
    try:
        __import__(mod_name)
    except Exception as exc:
        print("  cannot import %s : %s" % (mod_name, exc))
        return
    mod = sys.modules[mod_name]
    print("  module %s :" % mod_name)
    names = sorted(a for a in dir(mod) if not a.startswith("_"))
    for n in names:
        if filt and filt.lower() not in n.lower():
            continue
        print("    %s" % n)


def main():
    print("Looking for density-matrix and equilibrium-contour functions:\n")

    # 1. NanoLanguage top-level
    print("=== NanoLanguage symbols matching 'density'/'equilibrium' ===")
    nl_mod = sys.modules["NanoLanguage"]
    for n in sorted(dir(nl_mod)):
        if n.startswith("_"):
            continue
        if any(k in n.lower() for k in
               ("density", "equilibrium", "contour", "ozaki",
                "calculate", "selfenergy", "greens")):
            print("  %s" % n)

    # 2. Try direct calculate_* functions
    print("\n=== Trying calculate_* analogues ===")
    for name in [
        "calculateDensityMatrix", "calculate_density_matrix",
        "calculateEquilibriumDensityMatrix",
        "calculate_equilibrium_density_matrix",
        "calculateSpectralDensityMatrix",
        "calculateGreenFunctionComponent",
        "DensityMatrix",
        "ElectronDensity",
        "equilibriumDensityMatrix",
    ]:
        if hasattr(nl_mod, name):
            print("  %s : %s" % (name, type(getattr(nl_mod, name)).__name__))
        else:
            print("  %s : MISSING" % name)

    # 3. Search relevant NL submodules
    print("\n=== Inspecting NL submodules ===")
    for m in [
        "NL.Analysis.ElectronDensity",
        "NL.Analysis.MullikenPopulation",
        "NL.GreensFunction",
        "NL.GreensFunction.OzakiContour",
        "NL.GreensFunction.GreensFunctionMethods",
        "ATKExecutables.NL.GreensFunction.OzakiContour",
    ]:
        _print_module_attrs(m)

    # 4. AtomicShift on a *single* electrode without redoing electrode SCF?
    #    Inspect what ExternalPotentialAdditive et al. expose.
    print("\n=== ExternalPotential variants ===")
    for n in sorted(dir(nl_mod)):
        if any(k in n.lower() for k in ("shift", "external", "compensation",
                                          "potential")):
            print("  %s" % n)

    print("\nDone.")


if __name__ == "__main__":
    sys.exit(main() or 0)
