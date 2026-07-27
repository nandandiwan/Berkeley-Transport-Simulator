# -*- coding: utf-8 -*-
"""Dump QATK OzakiContour(M=64) pole positions/residues for Berkeley compare."""
from __future__ import absolute_import

import json
import os
import sys

import numpy as np
from NanoLanguage import *

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/qatk_ozaki_M64_poles.json"
M = int(sys.argv[2]) if len(sys.argv) > 2 else 64


def _try(obj, name, *args, **kw):
    try:
        a = getattr(obj, name)
        return a(*args, **kw) if callable(a) else a
    except Exception as exc:
        return f"ERR:{exc}"


def _arr(v):
    if isinstance(v, str) and v.startswith("ERR:"):
        return v
    try:
        return np.asarray(v, dtype=float).tolist()
    except Exception:
        try:
            return np.asarray(v.inUnitsOf(eV), dtype=float).tolist()
        except Exception:
            return repr(v)[:500]


def main():
    if not processIsMaster():
        return 0
    print("=" * 72)
    print(f"QATK OzakiContour pole dump  M={M}")
    print("=" * 72)

    oz = OzakiContour(number_of_poles=M)
    info = {"M": M, "ozaki_type": type(oz).__name__}
    for nm in (
        "numberOfPoles", "number_of_poles", "polePositions", "poleResidues",
        "polesAndResidues", "polesAndWeights", "samplingPoints",
        "samplingWeights", "cFracPoles", "cFracResidues", "uniqueString",
    ):
        v = _try(oz, nm)
        info[nm] = _arr(v) if not isinstance(v, str) else v
        print(f"  oz.{nm} -> {str(info[nm])[:120]}")

    cp = ContourParameters(equilibrium_contour=oz, method=SingleContour())
    eq = cp.equilibriumContour()
    info["eq_type"] = type(eq).__name__
    for nm in (
        "polePositions", "poleResidues", "polesAndResidues", "polesAndWeights",
        "samplingPoints", "samplingWeights", "cFracPoles", "cFracResidues",
        "fermiFunctionPoles", "circlePoints", "fermiLinePoints",
    ):
        v = _try(eq, nm)
        info[f"eq.{nm}"] = _arr(v) if not isinstance(v, str) else v
        if not str(info[f"eq.{nm}"]).startswith("ERR"):
            print(f"  eq.{nm} -> {str(info[f'eq.{nm}'])[:120]}")

    # Try calculator path used in ozaki SCF
    hp = SlaterKosterHamiltonianParametrization(basis_set=Bassani.Si_Basis)
    nap = NumericalAccuracyParameters(
        k_point_sampling=MonkhorstPackGrid(4, 4, 1))
    dap = DeviceAlgorithmParameters(
        equilibrium_method=GreensFunction(),
        self_energy_calculator_real=RecursionSelfEnergy(),
        self_energy_calculator_complex=RecursionSelfEnergy(),
    )
    calc = DeviceSemiEmpiricalCalculator(
        hamiltonian_parametrization=hp,
        numerical_accuracy_parameters=nap,
        device_algorithm_parameters=dap,
        contour_parameters=cp,
        checkpoint_handler=NoCheckpointHandler,
    )
    kT = float(calc.numericalAccuracyParameters().electronTemperature().inUnitsOf(eV))
    info["kT_eV"] = kT
    print(f"  calc kT = {kT:.8f} eV")

    for nm in ("contourParameters", "contour_parameters"):
        v = _try(calc, nm)
        if not isinstance(v, str):
            cp2 = v
            for nm2 in ("polePositions", "poleResidues", "polesAndResidues"):
                vv = _try(cp2, nm2)
                info[f"calc.{nm}.{nm2}"] = _arr(vv) if not isinstance(vv, str) else vv

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"\nWrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
