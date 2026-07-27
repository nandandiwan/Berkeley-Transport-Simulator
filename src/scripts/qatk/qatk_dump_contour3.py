# -*- coding: utf-8 -*-
"""Probe QATK's DoubleContour and equilibriumContour() in detail."""
from __future__ import absolute_import

import json
import os

import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HDF5_PATH = os.path.join(_SCRIPT_DIR, "Device_Silicon_alpha_100_results.hdf5")
OUTPUT_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR),
                          "DFT_data", "TB_pn_junction_2e19")


def _master_print(msg):
    if processIsMaster():
        print(msg, flush=True)


def _probe(obj, prefix=""):
    _master_print(f"{prefix}type: {type(obj).__name__}")
    for n in sorted(dir(obj)):
        if n.startswith("_"):
            continue
        try:
            v = getattr(obj, n)
            kind = "method" if callable(v) else "attr"
            _master_print(f"{prefix}  {kind:>6s} {n}")
        except Exception as exc:
            _master_print(f"{prefix}  ?? {n}: {exc}")


def _try(obj, name, *args, **kw):
    try:
        a = getattr(obj, name)
        if callable(a):
            return a(*args, **kw)
        return a
    except Exception as exc:
        return ("ERR: " + str(exc))


def main():
    device = nlread(HDF5_PATH, DeviceConfiguration)[-1]
    calc = device.calculator()
    cp = calc.contourParameters()
    eq = cp.equilibriumContour()

    _master_print("=== cp.method() (the contour type) ===")
    method = cp.method()
    _probe(method, prefix="  ")
    _master_print(f"  repr: {repr(method)[:300]}")

    _master_print("\n=== cp.equilibriumContour() ===")
    _probe(eq, prefix="  ")
    _master_print(f"  repr: {repr(eq)[:300]}")

    # Try standard getters
    for nm in ("circleEccentricity", "circlePoints", "fermiFunctionPoles",
               "fermiLinePoints", "integralLowerBound", "logarithmicBunching",
               "method", "name", "samplingPoints", "polePositions",
               "energies", "weights", "circle_eccentricity", "circle_points",
               "fermi_function_poles", "fermi_line_points",
               "integral_lower_bound", "logarithmic_bunching",
               "innerCircleEccentricity", "outerCircleEccentricity"):
        v = _try(eq, nm)
        _master_print(f"  eq.{nm}() -> {repr(v)[:200]}")

    _master_print("\n=== nonEquilibriumContour ===")
    neq = cp.nonEquilibriumContour()
    _probe(neq, prefix="  ")

    _master_print("\n=== Inspect cp.method() (DoubleContour) ===")
    for nm in ("inner", "outer", "first", "second", "list", "contours",
               "contour", "subContour", "leftContour", "rightContour"):
        v = _try(method, nm)
        _master_print(f"  method.{nm}() -> {repr(v)[:200]}")

    _master_print("\n=== Try semantic: SemiCircleContour ===")
    sc = SemiCircleContour()
    _probe(sc, prefix="  ")
    _master_print(f"  circleEccentricity = {sc.circleEccentricity()}")
    _master_print(f"  circlePoints = {sc.circlePoints()}")
    _master_print(f"  fermiFunctionPoles = {sc.fermiFunctionPoles()}")
    _master_print(f"  fermiLinePoints = {sc.fermiLinePoints()}")
    _master_print(f"  integralLowerBound = {sc.integralLowerBound()}")
    _master_print(f"  logarithmicBunching = {sc.logarithmicBunching()}")

    # Save the contour params to disk for documentation
    params = {
        "method_type": type(method).__name__,
        "equilibrium_type": type(eq).__name__,
        "non_equilibrium_type": type(neq).__name__,
    }
    if hasattr(eq, 'circleEccentricity'):
        params["circleEccentricity"] = eq.circleEccentricity()
        params["circlePoints"] = int(eq.circlePoints())
        params["fermiFunctionPoles"] = int(eq.fermiFunctionPoles())
        params["fermiLinePoints"] = int(eq.fermiLinePoints())
        try:
            params["integralLowerBound_eV"] = float(
                eq.integralLowerBound().inUnitsOf(eV))
        except Exception:
            params["integralLowerBound_eV"] = repr(eq.integralLowerBound())
        params["logarithmicBunching"] = bool(eq.logarithmicBunching())
    with open(os.path.join(OUTPUT_DIR, "qatk_contour_params.json"), "w") as f:
        json.dump(params, f, indent=2)
    _master_print(f"\nWrote {OUTPUT_DIR}/qatk_contour_params.json")
    _master_print(f"  params = {params}")


if __name__ == "__main__":
    main()
