# -*- coding: utf-8 -*-
"""Pull QATK's actual NEGF equilibrium contour from
calc.contourParameters() of the converged Si PN-junction device."""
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


def _probe_object(obj, prefix=""):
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


def _try_call(obj, name, *args, **kwargs):
    try:
        attr = getattr(obj, name)
        if callable(attr):
            return attr(*args, **kwargs)
        return attr
    except Exception as exc:
        return ("ERR: " + str(exc))


def main():
    _master_print(f"Loading {HDF5_PATH}")
    device = nlread(HDF5_PATH, DeviceConfiguration)[-1]
    calc = device.calculator()
    cp = calc.contourParameters()
    _master_print("\n=== calc.contourParameters() ===")
    _probe_object(cp, prefix="  ")

    # Print common probes
    _master_print("\n=== probe values ===")
    for nm in ("integralLowerBound", "integral_lower_bound",
               "circleIntegralPoints", "circle_integral_points",
               "fermiIntegralPoints", "fermi_integral_points",
               "fermiPolePoints", "realAxisIntegralPoints",
               "real_axis_integral_points", "method", "name",
               "contourPoints", "contour_points", "samplingPoints",
               "polePositions", "samples"):
        v = _try_call(cp, nm)
        _master_print(f"  cp.{nm}() -> {repr(v)[:200]}")

    # ContourParameters constructor and class  -----------------------
    _master_print("\n=== ContourParameters() default ===")
    try:
        cp_def = ContourParameters()
        _probe_object(cp_def, prefix="  ")
    except Exception as exc:
        _master_print(f"  ContourParameters() failed: {exc}")

    # OzakiContour and RealAxisContour --------------------------------
    for cls in (OzakiContour, SemiCircleContour, RealAxisContour,
                SingleContour, DoubleContour,
                SingleContourIntegralParameters,
                DoubleContourIntegralParameters):
        _master_print(f"\n=== {cls.__name__}() default ===")
        try:
            obj = cls()
            _probe_object(obj, prefix="  ")
        except Exception as exc:
            _master_print(f"  {cls.__name__}() failed: {exc}")

    # Try evaluating the actual contour points
    _master_print("\n=== Numerically evaluate the cp ===")
    bm = calc.numericalAccuracyParameters()
    kT = bm.electronTemperature()
    _master_print(f"  electronTemperature() = {kT}")
    Ef = 0.0  # not used at probe time
    _master_print(f"  attempting cp.points() / cp.weights()...")
    for nm in ("points", "weights", "energies", "samplingPoints",
               "samplingWeights", "polePositions", "poleResidues",
               "fermiPolePositions", "fermiPoleResidues",
               "circleIntegralEnergies", "circle_integral_energies",
               "realAxisIntegralEnergies", "real_axis_integral_energies",
               "polesAndResidues", "poleEnergiesAndResidues",
               "evaluate"):
        v = _try_call(cp, nm)
        _master_print(f"  cp.{nm}() -> {repr(v)[:200]}")

    # Try GreensFunction.contour
    _master_print("\n=== GreensFunction default contour ===")
    gf = GreensFunction()
    _probe_object(gf, prefix="  ")
    for nm in ("contour", "contourParameters", "contour_parameters",
               "method", "ozakiPoles", "samplingPoints"):
        v = _try_call(gf, nm)
        _master_print(f"  gf.{nm}() -> {repr(v)[:200]}")


if __name__ == "__main__":
    main()
