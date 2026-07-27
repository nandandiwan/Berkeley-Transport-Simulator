# -*- coding: utf-8 -*-
"""Dump QATK's actual NEGF equilibrium contour points/weights for the
converged Si PN-junction device.

QATK constructs a contour at runtime from
    DeviceAlgorithmParameters.equilibrium_method = GreensFunction(...)
together with the calculator's IterationControlParameters and the band
energies. We probe the calculator/algorithm parameters to get the
contour, and save:

    DFT_data/.../qatk_contour_E.npy        (n_E,)  complex energies (eV)
    DFT_data/.../qatk_contour_W.npy        (n_E,)  complex weights
    DFT_data/.../qatk_contour_meta.json    full metadata (n_poles, mu, kT, etc.)

If QATK's contour points exposed by the public API don't match the
internal contour used during NEGF SCF, we instead probe via a single
contour evaluation (set up a GreensFunction, ask for its points).
"""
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


def _safe_call(obj, name, *args, **kwargs):
    try:
        attr = getattr(obj, name)
        if callable(attr):
            return attr(*args, **kwargs)
        return attr
    except Exception as exc:
        return ("ERROR: " + str(exc))


def _probe_object(obj, prefix=""):
    """Print public attrs/methods of obj."""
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


def main():
    _master_print(f"Loading converged DeviceConfiguration from {HDF5_PATH}")
    device = nlread(HDF5_PATH, DeviceConfiguration)[-1]
    _master_print("  loaded")

    # ----- 1. Inspect calculator
    _master_print("\n=== device.calculator() ===")
    calc = device.calculator()
    _probe_object(calc, prefix="  ")

    # ----- 2. Inspect deviceAlgorithmParameters
    _master_print("\n=== calc.deviceAlgorithmParameters() ===")
    try:
        dap = calc.deviceAlgorithmParameters()
        _probe_object(dap, prefix="  ")
    except Exception as exc:
        _master_print(f"  failed: {exc}")
        dap = None

    # ----- 3. equilibriumMethod (GreensFunction)
    if dap is not None:
        _master_print("\n=== dap.equilibriumMethod() ===")
        for nm in ("equilibriumMethod", "equilibrium_method",
                   "equilibriumContour", "equilibrium_contour"):
            try:
                em = getattr(dap, nm)
                if callable(em):
                    em = em()
                _master_print(f"  via {nm}: type={type(em).__name__}")
                _probe_object(em, prefix="    ")
                break
            except Exception as exc:
                _master_print(f"  via {nm}: {exc}")
                em = None

    # ----- 4. iterationControlParameters
    _master_print("\n=== calc.iterationControlParameters() ===")
    try:
        icp = calc.iterationControlParameters()
        _probe_object(icp, prefix="  ")
    except Exception as exc:
        _master_print(f"  failed: {exc}")

    # ----- 5. numericalAccuracyParameters (often holds contour)
    _master_print("\n=== calc.numericalAccuracyParameters() ===")
    try:
        nap = calc.numericalAccuracyParameters()
        _probe_object(nap, prefix="  ")
    except Exception as exc:
        _master_print(f"  failed: {exc}")
        nap = None

    # ----- 6. Look for contour-related top-level NL symbols
    import sys as _sys
    nl = _sys.modules.get("NanoLanguage", None)
    if nl is not None:
        _master_print("\n=== Top-level NL symbols matching contour/ozaki/greens ===")
        for n in sorted(dir(nl)):
            ln = n.lower()
            if any(k in ln for k in ("contour", "ozaki", "greens", "polein")):
                _master_print(f"  {n}")

    # ----- 7. Try GreensFunction defaults
    try:
        gf = GreensFunction()
        _master_print("\n=== GreensFunction() default ===")
        _probe_object(gf, prefix="  ")
    except Exception as exc:
        _master_print(f"  GreensFunction() failed: {exc}")

    # ----- 8. Try OzakiContour on its own
    try:
        from NL.GreensFunction.OzakiContour import OzakiContour as _OzC
        _master_print("\n=== NL.GreensFunction.OzakiContour ===")
        oc = _OzC()
        _probe_object(oc, prefix="  ")
    except Exception as exc:
        _master_print(f"  NL.GreensFunction.OzakiContour failed: {exc}")

    # ----- 9. Try to extract effective contour by directly calling
    #          equilibriumMethod's points / weights
    try:
        em = calc.deviceAlgorithmParameters().equilibriumMethod()
        for nm in ("contourPoints", "contour_points", "points",
                   "energies", "polePositions",
                   "contourWeights", "contour_weights", "weights",
                   "poleResidues", "samplingPoints"):
            try:
                v = getattr(em, nm)
                if callable(v):
                    v = v()
                _master_print(f"\n  em.{nm}() -> {repr(v)[:200]}")
            except Exception as exc:
                pass
    except Exception:
        pass

    # ----- 10. Try GreensFunction.contour() via different signatures
    _master_print("\n=== Probing GreensFunction.contour() variants ===")
    try:
        gf = GreensFunction(integration_method="Ozaki")
        _master_print(f"  GreensFunction(integration_method='Ozaki') ok")
        for nm in ("contour", "contourPoints", "polePositions",
                   "energies", "samplingPoints",
                   "contourWeights"):
            v = _safe_call(gf, nm)
            _master_print(f"    {nm}() = {repr(v)[:200]}")
    except Exception as exc:
        _master_print(f"  GreensFunction(Ozaki): {exc}")

    # ----- 11. Try the MullikenPopulation alternate getters that might
    #          internally expose contour info
    _master_print("\n=== inspect Module NL.GreensFunction ===")
    try:
        import NL.GreensFunction as _NLGF
        for n in sorted(dir(_NLGF)):
            if n.startswith("_"):
                continue
            _master_print(f"  {n}")
    except Exception as exc:
        _master_print(f"  NL.GreensFunction: {exc}")


if __name__ == "__main__":
    main()
