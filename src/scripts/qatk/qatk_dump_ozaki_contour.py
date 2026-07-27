# -*- coding: utf-8 -*-
"""Inspect QATK's OzakiContour API and dump its (cE, cw) for comparison
with Berkeley's OzakiContour.

We try several strategies because QATK's OzakiContour may not directly
expose its sampling points -- it lives behind contourParameters()
machinery. We'll try:

  1. Construct OzakiContour() and probe its API.
  2. Set contourParameters().method(OzakiContour(n_poles=...)) on a
     calculator and inspect the resulting samplingPoints / polePositions
     if exposed.
  3. Build a fresh DeviceSemiEmpiricalCalculator with OzakiContour
     and see if it computes a density matrix differently from
     DoubleContour.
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
    _master_print("=" * 78)
    _master_print("Probe NL.OzakiContour API")
    _master_print("=" * 78)

    # --- Try direct construction ---
    try:
        oz = OzakiContour()
        _master_print("\n--- bare OzakiContour() ---")
        _probe(oz, prefix="  ")
        _master_print(f"  repr: {repr(oz)[:300]}")
    except Exception as exc:
        _master_print(f"  Could not construct OzakiContour(): {exc}")
        oz = None

    # --- Probe with explicit args ---
    if oz is not None:
        for nm in ("polePositions", "samplingPoints", "weights",
                   "energies", "polesAndWeights", "numberOfPoles",
                   "n_poles", "uniqueString", "cFracPoles"):
            v = _try(oz, nm)
            _master_print(f"  oz.{nm}() -> {repr(v)[:300]}")

    # --- Try setting it on a calculator ---
    _master_print("\n=== Configure DeviceSemiEmpiricalCalculator with OzakiContour ===")
    device = nlread(HDF5_PATH, DeviceConfiguration)[-1]
    calc_old = device.calculator()
    _master_print(f"  Original calc type: {type(calc_old).__name__}")
    # Get current contourParameters
    cp_old = calc_old.contourParameters()
    _master_print(f"  Original cp.method type: {type(cp_old.method()).__name__}")
    # Look at the original equilibrium settings to mirror them
    eq_old = cp_old.equilibriumContour()
    _master_print(f"  Original equilibriumContour: {type(eq_old).__name__}")

    # Try to construct a new ContourParameters with OzakiContour
    try:
        cp_new = ContourParameters(method=OzakiContour())
        _master_print(f"\n  New cp.method type: {type(cp_new.method()).__name__}")
        _master_print(f"  New equilibriumContour: "
                      f"{type(cp_new.equilibriumContour()).__name__}")
        # Inspect OzakiContour-specific eq
        oc = cp_new.equilibriumContour()
        _probe(oc, prefix="    ")
        for nm in ("circlePoints", "fermiFunctionPoles", "fermiLinePoints",
                   "integralLowerBound", "polePositions",
                   "numberOfPoles", "uniqueString",
                   "cFracPoles", "polesAndWeights", "samplingPoints"):
            v = _try(oc, nm)
            _master_print(f"    oc.{nm}() -> {repr(v)[:300]}")
    except Exception as exc:
        _master_print(f"  ERR: failed to build ContourParameters(method=OzakiContour()): {exc}")

    # --- Save metadata for any successful query ---
    info = {}
    try:
        oc = ContourParameters(method=OzakiContour()).equilibriumContour()
        for nm in ("circlePoints", "fermiFunctionPoles", "fermiLinePoints",
                   "logarithmicBunching", "circleEccentricity"):
            v = _try(oc, nm)
            try:
                info[nm] = float(v) if isinstance(v, (int, float)) else v
            except Exception:
                info[nm] = repr(v)
    except Exception as exc:
        info["error"] = str(exc)
    out = os.path.join(OUTPUT_DIR, "qatk_ozaki_inspect.json")
    with open(out, "w") as f:
        json.dump(info, f, indent=2, default=repr)
    _master_print(f"\nWrote {out}: {info}")


if __name__ == "__main__":
    main()
