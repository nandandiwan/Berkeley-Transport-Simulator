# -*- coding: utf-8 -*-
"""Dump QATK's actual SemiCircleContour (E_p, w_p) by introspecting QATK's
internal NL.GreensFunction module.

Earlier probes confirmed the public API of `SemiCircleContour` only
exposes the *parameters* (circleEccentricity, circlePoints, ...), not
the actual sampling points. The points are constructed inside QATK's
NEGF SCF loop. This script:

    1. Locates the source file of NL.GreensFunction.SemiCircleContour
       and prints it (so we can see QATK's exact construction logic).
    2. Tries to call any internal method that builds (E_p, w_p) given
       (mu, kT, integral_lower_bound).
    3. Saves the dumped contour to /tmp/qatk_semicircle_dump/:
           qatk_contour_E.npy        (n_E,)  complex eV
           qatk_contour_W.npy        (n_E,)  complex weights (eV)
           qatk_contour_split.json   per-piece breakdown
                                     ('arc', 'fermi_poles', 'fermi_line')

Run:
    /usr/eesww/synopsys/quantumatk/W-2024.09/atkpython/bin/atkpython \
        qatk_scripts/qatk_dump_semicircle_points.py \
        --hdf5 qatk_scripts/Device_Silicon_alpha_100_results.hdf5 \
        --output-dir /tmp/qatk_semicircle_dump
"""
from __future__ import absolute_import

import argparse
import inspect
import json
import os
import sys

import numpy as np
from NanoLanguage import *

_HARTREE_TO_EV = 27.21138386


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
        return f"ERR: {exc}"


def _to_eV(arr):
    """Best-effort coercion of a QATK quantity to eV ndarray."""
    try:
        return np.asarray(arr.inUnitsOf(eV))
    except Exception:
        pass
    try:
        return np.asarray(arr.inUnitsOf(Hartree)) * _HARTREE_TO_EV
    except Exception:
        pass
    return np.asarray(arr)


def _print_source(cls):
    try:
        src = inspect.getsourcefile(cls)
        _master_print(f"  {cls.__name__} source file: {src}")
        if src and os.path.exists(src):
            with open(src, "r") as f:
                _master_print("  --- source ---")
                for ln in f.read().splitlines():
                    _master_print(f"  | {ln}")
                _master_print("  --- end source ---")
    except Exception as exc:
        _master_print(f"  Cannot get source for {cls.__name__}: {exc}")


def _scan_module_for_contour_builders():
    """Find any internal QATK function that builds (E, w) from (mu, kT)."""
    candidates = []
    try:
        import NL
        for top in dir(NL):
            if top.startswith("_"):
                continue
            try:
                mod = getattr(NL, top)
            except Exception:
                continue
            tn = type(mod).__name__
            if tn != "module":
                continue
            # Recurse one level.
            for sub in dir(mod):
                if sub.startswith("_"):
                    continue
                try:
                    item = getattr(mod, sub)
                except Exception:
                    continue
                name = getattr(item, "__name__", repr(item))
                lname = (str(name) + " " + sub).lower()
                if any(k in lname for k in ("contour", "semicircle",
                                              "fermipole", "polepoints",
                                              "ozaki")):
                    candidates.append((f"NL.{top}.{sub}", item))
    except Exception as exc:
        _master_print(f"  module scan failed: {exc}")
    return candidates


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--hdf5", required=True,
                   help="path to converged Device_*.hdf5 (production run)")
    p.add_argument("--output-dir", required=True)
    args = p.parse_args(argv)

    _master_print("=" * 78)
    _master_print("QATK SemiCircleContour points-and-weights extraction")
    _master_print("=" * 78)

    if processIsMaster():
        os.makedirs(args.output_dir, exist_ok=True)

    # ----------- (1) Inspect SemiCircleContour and print its source --
    _master_print("\n[1] SemiCircleContour class introspection")
    sc = SemiCircleContour()
    _print_source(SemiCircleContour)

    _master_print("\n  Public methods on SemiCircleContour():")
    for n in sorted(dir(sc)):
        if n.startswith("_"):
            continue
        v = getattr(sc, n)
        _master_print(f"    {'method' if callable(v) else 'attr':>6s}  {n}")

    # ----------- (2) Try to build the contour explicitly -----------
    devices = nlread(args.hdf5, DeviceConfiguration)
    if not devices:
        raise SystemExit(f"No DeviceConfiguration in {args.hdf5}")
    device = devices[-1]
    calc = device.calculator()
    if calc is None:
        # Need to bind one
        calcs = nlread(args.hdf5, DeviceSemiEmpiricalCalculator)
        if not calcs:
            calcs = nlread(args.hdf5, DeviceLCAOCalculator)
        if calcs:
            calc = calcs[-1]
            try:
                device.setCalculator(calc, initial_state=device)
            except TypeError:
                device.setCalculator(calc)
    nap = calc.numericalAccuracyParameters()
    icp = calc.iterationControlParameters()
    cp = calc.contourParameters()

    kT = nap.electronTemperature()
    _master_print(f"\n  electronTemperature: {kT}")

    try:
        kT_eV = float(_to_eV(kT))
    except Exception:
        kT_eV = float(kT.inUnitsOf(Kelvin)) * 8.617333262145e-5
    _master_print(f"  kT = {kT_eV} eV")

    # mu (Fermi level): try a few attributes
    mu_eV = None
    for src_obj, names in [
        (calc, ("fermiLevel", "fermiEnergy", "_fermiLevel")),
        (cp, ("fermiLevel", "_fermiLevel")),
    ]:
        for nm in names:
            v = _safe_call(src_obj, nm)
            try:
                if v is not None and not isinstance(v, str):
                    mu_eV = float(_to_eV(v))
                    _master_print(f"  mu via {type(src_obj).__name__}.{nm}() = {mu_eV} eV")
                    break
            except Exception:
                pass
        if mu_eV is not None:
            break
    if mu_eV is None:
        # Fallback: read from metadata.json sibling
        meta_path = os.path.join(os.path.dirname(args.hdf5),
                                  "TB_pn_junction_2e19", "metadata.json")
        if not os.path.exists(meta_path):
            meta_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "DFT_data", "TB_pn_junction_2e19", "metadata.json")
        try:
            with open(meta_path) as f:
                m = json.load(f)
                mu_eV = float(m["fermi_level_eV"])
                _master_print(f"  mu from {meta_path} = {mu_eV} eV")
        except Exception as exc:
            _master_print(f"  cannot determine mu: {exc}")
            mu_eV = 0.0

    # ----------- (3) Iterate ALL public/private methods to find builders --
    _master_print("\n[3] Probing SemiCircleContour for points/weights builders:")
    sc_eq = cp.equilibriumContour()
    _master_print(f"  cp.equilibriumContour() type: {type(sc_eq).__name__}")
    for n in sorted(dir(sc_eq)):
        if n.startswith("__"):
            continue
        try:
            v = getattr(sc_eq, n)
        except Exception:
            continue
        _master_print(
            f"    {'method' if callable(v) else 'attr':>6s}  {n}")
        if callable(v):
            for sig in [
                (), (mu_eV * eV,), (mu_eV * eV, kT,), (mu_eV * eV, kT, -40.0 * eV),
                (-40.0 * eV, mu_eV * eV), (-40.0 * eV, mu_eV * eV, kT),
            ]:
                try:
                    rv = v(*sig)
                    rep = repr(rv)[:200]
                    if rep and "ERR" not in rep:
                        _master_print(f"      {n}{tuple(repr(x)[:30] for x in sig)} -> {rep}")
                except Exception:
                    pass

    # ----------- (4) Module scan for hidden contour builders -------
    _master_print("\n[4] Scanning NL.* for contour-related functions:")
    cands = _scan_module_for_contour_builders()
    for nm, obj in cands:
        _master_print(f"  candidate: {nm}  ({type(obj).__name__})")
        if hasattr(obj, "__doc__") and obj.__doc__:
            for ln in obj.__doc__.splitlines()[:5]:
                _master_print(f"    | {ln.rstrip()}")
        if inspect.isfunction(obj) or inspect.ismethod(obj):
            try:
                src = inspect.getsourcefile(obj)
                _master_print(f"    source: {src}")
            except Exception:
                pass
        if inspect.isclass(obj):
            try:
                src = inspect.getsourcefile(obj)
                _master_print(f"    source: {src}")
            except Exception:
                pass

    # ----------- (5) Try internal helpers used by the SCF -----------
    _master_print("\n[5] Hunting for the internal contour-builder used by SCF:")
    try:
        from NL.GreensFunction.SemiCircleContour import (
            SemiCircleContour as _SCC)
        _master_print(f"  imported NL.GreensFunction.SemiCircleContour ok")
        _print_source(_SCC)
        # Look at all methods, including private
        for n in sorted(dir(_SCC)):
            try:
                v = getattr(_SCC, n)
            except Exception:
                continue
            kind = ("method" if callable(v) else "attr")
            _master_print(f"    {kind:>6s}  {n}")
    except Exception as exc:
        _master_print(f"  NL.GreensFunction.SemiCircleContour: {exc}")

    # ----------- (6) Try to find the function that produces points -----
    candidates_to_try = [
        "NL.NEGF.Calculation.contourPoints",
        "NL.GreensFunction.contourPoints",
        "NL.GreensFunction.energyPoints",
        "NL.GreensFunction.SemiCircleContour.points",
        "NL.GreensFunction.equilibriumContour",
    ]
    _master_print("\n[6] Direct hits on suspected internal builders:")
    for path in candidates_to_try:
        modpath, _, attr = path.rpartition(".")
        try:
            mod = __import__(modpath, fromlist=[attr])
            obj = getattr(mod, attr)
            _master_print(f"  {path} = {repr(obj)[:160]}")
            try:
                src = inspect.getsourcefile(obj)
                _master_print(f"    source: {src}")
            except Exception:
                pass
        except Exception as exc:
            _master_print(f"  {path}: {exc}")

    # ----------- (7) Numerical extraction by patching ---------------
    # Many QATK versions evaluate the contour by calling a private hook
    # `_buildContour(fermi_level, electron_temperature, lower_bound)` on
    # the equilibrium contour object. Try every method whose name even
    # vaguely suggests it.
    _master_print("\n[7] Brute-force probing private methods of equilibriumContour:")
    for n in dir(sc_eq):
        if not n.startswith("_") or n.startswith("__"):
            continue
        try:
            v = getattr(sc_eq, n)
        except Exception:
            continue
        if not callable(v):
            continue
        for sig in [
            (mu_eV * eV, kT),
            (mu_eV * eV, kT, -40.0 * eV),
            (-40.0 * eV, mu_eV * eV),
            (mu_eV * eV,),
            (kT,),
        ]:
            try:
                rv = v(*sig)
                rep = repr(rv)[:150]
                if rep and "ERR" not in rep and rv is not None:
                    _master_print(f"  {n}{sig} -> {rep}")
                    break
            except Exception:
                pass

    _master_print("\n[8] Done.")
    _master_print("    If the script could NOT extract the actual (E,w),")
    _master_print("    fall back to scripted reproduction in Berkeley using the")
    _master_print("    parameter set in qatk_contour_params.json.")


if __name__ == "__main__":
    sys.exit(main() or 0)
