# -*- coding: utf-8 -*-
"""Dump QATK's actual SemiCircleContour (E_p, w_p) by calling _backEngine().

Runtime probe (W-2024.09): SemiCircleContour exposes:
    method  _backEngine
    method  _createObject
    method  _numberOfContourPoints  -> 48 (= 30 + 8 + 10)

We construct the contour via SemiCircleContour() with default params
and invoke `_backEngine(fermi_level, kT)` (or whatever signature works)
to obtain the back-end object that holds the actual sampling points.

Run:
    /usr/eesww/synopsys/quantumatk/W-2024.09/atkpython/bin/atkpython \
        qatk_scripts/qatk_dump_semicircle_v2.py \
        --hdf5 qatk_scripts/Device_Silicon_alpha_100_2e19.hdf5 \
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


def _to_eV(arr):
    try:
        return np.asarray(arr.inUnitsOf(eV))
    except Exception:
        pass
    try:
        return np.asarray(arr.inUnitsOf(Hartree)) * _HARTREE_TO_EV
    except Exception:
        pass
    return np.asarray(arr)


def _try(obj, name, *args, **kwargs):
    try:
        attr = getattr(obj, name)
        if callable(attr):
            return attr(*args, **kwargs)
        return attr
    except Exception as exc:
        return f"ERR: {exc}"


def _probe(obj, prefix="", limit=999):
    _master_print(f"{prefix}type: {type(obj).__name__}")
    n = 0
    for nm in sorted(dir(obj)):
        if nm.startswith("__"):
            continue
        try:
            v = getattr(obj, nm)
        except Exception:
            continue
        kind = ("method" if callable(v) else "attr ")
        _master_print(f"{prefix}  {kind}  {nm}")
        n += 1
        if n >= limit:
            break


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--hdf5", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--mu-eV", type=float, default=None,
                   help="Fermi level (eV). If unspecified, read from "
                        "DFT_data/TB_pn_junction_2e19/metadata.json.")
    p.add_argument("--temperature-K", type=float, default=300.0)
    args = p.parse_args(argv)

    if processIsMaster():
        os.makedirs(args.output_dir, exist_ok=True)

    if args.mu_eV is None:
        meta_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "DFT_data", "TB_pn_junction_2e19", "metadata.json")
        with open(meta_path) as f:
            args.mu_eV = float(json.load(f)["fermi_level_eV"])
    _master_print(f"  mu = {args.mu_eV} eV   T = {args.temperature_K} K")
    # Print device fermi level and any internal lead-mu offsets so we
    # can diagnose what mu QATK uses internally for the contour.
    try:
        for nm in ("fermiLevel", "fermiEnergy", "_fermiLevel"):
            v = _try(calc, nm) if False else None
    except Exception:
        pass
    # Pull kT from the calculator instead of constructing it manually so the
    # internal _backEngine sees the same PhysicalQuantity class it expects.
    devices = nlread(args.hdf5, DeviceConfiguration)
    if not devices:
        raise SystemExit(f"No DeviceConfiguration in {args.hdf5}")
    device = devices[-1]
    calc = device.calculator()
    if calc is None:
        calcs = nlread(args.hdf5, DeviceSemiEmpiricalCalculator)
        if not calcs:
            calcs = nlread(args.hdf5, DeviceLCAOCalculator)
        calc = calcs[-1]
        try:
            device.setCalculator(calc, initial_state=device)
        except TypeError:
            device.setCalculator(calc)
    nap = calc.numericalAccuracyParameters()
    kT_qty = nap.electronTemperature()
    mu_qty = args.mu_eV * eV
    kT_eV = float(_to_eV(kT_qty))
    _master_print(f"  kT_qty type = {type(kT_qty).__name__}, kT = {kT_eV} eV")
    _master_print(f"  mu_qty type = {type(mu_qty).__name__}")

    # Probe NLEngine module for helpers
    _master_print("\n[pre] Scanning NLEngine.* for energy/weight helpers:")
    try:
        import NLEngine
        for nm in sorted(dir(NLEngine)):
            ln = nm.lower()
            if any(t in ln for t in (
                "complex", "real", "imag", "energy", "weight",
                "contour", "fermi", "circle", "ozaki",
            )):
                obj = getattr(NLEngine, nm)
                kind = type(obj).__name__
                _master_print(f"  NLEngine.{nm}  ({kind})")
    except Exception as exc:
        _master_print(f"  NLEngine scan failed: {exc}")

    sc = SemiCircleContour()
    _master_print("\n[a] SemiCircleContour():")
    _probe(sc, prefix="  ")

    # ---- Try to inspect the _backEngine bytecode/signature ----
    _master_print("\n[a.1] Disassembly of _backEngine:")
    import dis
    try:
        be_fn = type(sc)._backEngine
        try:
            sig = inspect.signature(be_fn)
            _master_print(f"  signature: {sig}")
        except Exception as exc:
            _master_print(f"  signature err: {exc}")
        try:
            _master_print(f"  __wrapped__: {getattr(be_fn, '__wrapped__', None)}")
        except Exception:
            pass
        try:
            code = be_fn.__code__
            _master_print(f"  code.co_varnames: {code.co_varnames}")
            _master_print(f"  code.co_argcount: {code.co_argcount}")
            _master_print(f"  code.co_consts:   {code.co_consts}")
            _master_print(f"  code.co_names:    {code.co_names}")
            try:
                src = inspect.getsource(be_fn)
                for ln in src.splitlines():
                    _master_print(f"  | {ln}")
            except Exception as exc:
                _master_print(f"  no source: {exc}")
            _master_print("  --- bytecode ---")
            buf = []
            dis.dis(be_fn, file=type("Buf", (), {"write": buf.append})())
            for ln in "".join(buf).splitlines():
                _master_print(f"    {ln}")
        except Exception as exc:
            _master_print(f"  disassembly err: {exc}")
    except Exception as exc:
        _master_print(f"  could not get _backEngine: {exc}")

    # ---------------- _backEngine(fermi_level, kbT, degeneracy, side) ----
    # Discovered: NLEngine.equilibriumMesh(fermi, lowerBound_Hartree_float,
    #     fermi, kbT, eccen, logbunch, circlePts, fermiLinePts, fermiPoles,
    #     FERMIFUNCTION, contour_points)
    # The lower bound is passed as a raw numpy.float64 in Hartree, so
    # fermi_energy and kbT must be raw numpy.float64 in Hartree too.
    mu_H = float(_to_eV(mu_qty)) / _HARTREE_TO_EV
    kT_H = float(_to_eV(kT_qty)) / _HARTREE_TO_EV
    sig_attempts = [
        ("(mu_H, kT_H, deg=2, side=0)", (mu_H, kT_H, 2, 0)),
        ("(mu_H, kT_H, deg=2, side=1)", (mu_H, kT_H, 2, 1)),
        ("(mu_H, kT_H, deg=2, side=-1)", (mu_H, kT_H, 2, -1)),
        ("(mu_H, kT_H, deg=2, side='L')", (mu_H, kT_H, 2, "L")),
        ("(mu_H, kT_H, deg=2, side='R')", (mu_H, kT_H, 2, "R")),
        ("(mu_H, kT_H, deg=2, side=Left)", (mu_H, kT_H, 2, Left)),
        ("(mu_H, kT_H, deg=2, side=Right)", (mu_H, kT_H, 2, Right)),
        ("(mu_H, kT_H, deg=1, side=0)",  (mu_H, kT_H, 1, 0)),
    ]

    _master_print("\n[b] Trying _backEngine signatures:")
    be = None
    be_sig = None
    for label, args_tup in sig_attempts:
        try:
            r = sc._backEngine(*args_tup)
            _master_print(f"  _backEngine{label} -> {type(r).__name__}; "
                          f"repr={repr(r)[:160]}")
            be = r
            be_sig = label
            break
        except Exception as exc:
            _master_print(f"  _backEngine{label} FAILED: {exc}")

    if be is None:
        _master_print("\n  _backEngine not callable. Trying _createObject.")
        for label, args_tup in sig_attempts:
            try:
                r = sc._createObject(*args_tup)
                _master_print(f"  _createObject{label} -> "
                              f"{type(r).__name__}; repr={repr(r)[:120]}")
                be = r
                be_sig = "createObject_" + label
                break
            except Exception as exc:
                _master_print(f"  _createObject{label} FAILED: {exc}")

    if be is None:
        _master_print("\n  Both calls failed. Exiting.")
        return 1

    _master_print(f"\n[c] _backEngine returned (signature {be_sig}):")
    _probe(be, prefix="  ", limit=300)

    # ---------------- enumerate methods/attrs to find arrays ---------
    _master_print("\n[d] Probing for sampling-point arrays on the back-end:")
    candidates = [
        "energies", "points", "samplingPoints", "weights",
        "samplingWeights", "contourPoints", "contour_points",
        "polePositions", "poleResidues", "fermiPolePositions",
        "fermiPoleResidues", "fermiPoleWeights",
        "circleEnergies", "circleWeights",
        "fermiLineEnergies", "fermiLineWeights",
        "circle_points", "circle_energies",
        "circle_weights", "energy_points", "weight_points",
        "ePoints", "eWeights", "energyAndWeight",
        "samples", "sampling", "sampleEnergies",
    ]
    found = {}
    for nm in candidates:
        v = _try(be, nm)
        rep = repr(v)[:200]
        if "ERR" in rep or v is None:
            continue
        _master_print(f"  be.{nm}() -> {rep}")
        found[nm] = v

    # ---- Probe ALL methods that look array-returning ----------------
    _master_print("\n[e] Probing every public/private method on back-end:")
    for nm in sorted(dir(be)):
        if nm.startswith("__"):
            continue
        try:
            v = getattr(be, nm)
        except Exception:
            continue
        if not callable(v):
            continue
        try:
            r = v()
        except Exception:
            continue
        rep = repr(r)[:200]
        if any(tok in rep for tok in ("array", "ndarray", "Quantity", "list",
                                       "[", "(", "PhysicalQuantity")):
            _master_print(f"  be.{nm}() -> {rep}")
            if r is not None:
                found[nm] = r

    # ---------------- enumerate ContourSegments if present -----------
    _master_print("\n[f] Looking for sub-segments via _segments / segments:")
    for nm in ("segments", "_segments", "contourSegments",
               "subContours", "subContour"):
        v = _try(be, nm)
        if not isinstance(v, str):
            _master_print(f"  be.{nm}() -> {type(v).__name__} {repr(v)[:120]}")
            if isinstance(v, (list, tuple)):
                for i, seg in enumerate(v):
                    _master_print(f"    seg[{i}] type={type(seg).__name__}")
                    _probe(seg, prefix="      ", limit=80)
                    found[f"{nm}__{i}"] = seg

    # ---------------- iterate ContourPoints --------------------------
    cps_obj = None
    try:
        cps_obj = be.contourPoints()
    except Exception:
        try:
            cps_obj = be._ContourSegment__contour_points
        except Exception:
            pass
    if cps_obj is not None:
        try:
            n_pts = int(cps_obj.size())
        except Exception:
            n_pts = len(cps_obj)
        _master_print(f"\n[g] ContourPoints contains {n_pts} entries.")
        if n_pts > 0:
            cp0 = cps_obj[0]
            _master_print(f"  First point type: {type(cp0).__name__}")
            for nm in sorted(dir(cp0)):
                if nm.startswith("__"):
                    continue
                _master_print(f"    {nm}")

            # Try common accessors
            E_list = []
            W_list = []
            kind_list = []
            for i in range(n_pts):
                pt = cps_obj[i]
                # Coerce energy and weight to float (Hartree-internal)
                E_val = None
                W_val = None
                K_val = None
                for nm in ("energy", "Energy", "z", "point", "complexEnergy"):
                    v = _try(pt, nm)
                    if not isinstance(v, str) and v is not None:
                        E_val = v
                        break
                for nm in ("weight", "Weight", "w", "complexWeight"):
                    v = _try(pt, nm)
                    if not isinstance(v, str) and v is not None:
                        W_val = v
                        break
                for nm in ("kind", "type", "segmentKind", "pointKind",
                           "category"):
                    v = _try(pt, nm)
                    if not isinstance(v, str) and v is not None:
                        K_val = v
                        break
                E_list.append(E_val)
                W_list.append(W_val)
                kind_list.append(K_val)

            # Print first 5 points
            _master_print(f"\n  First 5 (E, W, kind):")
            for i in range(min(5, n_pts)):
                _master_print(f"    [{i}] E={E_list[i]!r}  W={W_list[i]!r}  "
                              f"kind={kind_list[i]!r}")

            # Coerce to numpy. SWIG std::complex<double>* is opaque,
            # but we can use ctypes to read 16 bytes (2 doubles) from
            # the address, exploiting the fact that std::complex<double>
            # is binary-compatible with two consecutive doubles.
            import ctypes
            def _coerce_complex(v):
                if v is None:
                    return None
                try:
                    return complex(v)
                except Exception:
                    pass
                # Read 2 doubles from the SWIG pointer address.
                try:
                    addr = int(v)  # SwigPyObject -> address
                    re_val = ctypes.c_double.from_address(addr).value
                    im_val = ctypes.c_double.from_address(
                        addr + ctypes.sizeof(ctypes.c_double)).value
                    return complex(re_val, im_val)
                except Exception:
                    pass
                return None

            # Probe accessor of the SWIG std::complex object
            try:
                cp0 = cps_obj[0]
                cp0_E = cp0.energy()
                _master_print(f"\n  Probe of energy obj on point[0]:")
                _master_print(f"    type: {type(cp0_E).__name__}")
                _master_print(f"    repr: {repr(cp0_E)}")
                _master_print(f"    str:  {str(cp0_E)}")
                for nm in sorted(dir(cp0_E)):
                    if not nm.startswith("_"):
                        _master_print(f"    .{nm}")
                # Try common SWIG patterns
                for nm in ("value", "real", "imag", "this", "thisown",
                           "deref"):
                    try:
                        v = getattr(cp0_E, nm)
                        if callable(v):
                            v = v()
                        _master_print(f"    cp0_E.{nm} = {v!r} ({type(v).__name__})")
                    except Exception as exc:
                        pass
            except Exception as exc:
                _master_print(f"  cannot probe energy: {exc}")

            # Maybe scaleWeight + a separate "real()" + "imag()" on point itself?
            for nm in ("realEnergy", "imagEnergy", "realWeight", "imagWeight",
                       "energyReal", "energyImag", "weightReal", "weightImag",
                       "complexEnergy", "complexWeight", "energyRe", "energyIm"):
                try:
                    v = getattr(cps_obj[0], nm)
                    if callable(v):
                        v = v()
                    _master_print(f"  cp0.{nm} = {v!r}")
                except Exception:
                    pass

            # Maybe there is a vectorised way
            for nm in ("energies", "weights", "Es", "Ws", "energyArray",
                       "weightArray"):
                try:
                    v = getattr(cps_obj, nm)
                    if callable(v):
                        v = v()
                    _master_print(f"  cps_obj.{nm} = {repr(v)[:160]}")
                except Exception:
                    pass

            E_np = np.asarray([_coerce_complex(v) for v in E_list],
                              dtype=object)
            W_np = np.asarray([_coerce_complex(v) for v in W_list],
                              dtype=object)
            if all(v is not None for v in E_np) and all(v is not None for v in W_np):
                E_arr_H = np.asarray(E_np, dtype=np.complex128)
                W_arr_H = np.asarray(W_np, dtype=np.complex128)
                # Convert from Hartree to eV (energies). Weights are in
                # Hartree; the integral ∫ G(E) f(E) dE has weights with
                # units of energy, so in eV the weight is W_H * Ha_to_eV.
                E_arr_eV = E_arr_H * _HARTREE_TO_EV
                W_arr_eV = W_arr_H * _HARTREE_TO_EV
                np.save(os.path.join(args.output_dir, "qatk_contour_E_eV.npy"),
                        E_arr_eV)
                np.save(os.path.join(args.output_dir, "qatk_contour_W_eV.npy"),
                        W_arr_eV)
                np.save(os.path.join(args.output_dir, "qatk_contour_E_Ha.npy"),
                        E_arr_H)
                np.save(os.path.join(args.output_dir, "qatk_contour_W_Ha.npy"),
                        W_arr_H)
                np.save(os.path.join(args.output_dir, "qatk_contour_kind.npy"),
                        np.asarray(kind_list, dtype=object))
                _master_print(f"\n  Saved contour ({n_pts} pts) to {args.output_dir}")
                _master_print(
                    f"  E_eV range: Re=[{E_arr_eV.real.min():+.4f}, "
                    f"{E_arr_eV.real.max():+.4f}]   "
                    f"Im=[{E_arr_eV.imag.min():+.4f}, "
                    f"{E_arr_eV.imag.max():+.4f}]")
                _master_print(
                    f"  W_eV range: |W|=[{np.abs(W_arr_eV).min():.4e}, "
                    f"{np.abs(W_arr_eV).max():.4e}]")
                # Also save the structured kind information
                kinds_unique = sorted({str(k) for k in kind_list})
                _master_print(f"  unique kinds: {kinds_unique}")
            else:
                _master_print("\n  Could not coerce all points to complex; "
                              "skipping save.")

    # ---------------- save what we have ------------------------------
    out_meta = {
        "be_sig": be_sig,
        "be_type": type(be).__name__,
        "param_circle_points": sc.circlePoints(),
        "param_fermi_function_poles": sc.fermiFunctionPoles(),
        "param_fermi_line_points": sc.fermiLinePoints(),
        "param_circle_eccentricity": sc.circleEccentricity(),
        "param_logarithmic_bunching": sc.logarithmicBunching(),
        "param_integral_lower_bound_eV": float(_to_eV(sc.integralLowerBound())),
        "mu_eV": args.mu_eV,
        "kT_eV": kT_eV,
        "_numberOfContourPoints": int(_try(sc, "_numberOfContourPoints")),
        "found_keys": sorted(found.keys()),
    }
    with open(os.path.join(args.output_dir,
                            "qatk_semicircle_probe.json"), "w") as f:
        json.dump(out_meta, f, indent=2, default=repr)
    _master_print(f"\n  Saved probe meta -> {args.output_dir}/qatk_semicircle_probe.json")

    # If we found an "energies" or "samplingPoints", coerce to ndarray
    saved_E = None
    saved_W = None
    for E_key, W_key in (
        ("energies", "weights"), ("samplingPoints", "samplingWeights"),
        ("contourPoints", "weights"), ("contour_points", "weights"),
        ("ePoints", "eWeights"), ("points", "weights"),
        ("circle_points", "circle_weights"),
        ("circleEnergies", "circleWeights"),
    ):
        if E_key in found and W_key in found:
            try:
                E_arr = _to_eV(found[E_key]).astype(np.complex128)
                W_arr = _to_eV(found[W_key]).astype(np.complex128)
                if E_arr.ndim == 1 and E_arr.shape == W_arr.shape:
                    saved_E, saved_W = E_arr, W_arr
                    _master_print(f"  PICKED ({E_key}, {W_key}) -> "
                                  f"shapes {E_arr.shape}, {W_arr.shape}")
                    break
            except Exception as exc:
                _master_print(f"  failed to coerce ({E_key},{W_key}): {exc}")

    if saved_E is not None:
        np.save(os.path.join(args.output_dir, "qatk_contour_E.npy"), saved_E)
        np.save(os.path.join(args.output_dir, "qatk_contour_W.npy"), saved_W)
        _master_print(f"  Saved E/W (n={saved_E.size}) to {args.output_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) or 0)
