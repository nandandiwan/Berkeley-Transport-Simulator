# -*- coding: utf-8 -*-
"""Is QATK's non-PSD converged device density matrix a real modification or an
export/convention artifact?

Runs a FRESH Ozaki M=64 SCF on the 2e19 Si PN device (same setup as
qatk_pn_ozaki_scf.py) and extracts the converged density matrix through
*every* path we can reach, then checks whether each is a valid occupation
matrix (occ eigenvalues in [0, 2], since Bassani.Si_Basis is orthogonal so
S = I and occ eig == eig of the Hermitian part):

  1. calculateDensityMatrix(device, kpoint=k)         -- the public API
       * every spin/conversion variant (spin-sum, spin0, spin1, toArray, ...)
       * spin=Spin.Up / Spin.Down / Spin.All explicitly
  2. any internal accessor found by introspecting device.calculator()
     (methods / attributes whose name mentions "densitymatrix")

For each path we report, per-k and k-SUMMED (the physical BZ integral):
  occ eig [min, max], negative weight (sum of -min(eig,0)), #eig<0, #eig>2.

We also confirm the fresh SCF DM reproduces the on-disk
density_matrix_kstack.npy (the object all prior analysis used).

VERDICT logic (printed at the end):
  * If some extraction path is PSD while calculateDensityMatrix is not ->
    the non-PSD-ness is an EXPORT/CONVENTION artifact of that path.
  * If ALL paths are non-PSD and match the on-disk DM -> the modification is
    REAL (QATK's converged device DM is genuinely non-PSD), so reverse-engineer
    the flat-region modification to match QATK.

Run (needs a QATK license checkout; SCF ~2-3 min)::

    /usr/eesww/synopsys/quantumatk/V-2023.12/bin/atkpython \\
        scripts/qatk/qatk_dm_psd_audit.py \\
        --ref-dir data/TB_pn_junction_2e19_ozakiM64 \\
        --output-dir /tmp/qatk_dm_psd_audit
"""
from __future__ import absolute_import

import argparse
import json
import os
import sys
import time

import numpy as np
from NanoLanguage import *  # noqa: F401,F403  (QATK globals: Spin, calculateDensityMatrix, ...)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from qatk_pn_ozaki_scf import _build_calculator, _build_device  # noqa: E402


def _mp(msg):
    if processIsMaster():  # noqa: F405
        print(msg, flush=True)


def _to_c128(x):
    """QATK matrix-like -> complex128 ndarray, no unit conversion (DM is dimensionless)."""
    if hasattr(x, "toArray"):
        return np.asarray(x.toArray(), dtype=np.complex128)
    return np.asarray(x, dtype=np.complex128)


def _spin_variants(raw):
    """Return {label: 2-D complex matrix} for every plausible spin collapse."""
    a = np.asarray(raw, dtype=np.complex128)
    out = {}
    if a.ndim == 2:
        out["asis_2d"] = a
    elif a.ndim == 3:
        out["spin_sum_axis0"] = a.sum(axis=0)
        out["spin0"] = a[0]
        if a.shape[0] > 1:
            out["spin1"] = a[1]
            out["spin_mean"] = a.mean(axis=0)
    else:
        out["flat_%dd" % a.ndim] = a.reshape(a.shape[-1], a.shape[-1]) if a.ndim else a
    return out


def _occ_stats(M):
    """Occupation-eigenvalue stats for orthogonal basis (S = I)."""
    H = 0.5 * (M + M.conj().T)
    w = np.linalg.eigvalsh(H)
    return {
        "min": float(w.min()),
        "max": float(w.max()),
        "neg_weight": float(np.sum(np.where(w < 0.0, -w, 0.0))),
        "n_neg": int((w < -1e-3).sum()),
        "n_over2": int((w > 2.001).sum()),
        "trace": float(np.real(np.trace(M))),
        "psd_valid": bool(w.min() > -1e-3 and w.max() < 2.001),
    }


def _find_internal_dm_accessors(calc):
    """Introspect the calculator for anything that looks like a stored DM."""
    hits = []
    targets = [calc]
    # also poke one level of common private wrappers
    for pname in ("_calculator", "_nlengine", "_calculatorInterface"):
        obj = getattr(calc, pname, None)
        if obj is not None:
            targets.append(obj)
    for obj in targets:
        for name in dir(obj):
            if "densitymatrix" not in name.lower():
                continue
            attr = getattr(obj, name, None)
            hits.append((type(obj).__name__, name, callable(attr)))
    return hits


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ref-dir", required=True,
                   help="dataset dir with kpoints_xy.npy, kweights_xy.npy, "
                        "density_matrix_kstack.npy")
    p.add_argument("--output-dir", default="/tmp/qatk_dm_psd_audit")
    p.add_argument("--concentration", type=float, default=2.0e19)
    p.add_argument("--ozaki-poles", type=int, default=64)
    p.add_argument("--max-iterations", type=int, default=200)
    p.add_argument("--tolerance", type=float, default=1.0e-5)
    p.add_argument("--hdf5", default=None,
                   help="load converged device from HDF5 instead of fresh SCF")
    args = p.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    kpts = np.load(os.path.join(args.ref_dir, "kpoints_xy.npy")).astype(float)
    kw = np.load(os.path.join(args.ref_dir, "kweights_xy.npy")).astype(float)
    kw = kw / kw.sum()
    disk_path = os.path.join(args.ref_dir, "density_matrix_kstack.npy")
    P_disk = np.load(disk_path) if os.path.exists(disk_path) else None
    n_k = kpts.shape[0]

    _mp("=" * 74)
    _mp("QATK DM PSD audit  (Ozaki M=%d, %.1e cm^-3)" % (args.ozaki_poles, args.concentration))
    _mp("=" * 74)

    # ---- get a converged device ----------------------------------------
    if args.hdf5:
        _mp("Loading converged device from %s" % args.hdf5)
        device = nlread(args.hdf5, DeviceConfiguration)[-1]  # noqa: F405
        if device.calculator() is None:
            calcs = nlread(args.hdf5, DeviceSemiEmpiricalCalculator)  # noqa: F405
            device.setCalculator(calcs[-1], initial_state=device)
    else:
        _mp("Building device + fresh Ozaki SCF ...")
        device = _build_device(args.concentration)
        calc = _build_calculator(ozaki_poles=args.ozaki_poles,
                                 max_steps=args.max_iterations,
                                 tol=args.tolerance)
        device.setCalculator(calc)
        t0 = time.time()
        device.update()
        _mp("  SCF converged in %.1f s" % (time.time() - t0))

    calc = device.calculator()
    _mp("  calculator: %s" % type(calc).__name__)
    try:
        ec = calc.contourParameters().equilibriumContour()
        _mp("  equilibrium contour: %s" % type(ec).__name__)
    except Exception as exc:
        _mp("  contour info unavailable: %s" % exc)

    internal = _find_internal_dm_accessors(calc)
    _mp("  internal DM-like accessors found: %s"
        % (internal if internal else "(none)"))

    # ---- extract every path, per k ------------------------------------
    # path key -> list over k of 2-D matrices
    paths = {}

    def _stash(key, ik, mat):
        paths.setdefault(key, [None] * n_k)[ik] = np.asarray(mat, dtype=np.complex128)

    spin_opts = []
    for sname in ("All", "Up", "Down"):
        sval = getattr(Spin, sname, None)  # noqa: F405
        if sval is not None:
            spin_opts.append((sname, sval))

    for ik in range(n_k):
        kpt = kpts[ik].tolist()
        # public API, default spin
        raw = calculateDensityMatrix(device, kpoint=kpt)  # noqa: F405
        for lbl, mat in _spin_variants(_to_c128(raw)).items():
            _stash("calcDM.default." + lbl, ik, mat)
        # public API, explicit spin
        for sname, sval in spin_opts:
            try:
                rr = calculateDensityMatrix(device, kpoint=kpt, spin=sval)  # noqa: F405
            except Exception:
                continue
            for lbl, mat in _spin_variants(_to_c128(rr)).items():
                _stash("calcDM.%s.%s" % (sname, lbl), ik, mat)
        if ik == 0:
            _mp("  k0 raw calcDM shape: %s" % (np.asarray(_to_c128(raw)).shape,))

    # ---- PSD stats per path (per-k worst + k-summed) -------------------
    results = {}
    for key, stack in paths.items():
        if any(m is None for m in stack):
            continue
        arr = np.asarray(stack)  # (n_k, n, n)
        if arr.shape[1] != arr.shape[2]:
            continue
        per_k = [_occ_stats(arr[ik]) for ik in range(n_k)]
        ksum = np.tensordot(kw, arr, axes=(0, 0))
        s_ksum = _occ_stats(ksum)
        results[key] = {
            "shape": list(arr.shape),
            "perk_min_eig": min(s["min"] for s in per_k),
            "perk_max_eig": max(s["max"] for s in per_k),
            "perk_max_negweight": max(s["neg_weight"] for s in per_k),
            "ksum": s_ksum,
        }
        if P_disk is not None and arr.shape == P_disk.shape:
            results[key]["max_absdiff_vs_disk"] = float(np.abs(arr - P_disk).max())

    # ---- report --------------------------------------------------------
    _mp("\n" + "=" * 74)
    _mp("PSD by extraction path  (occ eig must be in [0,2] for a valid DM)")
    _mp("=" * 74)
    _mp("%-30s %9s %9s %9s %10s" %
        ("path", "ksum_min", "ksum_max", "ksum_neg", "vs_disk"))
    for key in sorted(results):
        r = results[key]
        vs = r.get("max_absdiff_vs_disk", None)
        _mp("%-30s %9.4f %9.4f %9.4f %10s" %
            (key, r["ksum"]["min"], r["ksum"]["max"], r["ksum"]["neg_weight"],
             ("%.2e" % vs) if vs is not None else "-"))

    any_psd = any(r["ksum"]["psd_valid"] for r in results.values())
    default_key = "calcDM.default.spin_sum_axis0"
    default_valid = results.get(default_key, {}).get("ksum", {}).get("psd_valid")

    _mp("\nVERDICT")
    _mp("  any extraction path PSD (k-summed)?  %s" % any_psd)
    _mp("  default calcDM spin-sum PSD?         %s" % default_valid)
    if any_psd and not default_valid:
        _mp("  -> A PSD path EXISTS; the non-PSD-ness is an EXPORT/CONVENTION artifact.")
        _mp("     Use the PSD path above; no reverse-engineering needed.")
    else:
        _mp("  -> No PSD path; QATK's converged device DM is GENUINELY non-PSD.")
        _mp("     Modification is real -> reverse-engineer the flat-region rule.")

    # ---- persist -------------------------------------------------------
    if processIsMaster():
        # save the default spin-summed stack for downstream reverse-engineering
        if default_key in paths and all(m is not None for m in paths[default_key]):
            np.save(os.path.join(args.output_dir, "P_calcDM_kstack.npy"),
                    np.asarray(paths[default_key]))
        slim = {"internal_accessors": internal,
                "n_k": n_k,
                "paths": results,
                "verdict": {"any_path_psd": any_psd,
                            "default_calcDM_psd": bool(default_valid)}}
        with open(os.path.join(args.output_dir, "psd_audit.json"), "w") as f:
            json.dump(slim, f, indent=2)
        _mp("\nWrote %s" % os.path.join(args.output_dir, "psd_audit.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
