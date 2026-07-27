# -*- coding: utf-8 -*-
"""Dump QATK's per-orbital Mulliken populations from the converged
DeviceConfiguration in ``Device_Silicon_alpha_100_results.hdf5``.

This is the smoking-gun comparison for diagnosing whether Berkeley's
NEGF agrees with QATK at the per-orbital level. Berkeley already has

    DFT_data/TB_pn_junction_2e19/mulliken_qatk_per_atom.npy   shape (104,)

This script adds

    DFT_data/TB_pn_junction_2e19/mulliken_qatk_per_orbital.npy   shape (104, 10)

so the two codes can be compared at the per-orbital level (s, px, py,
pz, dxy, dyz, dzx, dx2y2, dz2, s*).

Why we want this
----------------
Berkeley's NEGF, fed QATK's *exact* phi and QATK's *cached* lead Sigma,
gives a per-atom error of roughly +0.25 me on the L extension and -0.20
me on the R extension. At the per-orbital level (Berkeley-internal),
this shows up as a large alternating px<->pz redistribution (~+/-0.36
me/orbital) on odd-numbered extension atoms.

If QATK has the SAME px<->pz redistribution -> the per-atom error is a
true Mulliken-aggregation feature and not a Berkeley bug. If QATK does
NOT have it -> the redistribution is a Berkeley artifact in either
(a) the contour-integrated G^R, or (b) the way Berkeley couples the
cached Sigma into the first/last PL block of the device.

Run:
    /usr/eesww/synopsys/quantumatk/V-2023.12/bin/atkpython \
        qatk_scripts/qatk_dump_orbital_occupation.py
"""
from __future__ import absolute_import

import json
import os

import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "DFT_data", "TB_pn_junction_2e19")
HDF5_PATH = os.path.join(_SCRIPT_DIR, "Device_Silicon_alpha_100_results.hdf5")

_OPA = 10
_N_CENTRAL_ATOMS = 104


def _master_print(msg):
    if processIsMaster():
        print(msg, flush=True)


def _try_extract_per_orbital(mulliken):
    """Try several QATK API spellings to extract per-orbital values.

    Returns (per_orbital_array, getter_name) on success or
    (None, errors) on failure.
    """
    errors = []
    candidates = [
        ("orbitals(spin=Spin.Sum)",
         lambda mp: np.asarray(mp.orbitals(spin=Spin.Sum), dtype=float)),
        ("orbitals()",
         lambda mp: np.asarray(mp.orbitals(), dtype=float)),
        ("evaluate(spin=Spin.Sum)",
         lambda mp: np.asarray(mp.evaluate(spin=Spin.Sum), dtype=float)),
        ("perOrbital(spin=Spin.Sum)",
         lambda mp: np.asarray(mp.perOrbital(spin=Spin.Sum), dtype=float)),
        ("perOrbital()",
         lambda mp: np.asarray(mp.perOrbital(), dtype=float)),
        # Some versions only expose a flat array; we'll reshape later.
        ("__call__(spin=Spin.Sum)",
         lambda mp: np.asarray(mp(spin=Spin.Sum), dtype=float)),
    ]
    for name, getter in candidates:
        try:
            arr = getter(mulliken)
        except Exception as exc:
            errors.append("%s : %s" % (name, exc))
            continue
        if arr.size == 0:
            errors.append("%s : returned empty" % name)
            continue
        return arr, name
    return None, errors


def main():
    _master_print("Loading converged DeviceConfiguration from %s" % HDF5_PATH)
    device_config = nlread(HDF5_PATH, DeviceConfiguration)[-1]
    _master_print("  loaded")

    if not os.path.isdir(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ----------------------------------------------------------------
    # 1) Per-atom Mulliken (sanity, should match the existing reference)
    # ----------------------------------------------------------------
    mulliken = MullikenPopulation(device_config)
    _master_print("\n=== Per-atom Mulliken (sanity check) ===")
    try:
        per_atom = np.asarray(mulliken.atoms(spin=Spin.Sum), dtype=float)
        _master_print("  per_atom shape : %s" % (per_atom.shape,))
        _master_print("  per_atom min   : %.6f" % per_atom.min())
        _master_print("  per_atom max   : %.6f" % per_atom.max())
        _master_print("  per_atom mean  : %.6f" % per_atom.mean())
    except Exception as exc:
        _master_print("  per-atom extraction failed: %s" % exc)
        per_atom = None

    # ----------------------------------------------------------------
    # 2) Per-orbital Mulliken (the main goal)
    # ----------------------------------------------------------------
    _master_print("\n=== Per-orbital Mulliken (main payload) ===")
    arr, info = _try_extract_per_orbital(mulliken)
    if arr is None:
        _master_print("  ALL per-orbital getters failed; tried:")
        for line in info:
            _master_print("    " + line)
        # As a last resort, look at the spec via dir()
        _master_print("\n  MullikenPopulation public methods:")
        for name in sorted(dir(mulliken)):
            if not name.startswith("_"):
                _master_print("    " + name)
        raise SystemExit(2)
    _master_print("  getter         : %s" % info)
    _master_print("  raw shape      : %s" % (arr.shape,))
    _master_print("  total electrons: %.6f" % float(arr.sum()))

    # Reshape to (n_atoms, opa) if we got back a flat array.
    if arr.ndim == 1:
        if arr.size % _OPA != 0:
            raise SystemExit(
                "  raw size %d is not a multiple of OPA=%d, cannot reshape"
                % (arr.size, _OPA))
            return
        arr = arr.reshape(-1, _OPA)
    elif arr.ndim == 2 and arr.shape[1] != _OPA and arr.shape[0] == _OPA:
        arr = arr.T

    if arr.shape != (_N_CENTRAL_ATOMS, _OPA):
        _master_print("  WARNING: per-orbital array has unexpected shape %s; "
                      "expected (%d, %d)"
                      % (arr.shape, _N_CENTRAL_ATOMS, _OPA))

    if processIsMaster():
        _master_print("  per-orbital min  : %.6f" % arr.min())
        _master_print("  per-orbital max  : %.6f" % arr.max())
        _master_print("  per-orbital mean : %.6f" % arr.mean())

        # Internal cross-check: sum across orbitals must match per-atom.
        sum_across_orb = arr.sum(axis=1)
        if per_atom is not None and per_atom.shape == sum_across_orb.shape:
            diff = sum_across_orb - per_atom
            _master_print("  consistency: max|sum_orb_per_atom - per_atom| = "
                          "%.3e" % np.abs(diff).max())

        # ------------------------------------------------------------
        # 3) Save
        # ------------------------------------------------------------
        out_path = os.path.join(OUTPUT_DIR, "mulliken_qatk_per_orbital.npy")
        np.save(out_path, arr)
        _master_print("  saved -> %s" % out_path)

        # ------------------------------------------------------------
        # 4) Pretty-print L and R extension
        # ------------------------------------------------------------
        labels = ['s', 'px', 'py', 'pz',
                  'dxy', 'dyz', 'dzx', 'dx2y2', 'dz2', 's*']
        _master_print("\n  Per-orbital L extension (atoms 0..7):")
        _master_print("    a | " + " ".join("%8s" % lab for lab in labels))
        for a in range(min(8, arr.shape[0])):
            _master_print(
                "  %3d | " % a + " ".join("%8.5f" % v for v in arr[a]))
        _master_print("\n  Per-orbital R extension (atoms %d..%d):"
                      % (arr.shape[0] - 8, arr.shape[0] - 1))
        _master_print("    a | " + " ".join("%8s" % lab for lab in labels))
        for a in range(max(0, arr.shape[0] - 8), arr.shape[0]):
            _master_print(
                "  %3d | " % a + " ".join("%8.5f" % v for v in arr[a]))

        meta = {
            "getter": info,
            "raw_shape": list(arr.shape),
            "total_electrons": float(arr.sum()),
            "per_orbital_min": float(arr.min()),
            "per_orbital_max": float(arr.max()),
            "per_orbital_mean": float(arr.mean()),
        }
        with open(os.path.join(OUTPUT_DIR,
                               "mulliken_qatk_per_orbital_meta.json"),
                  "w") as f:
            json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
