#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit every ``calculateDensityMatrix`` → numpy recipe at k=0.

Tests the prime suspects for corrupt ``density_matrix_kstack`` exports:

  * ``.inUnitsOf(eV)`` on a dimensionless DM
  * spin ``.sum(axis=0)`` vs ``[0]`` vs ``mean``
  * ``np.asarray`` vs ``.toArray()``

Loads a converged device from HDF5 (post-SCF in-memory state) and compares
each variant to:

  * on-disk ``density_matrix_kstack.npy[ik]`` (legacy export)
  * ``MullikenPopulation`` API orbitals
  * pole-sum ``P_from_arc`` if ``--reference-dir`` supplies arc data

Writes ``<output-dir>/``::

    variant_summary.json
    P_variant_<name>_k0.npy   (one file per 2-D variant)
    S_canonical_k0.npy

Run several times (repeat flag) to check stability::

    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \\
        scripts/qatk/qatk_dm_k0_variant_audit.py \\
        --hdf5 scripts/qatk/Device_Silicon_alpha_100_results.hdf5 \\
        --reference-dir tests/diagnostics/intrinsic_qatk \\
        --output-dir tests/diagnostics/intrinsic_dm_k0_variant_audit \\
        --repeats 3

Berkeley summary::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_dm_k0_variant_audit.py
"""
from __future__ import absolute_import

import argparse
import json
import os
import sys
import time

import numpy as np
from NanoLanguage import (
    DeviceConfiguration,
    MullikenPopulation,
    Spin,
    calculateDensityMatrix,
    calculateHamiltonianAndOverlap,
    nlread,
    processIsMaster,
)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from qatk_numpy_export import (  # noqa: E402
    density_matrix_variants,
    hamiltonian_to_numpy_eV,
    mulliken_orbital,
    occ_stats,
    overlap_to_numpy,
    overlap_variants,
    spin_summed_2d,
)


def _load_device(hdf5_path):
    device = nlread(hdf5_path, DeviceConfiguration)[-1]
    if device.calculator() is None:
        from NanoLanguage import DeviceLCAOCalculator, DeviceSemiEmpiricalCalculator
        for cls in (DeviceSemiEmpiricalCalculator, DeviceLCAOCalculator):
            calcs = nlread(hdf5_path, cls)
            if calcs:
                device.setCalculator(calcs[-1], initial_state=device)
                break
    if device.calculator() is None:
        raise RuntimeError("No calculator on %s" % hdf5_path)
    return device


def _norm_stats(P, S, P_ref, mull_api):
    d = P - P_ref
    mull = mulliken_orbital(P, S)
    api = np.asarray(mull_api, dtype=float).reshape(-1)
    return {
        "frob_vs_ref": float(np.linalg.norm(d)),
        "orb_max_me_vs_ref": float(np.max(np.abs(np.real(np.diag(d @ S)))) * 1e3),
        "mull_max_me_vs_api": float(np.max(np.abs(mull - api)) * 1e3),
        "occ": occ_stats(P),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="k=0 DM export variant audit")
    p.add_argument("--hdf5", required=True)
    p.add_argument("--reference-dir", required=True,
                   help="dir with kpoints_xy.npy and density_matrix_kstack.npy")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--k-index", type=int, default=0)
    p.add_argument("--repeats", type=int, default=1,
                   help="re-call calculateDensityMatrix N times (stability)")
    args = p.parse_args(argv)

    ref_dir = os.path.abspath(args.reference_dir)
    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    kpts = np.load(os.path.join(ref_dir, "kpoints_xy.npy"))
    ik = int(args.k_index)
    kpt = tuple(float(x) for x in kpts[ik])
    P_legacy = np.load(os.path.join(ref_dir, "density_matrix_kstack.npy"))[ik]
    P_arc_path = os.path.join(
        ref_dir, "..", "intrinsic_qatk_dm_full_k0", "P_from_arc_k0.npy")
    P_arc = np.load(P_arc_path) if os.path.isfile(P_arc_path) else None

    device = _load_device(args.hdf5)
    if processIsMaster():
        print("=" * 76)
        print("QATK DM k=0 export variant audit")
        print("=" * 76)
        print("  HDF5 : %s" % args.hdf5)
        print("  k    : %d  %s" % (ik, kpt))
        print("  calc : %s" % type(device.calculator()).__name__)

    t0 = time.time()
    Hk, Sk = calculateHamiltonianAndOverlap(device, kpoint=kpt)
    H = spin_summed_2d(hamiltonian_to_numpy_eV(Hk))
    S_vars = overlap_variants(Sk)
    S = S_vars.get("toArray", S_vars.get("asarray"))
    S = spin_summed_2d(S)

    mull_api = np.asarray(
        MullikenPopulation(device).orbitals(spin=Spin.Sum), dtype=float).reshape(-1)

    repeat_frobs = []
    P_variants = {}
    for rep in range(int(args.repeats)):
        Pk = calculateDensityMatrix(device, kpoint=kpt)
        variants = density_matrix_variants(Pk)
        if rep == 0:
            for key, val in variants.items():
                if key in ("raw_ndim", "raw_shape") or key.endswith("_error"):
                    continue
                if isinstance(val, np.ndarray) and val.ndim == 2:
                    P_variants[key] = val
        else:
            P0 = P_variants.get("asarray")
            P1 = variants.get("asarray")
            if P0 is not None and P1 is not None:
                repeat_frobs.append(float(np.linalg.norm(P0 - P1)))

    summary = {
        "hdf5": args.hdf5,
        "reference_dir": ref_dir,
        "k_index": ik,
        "kpoint": list(kpt),
        "raw_P_shape": variants.get("raw_shape"),
        "raw_P_ndim": variants.get("raw_ndim"),
        "legacy_kstack_occ": occ_stats(P_legacy),
        "repeat_asarray_frob": repeat_frobs,
        "variants": {},
    }

    if processIsMaster():
        print("\n  %-22s  %8s  %8s  %8s  %8s  PSD" % (
            "variant", "||dP||", "orb me", "mull me", "vs arc"))
        print("  " + "-" * 72)

    best_psd = None
    for name, P in sorted(P_variants.items()):
        st = _norm_stats(P, S, P_legacy, mull_api)
        st_arc = None
        if P_arc is not None:
            st_arc = float(np.linalg.norm(P - P_arc))
            st["frob_vs_arc"] = st_arc
        summary["variants"][name] = {
            k: v for k, v in st.items() if k != "occ"
        }
        summary["variants"][name]["occ"] = st["occ"]
        if st["occ"]["valid"]:
            score = st["frob_vs_ref"]
            if best_psd is None or score < best_psd[0]:
                best_psd = (score, name, st)

        if processIsMaster():
            arc_s = "%8.3f" % st_arc if st_arc is not None else "     n/a"
            psd = "OK" if st["occ"]["valid"] else "BAD"
            print("  %-22s  %8.3f  %8.3f  %8.3f  %s  %s" % (
                name,
                st["frob_vs_ref"],
                st["orb_max_me_vs_ref"],
                st["mull_max_me_vs_api"],
                arc_s,
                psd,
            ))
        np.save(os.path.join(out_dir, "P_variant_%s_k0.npy" % name), P)

    np.save(os.path.join(out_dir, "P_legacy_kstack_k0.npy"), P_legacy)
    np.save(os.path.join(out_dir, "S_canonical_k0.npy"), S)
    np.save(os.path.join(out_dir, "H_k0.npy"), H)
    if P_arc is not None:
        np.save(os.path.join(out_dir, "P_from_arc_k0.npy"), P_arc)

    if best_psd:
        summary["best_psd_variant"] = {
            "name": best_psd[1],
            "frob_vs_legacy": best_psd[0],
            "stats": {k: v for k, v in best_psd[2].items() if k != "occ"},
        }

    summary["elapsed_s"] = float(time.time() - t0)
    with open(os.path.join(out_dir, "variant_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    if processIsMaster():
        print("\n  Legacy kstack PSD: min=%+.4f max=%+.4f #neg=%d" % (
            summary["legacy_kstack_occ"]["min"],
            summary["legacy_kstack_occ"]["max"],
            summary["legacy_kstack_occ"]["n_neg"],
        ))
        if repeat_frobs:
            print("  Repeat stability (asarray): %s" % repeat_frobs)
        if best_psd:
            print("\n  Best PSD variant vs legacy: %s  ||dP||=%.3f" % (
                best_psd[1], best_psd[0]))
        print("  saved -> %s (%.1f s)" % (out_dir, summary["elapsed_s"]))

    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
