#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export intrinsic 2-PL (160-orb) slice at k=0 from live QATK.

Minimal reproduction bundle for the contour / DM mismatch:

  * Run Ozaki M=64 intrinsic SCF (conc=0) **or** load converged HDF5 + swap Ozaki.
  * At k=0 only: ``calculateDensityMatrix``, ``calculateHamiltonianAndOverlap``.
  * Save full-device and ``orb[0:2*n_lead]`` sub-blocks.

Paths written to ``<output-dir>/``:

  H_full_k0.npy, S_full_k0.npy, P_live_k0.npy
  H_2pl_k0.npy, S_2pl_k0.npy, P_live_2pl_k0.npy
  kpoint_k0.npy, metadata.json

Optional ``--frozen-rebuild``: also run frozen ``max_steps=0`` + ``update()`` and
save ``P_frozen_*`` (expect ~31 me/orb orbital mismatch vs SCF export subblock).

Run::

    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \\
        scripts/qatk/qatk_2pl_mini_export.py \\
        --reference-dir tests/diagnostics/intrinsic_qatk \\
        --output-dir tests/diagnostics/intrinsic_2pl_k0

Then compare (Berkeley)::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_2pl_mini_compare.py
"""
from __future__ import absolute_import

import argparse
import json
import os
import sys
import time

import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from qatk_pn_ozaki_scf import (  # noqa: E402
    _build_calculator,
    _build_device,
    _to_numpy,
)


def _load_device_from_hdf5(hdf5_path):
    devices = nlread(hdf5_path, DeviceConfiguration)
    device = devices[-1]
    if device.calculator() is None:
        for cls in (DeviceSemiEmpiricalCalculator, DeviceLCAOCalculator):
            calcs = nlread(hdf5_path, cls)
            if calcs:
                device.setCalculator(calcs[-1], initial_state=device)
                break
    if device.calculator() is None:
        raise RuntimeError("No calculator on %s" % hdf5_path)
    return device


def _extract_psh(Hk, Sk, Pk):
    """Spin-summed numpy arrays from QATK API objects."""
    P_arr = _to_numpy(Pk)
    S_arr = _to_numpy(Sk)
    H_arr = np.asarray(Hk.inUnitsOf(eV), dtype=np.complex128)
    if P_arr.ndim == 3:
        P_arr = P_arr.sum(axis=0) if P_arr.shape[0] in (1, 2) else P_arr[..., 0]
    if S_arr.ndim == 3:
        S_arr = S_arr[0] if S_arr.shape[0] in (1, 2) else S_arr[..., 0]
    if H_arr.ndim == 3:
        H_arr = H_arr[0] if H_arr.shape[0] in (1, 2) else H_arr[..., 0]
    return H_arr, S_arr, P_arr


def _save_slice(path, arr, idx):
    np.save(path, arr[np.ix_(idx, idx)])


def main(argv=None):
    p = argparse.ArgumentParser(description="QATK 2-PL mini export at k=0")
    p.add_argument("--reference-dir", required=True,
                   help="intrinsic_qatk (kpoints + optional scf P reference)")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--hdf5", default=None,
                   help="optional HDF5; default fresh Ozaki SCF build")
    p.add_argument("--concentration", type=float, default=0.0)
    p.add_argument("--ozaki-poles", type=int, default=64)
    p.add_argument("--k-index", type=int, default=0)
    p.add_argument("--frozen-rebuild", action="store_true",
                   help="also run frozen max_steps=0 rebuild path")
    p.add_argument("--no-scf", action="store_true",
                   help="with --hdf5: skip device.update(), only calculateDensityMatrix")
    args = p.parse_args(argv)

    ref_dir = args.reference_dir
    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    kpts = np.load(os.path.join(ref_dir, "kpoints_xy.npy"))
    ik = int(args.k_index)
    kpt = kpts[ik].tolist()

    n_lead = 80
    meta_ref = os.path.join(ref_dir, "qatk_sigma_meta.json")
    if os.path.isfile(meta_ref):
        with open(meta_ref) as f:
            n_lead = int(json.load(f).get("n_lead", n_lead))
    n_2pl = 2 * n_lead
    idx = np.arange(n_2pl)

    if processIsMaster():
        print("=" * 72)
        print("QATK 2-PL mini export (intrinsic k=0)")
        print("=" * 72)
        print("  reference : %s" % ref_dir)
        print("  output    : %s" % out_dir)
        print("  k index   : %d  kpt = %s" % (ik, kpt))
        print("  n_lead    : %d   2-PL slice = %d orbitals" % (n_lead, n_2pl))

    t0 = time.time()

    if args.hdf5:
        device = _load_device_from_hdf5(args.hdf5)
        calc = _build_calculator(
            ozaki_poles=args.ozaki_poles, max_steps=200, tol=1.0e-5)
        device.setCalculator(calc)
        mode = "hdf5+ozaki_swap"
        if not args.no_scf:
            if processIsMaster():
                print("\n  device.update() on HDF5 with Ozaki M=%d..." % args.ozaki_poles)
            device.update()
        else:
            mode = "hdf5_no_update"
    else:
        if processIsMaster():
            print("\n  Fresh intrinsic Ozaki SCF (conc=%g, M=%d)..." % (
                args.concentration, args.ozaki_poles))
        device = _build_device(args.concentration)
        calc = _build_calculator(
            ozaki_poles=args.ozaki_poles, max_steps=200, tol=1.0e-5)
        device.setCalculator(calc)
        device.update()
        mode = "fresh_ozaki_scf"

    if processIsMaster():
        print("  extract calculateDensityMatrix @ k=%d ..." % ik)
    Pk = calculateDensityMatrix(device, kpoint=kpt)
    Hk, Sk = calculateHamiltonianAndOverlap(device, kpoint=kpt)
    H, S, P_live = _extract_psh(Hk, Sk, Pk)

    np.save(os.path.join(out_dir, "H_full_k0.npy"), H)
    np.save(os.path.join(out_dir, "S_full_k0.npy"), S)
    np.save(os.path.join(out_dir, "P_live_k0.npy"), P_live)
    np.save(os.path.join(out_dir, "kpoint_k0.npy"), np.asarray(kpt, dtype=float))
    _save_slice(os.path.join(out_dir, "H_2pl_k0.npy"), H, idx)
    _save_slice(os.path.join(out_dir, "S_2pl_k0.npy"), S, idx)
    _save_slice(os.path.join(out_dir, "P_live_2pl_k0.npy"), P_live, idx)

    # Reference P from original SCF export if present
    ref_p_stack = os.path.join(ref_dir, "density_matrix_kstack.npy")
    if os.path.isfile(ref_p_stack):
        P_scf = np.load(ref_p_stack)[ik]
        np.save(os.path.join(out_dir, "P_scf_export_k0.npy"), P_scf)
        _save_slice(os.path.join(out_dir, "P_scf_export_2pl_k0.npy"), P_scf, idx)

    results = {
        "mode": mode,
        "k_index": ik,
        "kpoint": kpt,
        "n_lead": n_lead,
        "n_2pl": n_2pl,
        "n_orb_full": int(H.shape[0]),
        "ozaki_poles": int(args.ozaki_poles),
        "concentration_cm3": float(args.concentration),
        "elapsed_s": float(time.time() - t0),
    }

    if args.frozen_rebuild:
        if processIsMaster():
            print("\n  Frozen rebuild (max_steps=0) + update() ...")
        phi_path = os.path.join(ref_dir, "phi_qatk_atom_V.npy")
        phi_atom = np.load(phi_path) if os.path.isfile(phi_path) else np.zeros(104)
        device_fr = _build_device(args.concentration)
        shifts = [(i, -float(phi_atom[i]) * eV)
                  for i in range(phi_atom.shape[0])]
        device_fr.centralRegion().setExternalPotential(AtomicShift(shifts))
        calc_fr = _build_calculator(
            ozaki_poles=args.ozaki_poles, max_steps=0, tol=1.0e-5)
        device_fr.setCalculator(calc_fr)
        device_fr.update()
        Pk_fr = calculateDensityMatrix(device_fr, kpoint=kpt)
        Hk_fr, Sk_fr = calculateHamiltonianAndOverlap(device_fr, kpoint=kpt)
        _, _, P_frozen = _extract_psh(Hk_fr, Sk_fr, Pk_fr)
        np.save(os.path.join(out_dir, "P_frozen_k0.npy"), P_frozen)
        _save_slice(os.path.join(out_dir, "P_frozen_2pl_k0.npy"), P_frozen, idx)
        results["frozen_rebuild"] = True

    if processIsMaster():
        # Quick self-check vs export
        if os.path.isfile(os.path.join(out_dir, "P_scf_export_k0.npy")):
            P_scf = np.load(os.path.join(out_dir, "P_scf_export_k0.npy"))
            d_full = float(np.linalg.norm(P_live - P_scf))
            d_2pl = float(np.linalg.norm(
                P_live[np.ix_(idx, idx)] - P_scf[np.ix_(idx, idx)]))
            print("\n  live vs scf_export:")
            print("    full ||dP||_F = %.3e   2pl ||dP||_F = %.3e" % (d_full, d_2pl))
            results["live_vs_scf_export_frob_full"] = d_full
            results["live_vs_scf_export_frob_2pl"] = d_2pl

        with open(os.path.join(out_dir, "metadata.json"), "w") as f:
            json.dump(results, f, indent=2)
        print("\n  saved -> %s" % out_dir)
        print("  elapsed %.1f s" % results["elapsed_s"])

    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
