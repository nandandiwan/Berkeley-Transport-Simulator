#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit QATK density-matrix export paths vs live calculateDensityMatrix.

Compares several ways to obtain P(k) on the intrinsic device:

  A. SCF export on disk (density_matrix_kstack.npy from qatk_pn_ozaki_scf)
  B. Frozen rebuild + AtomicShift(-phi) + update()  (qatk_frozen_dm_second_solve)
  C. Load converged HDF5 -> calculateDensityMatrix **without** update
  D. Load HDF5 -> device.update() once -> calculateDensityMatrix
  E. Load HDF5 -> swap Ozaki M=64 max_steps=0 calc -> update() -> calculateDensityMatrix
  F. Fresh Ozaki intrinsic SCF (same as qatk_pn_ozaki_scf) -> live extract vs disk export
  G. MullikenPopulation.orbitals() vs diag(P@S)

Run::

    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \\
        scripts/qatk/qatk_dm_export_audit.py \\
        --hdf5 scripts/qatk/Device_Silicon_alpha_100_0.hdf5 \\
        --scf-dir tests/diagnostics/intrinsic_qatk \\
        --frozen-dir /tmp/qatk_frozen_dm_intrinsic_M64 \\
        --output-json /tmp/qatk_dm_export_audit_intrinsic.json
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
    _extract_density_matrix_kstack,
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


def _mulliken_from_api(device):
    """MullikenPopulation API per-orbital (spin-summed)."""
    mp = MullikenPopulation(device)
    for getter_name, getter in [
        ("orbitals(Spin.Sum)", lambda m: np.asarray(m.orbitals(spin=Spin.Sum), dtype=float)),
        ("orbitals()", lambda m: np.asarray(m.orbitals(), dtype=float)),
    ]:
        try:
            arr = getter(mp)
            return arr, getter_name
        except Exception:
            continue
    raise RuntimeError("MullikenPopulation.orbitals() failed")


def _stats_vs_ref(P_stack, S_stack, kw, P_ref, label):
    n_k = P_stack.shape[0]
    n_orb = P_stack.shape[1]
    opa = 10
    n_atoms = n_orb // opa
    frob = []
    orb_max = []
    atom_max = []
    for ik in range(n_k):
        d = P_stack[ik] - P_ref[ik]
        frob.append(float(np.linalg.norm(d)))
        dn = np.real(np.diag(d @ S_stack[ik]))
        orb_max.append(float(np.max(np.abs(dn)) * 1e3))
        atom_max.append(float(np.max(np.abs(
            dn.reshape(n_atoms, opa).sum(1))) * 1e3))
    n_w = np.zeros(n_orb)
    n_ref_w = np.zeros(n_orb)
    for ik in range(n_k):
        w = float(kw[ik])
        n_w += w * np.real(np.diag(P_stack[ik] @ S_stack[ik]))
        n_ref_w += w * np.real(np.diag(P_ref[ik] @ S_stack[ik]))
    return {
        "label": label,
        "frob_per_k_mean": float(np.mean(frob)),
        "frob_per_k_max": float(np.max(frob)),
        "orb_max_per_k_mean": float(np.mean(orb_max)),
        "orb_max_per_k_max": float(np.max(orb_max)),
        "atom_max_per_k_max": float(np.max(atom_max)),
        "kw_orb_max_me": float(np.max(np.abs(n_w - n_ref_w)) * 1e3),
        "kw_atom_max_me": float(np.max(np.abs(
            (n_w - n_ref_w).reshape(n_atoms, opa).sum(1))) * 1e3),
        "P_stack": P_stack,
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--hdf5", default=None,
                   help="SemiCircle geometry HDF5 (paths C-E); optional if "
                        "--run-fresh-ozaki-scf only")
    p.add_argument("--scf-dir", required=True)
    p.add_argument("--frozen-dir", default=None)
    p.add_argument("--ozaki-poles", type=int, default=64)
    p.add_argument("--concentration", type=float, default=0.0)
    p.add_argument("--run-fresh-ozaki-scf", action="store_true",
                   help="Path F: rebuild intrinsic Ozaki SCF and compare live "
                        "calculateDensityMatrix to disk export")
    p.add_argument("--skip-hdf5-paths", action="store_true",
                   help="Skip slow SemiCircle HDF5 paths C-E")
    p.add_argument("--output-json", default=None)
    args = p.parse_args(argv)

    if not args.run_fresh_ozaki_scf and not args.hdf5:
        p.error("provide --hdf5 and/or --run-fresh-ozaki-scf")

    scf_dir = args.scf_dir
    kpts = np.load(os.path.join(scf_dir, "kpoints_xy.npy"))
    kw = np.load(os.path.join(scf_dir, "kweights_xy.npy")).astype(float)
    P_scf = np.load(os.path.join(scf_dir, "density_matrix_kstack.npy"))
    S_scf = np.load(os.path.join(scf_dir, "S_device_kstack_DM.npy"))

    if processIsMaster():
        print("=" * 72)
        print("QATK DM export path audit")
        print("=" * 72)
        print("  HDF5    : %s" % (args.hdf5 or "(skipped)"))
        print("  SCF dir : %s" % scf_dir)
        print("  reference: density_matrix_kstack.npy from qatk_pn_ozaki_scf")

    results = {}

    # B: frozen on disk
    if args.frozen_dir and os.path.isdir(args.frozen_dir):
        P_frz = np.load(os.path.join(args.frozen_dir,
                                     "density_matrix_kstack.npy"))
        results["B_frozen_rebuild"] = _stats_vs_ref(
            P_frz, S_scf, kw, P_scf, "frozen rebuild vs SCF export")

    device = None
    if args.hdf5 and not args.skip_hdf5_paths:
        device = _load_device_from_hdf5(args.hdf5)
        calc_type = type(device.calculator()).__name__
        if processIsMaster():
            print("\n  Loaded HDF5 calculator: %s" % calc_type)
            try:
                cp = device.calculator().contourParameters()
                ec = cp.equilibriumContour()
                print("  equilibrium contour: %s  poles=%s" % (
                    type(ec).__name__,
                    ec.numberOfPoles() if hasattr(ec, "numberOfPoles") else "?"))
            except Exception as exc:
                print("  contour info: %s" % exc)

        # C: HDF5 calculateDensityMatrix without update
        if processIsMaster():
            print("\n--- C: HDF5 load, NO update, calculateDensityMatrix ---")
        t0 = time.time()
        P_c, S_c, _, _, _ = _extract_density_matrix_kstack(device, kpts, kw)
        if processIsMaster():
            print("  done in %.1f s" % (time.time() - t0))
        results["C_hdf5_no_update"] = _stats_vs_ref(
            P_c, S_c, kw, P_scf, "HDF5 no-update vs SCF export")

        # Mulliken API on loaded device (no update)
        if processIsMaster():
            try:
                api_orb, api_name = _mulliken_from_api(device)
                n_w_dm = np.zeros(P_scf.shape[1])
                for ik in range(P_scf.shape[0]):
                    n_w_dm += float(kw[ik]) * np.real(
                        np.diag(P_c[ik] @ S_c[ik]))
                dm_orb = n_w_dm.reshape(-1, 10)
                api_orb_2d = (api_orb.reshape(-1, 10)
                              if api_orb.size == dm_orb.size
                              else api_orb)
                max_api_dm = float(np.max(np.abs(api_orb_2d - dm_orb)) * 1e3)
                print("  Mulliken API (%s) vs diag(P@S) on path C: "
                      "max=%.4f me/orb" % (api_name, max_api_dm))
                results["C_api_vs_Pdiag_me"] = max_api_dm
            except Exception as exc:
                print("  Mulliken API failed: %s" % exc)

        # D: one more device.update() on loaded HDF5 then extract
        if processIsMaster():
            print("\n--- D: HDF5 load, device.update(), calculateDensityMatrix ---")
        t0 = time.time()
        device.update()
        P_d, S_d, _, _, _ = _extract_density_matrix_kstack(device, kpts, kw)
        if processIsMaster():
            print("  update+extract done in %.1f s" % (time.time() - t0))
        results["D_hdf5_after_update"] = _stats_vs_ref(
            P_d, S_d, kw, P_scf, "HDF5 after update vs SCF export")

        # E: swap fresh Ozaki calculator (max_steps=0), update, extract
        if processIsMaster():
            print("\n--- E: HDF5 load, swap Ozaki M=%d max_steps=0, update ---"
                  % args.ozaki_poles)
        device_e = _load_device_from_hdf5(args.hdf5)
        calc_e = _build_calculator(
            ozaki_poles=args.ozaki_poles, max_steps=0, tol=1.0e-5)
        device_e.setCalculator(calc_e)
        t0 = time.time()
        device_e.update()
        P_e, S_e, _, _, _ = _extract_density_matrix_kstack(device_e, kpts, kw)
        if processIsMaster():
            print("  swap+update+extract done in %.1f s" % (time.time() - t0))
        results["E_hdf5_swap_calc_update"] = _stats_vs_ref(
            P_e, S_e, kw, P_scf, "HDF5 swap calc vs SCF export")

        # Compare D vs B (frozen) if available
        if "B_frozen_rebuild" in results:
            results["D_vs_B_frozen"] = _stats_vs_ref(
                P_d, S_d, kw, results["B_frozen_rebuild"]["P_stack"],
                "HDF5 update vs frozen rebuild")

    # F: fresh Ozaki SCF — definitive export vs calculateDensityMatrix test
    if args.run_fresh_ozaki_scf:
        if processIsMaster():
            print("\n--- F: fresh Ozaki M=%d intrinsic SCF (qatk_pn_ozaki_scf) ---"
                  % args.ozaki_poles)
        t0 = time.time()
        dev_f = _build_device(args.concentration)
        calc_f = _build_calculator(
            ozaki_poles=args.ozaki_poles, max_steps=200, tol=1.0e-5)
        dev_f.setCalculator(calc_f)
        dev_f.update()
        if processIsMaster():
            print("  SCF converged in %.1f s" % (time.time() - t0))
            try:
                ec = calc_f.contourParameters().equilibriumContour()
                print("  contour: %s" % type(ec).__name__)
            except Exception:
                pass

        P_f1, S_f1, _, _, _ = _extract_density_matrix_kstack(dev_f, kpts, kw)
        results["F1_fresh_scf_extract"] = _stats_vs_ref(
            P_f1, S_f1, kw, P_scf, "fresh Ozaki SCF extract vs disk export")

        # Second extract without update — should match F1 exactly
        P_f2, S_f2, _, _, _ = _extract_density_matrix_kstack(dev_f, kpts, kw)
        results["F2_reextract_no_update"] = _stats_vs_ref(
            P_f2, S_f2, kw, P_f1, "re-extract vs first extract (same device)")

        dev_f.update()
        P_f3, S_f3, _, _, _ = _extract_density_matrix_kstack(dev_f, kpts, kw)
        results["F3_after_second_update"] = _stats_vs_ref(
            P_f3, S_f3, kw, P_f1, "second update vs first extract")

        if "B_frozen_rebuild" in results:
            results["F1_vs_frozen"] = _stats_vs_ref(
                P_f1, S_f1, kw, results["B_frozen_rebuild"]["P_stack"],
                "fresh SCF extract vs frozen rebuild")

        if processIsMaster():
            try:
                api_orb, api_name = _mulliken_from_api(dev_f)
                n_w_dm = np.zeros(P_f1.shape[1])
                for ik in range(P_f1.shape[0]):
                    n_w_dm += float(kw[ik]) * np.real(
                        np.diag(P_f1[ik] @ S_f1[ik]))
                dm_orb = n_w_dm.reshape(-1, 10)
                api_orb_2d = (api_orb.reshape(-1, 10)
                              if api_orb.size == dm_orb.size
                              else api_orb)
                max_api_dm = float(np.max(np.abs(api_orb_2d - dm_orb)) * 1e3)
                print("  Mulliken API (%s) vs diag(P@S) on path F: "
                      "max=%.4f me/orb" % (api_name, max_api_dm))
                results["F_api_vs_Pdiag_me"] = max_api_dm
            except Exception as exc:
                print("  Mulliken API on F failed: %s" % exc)

        device = dev_f

    # Print summary table
    if processIsMaster():
        print("\n" + "=" * 72)
        print("Summary vs SCF export (density_matrix_kstack.npy)")
        print("=" * 72)
        print("  %-28s  %8s  %8s  %8s  %8s" % (
            "path", "||dP||_k", "orb/k", "kw orb", "kw atom"))
        for key in ["B_frozen_rebuild", "C_hdf5_no_update",
                    "D_hdf5_after_update", "E_hdf5_swap_calc_update",
                    "F1_fresh_scf_extract", "F2_reextract_no_update",
                    "F3_after_second_update", "F1_vs_frozen"]:
            if key not in results:
                continue
            r = results[key]
            print("  %-28s  %8.3f  %8.3f  %8.3f  %8.3f" % (
                r["label"][:28],
                r["frob_per_k_mean"],
                r["orb_max_per_k_max"],
                r["kw_orb_max_me"],
                r["kw_atom_max_me"]))

        print("\n  Interpretation:")
        print("  - F1 ~ 0: disk export == live calculateDensityMatrix post-SCF")
        print("  - F2 ~ 0: calculateDensityMatrix is stable without re-update")
        print("  - F1 large vs B: frozen rebuild != in-memory SCF device")
        print("  - C uses SemiCircle HDF5; not comparable to Ozaki export")

        if device is not None:
            kpt = kpts[0].tolist()
            raw = calculateDensityMatrix(device, kpoint=kpt)
            arr = _to_numpy(raw)
            print("\n  calculateDensityMatrix raw shape @ k=0: %s" % (arr.shape,))
            if arr.ndim == 3:
                print("    ndim=3: spin components; export sums axis 0")

        if args.output_json:
            slim = {k: {kk: vv for kk, vv in v.items() if kk != "P_stack"}
                    for k, v in results.items() if isinstance(v, dict)}
            with open(args.output_json, "w") as f:
                json.dump(slim, f, indent=2)
            print("\n  JSON -> %s" % args.output_json)

    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
