#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export canonical ``density_matrix_kstack`` from a converged HDF5 device.

Uses ``qatk_numpy_export.extract_density_matrix_kstack`` (no ``inUnitsOf(eV)``
on P, ``toArray()`` for S).  Only writes ``density_matrix_kstack_valid.npy``
when all k-slices are PSD (often fails — use arc pole-sum reference instead).

Run::

    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \\
        scripts/qatk/qatk_export_valid_dm_kstack.py \\
        --hdf5 scripts/qatk/Device_Silicon_alpha_100_results.hdf5 \\
        --reference-dir tests/diagnostics/intrinsic_qatk \\
        --output-dir tests/diagnostics/intrinsic_qatk
"""
from __future__ import absolute_import

import argparse
import json
import os
import sys
import time

import numpy as np
from NanoLanguage import DeviceConfiguration, nlread, processIsMaster

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from qatk_numpy_export import occ_stats  # noqa: E402
from qatk_pn_ozaki_scf import _extract_density_matrix_kstack  # noqa: E402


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


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--hdf5", required=True)
    p.add_argument("--reference-dir", required=True,
                   help="dir with kpoints_xy.npy, kweights_xy.npy")
    p.add_argument("--output-dir", default=None,
                   help="defaults to reference-dir")
    p.add_argument("--compare-legacy", action="store_true",
                   help="print norms vs density_matrix_kstack.npy if present")
    args = p.parse_args(argv)

    ref_dir = os.path.abspath(args.reference_dir)
    out_dir = os.path.abspath(args.output_dir or ref_dir)
    kpts = np.load(os.path.join(ref_dir, "kpoints_xy.npy"))
    kw = np.load(os.path.join(ref_dir, "kweights_xy.npy")).astype(float)

    device = _load_device(args.hdf5)
    if processIsMaster():
        print("=" * 72)
        print("Export valid density_matrix_kstack from HDF5")
        print("=" * 72)
        print("  HDF5: %s" % args.hdf5)
        print("  out : %s" % out_dir)

    t0 = time.time()
    P_stack, S_stack, H_stack, Mull_per_orb, Mull_per_atom = \
        _extract_density_matrix_kstack(device, kpts, kw)

    meta = {
        "source_hdf5": args.hdf5,
        "n_k": int(P_stack.shape[0]),
        "n_orb": int(P_stack.shape[1]),
        "mulliken_total_e": float(Mull_per_atom.sum()),
        "elapsed_s": float(time.time() - t0),
        "psd_per_k": [],
    }

    bad = 0
    for ik in range(P_stack.shape[0]):
        st = occ_stats(P_stack[ik])
        meta["psd_per_k"].append(st)
        if not st["valid"]:
            bad += 1

    if processIsMaster():
        os.makedirs(out_dir, exist_ok=True)
        print("  Mulliken total: %.6f e" % Mull_per_atom.sum())
        print("  PSD k-slices  : %d/%d valid" % (P_stack.shape[0] - bad, P_stack.shape[0]))
        st0 = meta["psd_per_k"][0]
        print("  k=0 occ       : [%.4f, %.4f]  #neg=%d" % (
            st0["min"], st0["max"], st0["n_neg"]))

        legacy = os.path.join(ref_dir, "density_matrix_kstack.npy")
        if args.compare_legacy and os.path.isfile(legacy):
            P_old = np.load(legacy)
            d = P_stack - P_old
            frob = [float(np.linalg.norm(d[ik])) for ik in range(P_stack.shape[0])]
            print("  vs legacy ||dP||_F: mean=%.3f max=%.3f (k=0 %.3f)" % (
                np.mean(frob), np.max(frob), frob[0]))

        if bad == 0:
            out_path = os.path.join(out_dir, "density_matrix_kstack_valid.npy")
            np.save(out_path, P_stack)
            np.save(os.path.join(out_dir, "S_device_kstack_DM_valid.npy"), S_stack)
            meta_path = os.path.join(out_dir, "density_matrix_kstack_valid_meta.json")
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)
            print("  WROTE %s (%.1f s)" % (out_path, meta["elapsed_s"]))
        else:
            print("\n  NOT WRITTEN: calculateDensityMatrix k-stack is non-PSD.")
            print("  Use pole-sum arc DM (P_from_arc / density_matrix_kstack_arc.npy)")
            print("  for full-matrix comparison with Berkeley.")

    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main() or 0)
