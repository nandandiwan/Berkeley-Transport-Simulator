#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export QATK calculateDensityMatrix snapshot at fixed H (frozen phi).

Companion to ``qatk_G_pole_export.py``: saves the QATK-internal DM at the
same Hamiltonian so Berkeley can compare arc assembly vs ``calculateDensityMatrix``.

Writes ``<output-dir>/``::

    P_qatk_dm_k0.npy, S_k0.npy, H_k0.npy, metadata.json

Run::

    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \\
        scripts/qatk/qatk_dm_pipeline_snapshots.py \\
        --reference-dir tests/diagnostics/intrinsic_qatk \\
        --output-dir tests/diagnostics/intrinsic_dm_snapshots_k0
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

from qatk_pn_ozaki_scf import _build_calculator, _build_device  # noqa: E402


def _as2d_spin_summed(x):
    if hasattr(x, "toArray"):
        a = np.asarray(x.toArray(), dtype=np.complex128)
    elif hasattr(x, "inUnitsOf"):
        a = np.asarray(x.inUnitsOf(eV), dtype=np.complex128)
    else:
        a = np.asarray(x, dtype=np.complex128)
    if a.ndim == 3:
        return a.sum(axis=0) if a.shape[0] in (1, 2) else a[..., 0]
    return a


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--reference-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--concentration", type=float, default=0.0)
    p.add_argument("--ozaki-poles", type=int, default=64)
    p.add_argument("--k-index", type=int, default=0)
    args = p.parse_args(argv)

    ref_dir = os.path.abspath(args.reference_dir)
    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    kpts = np.load(os.path.join(ref_dir, "kpoints_xy.npy"))
    ik = int(args.k_index)
    kpt = tuple(float(x) for x in kpts[ik])
    phi = np.load(os.path.join(ref_dir, "phi_qatk_atom_V.npy"))

    if processIsMaster():
        print("=" * 72)
        print("QATK DM pipeline snapshot (frozen phi)")
        print("=" * 72)
        print("  k index : %d  kpt = %s" % (ik, kpt))

    t0 = time.time()
    device = _build_device(args.concentration)
    shifts = [(i, -float(phi[i]) * eV) for i in range(phi.shape[0])]
    device.centralRegion().setExternalPotential(AtomicShift(shifts))
    device.setCalculator(
        _build_calculator(ozaki_poles=args.ozaki_poles, max_steps=0, tol=1.0e-5))
    device.update()

    Pk = calculateDensityMatrix(device, kpoint=kpt)
    Hk, Sk = calculateHamiltonianAndOverlap(device, kpoint=kpt)
    H = _as2d_spin_summed(Hk.inUnitsOf(eV) if hasattr(Hk, "inUnitsOf") else Hk)
    S = _as2d_spin_summed(Sk)
    P = _as2d_spin_summed(Pk)

    np.save(os.path.join(out_dir, "H_k0.npy"), H)
    np.save(os.path.join(out_dir, "S_k0.npy"), S)
    np.save(os.path.join(out_dir, "P_qatk_dm_k0.npy"), P)

    meta = {
        "reference_dir": ref_dir,
        "k_index": ik,
        "kpoint": list(kpt),
        "ozaki_poles": int(args.ozaki_poles),
        "n_orb": int(H.shape[0]),
        "elapsed_s": float(time.time() - t0),
    }
    if os.path.isfile(os.path.join(ref_dir, "density_matrix_kstack.npy")):
        P_scf = np.load(os.path.join(ref_dir, "density_matrix_kstack.npy"))[ik]
        meta["vs_scf_export_frob"] = float(np.linalg.norm(P - P_scf))
        meta["vs_scf_export_orb_max_me"] = float(
            np.max(np.abs(np.real(np.diag((P - P_scf) @ S)))) * 1e3)

    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    if processIsMaster():
        print("  ||P_dm - P_scf_export||_F = %.3e" % meta.get("vs_scf_export_frob", -1))
        print("  orb max me = %.2f" % meta.get("vs_scf_export_orb_max_me", -1))
        print("  saved -> %s (%.1f s)" % (out_dir, meta["elapsed_s"]))
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
