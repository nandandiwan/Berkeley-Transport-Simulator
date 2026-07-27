#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export QATK retarded Green's function G(z_p) at Ozaki contour poles.

Uses a **frozen-phi** intrinsic device (``max_steps=0`` + ``AtomicShift(-phi)``)
so we avoid a full Poisson SCF.  At each contour pole ``z_p``:

  * ``calculateRetardedGreenFunction``  (QATK API)
  * ``calculateSelfEnergy`` left/right  (live Sigma at ``z_p``)
  * ``calculateHamiltonianAndOverlap`` @ k  (once)

Writes to ``<output-dir>/``::

    contour_E.npy, contour_W.npy
    H_k0.npy, S_k0.npy
    G_stack_2pl.npy          (n_E, n_2pl, n_2pl) spin-summed, units 1/eV
    SigmaL_stack.npy         (n_E, n_lead, n_lead) eV
    SigmaR_stack.npy
    metadata.json

Run (intrinsic Si, k=0, all 64 poles — ~5-15 min)::

    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \\
        scripts/qatk/qatk_G_pole_export.py \\
        --reference-dir tests/diagnostics/intrinsic_qatk \\
        --output-dir tests/diagnostics/intrinsic_G_poles_k0

Quick smoke (4 poles)::

    ... --pole-stop 4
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
_SRC_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from qatk_pn_ozaki_scf import _build_calculator, _build_device  # noqa: E402


def _to_numpy_eV(x):
    if hasattr(x, "inUnitsOf"):
        return np.asarray(x.inUnitsOf(eV), dtype=np.complex128)
    return np.asarray(x, dtype=np.complex128)


def _to_numpy_overlap(x):
    try:
        return np.asarray(x.toArray(), dtype=np.complex128)
    except Exception:
        return np.asarray(x, dtype=np.complex128)


_HARTREE_TO_EV = 27.211386245988


def _to_numpy_inv_eV(x):
    """Retarded G from QATK API -> numpy in units of 1/eV."""
    try:
        arr = np.asarray(x.toArray(), dtype=np.complex128)
    except Exception:
        arr = np.asarray(x, dtype=np.complex128)
    # API array is in 1/Hartree; Berkeley uses 1/eV.
    return arr / _HARTREE_TO_EV


def _spin_summed_2d(arr):
    a = np.asarray(arr, dtype=np.complex128)
    if a.ndim == 3:
        if a.shape[0] in (1, 2):
            return a.sum(axis=0)
        return a[..., 0]
    return a


def _pole_energy(z_complex):
    """Return (energy, eta) PhysicalQuantity pair for complex contour z (eV)."""
    z = complex(z_complex)
    e_real = float(z.real) * eV
    e_imag = float(z.imag)
    eta = max(e_imag, 1e-15) * eV
    return e_real, eta


def main(argv=None):
    p = argparse.ArgumentParser(description="Export QATK G(z_p) at Ozaki poles")
    p.add_argument("--reference-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--concentration", type=float, default=0.0)
    p.add_argument("--ozaki-poles", type=int, default=64)
    p.add_argument("--k-index", type=int, default=0)
    p.add_argument("--pole-start", type=int, default=0)
    p.add_argument("--pole-stop", type=int, default=None,
                   help="exclusive end; default all poles")
    p.add_argument("--fermi-eV", type=float, default=0.5786711605941421,
                   help="Berkeley OzakiContour mu (eV)")
    args = p.parse_args(argv)

    ref_dir = os.path.abspath(args.reference_dir)
    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    kpts = np.load(os.path.join(ref_dir, "kpoints_xy.npy"))
    ik = int(args.k_index)
    kpt = tuple(float(x) for x in kpts[ik])

    meta_sig = os.path.join(ref_dir, "qatk_sigma_meta.json")
    n_lead = 80
    if os.path.isfile(meta_sig):
        with open(meta_sig) as f:
            n_lead = int(json.load(f).get("n_lead", n_lead))
    n_2pl = 2 * n_lead
    idx = np.arange(n_2pl)

    cE_path = os.path.join(ref_dir, "qatk_sigma_contour_E.npy")
    if not os.path.isfile(cE_path):
        raise SystemExit("Missing %s — run sigma export first." % cE_path)
    cE_all = np.load(cE_path).astype(np.complex128)

    cw_path = os.path.join(ref_dir, "qatk_contour_W_eV.npy")
    cw_file = None
    if os.path.isfile(cw_path):
        cw_try = np.load(cw_path).astype(np.complex128)
        if cw_try.size >= cE_all.size:
            cw_file = cw_try

    from qatk_ozaki_weights import KT_EV, ozaki_contour_points_and_weights  # noqa: E402
    _, cw_berk = ozaki_contour_points_and_weights(
        args.fermi_eV, KT_EV, args.ozaki_poles)
    cw_all = cw_file if cw_file is not None else cw_berk

    n_E_total = min(int(args.ozaki_poles), cE_all.size)
    p0 = max(0, int(args.pole_start))
    p1 = int(args.pole_stop) if args.pole_stop is not None else n_E_total
    p1 = min(p1, n_E_total)
    pole_ix = np.arange(p0, p1, dtype=int)
    cE = cE_all[pole_ix]
    cw = cw_berk[pole_ix]

    phi_path = os.path.join(ref_dir, "phi_qatk_atom_V.npy")
    phi_atom = np.load(phi_path) if os.path.isfile(phi_path) else np.zeros(104)

    if processIsMaster():
        print("=" * 72)
        print("QATK G(z_p) pole export (frozen phi, intrinsic)")
        print("=" * 72)
        print("  reference : %s" % ref_dir)
        print("  output    : %s" % out_dir)
        print("  k index   : %d  kpt = %s" % (ik, kpt))
        print("  poles     : %d..%d of %d" % (p0, p1, n_E_total))
        print("  n_lead    : %d   2-PL slice = %d" % (n_lead, n_2pl))

    t0 = time.time()
    device = _build_device(args.concentration)
    shifts = [(i, -float(phi_atom[i]) * eV) for i in range(phi_atom.shape[0])]
    device.centralRegion().setExternalPotential(AtomicShift(shifts))
    calc = _build_calculator(
        ozaki_poles=args.ozaki_poles, max_steps=0, tol=1.0e-5)
    device.setCalculator(calc)

    if processIsMaster():
        print("\n  frozen NEGF update (max_steps=0) ...")
    device.update()
    if processIsMaster():
        print("  done in %.1f s" % (time.time() - t0))

    se_calc = RecursionSelfEnergy(tolerance=1e-13, maximum_iteration=400)

    Hk, Sk = calculateHamiltonianAndOverlap(device, kpoint=kpt)
    H = _spin_summed_2d(_to_numpy_eV(Hk))
    S = _spin_summed_2d(_to_numpy_overlap(Sk))
    n_orb = H.shape[0]

    n_p = pole_ix.size
    G_stack = np.zeros((n_p, n_2pl, n_2pl), dtype=np.complex128)
    sigL_stack = np.zeros((n_p, n_lead, n_lead), dtype=np.complex128)
    sigR_stack = np.zeros((n_p, n_lead, n_lead), dtype=np.complex128)
    g_man_check = np.zeros(n_p, dtype=float)

    if processIsMaster():
        print("\n  pole loop (%d points) ..." % n_p)

    for ip, z in enumerate(cE):
        e_real, eta = _pole_energy(z)
        sL = calculateSelfEnergy(
            device, energy=e_real, kpoint=kpt, contribution=Left,
            eta=eta, self_energy_calculator=se_calc)
        sR = calculateSelfEnergy(
            device, energy=e_real, kpoint=kpt, contribution=Right,
            eta=eta, self_energy_calculator=se_calc)
        sL_arr = _to_numpy_eV(sL)
        sR_arr = _to_numpy_eV(sR)
        sigL_stack[ip] = sL_arr
        sigR_stack[ip] = sR_arr

        G = calculateRetardedGreenFunction(
            device, energy=e_real, kpoint=kpt, eta=eta,
            self_energy_calculator=se_calc)
        G_api = _spin_summed_2d(_to_numpy_inv_eV(G))

        A = complex(z) * S - H
        A[:n_lead, :n_lead] -= sL_arr
        A[-n_lead:, -n_lead:] -= sR_arr
        G_man = np.linalg.inv(A)
        g_man_check[ip] = float(np.max(np.abs(G_api - G_man)))

        # Use manual inv with live QATK H,S,Sigma as the reference slice.
        G_stack[ip] = G_man[np.ix_(idx, idx)]

        if processIsMaster() and (ip == 0 or (ip + 1) % 8 == 0 or ip + 1 == n_p):
            print("    pole %3d  z=%+.4f%+.4fj eV  max|G_api-G_man|=%.2e  |G|~%.2e"
                  % (int(pole_ix[ip]), z.real, z.imag, g_man_check[ip],
                     float(np.max(np.abs(G_man)))))

    np.save(os.path.join(out_dir, "contour_E.npy"), cE)
    np.save(os.path.join(out_dir, "contour_W.npy"), cw)
    np.save(os.path.join(out_dir, "pole_indices.npy"), pole_ix)
    np.save(os.path.join(out_dir, "H_k0.npy"), H)
    np.save(os.path.join(out_dir, "S_k0.npy"), S)
    np.save(os.path.join(out_dir, "G_stack_2pl.npy"), G_stack)
    np.save(os.path.join(out_dir, "SigmaL_stack.npy"), sigL_stack)
    np.save(os.path.join(out_dir, "SigmaR_stack.npy"), sigR_stack)

    meta = {
        "reference_dir": ref_dir,
        "k_index": ik,
        "kpoint": list(kpt),
        "n_lead": n_lead,
        "n_2pl": n_2pl,
        "n_orb_full": int(n_orb),
        "ozaki_poles": int(args.ozaki_poles),
        "fermi_eV": float(args.fermi_eV),
        "pole_start": int(p0),
        "pole_stop": int(p1),
        "max_G_api_vs_manual": float(np.max(g_man_check)),
        "elapsed_s": float(time.time() - t0),
    }
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    if processIsMaster():
        print("\n  saved -> %s" % out_dir)
        print("  max|G_api-G_man| = %.2e" % meta["max_G_api_vs_manual"])
        print("  elapsed %.1f s" % meta["elapsed_s"])

    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
