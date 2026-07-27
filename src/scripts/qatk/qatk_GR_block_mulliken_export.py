#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export QATK G^R(z_p), build block Mulliken, compare to kstack reference.

At each Ozaki pole on converged SCF ``H_DM`` + cached ``qatk_sigma``:

  * ``G_api``  — ``calculateRetardedGreenFunction`` (QATK)
  * ``G_man``  — ``inv(zS - H_eff - Σ)`` (Berkeley dense, same H/Σ)

Mulliken paths (per k, then k-weighted):

  * ``dense_api``   — full ``Gint_api @ S`` Hermitised + baseline
  * ``dense_man``   — same from ``G_man``
  * ``blocks_api``  — NN PL blocks extracted from each ``G_api`` pole
  * ``blocks_man``  — NN PL blocks from each ``G_man`` pole
  * ``kstack_ref``  — ``Re diag(P_kstack @ S)``

Run (PN Ozaki M64, all k — needs atkpython, ~30–60 min)::

    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \\
        scripts/qatk/qatk_GR_block_mulliken_export.py \\
        --reference-dir data/TB_pn_junction_2e19_ozakiM64 \\
        --output-dir data/TB_pn_junction_2e19_ozakiM64/qatk_GR_block_mulliken \\
        --concentration 2e19 --use-scf-kstack --all-k

Smoke (k=0, 4 poles)::

    ... --k-index 0 --pole-stop 4 --save-full-G

Berkeley compare::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_qatk_GR_block_mulliken.py \\
        --export-dir data/TB_pn_junction_2e19_ozakiM64/qatk_GR_block_mulliken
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
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from gr_mulliken_numpy import (  # noqa: E402
    HARTREE_TO_EV,
    apply_H_shift,
    extract_nn_pl_blocks,
    green_manual,
    mulliken_atom_from_orbital,
    mulliken_atom_from_P,
    mulliken_orbital_from_gint,
    mulliken_orbital_from_gint_blocks,
)
from qatk_pn_ozaki_scf import _build_calculator, _build_device  # noqa: E402
from qatk_ozaki_weights import KT_EV, ozaki_contour_points_and_weights  # noqa: E402

OPA = 10


def _to_numpy_inv_eV(x):
    try:
        arr = np.asarray(x.toArray(), dtype=np.complex128)
    except Exception:
        arr = np.asarray(x, dtype=np.complex128)
    return arr / HARTREE_TO_EV


def _spin_summed_2d(arr):
    a = np.asarray(arr, dtype=np.complex128)
    if a.ndim == 3:
        return a.sum(axis=0) if a.shape[0] in (1, 2) else a[..., 0]
    return a


def _to_numpy_overlap(x):
    try:
        return np.asarray(x.toArray(), dtype=np.complex128)
    except Exception:
        return np.asarray(x, dtype=np.complex128)


def _pole_energy(z_complex):
    z = complex(z_complex)
    return float(z.real) * eV, max(float(z.imag), 1e-15) * eV


def _load_scf_stack(ref_dir, ik):
    meta_path = os.path.join(ref_dir, "metadata.json")
    meta = {}
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    H = np.load(os.path.join(ref_dir, "H_device_kstack_DM.npy")).astype(np.complex128)
    units = str(meta.get("hamiltonian_units", ""))
    if "Hartree" in units or float(np.max(np.abs(H))) < 3.0:
        H = H * HARTREE_TO_EV
    S = np.load(os.path.join(ref_dir, "S_device_kstack_DM.npy")).astype(np.complex128)
    sigL = np.load(os.path.join(ref_dir, "qatk_sigma_L.npy"))[ik]
    sigR = np.load(os.path.join(ref_dir, "qatk_sigma_R.npy"))[ik]
    shift = 0.0
    phi_path = os.path.join(ref_dir, "phi_qatk_atom_V.npy")
    if os.path.isfile(phi_path):
        phi = np.load(phi_path)
        Vbi = float(phi[-8:].mean() - phi[:8].mean())
        shift = -0.5 * Vbi
    Hk = apply_H_shift(H[ik], shift)
    return Hk, S[ik], sigL, sigR, shift, meta


def _process_one_k(
    ik,
    kpt,
    device,
    se_calc,
    ref_dir,
    out_dir,
    cE,
    cw,
    baseline,
    args,
    use_scf,
    P_kstack,
    kw,
    H_dev=None,
    S_dev=None,
):
    """Pole loop + Mulliken for one k-index."""
    n_lead = int(np.load(os.path.join(ref_dir, "qatk_sigma_L.npy")).shape[-1])
    n_orb = int(P_kstack.shape[1]) if P_kstack is not None else 1040

    if use_scf:
        H, S, sigL_k, sigR_k, shift, _ = _load_scf_stack(ref_dir, ik)
    else:
        Hk, Sk = calculateHamiltonianAndOverlap(device, kpoint=kpt)
        H = _spin_summed_2d(np.asarray(Hk.inUnitsOf(eV), dtype=np.complex128))
        S = _spin_summed_2d(np.asarray(Sk.toArray(), dtype=np.complex128))
        shift = 0.0
        sigL_k = sigR_k = None

    n_p = cE.size
    g_diff_api_dev = np.zeros(n_p, dtype=np.float64)
    g_diff_scf_dev = np.zeros(n_p, dtype=np.float64)
    G_api_stack = (np.zeros((n_p, n_orb, n_orb), dtype=np.complex128)
                   if args.save_full_G else None)
    G_man_stack = (np.zeros((n_p, n_orb, n_orb), dtype=np.complex128)
                   if args.save_full_G else None)

    Gint_api = np.zeros((n_orb, n_orb), dtype=np.complex128)
    Gint_man = np.zeros((n_orb, n_orb), dtype=np.complex128)
    n_blocks = n_orb // n_lead
    bs = n_lead
    Gd_a = [np.zeros((bs, bs), dtype=np.complex128) for _ in range(n_blocks)]
    Gu_a = [np.zeros((bs, bs), dtype=np.complex128) for _ in range(n_blocks - 1)]
    Gl_a = [np.zeros((bs, bs), dtype=np.complex128) for _ in range(n_blocks - 1)]
    Gd_m = [np.zeros((bs, bs), dtype=np.complex128) for _ in range(n_blocks)]
    Gu_m = [np.zeros((bs, bs), dtype=np.complex128) for _ in range(n_blocks - 1)]
    Gl_m = [np.zeros((bs, bs), dtype=np.complex128) for _ in range(n_blocks - 1)]

    for ip, z in enumerate(cE):
        e_real, eta = _pole_energy(z)
        if use_scf:
            sL = sigL_k[ip]
            sR = sigR_k[ip]
        else:
            sL = np.asarray(
                calculateSelfEnergy(
                    device, energy=e_real, kpoint=kpt, contribution=Left,
                    eta=eta, self_energy_calculator=se_calc).inUnitsOf(eV),
                dtype=np.complex128)
            sR = np.asarray(
                calculateSelfEnergy(
                    device, energy=e_real, kpoint=kpt, contribution=Right,
                    eta=eta, self_energy_calculator=se_calc).inUnitsOf(eV),
                dtype=np.complex128)

        G_man = green_manual(z, H, S, sL, sR, n_lead)
        if H_dev is not None and S_dev is not None:
            G_dev = green_manual(z, H_dev, S_dev, sL, sR, n_lead)
            g_diff_scf_dev[ip] = float(np.linalg.norm(G_man - G_dev))
        else:
            G_dev = G_man

        if args.skip_device or device is None:
            G_api = G_dev.copy()
        else:
            try:
                G_obj = calculateRetardedGreenFunction(
                    device, energy=e_real, kpoint=kpt, eta=eta,
                    self_energy_calculator=se_calc)
                G_api = _spin_summed_2d(_to_numpy_inv_eV(G_obj))
            except Exception as exc:
                if processIsMaster():
                    print("    pole %d G_api failed: %s — using G_dev" % (ip, exc))
                G_api = G_dev.copy()

        g_diff_api_dev[ip] = float(np.linalg.norm(G_api - G_dev))
        w = complex(cw[ip])
        Gint_api += w * G_api
        Gint_man += w * G_man
        if G_api_stack is not None:
            G_api_stack[ip] = G_api
            G_man_stack[ip] = G_man

        da, ua, la = extract_nn_pl_blocks(G_api, n_lead, n_orb)
        dm, um, lm = extract_nn_pl_blocks(G_man, n_lead, n_orb)
        for i, blk in enumerate(da):
            Gd_a[i] += w * blk
        for i, blk in enumerate(ua):
            Gu_a[i] += w * blk
        for i, blk in enumerate(la):
            Gl_a[i] += w * blk
        for i, blk in enumerate(dm):
            Gd_m[i] += w * blk
        for i, blk in enumerate(um):
            Gu_m[i] += w * blk
        for i, blk in enumerate(lm):
            Gl_m[i] += w * blk

    bd_api = (Gd_a, Gu_a, Gl_a)
    bd_man = (Gd_m, Gu_m, Gl_m)

    S_api = S_dev if S_dev is not None else S
    n_dense_api = mulliken_orbital_from_gint(
        Gint_api, S_api, hermitise=True, baseline=baseline)
    n_dense_man = mulliken_orbital_from_gint(
        Gint_man, S, hermitise=True, baseline=baseline)
    n_blk_api = mulliken_orbital_from_gint_blocks(
        *bd_api, S_api, n_orb=n_orb, block_size=n_lead,
        hermitise=True, baseline=baseline)
    n_blk_man = mulliken_orbital_from_gint_blocks(
        *bd_man, S, n_orb=n_orb, block_size=n_lead,
        hermitise=True, baseline=baseline)

    atom_dense_api = mulliken_atom_from_orbital(n_dense_api, OPA)
    atom_dense_man = mulliken_atom_from_orbital(n_dense_man, OPA)
    atom_blk_api = mulliken_atom_from_orbital(n_blk_api, OPA)
    atom_blk_man = mulliken_atom_from_orbital(n_blk_man, OPA)
    atom_kstack = None
    if P_kstack is not None:
        atom_kstack = mulliken_atom_from_P(P_kstack[ik], S, OPA)

    kdir = os.path.join(out_dir, "k%02d" % ik)
    os.makedirs(kdir, exist_ok=True)
    np.save(os.path.join(kdir, "G_api_vs_man_dev_norm.npy"), g_diff_api_dev)
    np.save(os.path.join(kdir, "G_scf_vs_dev_norm.npy"), g_diff_scf_dev)
    np.save(os.path.join(kdir, "G_api_vs_man_norm.npy"), g_diff_api_dev)
    np.save(os.path.join(kdir, "mulliken_dense_api.npy"), atom_dense_api)
    np.save(os.path.join(kdir, "mulliken_dense_man.npy"), atom_dense_man)
    np.save(os.path.join(kdir, "mulliken_blocks_api.npy"), atom_blk_api)
    np.save(os.path.join(kdir, "mulliken_blocks_man.npy"), atom_blk_man)
    if atom_kstack is not None:
        np.save(os.path.join(kdir, "mulliken_kstack_ref.npy"), atom_kstack)
    if G_api_stack is not None:
        np.save(os.path.join(kdir, "G_api_stack.npy"), G_api_stack)
        np.save(os.path.join(kdir, "G_man_stack.npy"), G_man_stack)
        np.save(os.path.join(kdir, "H_eff.npy"), H)
        np.save(os.path.join(kdir, "S.npy"), S)

    row = {
        "k_index": int(ik),
        "max_G_api_vs_dev": float(np.max(g_diff_api_dev)),
        "mean_G_api_vs_dev": float(np.mean(g_diff_api_dev)),
        "max_G_scf_vs_dev": float(np.max(g_diff_scf_dev)),
        "max_dn_dense_api_me": None,
        "max_dn_dense_man_me": None,
        "max_dn_blocks_api_me": None,
        "max_dn_blocks_man_me": None,
    }
    if atom_kstack is not None:
        row["max_dn_dense_api_me"] = float(
            np.max(np.abs(atom_dense_api - atom_kstack)) * 1e3)
        row["max_dn_dense_man_me"] = float(
            np.max(np.abs(atom_dense_man - atom_kstack)) * 1e3)
        row["max_dn_blocks_api_me"] = float(
            np.max(np.abs(atom_blk_api - atom_kstack)) * 1e3)
        row["max_dn_blocks_man_me"] = float(
            np.max(np.abs(atom_blk_man - atom_kstack)) * 1e3)

    if processIsMaster():
        print("  k=%2d  max|G_api-G_dev|=%.2e  max|G_scf-G_dev|=%.2e  "
              "dn_dense_man=%.3f me  dn_blocks_man=%.3f me  vs kstack"
              % (ik, row["max_G_api_vs_dev"],
                 row.get("max_G_scf_vs_dev") or 0.0,
                 row.get("max_dn_dense_man_me") or 0.0,
                 row.get("max_dn_blocks_man_me") or 0.0))

    return row, {
        "dense_api": atom_dense_api,
        "dense_man": atom_dense_man,
        "blocks_api": atom_blk_api,
        "blocks_man": atom_blk_man,
        "kstack": atom_kstack,
    }, float(kw[ik])


def main(argv=None):
    p = argparse.ArgumentParser(description="QATK G^R block Mulliken export")
    p.add_argument("--reference-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--concentration", type=float, default=2e19)
    p.add_argument("--ozaki-poles", type=int, default=64)
    p.add_argument("--fermi-eV", type=float, default=0.5786711605941421)
    p.add_argument("--k-index", type=int, default=0)
    p.add_argument("--all-k", action="store_true")
    p.add_argument("--use-scf-kstack", action="store_true",
                   help="H_DM + cached qatk_sigma (Berkeley production gauge)")
    p.add_argument("--pole-start", type=int, default=0)
    p.add_argument("--pole-stop", type=int, default=None)
    p.add_argument("--save-full-G", action="store_true",
                   help="Save G_api_stack.npy and G_man_stack.npy per k")
    p.add_argument("--skip-device", action="store_true",
                   help="Skip device update; G_api=G_man (offline test)")
    args = p.parse_args(argv)

    ref_dir = os.path.abspath(args.reference_dir)
    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    kpts = np.load(os.path.join(ref_dir, "kpoints_xy.npy"))
    kw = np.load(os.path.join(ref_dir, "kweights_xy.npy")).astype(float)
    kw = kw / kw.sum()
    n_k = kpts.shape[0]
    k_list = list(range(n_k)) if args.all_k else [int(args.k_index)]

    meta_ref = {}
    mp = os.path.join(ref_dir, "metadata.json")
    if os.path.isfile(mp):
        with open(mp) as f:
            meta_ref = json.load(f)
    Ef = float(meta_ref.get("fermi_level_eV", args.fermi_eV))
    n_poles = int(meta_ref.get("ozaki_poles", args.ozaki_poles))

    cE, cw = ozaki_contour_points_and_weights(Ef, KT_EV, n_poles)
    p0 = max(0, int(args.pole_start))
    p1 = int(args.pole_stop) if args.pole_stop is not None else n_poles
    p1 = min(p1, n_poles)
    cE = cE[p0:p1]
    cw = cw[p0:p1]
    baseline = 0.5

    P_kstack = None
    pk = os.path.join(ref_dir, "density_matrix_kstack.npy")
    if os.path.isfile(pk):
        P_kstack = np.load(pk)

    if processIsMaster():
        print("=" * 72)
        print("QATK G^R block Mulliken export")
        print("=" * 72)
        print("  ref       : %s" % ref_dir)
        print("  out       : %s" % out_dir)
        print("  scf H/Σ   : %s" % args.use_scf_kstack)
        print("  k list    : %s" % k_list)
        print("  poles     : %d..%d" % (p0, p1))

    device = None
    se_calc = None
    if not args.skip_device:
        phi_path = os.path.join(ref_dir, "phi_qatk_atom_V.npy")
        phi_atom = np.load(phi_path) if os.path.isfile(phi_path) else np.zeros(104)
        device = _build_device(args.concentration)
        shifts = [(i, -float(phi_atom[i]) * eV) for i in range(phi_atom.shape[0])]
        device.centralRegion().setExternalPotential(AtomicShift(shifts))
        calc = _build_calculator(
            ozaki_poles=n_poles, max_steps=0, tol=1.0e-5)
        device.setCalculator(calc)
        if processIsMaster():
            print("\n  frozen device update (max_steps=0) ...")
        t_dev = time.time()
        device.update()
        if processIsMaster():
            print("  device ready in %.1f s" % (time.time() - t_dev))
        se_calc = RecursionSelfEnergy(tolerance=1e-13, maximum_iteration=400)

    np.save(os.path.join(out_dir, "contour_E.npy"), cE)
    np.save(os.path.join(out_dir, "contour_W.npy"), cw)

    t0 = time.time()
    rows = []
    acc = {k: None for k in ("dense_api", "dense_man", "blocks_api", "blocks_man", "kstack")}

    for ik in k_list:
        kpt = tuple(float(x) for x in kpts[ik])
        H_dev = S_dev = None
        if device is not None and not args.skip_device:
            Hk, Sk = calculateHamiltonianAndOverlap(device, kpoint=kpt)
            H_dev = _spin_summed_2d(np.asarray(Hk.inUnitsOf(eV), dtype=np.complex128))
            S_dev = _spin_summed_2d(_to_numpy_overlap(Sk))
        row, atoms, wk = _process_one_k(
            ik, kpt, device, se_calc, ref_dir, out_dir,
            cE, cw, baseline, args, args.use_scf_kstack, P_kstack, kw,
            H_dev=H_dev, S_dev=S_dev)
        rows.append(row)
        for key in acc:
            if atoms.get(key) is None:
                continue
            if acc[key] is None:
                acc[key] = wk * atoms[key]
            else:
                acc[key] = acc[key] + wk * atoms[key]

    summary = {
        "reference_dir": ref_dir,
        "use_scf_kstack": bool(args.use_scf_kstack),
        "k_list": k_list,
        "pole_range": [int(p0), int(p1)],
        "baseline_per_spin": baseline,
        "per_k": rows,
        "elapsed_s": float(time.time() - t0),
    }
    if acc["kstack"] is not None:
        summary["kweighted_max_dn_me"] = {}
        for label in ("dense_api", "dense_man", "blocks_api", "blocks_man"):
            if acc[label] is not None:
                dn = (acc[label] - acc["kstack"]) * 1e3
                summary["kweighted_max_dn_me"][label] = float(np.max(np.abs(dn)))
        for label in acc:
            if acc[label] is not None:
                np.save(os.path.join(out_dir, "mulliken_kweighted_%s.npy" % label),
                        acc[label])

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    if processIsMaster():
        print("\n  k-weighted max |Δn| vs kstack (me/atom):")
        for k, v in summary.get("kweighted_max_dn_me", {}).items():
            print("    %-14s  %.4f" % (k, v))
        print("  saved -> %s  (%.1f s)" % (out_dir, summary["elapsed_s"]))

    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
