#!/usr/bin/env python3
"""Diagnose the ±0.34 me contact-edge error in frozen Ozaki NEGF vs QATK.

Tests three hypotheses:
  1. Spill-in (cross L|C|R blocks) handled differently
  2. Ozaki pole-count / integration error (edge-sensitive)
  3. Self-energy boundary effect (exponential decay from contacts)

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_contact_edge_decay.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401

from bias_parallel_workers import kweighted_equilibrium_observables_pool
from energy_integration import OzakiContour
from negf_functions import KT
from qatk_density import mulliken_atom_from_qatk_dm_stack
from si_data import device_central_region_partitions, load_pn_junction_data
from spill_in_density import (
    atk_mulliken_orbital_from_dm_blocks,
    equilibrium_mulliken_with_spill_in,
)

ROOT = tests._paths.ROOT
OZAKI_DIR = ROOT / "data" / "TB_pn_junction_2e19_ozakiM64"
OUT_PNG = ROOT / "tests" / "diagnostics" / "plots" / "contact_edge_decay.png"
HART = 27.211386245988


def _run_berkeley(H, S, kw, shift, qsigL, qsigR, cE, cw, base, nw):
    n_orb, _ = kweighted_equilibrium_observables_pool(
        H, S, kw, shift, qsigL, qsigR, cE, cw,
        baseline_per_orbital=base, n_workers=nw)
    opa = 10
    return 2.0 * n_orb.reshape(-1, opa).sum(axis=1)


def _exp_decay_fit(z, err, z0, side="left"):
    """Fit |err| ~ A exp(-(z-z0)/lambda) on contact side."""
    if side == "left":
        mask = z <= z0 + 25.0
        x = z[mask] - z[mask].min()
    else:
        mask = z >= z0 - 25.0
        x = z[mask].max() - z[mask]
    y = np.abs(err[mask])
    pos = y > 0.01
    if pos.sum() < 3:
        return float("nan"), float("nan")
    coef = np.polyfit(x[pos], np.log(y[pos]), 1)
    lam = -1.0 / coef[0] if coef[0] < 0 else float("nan")
    A = float(np.exp(coef[1]))
    return lam, A


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=OZAKI_DIR)
    ap.add_argument("--n-workers", type=int, default=16)
    ap.add_argument("--pole-sweep", action="store_true",
                    help="Also sweep M=32,96,128 (adds ~8 min)")
    args = ap.parse_args()
    D = args.data_dir

    meta = json.loads((D / "metadata.json").read_text())
    Ef = float(meta["fermi_level_eV"])
    opa = int(meta.get("orbs_per_atom", 10))

    # partitions from canonical 2e19 metadata (geometry identical)
    data = load_pn_junction_data(str(ROOT / "data" / "TB_pn_junction_2e19"))
    parts = device_central_region_partitions(data)

    H_dm = np.load(D / "H_device_kstack_DM.npy") * HART
    S_dm = np.load(D / "S_device_kstack_DM.npy")
    kw = np.load(D / "kweights_xy.npy").astype(float); kw /= kw.sum()
    phi = np.load(D / "phi_qatk_atom_V.npy")
    Vbi = float(phi[-8:].mean() - phi[:8].mean())
    n_ref = np.load(D / "mulliken_qatk_per_atom.npy")
    P_q = np.load(D / "density_matrix_kstack.npy")
    qsigL = np.load(D / "qatk_sigma_L.npy")
    qsigR = np.load(D / "qatk_sigma_R.npy")
    z = np.load(D / "central_coords_angstrom.npy")[:, 2]
    shift = -0.5 * Vbi * np.ones(H_dm.shape[1], np.complex128)

    print("=" * 76)
    print("Contact-edge diagnostic (frozen Ozaki H_DM)")
    print("=" * 76)

    # --- baseline Berkeley run (M=64) ---
    oc64 = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE64, cw64 = oc64.points_and_weights()
    n64 = _run_berkeley(H_dm, S_dm, kw, shift, qsigL, qsigR,
                        cE64, cw64, oc64.baseline_per_orbital, args.n_workers)
    err64 = (n64 - n_ref) * 1000.0

    # per-atom error profile
    L_ext, R_ext = parts.left_extension_atoms, parts.right_extension_atoms
    scat = parts.scattering_atoms
    print("\n  Per-region max|dn| (me/atom) @ M=64:")
    for name, idx in [("L-ext", L_ext), ("scattering", scat), ("R-ext", R_ext)]:
        e = err64[idx]
        print(f"    {name:12s}: max={np.max(np.abs(e)):6.3f}  mean={e.mean():+7.3f}")

    # exponential decay from contacts
    zL = z[L_ext].mean(); zR = z[R_ext].mean()
    lamL, AL = _exp_decay_fit(z, err64, z[L_ext[-1]], "left")
    lamR, AR = _exp_decay_fit(z, err64, z[R_ext[0]], "right")
    print(f"\n  Exponential decay fit |dn| ~ A exp(-dist/lambda):")
    print(f"    L contact: lambda={lamL:.2f} A  A={AL:.3f} me")
    print(f"    R contact: lambda={lamR:.2f} A  A={AR:.3f} me")

    # --- spill-in decomposition (k=0 quick check) ---
    bs = 80
    n_blocks = H_dm.shape[1] // bs
    P0 = P_q[0]
    D_diag, D_upper, D_lower = [], [], []
    for i in range(n_blocks):
        s, e = i * bs, (i + 1) * bs
        D_diag.append(P0[s:e, s:e])
        if i + 1 < n_blocks:
            sn, en = e, e + bs
            D_upper.append(P0[s:e, sn:en])
            D_lower.append(P0[sn:en, s:e])

    print("\n  Berkeley spill-in (full - cc-only) @ M=64, k=0:")
    H0 = H_dm[0].copy()
    H0[np.arange(H0.shape[0]), np.arange(H0.shape[0])] -= shift
    _, spill_rep = equilibrium_mulliken_with_spill_in(
        H0, S_dm[0], lambda *a, **kw: (_ for _ in ()).throw(RuntimeError()),
        cE64, cw64, parts,
        SL_arc_cache=qsigL[0], SR_arc_cache=qsigR[0],
        hermitise=True, baseline_per_orbital=oc64.baseline_per_orbital,
        orbs_per_atom=opa, return_report=True)
    print(f"    max spill L-ext = {spill_rep.max_spill_L_ext_me:.3f} me")
    print(f"    max spill R-ext = {spill_rep.max_spill_R_ext_me:.3f} me")
    print(f"    max spill scat  = {spill_rep.max_spill_scatter_me:.3f} me")

    # QATK DM spill-in @ k=0
    n_orb_full = atk_mulliken_orbital_from_dm_blocks(
        D_diag, D_upper, D_lower, S_dm[0], block_size=bs, n_orb=H_dm.shape[1],
        include_spill_in=True)
    n_orb_cc = atk_mulliken_orbital_from_dm_blocks(
        D_diag, D_upper, D_lower, S_dm[0], block_size=bs, n_orb=H_dm.shape[1],
        scatter_orb=parts.scattering_orb, include_spill_in=False)
    spill_q = 2.0 * (n_orb_full - n_orb_cc).reshape(-1, opa).sum(axis=1) * 1e3
    print("\n  QATK DM spill-in (full - cc-only) @ k=0:")
    print(f"    max spill L-ext = {np.max(np.abs(spill_q[L_ext])):.3f} me")
    print(f"    max spill R-ext = {np.max(np.abs(spill_q[R_ext])):.3f} me")
    print(f"    max spill scat  = {np.max(np.abs(spill_q[scat])):.3f} me")
    n_q_full, _ = mulliken_atom_from_qatk_dm_stack(P_q, S_dm, kw, orbs_per_atom=opa)
    print(f"    Mulliken from DM matches ref: "
          f"{np.max(np.abs(n_q_full - n_ref))*1e3:.4f} me")

    # --- optional pole count sweep ---
    if args.pole_sweep:
        print("\n  Ozaki pole-count sweep (max|dn| on contact atoms):")
        for M in (32, 48, 64, 96, 128):
            oc = OzakiContour(mu=Ef, kT=KT, n_poles=M)
            cE, cw = oc.points_and_weights()
            nM = _run_berkeley(H_dm, S_dm, kw, shift, qsigL, qsigR,
                               cE, cw, oc.baseline_per_orbital, args.n_workers)
            eM = (nM - n_ref) * 1000.0
            print(f"    M={M:3d}: L0={eM[0]:+.3f}  L7={eM[7]:+.3f}  "
                  f"scat_max={np.max(np.abs(eM[scat])):.3f}  "
                  f"R96={eM[96]:+.3f}  R103={eM[103]:+.3f}")

    # --- plot ---
    order = np.argsort(z)
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    ax = axes[0]
    ax.plot(z[order], err64[order], "C1.-", ms=4)
    ax.axhline(0, color="k", lw=0.4)
    for ia in (L_ext[0], L_ext[-1], R_ext[0], R_ext[-1]):
        ax.axvline(z[ia], color="gray", ls="--", lw=0.6, alpha=0.5)
    ax.set_ylabel("dn (me/atom)")
    ax.set_title("Berkeley - QATK per atom (M=64)")
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(z[order], spill_rep.spill_me_atom[order], "C2.-", ms=3,
            label="Berkeley spill")
    ax.plot(z[order], spill_q[order], "C3--", ms=3, label="QATK DM spill")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_ylabel("spill (me/atom)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    dist_from_L = z - z[L_ext[0]]
    dist_from_R = z[R_ext[-1]] - z
    ax.semilogy(dist_from_L[order], np.abs(err64[order]), "C0.-", ms=3,
                label="|dn| vs dist from L")
    ax.semilogy(dist_from_R[order], np.abs(err64[order]), "C4.-", ms=3,
                label="|dn| vs dist from R")
    ax.set_xlabel("distance from contact (A)")
    ax.set_ylabel("|dn| (me)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=140)
    plt.close(fig)
    print(f"\n  plot -> {OUT_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
