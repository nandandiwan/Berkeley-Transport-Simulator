#!/usr/bin/env python3
"""Per-k QATK frozen vs SCF vs Berkeley arc comparison.

After ``qatk_frozen_dm_second_solve.py`` on intrinsic (or doped), compare
per-k ``arc = P - S^{-1}`` for:

  * QATK SCF export
  * QATK frozen second solve
  * Berkeley dense arc (optional, from cached DM_B)

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_qatk_frozen_perk.py \\
        --scf-dir tests/diagnostics/intrinsic_qatk \\
        --frozen-dir /tmp/qatk_frozen_dm_intrinsic_M64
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

ROOT = tests._paths.ROOT
CACHE = ROOT / "tests" / "diagnostics" / "cache"
OUT_DIR = ROOT / "tests" / "diagnostics" / "plots"
OPA = 10
ORB_LABELS = ["s", "px", "py", "pz", "dxy", "dyz", "dxz", "dx2-y2", "dz2", "s*"]
P_SL = slice(1, 4)


def _on_atom_mean_block(delta: np.ndarray, n_atoms: int) -> np.ndarray:
    out = np.zeros((OPA, OPA), dtype=np.float64)
    for a in range(n_atoms):
        s, e = a * OPA, (a + 1) * OPA
        out += np.real(delta[s:e, s:e])
    return out / n_atoms


def _arc_stack(P_k: np.ndarray, S_k: np.ndarray) -> np.ndarray:
    n_k = P_k.shape[0]
    n_orb = P_k.shape[1]
    arc = np.zeros_like(P_k)
    for ik in range(n_k):
        Sinv = np.linalg.solve(
            S_k[ik], np.eye(n_orb, dtype=np.complex128))
        arc[ik] = P_k[ik] - Sinv
    return arc


def _perk_stats(P_a, P_b, S_k, kw, label: str) -> dict:
    n_k = P_a.shape[0]
    n_orb = P_a.shape[1]
    n_atoms = n_orb // OPA
    arc_a = _arc_stack(P_a, S_k)
    arc_b = _arc_stack(P_b, S_k)
    frob_arc = np.zeros(n_k)
    frob_full = np.zeros(n_k)
    orb_max = np.zeros(n_k)
    atom_max = np.zeros(n_k)
    M_mean = {}
    for ik in range(n_k):
        d_arc = arc_a[ik] - arc_b[ik]
        d_full = P_a[ik] - P_b[ik]
        frob_arc[ik] = float(np.linalg.norm(d_arc))
        frob_full[ik] = float(np.linalg.norm(d_full))
        n_a = np.real(np.diag(P_a[ik] @ S_k[ik]))
        n_b = np.real(np.diag(P_b[ik] @ S_k[ik]))
        orb_max[ik] = float(np.max(np.abs(n_a - n_b)) * 1e3)
        atom_max[ik] = float(np.max(np.abs(
            (n_a - n_b).reshape(n_atoms, OPA).sum(1))) * 1e3)
        M_mean[ik] = _on_atom_mean_block(d_arc, n_atoms)
    # k-weighted orbital
    n_w_a = np.zeros(n_orb)
    n_w_b = np.zeros(n_orb)
    for ik in range(n_k):
        w = float(kw[ik])
        n_w_a += w * np.real(np.diag(P_a[ik] @ S_k[ik]))
        n_w_b += w * np.real(np.diag(P_b[ik] @ S_k[ik]))
    return {
        "label": label,
        "frob_arc": frob_arc,
        "frob_full": frob_full,
        "orb_max_me": orb_max,
        "atom_max_me": atom_max,
        "M_mean": M_mean,
        "kw_orb_max_me": float(np.max(np.abs(n_w_a - n_w_b)) * 1e3),
        "kw_atom_max_me": float(np.max(np.abs(
            (n_w_a - n_w_b).reshape(n_atoms, OPA).sum(1))) * 1e3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scf-dir", type=Path, required=True)
    ap.add_argument("--frozen-dir", type=Path, required=True)
    ap.add_argument("--berkeley-dm", type=Path, default=None,
                    help="Optional DM_B_*.npy from probe_dm_block_structure")
    ap.add_argument("--tag", type=str, default=None)
    args = ap.parse_args()
    scf_dir = args.scf_dir.resolve()
    frozen_dir = args.frozen_dir.resolve()
    tag = args.tag or scf_dir.name

    P_scf = np.load(scf_dir / "density_matrix_kstack.npy")
    P_frz = np.load(frozen_dir / "density_matrix_kstack.npy")
    S_k = np.load(scf_dir / "S_device_kstack_DM.npy")
    kw = np.load(scf_dir / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()
    kpts = np.load(scf_dir / "kpoints_xy.npy")
    n_k, n_orb, _ = P_scf.shape
    n_atoms = n_orb // OPA

    print("=" * 76)
    print(f"Per-k QATK frozen vs SCF  ({tag})")
    print("=" * 76)
    print(f"  scf_dir   : {scf_dir}")
    print(f"  frozen_dir: {frozen_dir}")

    st_frz = _perk_stats(P_frz, P_scf, S_k, kw, "frozen vs SCF")
    print(f"\n  QATK frozen vs SCF export:")
    print(f"    ||arc||_F per-k: min={st_frz['frob_arc'].min():.4e}  "
          f"max={st_frz['frob_arc'].max():.4e}  mean={st_frz['frob_arc'].mean():.4e}")
    print(f"    max Mulliken orb per-k: min={st_frz['orb_max_me'].min():.3f}  "
          f"max={st_frz['orb_max_me'].max():.3f} me/orb")
    print(f"    max Mulliken atom per-k: min={st_frz['atom_max_me'].min():.3f}  "
          f"max={st_frz['atom_max_me'].max():.3f} me/atom")
    print(f"    k-weighted: max orb={st_frz['kw_orb_max_me']:.4f} me  "
          f"max atom={st_frz['kw_atom_max_me']:.4f} me")

    print(f"\n  {'k':>3s}  {'kx':>7s} {'ky':>7s}  "
          f"{'||d arc||':>10s}  {'orb me':>8s}  {'atom me':>8s}  "
          f"{'py diag':>8s}")
    for ik in range(n_k):
        M = st_frz["M_mean"][ik]
        py = float(np.diag(M)[2]) * 1e3
        print(f"  {ik:3d}  {kpts[ik,0]:+7.4f} {kpts[ik,1]:+7.4f}  "
              f"{st_frz['frob_arc'][ik]:10.4e}  "
              f"{st_frz['orb_max_me'][ik]:8.3f}  "
              f"{st_frz['atom_max_me'][ik]:8.3f}  "
              f"{py:+8.2f}")

    st_b = None
    if args.berkeley_dm is not None:
        DM_B = np.load(args.berkeley_dm)
        st_b_scf = _perk_stats(DM_B, P_scf, S_k, kw, "Berkeley vs SCF")
        st_b_frz = _perk_stats(DM_B, P_frz, S_k, kw, "Berkeley vs frozen")
        print(f"\n  Berkeley vs QATK SCF:")
        print(f"    k-weighted max orb = {st_b_scf['kw_orb_max_me']:.4f} me  "
              f"atom = {st_b_scf['kw_atom_max_me']:.4f} me")
        print(f"  Berkeley vs QATK frozen:")
        print(f"    k-weighted max orb = {st_b_frz['kw_orb_max_me']:.4f} me  "
              f"atom = {st_b_frz['kw_atom_max_me']:.4f} me")
        st_b = (st_b_scf, st_b_frz)

    # Does frozen reproduce SCF k-family pattern?
    ref = st_frz["M_mean"][0]
    print(f"\n  Arc block pattern corr(frozen-SCF, k0 vs k5): "
          f"{np.corrcoef(ref.ravel(), st_frz['M_mean'][5].ravel())[0,1]:.4f}")
    print(f"  QATK self-consistent per-k? "
          f"(if max orb << 15 me, export matches frozen NEGF)")

    # Plot
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(f"QATK frozen vs SCF per-k ({tag})", fontsize=11)

    ax = axes[0, 0]
    ax.bar(np.arange(n_k), st_frz["frob_arc"], color="C0", alpha=0.8)
    ax.set_xlabel("k index")
    ax.set_ylabel("||arc_frozen - arc_scf||_F")
    ax.set_title("Per-k arc Frobenius (QATK self)")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[0, 1]
    ax.plot(st_frz["orb_max_me"], "o-", ms=4, label="max orb (me)")
    ax.plot(st_frz["atom_max_me"], "s-", ms=4, label="max atom (me)")
    ax.set_xlabel("k index")
    ax.set_ylabel("Mulliken |Δ| (me)")
    ax.set_title("Per-k Mulliken (frozen - SCF)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for ik in (0, 5, 9, 15):
        py = np.diag(st_frz["M_mean"][ik])[2] * 1e3
        px = np.diag(st_frz["M_mean"][ik])[1] * 1e3
        ax.scatter(px, py, s=60, label=f"k={ik}")
    ax.axhline(0, color="k", lw=0.4)
    ax.axvline(0, color="k", lw=0.4)
    ax.set_xlabel("mean block diag px (me)")
    ax.set_ylabel("mean block diag py (me)")
    ax.set_title("Arc diff p-orbital pattern (frozen-SCF)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    if st_b is not None:
        st_b_scf, st_b_frz = st_b
        ax.plot(st_b_scf["frob_arc"], "o-", ms=3, label="Berk vs SCF arc")
        ax.plot(st_b_frz["frob_arc"], "s-", ms=3, label="Berk vs frozen arc")
        ax.plot(st_frz["frob_arc"], "^-", ms=3, label="frozen vs SCF arc")
    else:
        ax.plot(st_frz["frob_arc"], "o-", ms=3, label="frozen vs SCF")
    ax.set_xlabel("k index")
    ax.set_ylabel("||Δarc||_F")
    ax.set_title("Per-k arc errors")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_png = OUT_DIR / f"probe_qatk_frozen_perk_{tag}.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"\n  plot -> {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
