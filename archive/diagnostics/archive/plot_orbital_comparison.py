"""
Visualize the Berkeley-vs-QATK per-orbital comparison across the
whole 104-atom device.

Loads:
    diagnostics/probe_orbital_occupation.npz   (Berkeley)
    DFT_data/.../mulliken_qatk_per_orbital.npy (QATK)

Produces:
    diagnostics/plot_orbital_comparison.png
    - per-atom error vs z (Berkeley - QATK)
    - per-orbital error vs z, one curve per orbital
    - per-orbital error histogram (showing it's a constant shift)
    - sums-of-pairs to test px+py+pz cubic-shell invariance
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR = ROOT / "tests" / "diagnostics"

ORBITAL_LABELS = ['s', 'px', 'py', 'pz',
                  'dxy', 'dyz', 'dzx', 'dx2y2', 'dz2', 's*']
ORBITAL_COLORS = ['k', 'C0', 'C1', 'C2',
                  'C4', 'C5', 'C6', 'C7', 'C8', 'C3']


def main():
    b = np.load(OUT_DIR / "probe_orbital_occupation.npz")
    n_orb_B = b['n_orb_herm']
    n_orb_Q = np.load(DATA_DIR / "mulliken_qatk_per_orbital.npy")
    z_atom = np.load(DATA_DIR / "central_coords_angstrom.npy")[:, 2]
    phi_qatk = np.load(DATA_DIR / "phi_qatk_atom_V.npy")

    err_orb = (n_orb_B - n_orb_Q) * 1000           # me / orbital, signed
    err_atom = err_orb.sum(axis=1)                 # me/atom

    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    # ---- 1: per-atom error vs z ----
    ax = axes[0]
    ax.plot(z_atom, err_atom, 'C0o-', ms=4, lw=1)
    ax.axhline(0.0, color='k', ls=':', alpha=0.5)
    ax.set_ylabel("Berk - QATK per atom (me/atom)")
    ax.set_title("Per-atom error vs z (NEGF at QATK phi, cached QATK Sigma)")
    ax.grid(alpha=0.3)
    bulk_min = err_atom[12:92].min()
    bulk_max = err_atom[12:92].max()
    ax.text(0.02, 0.95,
            f"bulk(12..91) range: [{bulk_min:+.3f}, {bulk_max:+.3f}] me\n"
            f"L extension(0..7) mean: {err_atom[:8].mean():+.3f} me\n"
            f"R extension(96..103) mean: {err_atom[-8:].mean():+.3f} me",
            transform=ax.transAxes, va='top', fontsize=9,
            bbox=dict(facecolor='white', alpha=0.8))

    # ---- 2: per-orbital error vs z (one curve per orbital) ----
    ax = axes[1]
    for o in range(10):
        ax.plot(z_atom, err_orb[:, o], '.-', ms=3, lw=0.8,
                color=ORBITAL_COLORS[o], label=ORBITAL_LABELS[o])
    ax.axhline(0.0, color='k', ls=':', alpha=0.5)
    ax.set_ylabel("Berk - QATK per orbital (me)")
    ax.set_xlabel("z (Å)")
    ax.set_title("Per-orbital error vs z (10 orbitals/atom)")
    ax.grid(alpha=0.3)
    ax.legend(loc='center left', bbox_to_anchor=(1.0, 0.5),
              fontsize=8, ncol=1)

    # ---- 3: distribution of per-orbital errors ----
    ax = axes[2]
    width = 0.08
    x = np.arange(10)
    means = err_orb.mean(axis=0)
    stds = err_orb.std(axis=0)
    bars = ax.bar(x, means, yerr=stds, width=0.7,
                  color=[ORBITAL_COLORS[o] for o in range(10)],
                  capsize=5, edgecolor='k', linewidth=0.5)
    ax.axhline(0.0, color='k', ls=':', alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(ORBITAL_LABELS)
    ax.set_ylabel("mean per-orbital error (me/atom)")
    ax.set_xlabel("orbital")
    ax.set_title("Mean per-orbital error across 104 atoms ± std "
                 "(uniform = systematic bias)")
    ax.grid(alpha=0.3)
    for o in range(10):
        ax.text(o, means[o] + (1.5 if means[o] > 0 else -2.0),
                f"{means[o]:+.2f}\n±{stds[o]:.2f}",
                ha='center', fontsize=8)

    fig.tight_layout()
    out_png = OUT_DIR / "plot_orbital_comparison.png"
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"Saved -> {out_png}")

    # ---- Also print stats to stdout -----------------------------------
    print(f"\n  Per-orbital error mean ± std across 104 atoms (me/atom):")
    print(f"    {'orb':>6s} {'mean':>10s} {'std':>10s} "
          f"{'min':>10s} {'max':>10s}")
    for o in range(10):
        print(f"    {ORBITAL_LABELS[o]:>6s} {means[o]:>+10.3f} "
              f"{stds[o]:>10.3f} {err_orb[:,o].min():>+10.3f} "
              f"{err_orb[:,o].max():>+10.3f}")

    # ---- Test cubic-shell invariance ---------------------------------
    print(f"\n  Sum px+py+pz per atom (Berkeley vs QATK):")
    p_sum_B = n_orb_B[:, 1] + n_orb_B[:, 2] + n_orb_B[:, 3]
    p_sum_Q = n_orb_Q[:, 1] + n_orb_Q[:, 2] + n_orb_Q[:, 3]
    err_p = (p_sum_B - p_sum_Q) * 1000
    print(f"    Berkeley range: [{p_sum_B.min():.6f}, {p_sum_B.max():.6f}]")
    print(f"    QATK     range: [{p_sum_Q.min():.6f}, {p_sum_Q.max():.6f}]")
    print(f"    delta px+py+pz: mean={err_p.mean():+.3f} me, "
          f"max|delta|={np.abs(err_p).max():.3f} me")
    print(f"  -> The p-shell SUM matches if the px<->py<->pz redistribution"
          f" is just an orbital-permutation/labeling effect that conserves"
          f" the p-shell total.")


if __name__ == "__main__":
    main()
