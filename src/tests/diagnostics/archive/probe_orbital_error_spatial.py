"""Spatial decomposition of the 9.3 me/orbital Berkeley-vs-QATK error:

Question: does the per-orbital error (max 9.3 me, py_max +7.2 me) have
boundary structure that could drive the Poisson spike, OR is it spatially
uniform / bulk?

We use the M=64 Ozaki cache from probe_pole_convergence.npz (computed at
QATK's exact converged phi, so any error is purely contour/NEGF, not SCF).

Output:
  probe_orbital_error_spatial.png   3-panel figure:
    (a) per-atom error vs z (already known to be < 0.4 me)
    (b) per-orbital error vs z, one curve per orbital (s, px, py, pz, ...)
    (c) per-atom 1st diff (residual divergence ~ Poisson source error)

Conclusion criterion:
   - If per-atom error has a SPIKE at first/last atom -> contour
     contributes to the Poisson boundary artifact.
   - If error is flat/uniform across z -> contour error does NOT
     contribute to the boundary spike, the spike is FEM-side only.
"""
from __future__ import annotations
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR = ROOT / "tests" / "diagnostics"

ORBITAL_LABELS = ['s', 'px', 'py', 'pz',
                  'dxy', 'dyz', 'dzx', 'dx2y2', 'dz2', 's*']


def main():
    print("=" * 78)
    print("Spatial decomposition of Berkeley-vs-QATK 9.3 me/orbital error")
    print("=" * 78)

    npz = np.load(OUT_DIR / "probe_pole_convergence.npz")
    n_orb_M64 = npz["n_orb_M64"]              # (n_atoms, 10)
    n_orb_Q = npz["n_orb_Q"]                  # (n_atoms, 10)
    n_atoms = n_orb_M64.shape[0]
    z_atom = np.load(DATA_DIR / "central_coords_angstrom.npy")[:, 2]

    err_orb = (n_orb_M64 - n_orb_Q) * 1000.0  # me per orbital
    err_atom = err_orb.sum(axis=1)            # me per atom

    print(f"  per-atom error: mean = {err_atom.mean():+.3f} me, "
          f"std = {err_atom.std():.3f} me, "
          f"max|err| = {np.abs(err_atom).max():.3f} me")
    boundary_atoms = np.r_[0, 1, 2, n_atoms-3, n_atoms-2, n_atoms-1]
    print(f"  Boundary atoms err: "
          f"first 3 = {err_atom[:3]}, last 3 = {err_atom[-3:]}")
    print(f"  Bulk atoms err (mid 8..96): "
          f"mean = {err_atom[8:-8].mean():+.3f} me, "
          f"std = {err_atom[8:-8].std():.3f} me, "
          f"max|err| = {np.abs(err_atom[8:-8]).max():.3f} me")

    # Estimate Poisson-relevant quantity: net charge per atom is
    # what feeds rho.  err_atom is exactly that error (in me).
    # For the SCF, Poisson sees charge Δrho ~ e * err_atom * 1e-3.
    # The boundary spike in phi has been ~50 mV; that corresponds to
    # roughly Δrho * (depletion-scale) / (eps).  Order of magnitude:
    # if we observed ~50 mV spike from per-atom err of 0.4 me, that's
    # almost certainly NOT the cause -- a uniform 0.4 me per-atom error
    # would translate to <1 mV via Poisson.

    # Also check per-orbital error spatial pattern: do certain orbitals
    # vary across z while others stay flat?
    print(f"\n  Per-orbital error: bulk vs boundary")
    print("  " + "orbital".ljust(8) +
          "boundary mean".rjust(15) + "  bulk mean".rjust(11) +
          "  boundary - bulk".rjust(18))
    for o in range(10):
        b_mean = err_orb[boundary_atoms, o].mean()
        m_mean = err_orb[8:-8, o].mean()
        print(f"  {ORBITAL_LABELS[o]:>8s}  {b_mean:>+12.3f} me  "
              f"{m_mean:>+8.3f} me  {b_mean - m_mean:>+12.3f} me")

    # ---- plot ----
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    ax = axes[0]
    ax.plot(z_atom, err_atom, 'b.-', ms=5, lw=1)
    ax.axhline(0, color='k', ls=':', alpha=0.5)
    ax.axvspan(z_atom[0]  - 0.5, z_atom[2]  + 0.5, color='r', alpha=0.10,
               label='Left boundary (atoms 0..2)')
    ax.axvspan(z_atom[-3] - 0.5, z_atom[-1] + 0.5, color='g', alpha=0.10,
               label='Right boundary')
    ax.set_xlabel('z (Å)')
    ax.set_ylabel(r'$n_{\rm Berk} - n_{\rm QATK}$ per atom (me)')
    ax.set_title("Per-atom error vs z\n(this is what feeds Poisson)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc='best')

    ax = axes[1]
    for o in range(10):
        ax.plot(z_atom, err_orb[:, o], '.-', ms=3, lw=0.8,
                label=ORBITAL_LABELS[o])
    ax.axhline(0, color='k', ls=':', alpha=0.5)
    ax.set_xlabel('z (Å)')
    ax.set_ylabel(r'$n_{\rm Berk} - n_{\rm QATK}$ per orbital (me)')
    ax.set_title("Per-orbital error vs z\n(decomposition of the err)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc='upper right', ncol=2)

    ax = axes[2]
    # Order-of-magnitude estimate of phi from per-atom err only.
    # 1D Poisson: d^2 phi/dz^2 = -rho/eps_Si.   rho_per_atom = e * err_atom
    # converted to volumetric density: divide by (a_Si / 4) * area.
    # For a rough scale: Vbi ~ 1.1 V from full doping.  err ~ 0.4 me / atom
    # is ~5 orders of magnitude smaller than the full doping density.
    err_atom_cum = np.cumsum(err_atom - err_atom.mean()) * (z_atom[1] - z_atom[0])
    # cumulative deficit -> ~ E-field from the residual charge
    ax.plot(z_atom, err_atom_cum, 'r.-', ms=4, lw=1)
    ax.axhline(0, color='k', ls=':', alpha=0.5)
    ax.set_xlabel('z (Å)')
    ax.set_ylabel("cum.  err  (me · Å)")
    ax.set_title(r"Cumulative err charge integrated $\sim$ E-field" +
                 "\n(should be small if error is bulk)")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_png = OUT_DIR / "probe_orbital_error_spatial.png"
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"\n  Plot -> {out_png}")

    # ---- final verdict ----
    print(f"\n  " + "=" * 60)
    boundary_max = np.abs(err_atom[boundary_atoms]).max()
    bulk_max = np.abs(err_atom[8:-8]).max()
    if boundary_max > 5.0 * max(bulk_max, 1e-6):
        print(f"  VERDICT: per-atom error IS amplified at boundary ({boundary_max:.3f} me) "
              f"vs bulk ({bulk_max:.3f} me).  Contour likely contributes "
              f"to Poisson boundary spike.")
    else:
        print(f"  VERDICT: per-atom error is SPATIALLY UNIFORM "
              f"(boundary {boundary_max:.3f} me ~ bulk {bulk_max:.3f} me).")
        print(f"           Contour error CANNOT explain the Poisson "
              f"boundary spike.")
        print(f"           The spike must come from the FEM "
              f"translation / mesh.")


if __name__ == "__main__":
    main()
