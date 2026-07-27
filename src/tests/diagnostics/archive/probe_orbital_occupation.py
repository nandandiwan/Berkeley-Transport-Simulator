"""
Per-orbital occupation diagnostic at QATK's exact phi, using the cached
QATK Sigma.  This is the cleanest separation of NEGF-vs-Poisson:

    - phi is fixed to QATK's reference, so any deviation cannot come
      from the iterative Poisson solve.
    - Sigma is QATK's own Sigma (cached at gauge-shifted poles).
    - Only the contour integration + RGF + Mulliken comes from Berkeley.

If atoms 0..7 (or 96..103) carry per-orbital deviations relative to a
deep-bulk reference atom (atom 7 / atom 96), those deviations live in
specific orbitals and identify the NEGF mechanism (e.g. py/pz coupling
through the boundary block, or an orbital-dependent baseline issue).

Outputs:
    diagnostics/probe_orbital_occupation_perorbital.png
    diagnostics/probe_orbital_occupation.npz       (n_orb_per_atom shape (104, 10))

To compare with QATK, run ``qatk_scripts/qatk_dump_orbital_occupation.py``
on the QATK side and cross-load both npz files in a follow-up plot.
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

from energy_integration import OzakiContour
from negf_functions import KT
from negf_si import upper_arc_equilibrium_population_recursive
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
SHIFT_DIR = Path("/tmp/qatk_sigma_centered_shift/run")
OUT_DIR = ROOT / "tests" / "diagnostics"

ORBITAL_LABELS = ['s', 'px', 'py', 'pz',
                  'dxy', 'dyz', 'dzx', 'dx2y2', 'dz2', 's*']


def negf_at_qatk_phi(*, hermitise=True):
    """Run Berkeley NEGF at QATK's exact phi and return n_orb (1040,)."""
    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)
    # Use the SAME Vbi convention as silicon_pn_equilibrium.py and
    # scf_qatk_sigma_centered.py: derived from phi_qatk_atom_V.
    phi_qatk_atom_V = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    Vbi = float(phi_qatk_atom_V[-8:].mean() - phi_qatk_atom_V[:8].mean())
    n_lead = int(data.metadata["n_lead_orbitals"])
    opa = int(data.orbs_per_atom or 10)

    H_dev_k = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev_k = np.load(DATA_DIR / "S_device_kstack.npy")
    kweights = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    n_k = H_dev_k.shape[0]
    n_atoms = H_dev_k.shape[1] // opa
    print(f"  data dir          : {DATA_DIR}")
    print(f"  N_orb={H_dev_k.shape[1]}, n_atoms={n_atoms}, opa={opa}, "
          f"n_lead={n_lead}, n_k={n_k}")

    qsigL = np.load(SHIFT_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(SHIFT_DIR / "qatk_sigma_R.npy")
    qE_shift = np.load(SHIFT_DIR / "qatk_sigma_contour_E.npy")

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    if not np.allclose(qE_shift + 0.5 * Vbi, cE, atol=1e-9):
        raise SystemExit("cache pole convention mismatch")

    phi_orb_qatk = np.repeat(phi_qatk_atom_V, opa)
    phi_orb_cen = (phi_orb_qatk - 0.5 * Vbi).astype(np.complex128)
    print(f"  Vbi={Vbi:+.4f} V, Ef={Ef:+.4f} eV, hermitise={hermitise}")

    n_orb_acc = np.zeros(H_dev_k.shape[1], dtype=np.float64)
    for ik in range(n_k):
        H = H_dev_k[ik].astype(np.complex128).copy()
        diag = np.arange(H.shape[0])
        H[diag, diag] -= phi_orb_cen
        S = np.asarray(S_dev_k[ik], dtype=np.complex128)
        n_orb_k = upper_arc_equilibrium_population_recursive(
            H, S,
            sigma_fn=lambda *a, **kw_: (
                _ for _ in ()).throw(RuntimeError("cache only")),
            contour_E=cE,
            contour_weights=cw,
            eta=0.0,
            population_model="mulliken",
            SL_arc_cache=qsigL[ik],
            SR_arc_cache=qsigR[ik],
            hermitise=hermitise,
            baseline_per_orbital=oc.baseline_per_orbital,
        )
        n_orb_acc += float(kweights[ik]) * n_orb_k

    n_orb_full = 2.0 * n_orb_acc            # spin-sum, atom-total units
    n_atom = n_orb_full.reshape(n_atoms, opa).sum(axis=1)
    return n_orb_full.reshape(n_atoms, opa), n_atom, phi_qatk_atom_V


def main():
    print("=" * 76)
    print("Per-orbital occupation diagnostic (NEGF at QATK phi, cached Sigma)")
    print("=" * 76)

    # ---- both hermitise=True (production) and False (sensitivity) ------
    n_orb_T, n_atom_T, phi_qatk = negf_at_qatk_phi(hermitise=True)
    print(f"\n  hermitise=True  : sum n_atom = {n_atom_T.sum():.4f}")

    n_orb_F, n_atom_F, _ = negf_at_qatk_phi(hermitise=False)
    print(f"  hermitise=False : sum n_atom = {n_atom_F.sum():.4f}")

    n_qatk_atom = np.load(DATA_DIR / "mulliken_qatk_per_atom.npy")
    print(f"  QATK reference  : sum n_atom = {n_qatk_atom.sum():.4f}")

    # ---- Per-atom error vs QATK reference ----------------------------
    err_T = (n_atom_T - n_qatk_atom) * 1000      # me/atom
    err_F = (n_atom_F - n_qatk_atom) * 1000

    n_atoms = len(n_atom_T)
    print(f"\n  Per-atom error vs QATK (me/atom):")
    print(f"    {'a':>3s} {'err_herm':>10s} {'err_nohrm':>10s}  "
          f"{'phi_QATK(V)':>12s}")
    for a in (list(range(8)) + [n_atoms // 2 - 4, n_atoms // 2 + 4]
              + list(range(n_atoms - 8, n_atoms))):
        print(f"    {a:>3d} {err_T[a]:>+10.3f} {err_F[a]:>+10.3f}  "
              f"{phi_qatk[a]:>+12.6f}")

    # ---- Per-orbital deviation: atom a vs interior reference atom 7 ---
    a_ref_L = 7      # deepest L extension atom (~3.9996 in QATK)
    a_ref_R = n_atoms - 8  # deepest R extension atom mirror

    print(f"\n  Per-orbital pattern at L extension (atom 0..7, hermitise=True):")
    print(f"    Reference: atom {a_ref_L}, "
          f"sum = {n_orb_T[a_ref_L].sum():.6f}")
    print(f"    {'a':>3s} | " + " ".join(f"{lab:>8s}" for lab in ORBITAL_LABELS)
          + "  |  total  delta_sum(me)")
    for a in range(8):
        delta = (n_orb_T[a] - n_orb_T[a_ref_L]) * 1000
        total = n_orb_T[a].sum()
        delta_sum = (total - n_orb_T[a_ref_L].sum()) * 1000
        print(f"    {a:>3d} | "
              + " ".join(f"{d:>+8.3f}" for d in delta)
              + f"  |  {total:.6f}  {delta_sum:+.3f}")

    print(f"\n  Per-orbital pattern at R extension (atom -8..-1, hermitise=True):")
    print(f"    Reference: atom {a_ref_R}, "
          f"sum = {n_orb_T[a_ref_R].sum():.6f}")
    print(f"    {'a':>3s} | " + " ".join(f"{lab:>8s}" for lab in ORBITAL_LABELS)
          + "  |  total  delta_sum(me)")
    for a in range(n_atoms - 8, n_atoms):
        delta = (n_orb_T[a] - n_orb_T[a_ref_R]) * 1000
        total = n_orb_T[a].sum()
        delta_sum = (total - n_orb_T[a_ref_R].sum()) * 1000
        print(f"    {a:>3d} | "
              + " ".join(f"{d:>+8.3f}" for d in delta)
              + f"  |  {total:.6f}  {delta_sum:+.3f}")

    # ---- The interior bulk pattern: atom 7 vs atom 96 -----------------
    print(f"\n  Interior-bulk per-orbital pattern: atom {a_ref_L} vs atom {a_ref_R}")
    print(f"    {'orb':>4s} {'label':>8s} {'a_L':>10s} {'a_R':>10s} "
          f"{'delta':>10s}")
    for o in range(10):
        d = (n_orb_T[a_ref_R, o] - n_orb_T[a_ref_L, o]) * 1000
        print(f"    {o:>4d} {ORBITAL_LABELS[o]:>8s} "
              f"{n_orb_T[a_ref_L, o] * 1000:>10.4f} "
              f"{n_orb_T[a_ref_R, o] * 1000:>10.4f} {d:>+10.4f}")

    # ---- Hermitization sensitivity ------------------------------------
    print(f"\n  Hermitization-on-vs-off per-atom delta (me/atom, "
          f"L-side and R-side):")
    delta_herm = (n_atom_T - n_atom_F) * 1000
    for a in (list(range(4)) + list(range(n_atoms - 4, n_atoms))):
        print(f"    atom {a:>3d}: herm_T - herm_F = {delta_herm[a]:+8.4f} me")
    print(f"    L-extension mean: {delta_herm[:8].mean():+8.4f} me")
    print(f"    R-extension mean: {delta_herm[-8:].mean():+8.4f} me")
    print(f"    bulk-interior mean (atoms 12-92, junction excluded): "
          f"{delta_herm[12:92].mean():+8.4f} me")

    # ---- Save -----------------------------------------------------------
    np.savez(
        OUT_DIR / "probe_orbital_occupation.npz",
        n_orb_herm=n_orb_T,           # (104, 10) Berkeley NEGF, herm=True
        n_orb_noherm=n_orb_F,         # (104, 10) Berkeley NEGF, herm=False
        n_atom_herm=n_atom_T,
        n_atom_noherm=n_atom_F,
        n_qatk_atom=n_qatk_atom,
        phi_qatk_atom_V=phi_qatk,
    )
    print(f"\n  Saved -> {OUT_DIR / 'probe_orbital_occupation.npz'}")

    # ---- Plot 1: per-atom error -----------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    z_axis = np.arange(n_atoms)
    ax = axes[0]
    ax.plot(z_axis, err_T, 'C0.-', ms=4, label='Berkeley - QATK (herm=True)')
    ax.plot(z_axis, err_F, 'C3.-', ms=4, label='Berkeley - QATK (herm=False)')
    ax.axhline(0.0, color='k', ls=':', alpha=0.4)
    ax.set_ylabel(r'$n_{\rm Berk} - n_{\rm QATK}$ (me/atom)')
    ax.set_title("NEGF at QATK phi: per-atom error vs QATK ref "
                 f"(L mean {err_T[:8].mean():+.3f}, "
                 f"R mean {err_T[-8:].mean():+.3f})")
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=9)

    ax = axes[1]
    width = 0.09
    x = np.arange(10)
    ax.set_title('Per-orbital deviation atom_a - atom_7 (herm=True), '
                 'L extension')
    for j, a in enumerate(range(8)):
        ax.bar(x + (j - 3.5) * width,
               (n_orb_T[a] - n_orb_T[a_ref_L]) * 1000,
               width=width, label=f'atom {a}')
    ax.axhline(0.0, color='k', ls=':', alpha=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(ORBITAL_LABELS, rotation=0)
    ax.set_xlabel('orbital')
    ax.set_ylabel(r'$n_{\rm orb,a} - n_{\rm orb,7}$ (me)')
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=7, ncol=4)
    fig.tight_layout()
    out_png = OUT_DIR / "probe_orbital_occupation_perorbital.png"
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"  Plot   -> {out_png}")


if __name__ == "__main__":
    main()
