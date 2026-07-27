"""Forward-pass precision audit: input QATK converged phi to Berkeley NEGF
+ translator and demand n(z) match QATK Mulliken to machine precision.

This is the foundation for bias / complex geometry: if our forward pass
isn't bit-exact at equilibrium, every downstream calculation is built on
sand.

The forward pass has 4 links:

  Link 1.  phi(r) -> phi_orb       (translator: fem_to_atom + broadcast)
  Link 2.  H, S, phi_orb -> P(k)   (NEGF contour integration with Sigma)
  Link 3.  P(k), S(k) -> n_orb     (Mulliken formula: 2 Re Tr(P S)_ii / spin)
  Link 4.  n_orb -> n_atom         (sum over orbitals on each atom)

We have QATK's converged P(k) saved verbatim (density_matrix_kstack.npy)
and QATK's reported Mulliken per atom and per orbital. So we can audit
each link separately:

  Test A: Mulliken formula precision
          Berkeley's Mulliken formula applied to QATK's exact P(k) ->
          must match mulliken_qatk_per_atom.npy and per_orbital.npy to
          machine precision (~1e-10).
          If not, our Mulliken implementation is wrong (link 3).

  Test B: Contour integration precision
          Berkeley's NEGF P(k) at QATK exact phi (centered gauge) vs
          QATK exact P(k) diagonal.  Difference is the
          contour + Sigma + RGF error (link 2).
          Per-k breakdown shows whether the error is k-dependent.

  Test C: Full forward-pass precision
          Apply Berkeley Mulliken formula to Berkeley NEGF P(k):
          this is what the SCF actually computes.  Compare to QATK
          reported Mulliken.  Should equal Test A error + Test B error
          (modulo cancellation).

This isolates the root cause of any residual error and tells us EXACTLY
which link to fix to get bit-exact agreement at equilibrium.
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


def mulliken_from_P(P_k, S_k, kweights, spin_factor=1.0):
    """Mulliken formula given a k-resolved density matrix.

    n_orb_i = spin_factor * sum_k w_k * Re((P_k @ S_k)_ii)

    QATK's stored ``density_matrix_kstack.npy`` is the SPIN-SUMMED total P
    (Tr(P) = total electrons), so spin_factor = 1.0 here.

    Berkeley's NEGF contour integral returns per-spin n_orb -- the * 2
    is applied at the call site for Berkeley NEGF only, NOT for QATK P.
    """
    n_orb = P_k.shape[1]
    n_orb_acc = np.zeros(n_orb, dtype=float)
    for ik in range(len(kweights)):
        M = P_k[ik] @ S_k[ik]
        n_orb_acc += float(kweights[ik]) * np.real(np.diag(M))
    return spin_factor * n_orb_acc


def main():
    print("=" * 78)
    print("Forward-pass precision audit: phi_QATK -> n(z) bit-exactness")
    print("=" * 78)

    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)
    opa = int(data.orbs_per_atom or 10)

    H_dev_k = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev_k = np.load(DATA_DIR / "S_device_kstack.npy")
    kweights = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    P_QATK_stack = np.load(DATA_DIR / "density_matrix_kstack.npy")
    n_qatk_per_atom = np.load(DATA_DIR / "mulliken_qatk_per_atom.npy")
    n_qatk_per_orbital = np.load(DATA_DIR / "mulliken_qatk_per_orbital.npy")
    phi_qatk_atom = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    n_k = H_dev_k.shape[0]
    n_orb = H_dev_k.shape[1]
    n_atoms = n_orb // opa
    Vbi = float(phi_qatk_atom[-8:].mean() - phi_qatk_atom[:8].mean())

    print(f"  n_atoms={n_atoms}, opa={opa}, n_orb={n_orb}, n_k={n_k}")
    print(f"  Vbi = {Vbi:+.6f} V, Ef = {Ef:+.6f} eV")
    print(f"  P_QATK shape: {P_QATK_stack.shape}, "
          f"S shape: {S_dev_k.shape}")
    print(f"  S - I max-abs (should be 0 for orthonormal TB): "
          f"{np.abs(S_dev_k - np.eye(n_orb)[None, :, :]).max():.3e}")
    print(f"  P_QATK Hermiticity check: max|P-P^H|/|P| = "
          f"{(np.abs(P_QATK_stack - np.conjugate(np.transpose(P_QATK_stack, (0,2,1)))).max() / np.abs(P_QATK_stack).max()):.3e}")

    # ----------------------------------------------------------------
    # Test A: Mulliken formula on QATK's exact P
    # ----------------------------------------------------------------
    print("\n" + "=" * 78)
    print("Test A: Berkeley Mulliken(QATK_P) vs QATK reported Mulliken")
    print("=" * 78)
    n_orb_A = mulliken_from_P(P_QATK_stack, S_dev_k, kweights)
    n_orb_A_per_atom = n_orb_A.reshape(n_atoms, opa)
    n_atom_A = n_orb_A_per_atom.sum(axis=1)

    err_A_per_orb = (n_orb_A_per_atom - n_qatk_per_orbital) * 1000   # me
    err_A_per_atom = (n_atom_A - n_qatk_per_atom) * 1000

    print(f"  Total electrons: Berk_formula(QATK_P) = {n_atom_A.sum():.6f},  "
          f"QATK reported = {n_qatk_per_atom.sum():.6f}")
    print(f"  Per-atom error: max|err| = {np.abs(err_A_per_atom).max():.3e} me, "
          f"std = {err_A_per_atom.std():.3e} me")
    print(f"  Per-orbital error per orbital channel:")
    print("  " + "orb".rjust(7) + "  " + "mean (me)".rjust(13) +
          "  " + "max|err| (me)".rjust(15) + "  " + "std (me)".rjust(11))
    for o in range(opa):
        col = err_A_per_orb[:, o]
        print(f"  {ORBITAL_LABELS[o]:>7s}  {col.mean():>+11.6e}  "
              f"{np.abs(col).max():>13.6e}  {col.std():>9.6e}")

    # ----------------------------------------------------------------
    # Test B: Berkeley contour-integrated P vs QATK exact P
    # ----------------------------------------------------------------
    print("\n" + "=" * 78)
    print("Test B: Berkeley NEGF P(k) vs QATK P(k) at QATK exact phi")
    print("=" * 78)
    if not (SHIFT_DIR / "qatk_sigma_L.npy").exists():
        print(f"  SHIFT_DIR not found: {SHIFT_DIR}")
        print(f"  -> SKIP Test B (run qatk_compute_sigma.py to populate cache)")
        return
    qsigL = np.load(SHIFT_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(SHIFT_DIR / "qatk_sigma_R.npy")

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    print(f"  Berkeley contour: Ozaki M=64, baseline = "
          f"{oc.baseline_per_orbital}")

    phi_orb_qatk_V = np.repeat(phi_qatk_atom, opa)
    phi_orb_cen = (phi_orb_qatk_V - 0.5 * Vbi).astype(np.complex128)

    n_orb_B = np.zeros(n_orb, dtype=np.float64)
    for ik in range(n_k):
        H = H_dev_k[ik].astype(np.complex128).copy()
        diag = np.arange(H.shape[0])
        H[diag, diag] -= phi_orb_cen
        S = np.asarray(S_dev_k[ik], dtype=np.complex128)
        n_k_orb = upper_arc_equilibrium_population_recursive(
            H, S,
            sigma_fn=lambda *a, **kw_: (
                _ for _ in ()).throw(RuntimeError("cache only")),
            contour_E=cE, contour_weights=cw,
            eta=0.0, population_model="mulliken",
            SL_arc_cache=qsigL[ik], SR_arc_cache=qsigR[ik],
            hermitise=True,
            baseline_per_orbital=oc.baseline_per_orbital,
        )
        n_orb_B += float(kweights[ik]) * n_k_orb
    n_orb_B *= 2.0    # spin double
    n_orb_B_per_atom = n_orb_B.reshape(n_atoms, opa)
    n_atom_B = n_orb_B_per_atom.sum(axis=1)

    err_B_per_orb = (n_orb_B_per_atom - n_qatk_per_orbital) * 1000
    err_B_per_atom = (n_atom_B - n_qatk_per_atom) * 1000

    print(f"  Berkeley NEGF total electrons = {n_atom_B.sum():.6f},  "
          f"QATK = {n_qatk_per_atom.sum():.6f}")
    print(f"  Per-atom error: max|err| = {np.abs(err_B_per_atom).max():.3e} me, "
          f"std = {err_B_per_atom.std():.3e} me")
    print(f"  Per-orbital error per orbital channel:")
    print("  " + "orb".rjust(7) + "  " + "mean (me)".rjust(13) +
          "  " + "max|err| (me)".rjust(15) + "  " + "std (me)".rjust(11))
    for o in range(opa):
        col = err_B_per_orb[:, o]
        print(f"  {ORBITAL_LABELS[o]:>7s}  {col.mean():>+11.6e}  "
              f"{np.abs(col).max():>13.6e}  {col.std():>9.6e}")

    # Berkeley vs QATK: P(k) full per-element comparison.
    # We need Berkeley to also save P_full(k) for this; for now compute it
    # block-diagonal-only at one k-point as a sanity check.
    # (TODO: run a separate diag with full P for the RGF debug pass.)

    # ----------------------------------------------------------------
    # Save and summary
    # ----------------------------------------------------------------
    np.savez(OUT_DIR / "probe_forward_pass_precision.npz",
             n_atom_QATK=n_qatk_per_atom,
             n_atom_BerkA=n_atom_A,    # Berkeley Mulliken on QATK P
             n_atom_BerkB=n_atom_B,    # Berkeley NEGF P -> Berkeley Mulliken
             n_orb_per_atom_QATK=n_qatk_per_orbital,
             n_orb_per_atom_BerkA=n_orb_A_per_atom,
             n_orb_per_atom_BerkB=n_orb_B_per_atom,
             err_A_per_atom_me=err_A_per_atom,
             err_B_per_atom_me=err_B_per_atom)
    print(f"\nSaved -> {OUT_DIR / 'probe_forward_pass_precision.npz'}")

    # ----------------------------------------------------------------
    # Plot
    # ----------------------------------------------------------------
    z_atom = np.load(DATA_DIR / "central_coords_angstrom.npy")[:, 2]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    ax.plot(z_atom, err_A_per_atom, 'b.-', ms=4, lw=1,
            label=f'Test A: Berk Mulliken(QATK P) - QATK Mulliken '
                  f'(max {np.abs(err_A_per_atom).max():.2e} me)')
    ax.plot(z_atom, err_B_per_atom, 'r.-', ms=4, lw=1,
            label=f'Test B: Berk NEGF(QATK phi) - QATK Mulliken '
                  f'(max {np.abs(err_B_per_atom).max():.2e} me)')
    ax.axhline(0, color='k', ls=':', alpha=0.5)
    ax.set_xlabel('z (Å)')
    ax.set_ylabel('per-atom error (me)')
    ax.set_title("Per-atom forward-pass error vs z")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    ax = axes[1]
    for o in range(opa):
        ax.plot(z_atom, err_B_per_orb[:, o], '.-', ms=3, lw=0.7,
                label=ORBITAL_LABELS[o])
    ax.axhline(0, color='k', ls=':', alpha=0.5)
    ax.set_xlabel('z (Å)')
    ax.set_ylabel('per-orbital error (me)')
    ax.set_title("Test B per-orbital decomposition")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    out_png = OUT_DIR / "probe_forward_pass_precision.png"
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"Plot   -> {out_png}")

    # ----------------------------------------------------------------
    # Verdict
    # ----------------------------------------------------------------
    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    A_max = np.abs(err_A_per_atom).max()
    B_max = np.abs(err_B_per_atom).max()
    if A_max < 1e-6:
        print(f"  Test A: Berkeley Mulliken formula is BIT-EXACT "
              f"({A_max:.2e} me).  Link 3 is correct.")
    else:
        print(f"  Test A: Berkeley Mulliken formula has {A_max:.3e} me/atom "
              f"residual.  Link 3 is NOT bit-exact -- fix this first.")
    if B_max < 1e-6:
        print(f"  Test B: Berkeley NEGF P(k) matches QATK P(k) bit-exactly "
              f"({B_max:.2e} me).  Link 2 is correct.")
    else:
        print(f"  Test B: Berkeley NEGF P(k) has {B_max:.3e} me/atom "
              f"residual vs QATK.  Contour, Sigma application, or RGF "
              f"is the bottleneck.")


if __name__ == "__main__":
    main()
