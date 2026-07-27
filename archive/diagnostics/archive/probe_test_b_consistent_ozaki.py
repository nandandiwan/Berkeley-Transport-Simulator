"""
Re-run Test B with FULLY CONSISTENT W-2024.09 Ozaki data.

DISCOVERED BUG: H_DM (W-2024.09 Ozaki H_device_kstack_DM.npy) is in HARTREE,
not eV. The fix to qatk_pn_ozaki_scf.py to use Hk.inUnitsOf(eV) didn't actually
convert (or the run was before the fix). Empirically:
  H_OLD/H_DM = 27.211385 = exact Hartree-to-eV conversion factor.

The previous Test B mixed V-2023.12 H (H_OLD, eV, ~bare) with W-2024.09 phi/Sigma
from Ozaki SCF. This version-mismatch could be the source of the boundary error.

This script:
  1. Loads H_DM (Hartree, has phi_DM_QATK_gauge baked in via -V0*phi*S=I).
  2. Multiplies by 27.211385 to convert to eV.
  3. Subtracts phi_DM_orb (in QATK gauge) from diagonal to get T_bare in W-2024.09.
  4. Subtracts phi_orb_cen (centered Ozaki phi) from diagonal -> H_eff.
  5. Runs Berkeley NEGF and compares to QATK Mulliken.

Equivalently (and simpler): H_eff = 27.211385 * H_DM + 0.5*Vbi (constant
on diagonal), since H_DM_eV = T - phi_DM_QATK_gauge and we want
T - phi_centered = T - (phi_DM - 0.5*Vbi) = H_DM_eV + 0.5*Vbi.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from energy_integration import OzakiContour
from negf_functions import KT
from negf_si import upper_arc_equilibrium_population_recursive
from si_data import load_pn_junction_data


DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
NEW_DIR = Path("/tmp/qatk_pn_ozaki_M64")
HARTREE_TO_EV = 27.211386245988  # CODATA 2018

ORBITAL_LABELS = ['s', 'px', 'py', 'pz',
                  'dxy', 'dyz', 'dzx', 'dx2y2', 'dz2', 's*']


def main():
    print("=" * 78)
    print("Test B (corrected): All-Ozaki W-2024.09 Berkeley NEGF vs QATK Mulliken")
    print("=" * 78)

    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)

    phi_qatk = np.load(NEW_DIR / "phi_qatk_atom_V.npy")
    n_qatk_atom = np.load(NEW_DIR / "mulliken_qatk_per_atom.npy")
    n_qatk_orb = np.load(NEW_DIR / "mulliken_qatk_per_orbital.npy")
    H_DM_hartree = np.load(NEW_DIR / "H_device_kstack_DM.npy")
    S_DM = np.load(NEW_DIR / "S_device_kstack_DM.npy")
    qsigL = np.load(NEW_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(NEW_DIR / "qatk_sigma_R.npy")
    qE = np.load(NEW_DIR / "qatk_sigma_contour_E.npy")
    kw = np.load(NEW_DIR / "kweights_xy.npy").astype(float)

    Vbi = float(phi_qatk[-8:].mean() - phi_qatk[:8].mean())
    n_k = H_DM_hartree.shape[0]
    n_orb = H_DM_hartree.shape[1]
    n_atoms = n_orb // 10
    opa = 10
    print(f"  Ef         : {Ef:+.6f} eV")
    print(f"  Vbi        : {Vbi:+.6f} V")
    print(f"  H_DM (Hartree, has phi_QATK_gauge baked in)  : {H_DM_hartree.shape}")
    print(f"  qsigL      : {qsigL.shape}")

    # Convert Hartree -> eV
    H_DM_eV = H_DM_hartree * HARTREE_TO_EV
    print(f"  H_DM_eV[0,0,0]: {H_DM_eV[0,0,0]:+.6f}  "
          f"(expected ~T-phi[0]= bare-phi[0]*1)")

    # Centered-gauge phi (Berkeley convention: phi_centered = phi_QATK - 0.5*Vbi)
    phi_orb_qatk = np.repeat(phi_qatk, opa)
    phi_orb_cen = (phi_orb_qatk - 0.5 * Vbi).astype(np.complex128)

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    cE = np.asarray(cE, dtype=np.complex128)
    cw = np.asarray(cw, dtype=np.complex128)
    cE_check = cE - 0.5 * Vbi
    diff = float(np.max(np.abs(cE_check - qE)))
    print(f"  Berkeley contour matches qE cache: max diff = {diff:.2e}")
    assert diff < 1e-6, "contour points do not match"

    # ========================================================================
    # Method 1: Use H_DM_eV directly (QATK gauge, has phi_DM baked in).
    # To convert to centered gauge: H_eff = H_DM_eV + 0.5*Vbi (uniform on diagonal).
    # Then subtract the *centered* phi from diagonal (S=I orthogonal) to get
    # H at zero-phi minus phi_centered.
    # WAIT - let me redo. H_DM_eV = T - phi_DM_QATK. We want H_eff = T - phi_cen.
    # phi_cen = phi_DM_QATK - 0.5*Vbi. So H_eff = T - phi_DM + 0.5*Vbi
    #         = H_DM_eV + 0.5*Vbi.
    # No need to subtract anything else.
    # ========================================================================
    print("\n" + "-" * 78)
    print("METHOD 1: H_eff = H_DM_eV + 0.5*Vbi (constant shift, uses QATK gauge "
          "Sigma directly)")
    print("-" * 78)

    n_orb_M1 = np.zeros(n_orb, dtype=np.float64)
    diag = np.arange(n_orb)
    for ik in range(n_k):
        H = H_DM_eV[ik].astype(np.complex128).copy()
        # Convert from QATK gauge to centered gauge: add +0.5*Vbi to diagonal
        # (since H_QATK_gauge has phi_QATK = phi_cen + 0.5*Vbi baked in, and we
        # want H_centered = T - phi_cen = T - phi_QATK + 0.5*Vbi = H_QATK + 0.5*Vbi)
        H[diag, diag] += 0.5 * Vbi
        S = np.asarray(S_DM[ik], dtype=np.complex128)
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
        n_orb_M1 += float(kw[ik]) * n_k_orb
    n_orb_M1 *= 2.0  # spin doubling
    n_orb_M1_pa = n_orb_M1.reshape(n_atoms, opa)
    n_atom_M1 = n_orb_M1_pa.sum(axis=1)
    err_M1 = (n_atom_M1 - n_qatk_atom) * 1000.0
    print(f"  Berkeley M1 total : {n_atom_M1.sum():.6f} e")
    print(f"  QATK total        : {n_qatk_atom.sum():.6f} e")
    print(f"  per-atom : max|.| = {np.abs(err_M1).max():.4e} me/atom,"
          f" std = {err_M1.std():.4e}")

    # Top-10 worst atoms
    idx_worst = np.argsort(np.abs(err_M1))[::-1][:10]
    print(f"\n  Top 10 worst atoms (M1):")
    print(f"  idx | phi(V)  | n_QATK     | n_Berkeley | err(me)")
    for i in idx_worst:
        print(f"  {i:3d} | {phi_qatk[i]:+.4f} | {n_qatk_atom[i]:.6f}  | "
              f"{n_atom_M1[i]:.6f}  | {err_M1[i]:+.4e}")

    # Boundary atoms specifically
    print(f"\n  Boundary atoms (M1):")
    for i in [0, 1, 2, 3, 4, 5, 6, 7, 96, 97, 98, 99, 100, 101, 102, 103]:
        print(f"  {i:3d} | phi={phi_qatk[i]:+.4f} | "
              f"err={err_M1[i]:+.4e} me")

    # Save results
    np.savez(NEW_DIR / "test_b_corrected.npz",
             phi_qatk=phi_qatk,
             n_qatk_atom=n_qatk_atom,
             n_berkeley_M1=n_atom_M1,
             err_M1=err_M1,
             Vbi=Vbi, Ef=Ef)
    print(f"\nSaved -> {NEW_DIR / 'test_b_corrected.npz'}")


if __name__ == "__main__":
    main()
