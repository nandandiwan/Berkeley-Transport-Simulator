"""
Bit-exact verification: Berkeley NEGF (Pade Ozaki M=64) + QATK Sigma cache
+ QATK phi (all in QATK's freshly-converged OzakiContour M=64 SCF state)
should match QATK Mulliken to machine precision.

Inputs:
    /tmp/qatk_pn_ozaki_M64/
        phi_qatk_atom_V.npy          (104,)
        mulliken_qatk_per_atom.npy   (104,)
        mulliken_qatk_per_orbital.npy (104, 10)
        density_matrix_kstack.npy    (16, 1040, 1040) complex
        S_device_kstack_DM.npy       (16, 1040, 1040) complex
        qatk_sigma_L.npy             (16, 64, 80, 80) complex
        qatk_sigma_R.npy             (16, 64, 80, 80) complex
        qatk_sigma_contour_E.npy     (64,) complex (gauge-shifted)

Procedure:
    Test A: Berkeley Mulliken-from-QATK-P -> compare to QATK Mulliken
            (verifies the Mulliken formula is bit-exact -- already done).
    Test B: Berkeley NEGF (Pade Ozaki M=64 + QATK Sigma cache + QATK phi)
            -> compare to QATK Mulliken (verifies the FULL forward pass).
            Since both Berkeley and QATK use the SAME Pade Ozaki M=64
            contour formula, the residual should be MACHINE PRECISION.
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
ORBITAL_LABELS = ['s', 'px', 'py', 'pz',
                  'dxy', 'dyz', 'dzx', 'dx2y2', 'dz2', 's*']


def mulliken_from_P(P_k, S_k, kweights, spin_factor=1.0):
    n_orb = P_k.shape[1]
    accum = np.zeros(n_orb, dtype=float)
    for ik in range(len(kweights)):
        accum += float(kweights[ik]) * np.real(
            np.diag(P_k[ik] @ S_k[ik]))
    return spin_factor * accum


def main():
    print("=" * 78)
    print("Berkeley NEGF + QATK Sigma at QATK's Ozaki M=64 SCF state")
    print("=" * 78)

    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)

    phi_qatk = np.load(NEW_DIR / "phi_qatk_atom_V.npy")
    n_qatk_atom = np.load(NEW_DIR / "mulliken_qatk_per_atom.npy")
    n_qatk_orb = np.load(NEW_DIR / "mulliken_qatk_per_orbital.npy")
    P_qatk = np.load(NEW_DIR / "density_matrix_kstack.npy")
    S_qatk = np.load(NEW_DIR / "S_device_kstack_DM.npy")
    qsigL = np.load(NEW_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(NEW_DIR / "qatk_sigma_R.npy")
    qE = np.load(NEW_DIR / "qatk_sigma_contour_E.npy")

    Vbi = float(phi_qatk[-8:].mean() - phi_qatk[:8].mean())
    print(f"  Ef         : {Ef:+.6f} eV")
    print(f"  Vbi        : {Vbi:+.6f} V")
    print(f"  phi range  : [{phi_qatk.min():+.4f}, "
          f"{phi_qatk.max():+.4f}] V")
    print(f"  QATK total : {n_qatk_atom.sum():.6f} e (target 416.0)")
    print(f"  QATK range : [{n_qatk_atom.min():.6f}, "
          f"{n_qatk_atom.max():.6f}]")

    H_dev = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev = np.load(DATA_DIR / "S_device_kstack.npy")
    kw = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    n_k = H_dev.shape[0]
    n_orb = H_dev.shape[1]
    n_atoms = n_orb // 10
    opa = 10
    print(f"  H_device   : {H_dev.shape}, n_atoms={n_atoms}, n_k={n_k}")

    # --- Test A: Mulliken-from-QATK-P
    print("\n" + "-" * 78)
    print("TEST A: Mulliken-from-QATK-P")
    print("-" * 78)
    n_orb_A = mulliken_from_P(P_qatk, S_qatk, kw, spin_factor=1.0)
    n_orb_A_pa = n_orb_A.reshape(n_atoms, opa)
    n_atom_A = n_orb_A_pa.sum(axis=1)
    err_A_orb = (n_orb_A_pa - n_qatk_orb) * 1000.0
    err_A_atom = (n_atom_A - n_qatk_atom) * 1000.0
    print(f"  Berkeley total : {n_atom_A.sum():.6f} e")
    print(f"  QATK total     : {n_qatk_atom.sum():.6f} e")
    print(f"  per-orbital  : max|.| = {np.abs(err_A_orb).max():.4e} me/orb,"
          f" std = {err_A_orb.std():.4e}")
    print(f"  per-atom     : max|.| = {np.abs(err_A_atom).max():.4e} me/atom,"
          f" std = {err_A_atom.std():.4e}")

    # --- Test B: Berkeley NEGF (Pade Ozaki M=64) + QATK Sigma + QATK phi
    print("\n" + "-" * 78)
    print("TEST B: Berkeley NEGF (Pade Ozaki M=64) + QATK Sigma + QATK phi")
    print("-" * 78)

    # Centered-gauge orbital potential.
    phi_orb_qatk = np.repeat(phi_qatk, opa)
    phi_orb_cen = (phi_orb_qatk - 0.5 * Vbi).astype(np.complex128)

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    cE = np.asarray(cE, dtype=np.complex128)
    cw = np.asarray(cw, dtype=np.complex128)
    cE_check = cE - 0.5 * Vbi
    diff = np.max(np.abs(cE_check - qE))
    print(f"  Pade Ozaki contour vs Sigma cache contour: "
          f"max diff = {diff:.4e}")

    n_orb_B = np.zeros(n_orb, dtype=np.float64)
    for ik in range(n_k):
        H = H_dev[ik].astype(np.complex128).copy()
        diag = np.arange(H.shape[0])
        H[diag, diag] -= phi_orb_cen
        S = np.asarray(S_dev[ik], dtype=np.complex128)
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
        n_orb_B += float(kw[ik]) * n_k_orb
    n_orb_B *= 2.0  # spin doubling for Berkeley contour result
    n_orb_B_pa = n_orb_B.reshape(n_atoms, opa)
    n_atom_B = n_orb_B_pa.sum(axis=1)
    err_B_orb = (n_orb_B_pa - n_qatk_orb) * 1000.0
    err_B_atom = (n_atom_B - n_qatk_atom) * 1000.0
    print(f"  Berkeley total : {n_atom_B.sum():.6f} e")
    print(f"  QATK total     : {n_qatk_atom.sum():.6f} e")
    print(f"  per-orbital  : max|.| = {np.abs(err_B_orb).max():.4e} me/orb,"
          f" std = {err_B_orb.std():.4e}")
    print(f"  per-atom     : max|.| = {np.abs(err_B_atom).max():.4e} me/atom,"
          f" std = {err_B_atom.std():.4e}")

    # Top-10 worst atoms
    idx_worst = np.argsort(np.abs(err_B_atom))[::-1][:10]
    print(f"\n  Top 10 worst atoms (Test B):")
    print(f"  idx | phi(V)  | n_QATK     | n_Berkeley | err(me)")
    for i in idx_worst:
        print(f"  {i:3d} | {phi_qatk[i]:+.4f} | {n_qatk_atom[i]:.6f}  | "
              f"{n_atom_B[i]:.6f}  | {err_B_atom[i]:+.4e}")

    print("\n" + "=" * 78)
    if np.abs(err_B_atom).max() < 1e-4:
        print(f"PASS: Berkeley NEGF + QATK Sigma + QATK phi bit-matches QATK")
        print(f"      max err = {np.abs(err_B_atom).max():.4e} me/atom")
    else:
        print(f"residual = {np.abs(err_B_atom).max():.4e} me/atom "
              f"(target < 1e-4)")
    print("=" * 78)

    np.savez(NEW_DIR / "berkeley_vs_qatk_M64.npz",
             phi_qatk=phi_qatk,
             n_qatk_atom=n_qatk_atom,
             n_qatk_orb=n_qatk_orb,
             n_berkeley_atom=n_atom_B,
             n_berkeley_orb=n_orb_B_pa,
             err_atom_me=err_B_atom,
             err_orb_me=err_B_orb,
             Vbi=Vbi, Ef=Ef)
    print(f"Saved -> {NEW_DIR / 'berkeley_vs_qatk_M64.npz'}")


if __name__ == "__main__":
    main()
