"""
Bit-exact verification (v2): Use QATK's freshly extracted H, S from the
W-2024.09 OzakiContour M=64 SCF.  This H ALREADY includes the converged
phi on its diagonal, so we do NOT subtract phi in Berkeley.

If the residual is still ~0.4 me/atom, the problem is not the H gauge --
it is something inside Berkeley's NEGF / Sigma application / RGF.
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


DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
NEW_DIR = Path("/tmp/qatk_pn_ozaki_M64")


def mulliken_from_P(P_k, S_k, kweights, spin_factor=1.0):
    n_orb = P_k.shape[1]
    accum = np.zeros(n_orb, dtype=float)
    for ik in range(len(kweights)):
        accum += float(kweights[ik]) * np.real(
            np.diag(P_k[ik] @ S_k[ik]))
    return spin_factor * accum


def main():
    print("=" * 78)
    print("Bit-exact verification v2: ALL inputs from W-2024.09 Ozaki SCF")
    print("=" * 78)

    Ef = 0.5786711605941421  # from V-2023.12 metadata; consistent with new
    phi_qatk = np.load(NEW_DIR / "phi_qatk_atom_V.npy")
    n_qatk_atom = np.load(NEW_DIR / "mulliken_qatk_per_atom.npy")
    n_qatk_orb = np.load(NEW_DIR / "mulliken_qatk_per_orbital.npy")
    P_qatk = np.load(NEW_DIR / "density_matrix_kstack.npy")
    S_qatk = np.load(NEW_DIR / "S_device_kstack_DM.npy")
    H_qatk = np.load(NEW_DIR / "H_device_kstack_DM.npy")  # converged H
    qsigL = np.load(NEW_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(NEW_DIR / "qatk_sigma_R.npy")
    kpts = np.load(NEW_DIR / "kpoints_xy.npy")
    kw = np.load(NEW_DIR / "kweights_xy.npy").astype(float)

    Vbi = float(phi_qatk[-8:].mean() - phi_qatk[:8].mean())
    n_k = H_qatk.shape[0]
    n_orb = H_qatk.shape[1]
    n_atoms = n_orb // 10
    opa = 10
    print(f"  Ef         : {Ef:+.6f} eV")
    print(f"  Vbi        : {Vbi:+.6f} V")
    print(f"  k_grid     : {kpts.shape}, sum(weights) = {kw.sum():.6f}")
    print(f"  H, S, P    : {H_qatk.shape}")

    # Test A: Mulliken from QATK P, S (no Berkeley NEGF, just the formula)
    n_orb_A = mulliken_from_P(P_qatk, S_qatk, kw, spin_factor=1.0)
    n_atom_A = n_orb_A.reshape(n_atoms, opa).sum(axis=1)
    err_A = (n_atom_A - n_qatk_atom) * 1000.0
    print(f"\nTest A (Mulliken-from-QATK-P): max|.| = "
          f"{np.abs(err_A).max():.4e} me/atom")

    # Test B: Berkeley NEGF using converged H directly (no -= phi step)
    print("\nTest B: Berkeley NEGF (Pade Ozaki M=64) + QATK Sigma + "
          "QATK CONVERGED H (no -= phi)")

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    cE = np.asarray(cE, dtype=np.complex128)
    cw = np.asarray(cw, dtype=np.complex128)

    n_orb_B = np.zeros(n_orb, dtype=np.float64)
    for ik in range(n_k):
        H = H_qatk[ik].astype(np.complex128).copy()
        S = S_qatk[ik].astype(np.complex128).copy()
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
    n_orb_B *= 2.0  # spin doubling

    n_orb_B_pa = n_orb_B.reshape(n_atoms, opa)
    n_atom_B = n_orb_B_pa.sum(axis=1)
    err_B = (n_atom_B - n_qatk_atom) * 1000.0
    err_B_orb = (n_orb_B_pa - n_qatk_orb) * 1000.0
    print(f"  Berkeley total : {n_atom_B.sum():.6f} e")
    print(f"  QATK total     : {n_qatk_atom.sum():.6f} e")
    print(f"  Test B residual:")
    print(f"    per-orbital  : max|.| = {np.abs(err_B_orb).max():.4e} me/orb,"
          f" std = {err_B_orb.std():.4e}")
    print(f"    per-atom     : max|.| = {np.abs(err_B).max():.4e} me/atom,"
          f" std = {err_B.std():.4e}")

    # Top-10
    idx = np.argsort(np.abs(err_B))[::-1][:10]
    print(f"\n  Top 10 worst atoms:")
    print(f"  idx | phi(V)  | n_QATK     | n_Berkeley | err(me)")
    for i in idx:
        print(f"  {i:3d} | {phi_qatk[i]:+.4f} | {n_qatk_atom[i]:.6f}  | "
              f"{n_atom_B[i]:.6f}  | {err_B[i]:+.4e}")

    print("\n" + "=" * 78)
    if np.abs(err_B).max() < 1e-4:
        print(f"PASS: bit-exact, max err = {np.abs(err_B).max():.4e} me/atom")
    else:
        print(f"residual = {np.abs(err_B).max():.4e} me/atom "
              f"(target < 1e-4)")
    print("=" * 78)


if __name__ == "__main__":
    main()
