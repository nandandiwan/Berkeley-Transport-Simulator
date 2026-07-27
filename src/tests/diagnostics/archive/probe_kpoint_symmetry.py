"""
Test the kx<->ky (sigma_d) symmetry of H_dev_k and S_dev_k.

For [001] zinc-blende silicon with a=b lattice constants, the device's
xy-symmetry includes a sigma_d diagonal mirror that maps (x, y) -> (y, x)
and px <-> py, dxy -> dxy, dyz <-> dzx, dx2y2 -> -dx2y2, dz2 -> dz2.
Applied to the Hamiltonian:
    H(ky, kx) = U H(kx, ky) U^H
where U is the orbital permutation/sign matrix encoding the
(px<->py, dyz<->dzx, dx2y2->-dx2y2) basis swap.

If this identity holds for H_dev_k as exported from QATK, then BZ
integration over the swap-closed grid AUTOMATICALLY gives Mulliken with
px = py at every atom: Berkeley should reproduce QATK's px=py to
machine precision, and any deviation comes from a Berkeley bug
downstream (RGF / contour / Mulliken).

If the identity does NOT hold, the export step (`qatk_export_device_Hk.py`
through QATK's `calculateHamiltonianAndOverlap`) has a basis-ordering
mismatch with QATK's MullikenPopulation reporting basis.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"


# ---- orbital ordering: s, px, py, pz, dxy, dyz, dzx, dx2y2, dz2, s* ---
# Under sigma_d (x<->y) the orbital basis transforms:
#   s     -> s          (sign +1)
#   px    -> py         (swap with sign +1)
#   py    -> px         (swap with sign +1)
#   pz    -> pz         (sign +1)
#   dxy   -> dxy        (sign +1)  [x*y -> y*x]
#   dyz   -> dzx        (swap with sign +1) [y*z -> x*z]
#   dzx   -> dyz        (swap with sign +1) [z*x -> z*y]
#   dx2y2 -> -dx2y2     (sign -1)  [x^2 - y^2 -> y^2 - x^2]
#   dz2   -> dz2        (sign +1)
#   s*    -> s*         (sign +1)
def build_swap_matrix(opa=10):
    """Permutation+sign matrix on a single 10-orbital atom block."""
    U = np.zeros((opa, opa), dtype=np.float64)
    # (target_idx, source_idx, sign)
    pairs = [
        (0, 0, +1),     # s
        (1, 2, +1),     # px <- py
        (2, 1, +1),     # py <- px
        (3, 3, +1),     # pz
        (4, 4, +1),     # dxy
        (5, 6, +1),     # dyz <- dzx
        (6, 5, +1),     # dzx <- dyz
        (7, 7, -1),     # dx2y2 -> -dx2y2
        (8, 8, +1),     # dz2
        (9, 9, +1),     # s*
    ]
    for ti, si, sgn in pairs:
        U[ti, si] = sgn
    return U


def build_full_swap(n_orb, opa=10):
    """Block-diagonal kron(I_natoms, U)."""
    n_atoms = n_orb // opa
    U_atom = build_swap_matrix(opa)
    U_full = np.kron(np.eye(n_atoms), U_atom)
    return U_full


def find_partner(kpts, k_target, atol=1e-8):
    """Return the index of k_target in kpts."""
    for i, k in enumerate(kpts):
        if np.allclose(k[:2], k_target[:2], atol=atol):
            return i
    return -1


def main():
    print("=" * 76)
    print("kx<->ky sigma_d symmetry test of H_dev_k, S_dev_k")
    print("=" * 76)

    H_k = np.load(DATA_DIR / "H_device_kstack.npy")  # (n_k, N, N)
    S_k = np.load(DATA_DIR / "S_device_kstack.npy")
    kpts = np.load(DATA_DIR / "kpoints_xy.npy")
    n_k, n_orb, _ = H_k.shape

    U = build_full_swap(n_orb, opa=10)
    print(f"  H shape: {H_k.shape}")
    print(f"  swap matrix U: shape={U.shape}, ||U U^T - I|| = "
          f"{np.linalg.norm(U @ U.T - np.eye(n_orb)):.3e}")
    print(f"  permutation orbital order:")
    print("    s, px, py, pz, dxy, dyz, dzx, dx2y2, dz2, s*")
    print("    sigma_d:")
    print("    s -> s, px <-> py, pz, dxy, dyz <-> dzx, "
          "dx2y2 -> -dx2y2, dz2, s*")

    print(f"\n  Test: H(ky, kx) ?= U H(kx, ky) U^H for each k")
    print(f"  {'k_idx':>5s} {'kx':>10s} {'ky':>10s} {'partner':>8s} "
          f"{'res_H':>15s} {'res_S':>15s} "
          f"{'norm_H':>15s} {'norm_S':>15s}")
    for ik in range(n_k):
        k = kpts[ik]
        k_swap = np.array([k[1], k[0], k[2]])
        jk = find_partner(kpts, k_swap)
        if jk < 0:
            print(f"    k={k[:2]} has NO swap partner in grid")
            continue
        # H(ky,kx) ?= U H(kx,ky) U^H
        H_target = U @ H_k[ik] @ U.T
        H_actual = H_k[jk]
        res_H = np.linalg.norm(H_target - H_actual)
        norm_H = np.linalg.norm(H_actual)
        S_target = U @ S_k[ik] @ U.T
        S_actual = S_k[jk]
        res_S = np.linalg.norm(S_target - S_actual)
        norm_S = np.linalg.norm(S_actual)
        print(f"    {ik:>5d} {k[0]:>+10.4f} {k[1]:>+10.4f} {jk:>8d} "
              f"{res_H:>15.6e} {res_S:>15.6e} "
              f"{norm_H:>15.6e} {norm_S:>15.6e}")

    # Pick the k=(0.125, 0.375) <-> (0.375, 0.125) pair and inspect the
    # specific px-px / py-py block of one NN H block.
    k1 = np.array([0.125, 0.375])
    k2 = np.array([0.375, 0.125])
    i1 = find_partner(kpts, np.array([k1[0], k1[1], 0.0]))
    i2 = find_partner(kpts, np.array([k2[0], k2[1], 0.0]))
    print(f"\n  Inspect H_dev_k[k1=({k1})]: atoms 7,8 NN block "
          f"(slots [70:80, 80:90])")
    H1 = H_k[i1]
    H2 = H_k[i2]
    blk1 = H1[70:80, 80:90]
    blk2 = H2[70:80, 80:90]
    blk1_swap = build_swap_matrix() @ blk1 @ build_swap_matrix().T
    print(f"    ||blk(k1)|| = {np.linalg.norm(blk1):.4e}")
    print(f"    ||blk(k2)|| = {np.linalg.norm(blk2):.4e}")
    print(f"    ||U blk(k1) U^H - blk(k2)|| = "
          f"{np.linalg.norm(blk1_swap - blk2):.4e}")
    print(f"    ||blk(k1) - blk(k2)|| = "
          f"{np.linalg.norm(blk1 - blk2):.4e}")

    # H[atom 7 px-px diagonal] at k1 vs H[atom 7 py-py diagonal] at k2
    print(f"\n  On-site of atom 7 (slot 70..79):")
    print(f"    {'orb':>6s} {'k1':>14s} {'k2':>14s}")
    labels = ['s', 'px', 'py', 'pz', 'dxy', 'dyz', 'dzx',
              'dx2y2', 'dz2', 's*']
    for o in range(10):
        print(f"    {labels[o]:>6s} "
              f"{H1[70+o, 70+o]:>+14.6e} {H2[70+o, 70+o]:>+14.6e}")


if __name__ == "__main__":
    main()
