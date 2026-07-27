"""Compare Berkeley's atom_to_fem_density to QATK's grid n(r).

Goal: see if Berkeley's translator reproduces QATK's grid density,
especially at the boundary atoms where the SCF instability comes from.
"""
from __future__ import annotations
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"


def main():
    rho_qatk = np.load(DATA_DIR / "rho_qatk_grid_eA3.npy")  # 11x11x381 e/A^3
    qx = np.load(DATA_DIR / "phi_qatk_axis_x_A.npy")
    qy = np.load(DATA_DIR / "phi_qatk_axis_y_A.npy")
    qz = np.load(DATA_DIR / "phi_qatk_axis_z_A.npy")
    n_qatk_atom = np.load(DATA_DIR / "n_qatk_atom_diff_e.npy")  # per-atom
    coords = np.load(DATA_DIR / "central_coords_angstrom.npy")
    print(f"rho_qatk shape: {rho_qatk.shape}")
    print(f"qz: [{qz[0]:.2f}, {qz[-1]:.2f}], n_pts={qz.size}")
    print(f"n_qatk_atom shape: {n_qatk_atom.shape}, "
          f"sum = {n_qatk_atom.sum():.4f} e (should ~ 0 = no excess charge)")
    print(f"n_qatk_atom range: [{n_qatk_atom.min():.4e}, {n_qatk_atom.max():.4e}]")

    # Build a Berkeley-like Gaussian smearing on the SAME QATK grid
    # (using QATK's grid as the FEM cell mids, ie. one Gaussian per atom).
    # Berkeley uses sigma = median nearest-neighbour distance.
    from scipy.spatial import cKDTree
    tree = cKDTree(coords)
    dd, _ = tree.query(coords, k=2)
    sigma = float(np.median(dd[:, 1]))
    print(f"Berkeley sigma = {sigma:.3f} A (median NN distance)")

    # Build full grid coords
    XX, YY, ZZ = np.meshgrid(qx, qy, qz, indexing='ij')
    grid_pts = np.stack([XX.ravel(), YY.ravel(), ZZ.ravel()], axis=1)
    print(f"grid_pts shape: {grid_pts.shape}")

    # Compute Berkeley's smeared density on QATK's grid
    inv_2s2 = 1.0 / (2.0 * sigma**2)
    n_berk = np.zeros(grid_pts.shape[0], dtype=np.float64)
    grid_dx = (qx[1] - qx[0]) if len(qx) > 1 else 1.0
    grid_dy = (qy[1] - qy[0]) if len(qy) > 1 else 1.0
    grid_dz = (qz[1] - qz[0]) if len(qz) > 1 else 1.0
    cell_volume_A3 = grid_dx * grid_dy * grid_dz
    print(f"grid cell volume (per voxel) = {cell_volume_A3:.4f} A^3")

    # Berkeley's atom-to-fem-density: smear preserving total charge (per atom)
    # over the grid integral. Each atom's density:
    #   rho_atom_i(r) = v_i * exp(-d^2/(2 sigma^2)) / Z_i
    #   Z_i = sum_grid w_g * cell_volume    (so sum_g rho_atom_i(g)*V_g = v_i)
    # The cKDTree query for ALL grid points × ALL atoms is too big; do per-atom
    # weighted distance.
    n_atoms = coords.shape[0]
    for i in range(n_atoms):
        d2 = np.sum((grid_pts - coords[i])**2, axis=1)
        w = np.exp(-d2 * inv_2s2)
        denom = float(np.sum(w * cell_volume_A3))
        if denom > 0:
            n_berk += n_qatk_atom[i] * w / denom

    n_berk_grid = n_berk.reshape(rho_qatk.shape)
    print(f"n_berk_grid range: [{n_berk_grid.min():.3e}, "
          f"{n_berk_grid.max():.3e}] e/A^3")

    # z-averaged comparison
    rho_qatk_z = rho_qatk.mean(axis=(0, 1))
    n_berk_z = n_berk_grid.mean(axis=(0, 1))
    print()
    print("Z-averaged density comparison:")
    print(f"  rho_qatk_z range: [{rho_qatk_z.min():.3e}, {rho_qatk_z.max():.3e}]")
    print(f"  n_berk_z range:   [{n_berk_z.min():.3e}, {n_berk_z.max():.3e}]")

    # Plot
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    ax = axes[0]
    ax.plot(qz, rho_qatk_z, label='QATK grid (z-avg)', lw=1.5)
    ax.plot(qz, n_berk_z, label='Berkeley translator (z-avg)', lw=1.5)
    # Show atom positions
    for c in coords[:, 2]:
        ax.axvline(c, color='gray', alpha=0.2, lw=0.4)
    ax.set_ylabel("density (e/A^3, z-averaged)")
    ax.set_xlabel("z (A)")
    ax.legend()
    ax.set_title("QATK grid n(r) vs Berkeley Gaussian-smeared n_atom")

    ax = axes[1]
    diff = (n_berk_z - rho_qatk_z)
    ax.plot(qz, diff, color='C2', lw=1.0)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel("z (A)")
    ax.set_ylabel("Berkeley - QATK (e/A^3)")
    ax.set_title("Difference (z-avg)")

    out = ROOT / "tests" / "diagnostics" / "plots" / "translator_vs_qatk_grid.png"
    plt.savefig(out, dpi=120, bbox_inches='tight')
    print(f"\nSaved -> {out}")

    # Specifically inspect boundaries
    print()
    print("=== BOUNDARY focus (atoms 0 and 103) ===")
    n0 = n_qatk_atom[0]
    n103 = n_qatk_atom[-1]
    print(f"  Atom 0  (z={coords[0,2]:.3f}):   per-atom diff-e = {n0:.4e}")
    print(f"  Atom 103 (z={coords[-1,2]:.3f}): per-atom diff-e = {n103:.4e}")

    # Spatial integral check: sum of rho * cell_volume should equal sum of atom_diff
    integral_qatk = float(np.sum(rho_qatk) * cell_volume_A3)
    integral_berk = float(np.sum(n_berk_grid) * cell_volume_A3)
    print(f"  Total integral (QATK):     {integral_qatk:.4f} e (target = "
          f"{n_qatk_atom.sum():.4f})")
    print(f"  Total integral (Berkeley): {integral_berk:.4f} e")

    # Save raw arrays for inspection
    np.savez(out.parent / "translator_compare.npz",
             qz=qz, rho_qatk_z=rho_qatk_z, n_berk_z=n_berk_z,
             rho_qatk=rho_qatk, n_berk=n_berk_grid)


if __name__ == "__main__":
    main()
