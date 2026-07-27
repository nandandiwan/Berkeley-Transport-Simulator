"""Compare Gaussian-smear vs Slater-orbital-radial smear of per-atom
EDD as the FEM Poisson source.

Inputs:
  - QATK converged Mulliken per atom (n_qatk_atom)
  - QATK doping per atom (NdNa)
  - Berkeley FEM mesh

Methods compared (all on the same atomic-Mulliken input):
  (A) atom_to_fem_density            -- Gaussian (current code)
  (B) atom_to_fem_density_slater     -- spherical Slater radial squared
  (C) reference: QATK grid EDD direct interpolation (best case)

Output: phi(z) errors vs phi_qatk_atom_V for all three.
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

from atom_fem_translator import AtomFEMTranslator
from fem_mesh import build_device_box_spaces
from negf_functions import V0
from poisson_si import PoissonFE3D, alpha_from_density_scale
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR  = ROOT / "tests" / "diagnostics" / "plots"
EPS_R = 11.7


def setup_problem(method, *, zeta_per_A=0.8, n_quantum=3):
    """Build mesh+translator+poisson, return phi_atom_V solution.

    ``method`` is one of ``"gaussian"``, ``"slater"``, ``"qatk_grid"``.
    """
    data = load_pn_junction_data(DATA_DIR)
    coords_all = np.asarray(data.coords_all, dtype=float)
    elements = np.array([str(e) for e in data.elements])
    is_si = (elements == "Si") | (elements == "14") | (elements == "b'Si'")
    coords_orb = coords_all[is_si]
    n_atoms = coords_orb.shape[0]
    n_orbitals = data.n_orbitals
    opa = n_orbitals // n_atoms

    phi_qatk = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    qx = np.load(DATA_DIR / "phi_qatk_axis_x_A.npy")
    qy = np.load(DATA_DIR / "phi_qatk_axis_y_A.npy")
    qz = np.load(DATA_DIR / "phi_qatk_axis_z_A.npy")
    Vbi = float(phi_qatk[-8:].mean() - phi_qatk[:8].mean())

    n_qatk_atom_diff = np.load(DATA_DIR / "n_qatk_atom_diff_e.npy")  # per-atom EDD

    Lx = float(qx[-1] - qx[0])
    Ly = float(qy[-1] - qy[0])
    Lz = float(qz[-1] - qz[0]) * 1.001
    extent = np.array([Lx, Ly, Lz])
    mesh_res = (16, 16, 280)
    fem_mesh = build_device_box_spaces(extent, mesh_res)
    domain, Vspace, Qspace = fem_mesh.domain, fem_mesh.V, fem_mesh.Q

    a_uc = 1.920007042956
    coords_tiles = []
    for ix in range(2):
        for iy in range(2):
            tile = coords_orb.copy()
            tile[:, 0] += ix * a_uc
            tile[:, 1] += iy * a_uc
            coords_tiles.append(tile)
    coords_in_mesh = np.concatenate(coords_tiles, axis=0)
    coords_in_mesh[:, 2] -= qz[0]
    n_atoms_tiled = coords_in_mesh.shape[0]
    n_orbitals_tiled = n_orbitals * 4

    translator = AtomFEMTranslator(
        coords_in_mesh, domain, n_orbitals_tiled,
        orbs_per_atom=opa,
        physical_atom_volume_m3=float(data.metadata["atom_volume_angstrom3"]) * 1e-30,
        verbose=False)

    # Per-atom NdNa
    p_idx = np.asarray(data.metadata["p_type_atom_indices"], dtype=int)
    n_idx = np.asarray(data.metadata["n_type_atom_indices"], dtype=int)
    NdNa_atom = np.zeros(n_atoms)
    NdNa_atom[p_idx] = float(data.metadata["doping_compensation_per_atom"]["p_type"])
    NdNa_atom[n_idx] = float(data.metadata["doping_compensation_per_atom"]["n_type"])
    NdNa_atom_tiled = np.tile(NdNa_atom, 4)
    n_qatk_atom_diff_tiled = np.tile(n_qatk_atom_diff, 4)

    poisson = PoissonFE3D(domain, Vspace, Qspace, translator,
                          eps_face=1e-6, anderson_depth=1, contact_axis=2)
    alpha = alpha_from_density_scale(
        length_unit_m=1.0e-10, density_scale_m3=1.0e24)
    BC_L = float(phi_qatk[:8].mean()) / V0
    BC_R = float(phi_qatk[-8:].mean()) / V0
    poisson.make_problem(alpha, EPS_R, BC_L, BC_R, prefix=f"{method}_")

    if method == "gaussian":
        rho_fixed = translator.atom_to_fem_density(NdNa_atom_tiled)
        n_cells = translator.atom_to_fem_density(n_qatk_atom_diff_tiled)
    elif method == "slater":
        rho_fixed = translator.atom_to_fem_density_slater(
            NdNa_atom_tiled, zeta_per_A=zeta_per_A, n_quantum=n_quantum)
        n_cells = translator.atom_to_fem_density_slater(
            n_qatk_atom_diff_tiled, zeta_per_A=zeta_per_A, n_quantum=n_quantum)
    elif method == "qatk_grid":
        rho_fixed = translator.atom_to_fem_density(NdNa_atom_tiled)
        rho_qatk_grid = np.load(DATA_DIR / "rho_qatk_grid_eA3.npy")
        interp = RegularGridInterpolator(
            (qx, qy, qz), rho_qatk_grid,
            method='linear', bounds_error=False, fill_value=0.0)
        cell_mids = translator.cell_mids
        x_q = np.clip(cell_mids[:, 0], qx[0], qx[-1])
        y_q = np.clip(cell_mids[:, 1], qy[0], qy[-1])
        z_q = np.clip(cell_mids[:, 2] + qz[0], qz[0], qz[-1])
        edd_eA3 = interp(np.column_stack([x_q, y_q, z_q]))
        n_cells = edd_eA3 * 1.0e6
    else:
        raise ValueError(f"unknown method {method!r}")

    poisson.set_density_inputs(
        n_cells=n_cells,
        p_cells=np.zeros_like(n_cells),
        J_cells=np.zeros_like(n_cells),
        rho_fixed_cells=rho_fixed)
    poisson.phi.x.array[:] = 0.0
    poisson.set_phi_uniform_ramp(BC_L, BC_R, axis=2)
    poisson.reset_anderson()
    poisson.anderson_step(1.0, max_step=None)
    phi_atom_V_tiled = poisson.get_phi_atom() * V0
    phi_atom_V = phi_atom_V_tiled[:n_atoms]
    return coords_orb[:, 2], phi_atom_V, phi_qatk


def main():
    print("=" * 78)
    print("Per-atom smear methods: Gaussian vs Slater vs QATK grid")
    print("=" * 78)

    z_atom, phi_g, phi_q = setup_problem("gaussian")
    err_g = (phi_g - phi_q) * 1000

    print(f"\nGaussian smear (current code):")
    print(f"  max|err| = {np.abs(err_g).max():.2f} mV")
    print(f"  bulk     = {np.abs(err_g[5:-5]).max():.2f} mV")
    print(f"  bdry 0/-1 = {err_g[0]:+.2f}, {err_g[-1]:+.2f} mV")

    # Try a few zeta values for Slater
    results_slater = {}
    for zeta in [0.5, 0.8, 1.2, 1.5, 2.0]:
        _, phi_s, _ = setup_problem("slater", zeta_per_A=zeta, n_quantum=3)
        err_s = (phi_s - phi_q) * 1000
        results_slater[zeta] = (phi_s, err_s)
        print(f"\nSlater zeta={zeta:.2f}/A, n=3:")
        print(f"  max|err| = {np.abs(err_s).max():.2f} mV")
        print(f"  bulk     = {np.abs(err_s[5:-5]).max():.2f} mV")
        print(f"  bdry 0/-1 = {err_s[0]:+.2f}, {err_s[-1]:+.2f} mV")

    z_atom_q, phi_qg, _ = setup_problem("qatk_grid")
    err_qg = (phi_qg - phi_q) * 1000
    print(f"\nQATK grid EDD reference:")
    print(f"  max|err| = {np.abs(err_qg).max():.2f} mV")
    print(f"  bulk     = {np.abs(err_qg[5:-5]).max():.2f} mV")
    print(f"  bdry 0/-1 = {err_qg[0]:+.2f}, {err_qg[-1]:+.2f} mV")

    # Plot
    order = np.argsort(z_atom)
    z_s = z_atom[order]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(z_s, err_g[order], "C1.-", lw=1, ms=3, label="Gaussian")
    for zeta, (phi_s, err_s) in results_slater.items():
        ax.plot(z_s, err_s[order], lw=1, alpha=0.7,
                label=f"Slater zeta={zeta:.2f}/A, max={np.abs(err_s).max():.1f} mV")
    ax.plot(z_s, err_qg[order], "k.-", lw=1.5, ms=4,
            label=f"QATK grid (best, max={np.abs(err_qg).max():.1f} mV)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("z (A)")
    ax.set_ylabel("phi error (mV)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    ax.set_title("FEM Poisson source: Gaussian vs Slater vs QATK grid EDD")
    fig.tight_layout()
    out = OUT_DIR / "slater_vs_gaussian.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"\nPlot -> {out}")


if __name__ == "__main__":
    main()
