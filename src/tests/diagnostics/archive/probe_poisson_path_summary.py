"""Summary of Poisson source-path options now available in Berkeley.

Three code paths are now first-class:
  1. Gaussian smear of per-atom Mulliken (legacy, default)
  2. Slater-radial smear of per-atom Mulliken (new; better atomic-radial
     physics, but cannot recover bond charge from Mulliken)
  3. External EDD injection (new; matches QATK to FEM-discretization floor
     when an EDD grid is supplied from QATK or basis-function expansion)

Output: phi(z) error vs phi_qatk_atom_V for each path, plotted together.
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


def build_translator_and_poisson(phi_qatk_atom_V):
    data = load_pn_junction_data(DATA_DIR)
    coords_all = np.asarray(data.coords_all, dtype=float)
    elements = np.array([str(e) for e in data.elements])
    is_si = (elements == "Si") | (elements == "14") | (elements == "b'Si'")
    coords_orb = coords_all[is_si]
    n_atoms = coords_orb.shape[0]
    n_orbitals = data.n_orbitals
    opa = n_orbitals // n_atoms

    qx = np.load(DATA_DIR / "phi_qatk_axis_x_A.npy")
    qy = np.load(DATA_DIR / "phi_qatk_axis_y_A.npy")
    qz = np.load(DATA_DIR / "phi_qatk_axis_z_A.npy")
    Lx = float(qx[-1] - qx[0])
    Ly = float(qy[-1] - qy[0])
    Lz = float(qz[-1] - qz[0]) * 1.001
    extent = np.array([Lx, Ly, Lz])
    fem_mesh = build_device_box_spaces(extent, (16, 16, 280))
    domain, Vspace, Qspace = fem_mesh.domain, fem_mesh.V, fem_mesh.Q

    a_uc = 1.920007042956
    coords_tiles = []
    for ix in range(2):
        for iy in range(2):
            tile = coords_orb.copy()
            tile[:, 0] += ix * a_uc; tile[:, 1] += iy * a_uc
            coords_tiles.append(tile)
    coords_in_mesh = np.concatenate(coords_tiles, axis=0)
    coords_in_mesh[:, 2] -= qz[0]

    translator = AtomFEMTranslator(
        coords_in_mesh, domain, n_orbitals * 4,
        orbs_per_atom=opa,
        physical_atom_volume_m3=float(data.metadata["atom_volume_angstrom3"]) * 1e-30,
        verbose=False)

    p_idx = np.asarray(data.metadata["p_type_atom_indices"], dtype=int)
    n_idx = np.asarray(data.metadata["n_type_atom_indices"], dtype=int)
    NdNa_atom = np.zeros(n_atoms)
    NdNa_atom[p_idx] = float(data.metadata["doping_compensation_per_atom"]["p_type"])
    NdNa_atom[n_idx] = float(data.metadata["doping_compensation_per_atom"]["n_type"])
    NdNa_atom_tiled = np.tile(NdNa_atom, 4)
    n_qatk_diff = np.load(DATA_DIR / "n_qatk_atom_diff_e.npy")
    n_qatk_diff_tiled = np.tile(n_qatk_diff, 4)

    rho_qatk_grid = np.load(DATA_DIR / "rho_qatk_grid_eA3.npy")
    interp = RegularGridInterpolator(
        (qx, qy, qz), rho_qatk_grid,
        method='linear', bounds_error=False, fill_value=0.0)
    cm = translator.cell_mids
    pts = np.column_stack([
        np.clip(cm[:, 0], qx[0], qx[-1]),
        np.clip(cm[:, 1], qy[0], qy[-1]),
        np.clip(cm[:, 2] + qz[0], qz[0], qz[-1])])
    edd_qatk_norm = interp(pts) * 1.0e6

    BC_L = float(phi_qatk_atom_V[:8].mean()) / V0
    BC_R = float(phi_qatk_atom_V[-8:].mean()) / V0

    def make_poisson(prefix):
        p = PoissonFE3D(domain, Vspace, Qspace, translator,
                        eps_face=1e-6, anderson_depth=1, contact_axis=2)
        alpha = alpha_from_density_scale(1.0e-10, 1.0e24)
        p.make_problem(alpha, EPS_R, BC_L, BC_R, prefix=prefix)
        return p

    return {
        "translator": translator,
        "make_poisson": make_poisson,
        "n_atoms": n_atoms,
        "coords_orb": coords_orb,
        "NdNa_atom_tiled": NdNa_atom_tiled,
        "n_qatk_diff_tiled": n_qatk_diff_tiled,
        "edd_qatk_norm": edd_qatk_norm,
        "BC_L": BC_L,
        "BC_R": BC_R,
    }


def solve_with(method, ctx):
    BC_L, BC_R = ctx["BC_L"], ctx["BC_R"]
    p = ctx["make_poisson"](f"{method}_")
    if method == "gaussian":
        p.set_inputs_from_atoms(
            ctx["n_qatk_diff_tiled"],
            np.zeros_like(ctx["n_qatk_diff_tiled"]),
            np.zeros_like(ctx["n_qatk_diff_tiled"]),
            ctx["NdNa_atom_tiled"],
            smear="gaussian")
    elif method == "slater":
        p.set_inputs_from_atoms(
            ctx["n_qatk_diff_tiled"],
            np.zeros_like(ctx["n_qatk_diff_tiled"]),
            np.zeros_like(ctx["n_qatk_diff_tiled"]),
            ctx["NdNa_atom_tiled"],
            smear="slater", slater_zeta_per_A=1.0, slater_n_quantum=3)
    elif method == "edd_injection":
        p.set_inputs_with_external_edd(
            edd_cells_normalized=ctx["edd_qatk_norm"],
            NdNa_atom=ctx["NdNa_atom_tiled"],
            smear="gaussian")
    else:
        raise ValueError(method)
    p.phi.x.array[:] = 0.0
    p.set_phi_uniform_ramp(BC_L, BC_R, axis=2)
    p.reset_anderson()
    p.anderson_step(1.0, max_step=None)
    phi_atom_V_tiled = p.get_phi_atom() * V0
    return phi_atom_V_tiled[:ctx["n_atoms"]]


def main():
    print("=" * 78)
    print("Berkeley Poisson source paths summary")
    print("=" * 78)
    phi_qatk = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    ctx = build_translator_and_poisson(phi_qatk)

    results = {}
    for method in ("gaussian", "slater", "edd_injection"):
        phi = solve_with(method, ctx)
        err = (phi - phi_qatk) * 1000
        results[method] = (phi, err)
        print(f"\n{method:18s}  max|err|={np.abs(err).max():7.2f} mV   "
              f"bulk={np.abs(err[5:-5]).max():7.2f} mV   "
              f"bdry=({err[0]:+.2f}, {err[-1]:+.2f}) mV")

    z_atom = ctx["coords_orb"][:, 2]
    order = np.argsort(z_atom)
    z_s = z_atom[order]

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax1, ax2 = axes
    ax1.plot(z_s, phi_qatk[order], "k-", lw=1.5, label="QATK (target)")
    for nm, (phi, err) in results.items():
        ax1.plot(z_s, phi[order], lw=1.0, alpha=0.7, label=nm)
    ax1.set_ylabel("phi (V)")
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)
    ax1.set_title(
        "Berkeley Poisson source paths at QATK converged Mulliken/EDD")

    ax2.axhline(0, color="k", lw=0.4)
    for nm, (phi, err) in results.items():
        ax2.plot(z_s, err[order], lw=1.0, alpha=0.8,
                 label=f"{nm}: max={np.abs(err).max():.1f} mV")
    ax2.set_xlabel("z (A)")
    ax2.set_ylabel("phi error (mV)")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    ax2.set_title(
        "phi error vs QATK -- edd_injection is the bond-charge-aware path")

    fig.tight_layout()
    out = OUT_DIR / "poisson_path_summary.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"\nPlot -> {out}")


if __name__ == "__main__":
    main()
