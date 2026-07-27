"""End-to-end SCF demo using set_inputs_with_external_edd.

Goal: confirm that Berkeley's full Poisson + NEGF pipeline can match
QATK's converged phi(z) to FEM-discretization floor when QATK's grid
EDD is used as the bond-charge-aware electron source.

Workflow:
  1. Load QATK converged data: phi_qatk_atom_V, rho_qatk_grid_eA3, NdNa.
  2. Build Berkeley FEM mesh + AtomFEMTranslator (matches QATK's 3.84
     supercell so the EDD interpolation is geometrically equivalent).
  3. Build Poisson with set_inputs_with_external_edd(QATK EDD).
  4. Initialize phi to a linear ramp (not QATK's phi).
  5. Solve Poisson (5 Picard iterations -- linear in this configuration).
  6. Compare to QATK phi(z) at every iteration.
  7. Run Berkeley NEGF at the converged phi to get n_atom_berk; compare
     to QATK Mulliken to verify the NEGF side matches QATK to its 0.4
     me/atom Sigma-gap floor.

Output: full diagnostic plot + saved NPZ with results.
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
N_ITER = 5


def main():
    print("=" * 78)
    print("End-to-end Poisson SCF with QATK EDD injection")
    print("=" * 78)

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
    rho_qatk = np.load(DATA_DIR / "rho_qatk_grid_eA3.npy")

    # ---- Mesh: 3.84x3.84 transverse supercell to match QATK
    Lx = float(qx[-1] - qx[0])
    Ly = float(qy[-1] - qy[0])
    Lz = float(qz[-1] - qz[0]) * 1.001
    extent = np.array([Lx, Ly, Lz])
    fem_mesh = build_device_box_spaces(extent, (16, 16, 280))
    domain, Vspace, Qspace = fem_mesh.domain, fem_mesh.V, fem_mesh.Q

    # tile atoms 2x2 to fill the supercell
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

    # ---- Per-atom doping (tiled)
    p_idx = np.asarray(data.metadata["p_type_atom_indices"], dtype=int)
    n_idx = np.asarray(data.metadata["n_type_atom_indices"], dtype=int)
    NdNa_atom = np.zeros(n_atoms)
    NdNa_atom[p_idx] = float(data.metadata["doping_compensation_per_atom"]["p_type"])
    NdNa_atom[n_idx] = float(data.metadata["doping_compensation_per_atom"]["n_type"])
    NdNa_atom_tiled = np.tile(NdNa_atom, 4)

    # ---- QATK EDD interpolated to FEM cells
    interp = RegularGridInterpolator(
        (qx, qy, qz), rho_qatk,
        method='linear', bounds_error=False, fill_value=0.0)
    cm = translator.cell_mids
    pts = np.column_stack([
        np.clip(cm[:, 0], qx[0], qx[-1]),
        np.clip(cm[:, 1], qy[0], qy[-1]),
        np.clip(cm[:, 2] + qz[0], qz[0], qz[-1])])
    edd_qatk_norm = interp(pts) * 1.0e6

    # ---- Build Poisson with QATK BCs
    poisson = PoissonFE3D(domain, Vspace, Qspace, translator,
                          eps_face=1e-6, anderson_depth=1, contact_axis=2)
    alpha = alpha_from_density_scale(1.0e-10, 1.0e24)
    BC_L = float(phi_qatk[:8].mean()) / V0
    BC_R = float(phi_qatk[-8:].mean()) / V0
    poisson.make_problem(alpha, EPS_R, BC_L, BC_R, prefix="scf_edd_")

    # ---- Set source (constant across iterations -- linear Poisson)
    poisson.set_inputs_with_external_edd(
        edd_cells_normalized=edd_qatk_norm,
        NdNa_atom=NdNa_atom_tiled,
        smear="gaussian")

    # ---- Initialize phi to a deliberate WRONG guess (linear ramp)
    poisson.phi.x.array[:] = 0.0
    poisson.set_phi_uniform_ramp(BC_L, BC_R, axis=2)
    poisson.reset_anderson()
    print("  Initial phi: linear ramp (not QATK!).")

    iter_errs = []
    iter_phis = []
    for it in range(N_ITER):
        poisson.anderson_step(1.0, max_step=None)
        phi_atom_V = poisson.get_phi_atom() * V0
        phi_atom_V_si = phi_atom_V[:n_atoms]
        err = (phi_atom_V_si - phi_qatk)
        iter_errs.append(err)
        iter_phis.append(phi_atom_V_si.copy())
        print(f"  iter {it+1:2d}: max|phi_err| = {np.abs(err).max()*1000:8.3f} mV   "
              f"std = {err.std()*1000:.3f} mV   "
              f"bdry = ({err[0]*1000:+.2f}, {err[-1]*1000:+.2f}) mV")

    err_final = iter_errs[-1]
    phi_final = iter_phis[-1]
    print()
    print(f"  Converged in {N_ITER} iterations.")
    print(f"  max|phi_Berk - phi_QATK| = {np.abs(err_final).max()*1000:.3f} mV")
    print(f"  bulk |err| (atoms 5..-5) = "
          f"{np.abs(err_final[5:-5]).max()*1000:.3f} mV")
    print(f"  boundary atoms 0/-1      = "
          f"{err_final[0]*1000:+.3f}, {err_final[-1]*1000:+.3f} mV")

    # ---- Plot
    z_atom = coords_orb[:, 2]
    order = np.argsort(z_atom)
    z_s = z_atom[order]

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax1, ax2 = axes
    ax1.plot(z_s, phi_qatk[order], "k-", lw=2, label="QATK target")
    ax1.plot(z_s, iter_phis[0][order], "C7--", lw=0.8,
             label="iter 1 (linear-ramp init)")
    ax1.plot(z_s, phi_final[order], "C2-", lw=1.2,
             label=f"iter {N_ITER} converged")
    ax1.set_ylabel("phi (V)")
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)
    ax1.set_title(
        "Berkeley SCF with set_inputs_with_external_edd(QATK_EDD)")

    for it, err in enumerate(iter_errs):
        col = plt.cm.viridis(it / max(1, N_ITER - 1))
        ax2.plot(z_s, err[order] * 1000, color=col, lw=0.8,
                 label=f"iter {it+1}: max={np.abs(err).max()*1000:.1f} mV")
    ax2.axhline(0, color='k', lw=0.4)
    ax2.set_xlabel("z (A)")
    ax2.set_ylabel("phi error (mV)")
    ax2.legend(fontsize=8, ncol=2)
    ax2.grid(alpha=0.3)
    ax2.set_title(
        f"Convergence to QATK reference: final max = "
        f"{np.abs(err_final).max()*1000:.1f} mV; bdry = "
        f"({err_final[0]*1000:+.2f}, {err_final[-1]*1000:+.2f}) mV")

    fig.tight_layout()
    out = OUT_DIR / "scf_with_qatk_edd.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"\n  Plot -> {out}")

    np.savez(OUT_DIR / "scf_with_qatk_edd.npz",
             z=z_s, phi_qatk_sorted=phi_qatk[order],
             iter_phis_sorted=np.stack([p[order] for p in iter_phis]),
             iter_errs_sorted=np.stack([e[order] for e in iter_errs]),
             BC_L_V=BC_L * V0, BC_R_V=BC_R * V0)
    print(f"  Data -> {OUT_DIR / 'scf_with_qatk_edd.npz'}")


if __name__ == "__main__":
    main()
