"""Decisive FEM source test: feed QATK's actual converged 3D charge
density (ElectronDifferenceDensity) directly to Berkeley's FEM Poisson.

If Berkeley FEM(qatk_rho_grid) -> phi_berk that matches QATK's phi within
the FEM discretization error (~few mV), the 26 mV bulk error from
probe_fem_smear_sigma.py is entirely in the per-atom Mulliken-Gaussian
source representation (Berkeley's atom_to_fem_density), NOT in the FEM
solver itself.

That tells us:
  - Replace the Mulliken-Gaussian source with QATK-style continuous
    density (built from per-orbital populations using the basis-set
    spatial profile) to get QATK-equivalent results.
  - Keep the 3D FEM solver -- it works fine.

Approach:
  1. Build the same Berkeley FEM mesh (matched to QATK transverse extent
     3.84x3.84 A and 11x11x381 grid).
  2. Set up the Poisson equation but with rho_fixed_fn directly = QATK's
     rho_grid (interpolated to DG0 cells).  Set n=p=J=0.
  3. Solve once.
  4. Compare resulting phi_atom to phi_qatk_atom.

Expected: max|err| << 26 mV, confirming the source representation is
the culprit.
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
from atomistic_device import atomistic_device_from_tb_data
from fem_mesh import build_device_box_spaces
from negf_functions import V0
from poisson_si import PoissonFE3D, alpha_from_density_scale
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR = ROOT / "tests" / "diagnostics"
EPS_R = 11.7


def main():
    print("=" * 78)
    print("FEM Poisson with QATK's actual rho_grid as source")
    print("=" * 78)

    data = load_pn_junction_data(DATA_DIR)
    device = atomistic_device_from_tb_data(data)
    phi_qatk_atom_V = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    Vbi = float(phi_qatk_atom_V[-8:].mean() - phi_qatk_atom_V[:8].mean())
    print(f"  Vbi = {Vbi:.4f} V")

    rho_qatk_grid = np.load(DATA_DIR / "rho_qatk_grid_eA3.npy")
    qx = np.load(DATA_DIR / "phi_qatk_axis_x_A.npy")
    qy = np.load(DATA_DIR / "phi_qatk_axis_y_A.npy")
    qz = np.load(DATA_DIR / "phi_qatk_axis_z_A.npy")
    print(f"  QATK rho grid: shape {rho_qatk_grid.shape}, "
          f"range [{rho_qatk_grid.min():+.3e}, "
          f"{rho_qatk_grid.max():+.3e}] e/A^3")
    print(f"  z-axis range: [{qz[0]:.3f}, {qz[-1]:.3f}] A")

    # Build a Berkeley FEM mesh matching QATK's transverse extent.
    # The atomic coordinates remain at the original 1.92x1.92 positions;
    # we just enlarge the mesh and feed the rho directly.
    Lx = float(qx[-1] - qx[0]) + (qx[1] - qx[0])    # add one cell
    Ly = float(qy[-1] - qy[0]) + (qy[1] - qy[0])
    Lz = float(qz[-1] - qz[0]) + (qz[1] - qz[0])
    extent = np.array([Lx, Ly, Lz])
    mesh_res = (10, 10, 250)        # FEM tetrahedra; fewer than QATK's grid
    print(f"  Berkeley mesh extent: {tuple(round(v, 3) for v in extent)} A")
    print(f"  Berkeley mesh res:    {mesh_res}")

    fem_mesh = build_device_box_spaces(extent, mesh_res)
    domain = fem_mesh.domain
    Vspace = fem_mesh.V
    Qspace = fem_mesh.Q

    # Atom coordinates as before (only used for fem_to_atom point sampling)
    coords_dev = device.coords_mesh.copy()
    # Shift atomic coords into the centre of the larger transverse box so
    # they live inside the mesh
    shift_x = (Lx - 1.92) / 2.0
    shift_y = (Ly - 1.92) / 2.0
    coords_dev[:, 0] += shift_x
    coords_dev[:, 1] += shift_y
    print(f"  shifted atomic coords by ({shift_x:.3f}, {shift_y:.3f}) A "
          f"to centre them in the mesh")

    n_orbitals = device.n_orbitals
    opa = n_orbitals // device.n_atoms

    translator = AtomFEMTranslator(
        coords_dev, domain, n_orbitals,
        orbs_per_atom=opa,
        physical_atom_volume_m3=float(data.metadata["atom_volume_angstrom3"])*1e-30,
        verbose=False)

    poisson = PoissonFE3D(domain, Vspace, Qspace, translator,
                          eps_face=1e-6, anderson_depth=1, contact_axis=2)
    alpha = alpha_from_density_scale(
        length_unit_m=1.0e-10, density_scale_m3=1.0e24)
    BC_L = 0.0
    BC_R = Vbi / V0
    poisson.make_problem(alpha, EPS_R, BC_L, BC_R, prefix="qrho_")

    # Build interpolator from QATK rho grid -> Berkeley DG0 cell mids.
    # QATK rho is e/A^3.  DG0 stores normalized volumetric density (units of
    # density_scale_m3 = 1e24 m^-3 = 1e6 cm^-3 = 1e-30 e/cm^3 = 1e-30/1e24 = 1e-54?).
    # Actually density_scale_m3 means: "stored value = physical_value (in 1/m^3) /
    # density_scale_m3". So stored = (e/m^3) / 1e24.  e/A^3 = 1e30 e/m^3.
    # Therefore stored = 1e30 / 1e24 = 1e6 per (e/A^3).
    # But our convention stores SIGNED charge density.  The Poisson source
    # term is alpha * rho_fixed_fn (with alpha = e / (eps_0 * V0 * length^2 *
    # density_scale)).  Sign handling: rho_fixed_fn = rho_FROM_DOPING_ETC,
    # the "n_fn - p_fn" is electronic.  When using rho_qatk_grid, we pass
    # the entire effective source via rho_fixed_fn and zero out n,p,J.
    nx, ny, nz = rho_qatk_grid.shape
    qx_full = qx.copy()
    qy_full = qy.copy()
    qz_full = qz.copy()
    # Extend grid by one cell on the high side (periodic in xy, repeat last in z).
    interp = RegularGridInterpolator(
        (qx_full, qy_full, qz_full), rho_qatk_grid,
        method='linear', bounds_error=False, fill_value=0.0)
    cell_mids = translator.cell_mids
    # Map Berkeley cell mids to QATK grid coordinates.  The transverse
    # is 3.84A, periodic in QATK; we wrap.
    x_w = np.mod(cell_mids[:, 0] - shift_x + 1.92 / 2 - Lx / 2 + qx[-1] / 2,
                 qx[-1] - qx[0]) + qx[0]
    y_w = np.mod(cell_mids[:, 1] - shift_y + 1.92 / 2 - Ly / 2 + qy[-1] / 2,
                 qy[-1] - qy[0]) + qy[0]
    # Simpler: just shift back to original 1.92 cell, then fold periodically
    # NO -- to keep this tractable, use simple periodic wrap on the qx range
    x_q = np.mod(cell_mids[:, 0] - shift_x, qx[-1] - qx[0])
    y_q = np.mod(cell_mids[:, 1] - shift_y, qy[-1] - qy[0])
    z_q = np.clip(cell_mids[:, 2], qz[0], qz[-1])
    pts = np.column_stack([x_q, y_q, z_q])
    rho_cells_eA3 = interp(pts)             # e/A^3
    rho_cells_m3 = rho_cells_eA3 * 1.0e30   # e/m^3
    rho_cells_normalized = rho_cells_m3 / 1.0e24
    # Berkeley source convention: rho_fixed_fn enters with positive sign.
    # The FEM equation L = alpha*(rho_fixed - n + p) means:
    # rho_fixed_fn represents the total effective volumetric source (positive).
    # QATK's rho is electron-difference: positive = excess electrons.
    # Poisson equation -div(eps grad phi) = -e * (electrons - ions).
    # Sign convention: see Berkeley's Mulliken path which has
    # n_input = n_atom - n_neutral (positive when extra electrons), then
    # rho_fixed_fn = NdNa, and the "- n_fn" contributes -e * extra_electrons.
    # So to match: rho_fixed_fn_total = NdNa - rho_qatk_diff.
    # But for the QATK-rho-only test, we can just put -rho_qatk in rho_fixed_fn
    # to mimic the same sign handling.
    n_zero = np.zeros_like(rho_cells_normalized)
    poisson.set_density_inputs(
        n_cells=n_zero, p_cells=n_zero, J_cells=n_zero,
        rho_fixed_cells=-rho_cells_normalized)
    poisson.phi.x.array[:] = 0.0
    poisson.enforce_dirichlet_values()
    poisson.reset_anderson()
    poisson.anderson_step(1.0, max_step=None)

    phi_atom_V = poisson.get_phi_atom() * V0
    z_atom_orig = device.coords_mesh[:, 2] + device.origin[2]
    z_sort = np.argsort(z_atom_orig)
    z_atom_sorted = z_atom_orig[z_sort]
    phi_atom_sorted = phi_atom_V[z_sort]
    err = phi_atom_sorted - phi_qatk_atom_V[z_sort]
    print(f"\n  max|phi_Berk(QATK_rho) - phi_QATK| = "
          f"{np.abs(err).max()*1000:.3f} mV")
    print(f"  bulk |err| max (atoms 2..-2):           "
          f"{np.abs(err[2:-2]).max()*1000:.3f} mV")
    print(f"  Boundary atom 0 / -1 err: "
          f"{err[0]*1000:+.3f}, {err[-1]*1000:+.3f} mV")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(z_atom_sorted, phi_qatk_atom_V[z_sort], 'k.-', ms=4, lw=2,
                 label='QATK')
    axes[0].plot(z_atom_sorted, phi_atom_sorted, 'b.--', ms=3, lw=1,
                 label='Berkeley FEM(QATK rho_grid)')
    axes[0].set_xlabel('z (Å)')
    axes[0].set_ylabel(r'$\phi$ (V)')
    axes[0].set_title("phi: Berkeley FEM with QATK's actual rho_grid as source")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(z_atom_sorted, err * 1000, 'r.-', ms=4, lw=1)
    axes[1].axhline(0, color='k', ls=':', alpha=0.5)
    axes[1].set_xlabel('z (Å)')
    axes[1].set_ylabel(r'$\phi_{\rm Berk} - \phi_{\rm QATK}$ (mV)')
    axes[1].set_title(
        f"Residual phi error (max {np.abs(err).max()*1000:.2f} mV)\n"
        f"compare vs Mulliken-Gaussian: 26 mV")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    out_png = OUT_DIR / "probe_fem_with_qatk_rho.png"
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"\n  Plot -> {out_png}")


if __name__ == "__main__":
    main()
