"""Quick sign-fix: feed Berkeley's FEM Poisson the SAME source QATK uses.

QATK's Poisson source = alpha_doping_NdNa(z) + ElectronDifferenceDensity(x,y,z)

In Berkeley's FEM equation:
  -div(eps_r grad phi) = alpha * (rho_fixed_fn - n_fn + p_fn + J_fn*phi)

We use rho_fixed_fn = (NdNa_grid - EDD_grid)_normalized, with
  - NdNa_grid: a smooth z-profile (step function with the 2e19 cm^-3 levels)
    evaluated directly at each FEM cell center  (NO per-atom Gaussian smearing)
  - EDD_grid:  QATK's converged ElectronDifferenceDensity tri-linearly
    interpolated at each FEM cell center

n_fn = p_fn = J_fn = 0.

Sign reasoning:
  - Berkeley's bulk-LCN convention: rho_total = NdNa - (n - 4 - NdNa) = NdNa
    (in bulk, electrons exactly compensate the doping). So bulk rho = NdNa,
    positive in n-region. ✓
  - For Poisson  -div(eps grad phi) = rho/eps0  (SI)  with electron charge
    convention "rho = -e*(electrons - reference)", positive rho yields
    positive phi.  In QATK n-region we have higher phi → positive rho.
    NdNa_alpha is +ve in n-region (donors, ionized to +1) ✓
    EDD has the small depletion correction: in n-bulk EDD≈0 (compensated),
    only nonzero near junction or boundaries.
  - The MINUS sign on EDD comes from electrons contributing -e: when EDD
    > 0 (extra electrons), source decreases. So:
       rho_total = NdNa - EDD.

If sign is correct, max|phi_Berk - phi_QATK| should be << 26 mV.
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
    print("Berkeley FEM with QATK source (NdNa_grid - EDD_grid)")
    print("=" * 78)

    data = load_pn_junction_data(DATA_DIR)
    device = atomistic_device_from_tb_data(data)
    phi_qatk_atom_V = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    phi_qatk_grid_V = np.load(DATA_DIR / "phi_qatk_grid_V.npy")
    Vbi = float(phi_qatk_atom_V[-8:].mean() - phi_qatk_atom_V[:8].mean())
    rho_qatk_grid = np.load(DATA_DIR / "rho_qatk_grid_eA3.npy")  # e/A^3
    qx = np.load(DATA_DIR / "phi_qatk_axis_x_A.npy")
    qy = np.load(DATA_DIR / "phi_qatk_axis_y_A.npy")
    qz = np.load(DATA_DIR / "phi_qatk_axis_z_A.npy")

    # Doping profile (alpha doping) -- smooth step function
    slab_p = data.metadata["doping_slabs_angstrom"]["p_type"]    # [z_p_start, z_p_end]
    slab_n = data.metadata["doping_slabs_angstrom"]["n_type"]
    p_per_atom = float(data.metadata["doping_compensation_per_atom"]["p_type"])
    n_per_atom = float(data.metadata["doping_compensation_per_atom"]["n_type"])
    atom_volume_A3 = float(data.metadata["atom_volume_angstrom3"])
    NdNa_p_volumetric = p_per_atom / atom_volume_A3      # e/A^3
    NdNa_n_volumetric = n_per_atom / atom_volume_A3
    print(f"  Si atom_volume = {atom_volume_A3:.3f} A^3/atom")
    print(f"  alpha doping per atom: p={p_per_atom:.4e}, n={n_per_atom:.4e}")
    print(f"  alpha doping volumetric: p={NdNa_p_volumetric:.4e}, "
          f"n={NdNa_n_volumetric:.4e} e/A^3")

    def NdNa_z(z_array):
        """NdNa(z) in e/A^3, smooth step at midpoint of slabs."""
        z_arr = np.asarray(z_array, dtype=float)
        out = np.zeros_like(z_arr)
        in_p = (z_arr >= slab_p[0]) & (z_arr < slab_p[1])
        in_n = (z_arr >= slab_n[0]) & (z_arr < slab_n[1])
        out[in_p] = NdNa_p_volumetric
        out[in_n] = NdNa_n_volumetric
        return out

    # Build a Berkeley FEM mesh that COINCIDES with QATK's grid extent
    # (no extra cell pad). Use exactly QATK's 11x11x381 z-extent so the
    # Dirichlet BC at z=0 / z=L falls at the same z as QATK's BC.
    Lx_qatk = float(qx[-1] - qx[0])
    Ly_qatk = float(qy[-1] - qy[0])
    Lz_qatk = float(qz[-1] - qz[0])
    extent = np.array([Lx_qatk, Ly_qatk, Lz_qatk])
    mesh_res = (10, 10, 380)        # match QATK's z-resolution
    print(f"  Berkeley mesh extent: {tuple(round(v, 3) for v in extent)} A")

    fem_mesh = build_device_box_spaces(extent, mesh_res)
    domain = fem_mesh.domain
    Vspace = fem_mesh.V
    Qspace = fem_mesh.Q

    # Atom coords for sampling phi (shift to mesh centre)
    coords_dev = device.coords_mesh.copy()
    shift_x = (Lx_qatk - 1.92) / 2.0
    shift_y = (Ly_qatk - 1.92) / 2.0
    coords_dev[:, 0] += shift_x
    coords_dev[:, 1] += shift_y
    n_orbitals = device.n_orbitals
    opa = n_orbitals // device.n_atoms

    translator = AtomFEMTranslator(
        coords_dev, domain, n_orbitals,
        orbs_per_atom=opa,
        physical_atom_volume_m3=atom_volume_A3 * 1e-30,
        verbose=False)

    poisson = PoissonFE3D(domain, Vspace, Qspace, translator,
                          eps_face=1e-6, anderson_depth=1, contact_axis=2)
    alpha = alpha_from_density_scale(
        length_unit_m=1.0e-10, density_scale_m3=1.0e24)
    BC_L = 0.0
    BC_R = Vbi / V0
    poisson.make_problem(alpha, EPS_R, BC_L, BC_R, prefix="qsrc_")

    # Sample NdNa and EDD at FEM cell centres
    cell_mids = translator.cell_mids
    z_cells = cell_mids[:, 2]

    # 1. NdNa on cells (smooth function of z only).
    NdNa_cells = NdNa_z(z_cells)         # e/A^3

    # 2. EDD interpolated from QATK grid -- handle xy by simple periodic wrap.
    edd_interp = RegularGridInterpolator(
        (qx, qy, qz), rho_qatk_grid,
        method='linear', bounds_error=False, fill_value=0.0)
    x_q = np.mod(cell_mids[:, 0] - shift_x, qx[-1] - qx[0])
    y_q = np.mod(cell_mids[:, 1] - shift_y, qy[-1] - qy[0])
    z_q = np.clip(cell_mids[:, 2], qz[0], qz[-1])
    EDD_cells = edd_interp(np.column_stack([x_q, y_q, z_q]))   # e/A^3

    # 3. Combined source.  Sign convention: rho = NdNa - EDD.
    rho_total_eA3 = NdNa_cells - EDD_cells

    # 4. Convert to Berkeley FEM normalized units.
    # Berkeley's FEM equation:  -div(eps grad phi)/V0/length^2 =
    #   alpha * (rho_fixed_fn - n_fn + p_fn + J*phi)
    # where alpha = e / (eps0 * V0 * length^2 * density_scale)
    # and rho_fixed_fn is "stored value = volumetric_density_in_m^-3 / density_scale_m3".
    # 1 e/A^3 = 1e30 e/m^3.  density_scale_m3 = 1e24 m^-3.
    # So stored = 1e30 / 1e24 = 1e6 per (e/A^3).
    rho_total_normalized = rho_total_eA3 * 1.0e6        # in stored units

    n_zero = np.zeros_like(rho_total_normalized)
    poisson.set_density_inputs(
        n_cells=n_zero, p_cells=n_zero, J_cells=n_zero,
        rho_fixed_cells=rho_total_normalized)
    poisson.phi.x.array[:] = 0.0
    poisson.enforce_dirichlet_values()
    poisson.reset_anderson()
    poisson.anderson_step(1.0, max_step=None)

    phi_atom_V = poisson.get_phi_atom() * V0
    z_atom_orig = device.coords_mesh[:, 2] + device.origin[2]
    z_sort = np.argsort(z_atom_orig)
    z_atom_sorted = z_atom_orig[z_sort]
    err_V = phi_atom_V[z_sort] - phi_qatk_atom_V[z_sort]
    print(f"\n  Result with rho = NdNa(z) - EDD(x,y,z):")
    print(f"    max|phi_err| = {np.abs(err_V).max()*1000:.3f} mV")
    print(f"    bulk |err| max (atoms 2..-2) = "
          f"{np.abs(err_V[2:-2]).max()*1000:.3f} mV")
    print(f"    boundary atom 0 / -1 err: "
          f"{err_V[0]*1000:+.3f}, {err_V[-1]*1000:+.3f} mV")

    # Compare also with NdNa-only source (no EDD) to isolate the EDD contribution.
    rho_NdNa_only = NdNa_cells * 1.0e6
    poisson.set_density_inputs(
        n_cells=n_zero, p_cells=n_zero, J_cells=n_zero,
        rho_fixed_cells=rho_NdNa_only)
    poisson.phi.x.array[:] = 0.0
    poisson.enforce_dirichlet_values()
    poisson.reset_anderson()
    poisson.anderson_step(1.0, max_step=None)
    phi_atom_V_no_EDD = poisson.get_phi_atom() * V0
    err_no_EDD = phi_atom_V_no_EDD[z_sort] - phi_qatk_atom_V[z_sort]
    print(f"\n  Result with rho = NdNa(z) only (no EDD):")
    print(f"    max|phi_err| = {np.abs(err_no_EDD).max()*1000:.3f} mV")
    print(f"    bulk |err| max (atoms 2..-2) = "
          f"{np.abs(err_no_EDD[2:-2]).max()*1000:.3f} mV")

    # Try eps_r sweep (12.0 is QATK's typical Si dielectric)
    sweep_eps_r = []
    for eps_r in (10.5, 11.0, 11.7, 12.0, 12.5):
        fem_mesh2 = build_device_box_spaces(extent, mesh_res)
        translator2 = AtomFEMTranslator(
            coords_dev, fem_mesh2.domain, n_orbitals,
            orbs_per_atom=opa,
            physical_atom_volume_m3=atom_volume_A3 * 1e-30,
            verbose=False)
        poisson2 = PoissonFE3D(
            fem_mesh2.domain, fem_mesh2.V, fem_mesh2.Q, translator2,
            eps_face=1e-6, anderson_depth=1, contact_axis=2)
        poisson2.make_problem(alpha, eps_r, BC_L, BC_R, prefix=f"eps_{eps_r:.1f}_")
        cell_mids2 = translator2.cell_mids
        NdNa_c2 = NdNa_z(cell_mids2[:, 2])
        x_q2 = np.mod(cell_mids2[:, 0] - shift_x, qx[-1] - qx[0])
        y_q2 = np.mod(cell_mids2[:, 1] - shift_y, qy[-1] - qy[0])
        z_q2 = np.clip(cell_mids2[:, 2], qz[0], qz[-1])
        EDD_c2 = edd_interp(np.column_stack([x_q2, y_q2, z_q2]))
        rho_c2 = (NdNa_c2 - EDD_c2) * 1e6
        n_z2 = np.zeros_like(rho_c2)
        poisson2.set_density_inputs(n_z2, n_z2, n_z2, rho_c2)
        poisson2.phi.x.array[:] = 0.0
        poisson2.enforce_dirichlet_values()
        poisson2.reset_anderson()
        poisson2.anderson_step(1.0, max_step=None)
        phi_e = poisson2.get_phi_atom() * V0
        err_e = phi_e[z_sort] - phi_qatk_atom_V[z_sort]
        sweep_eps_r.append((eps_r, err_e))
        print(f"  eps_r={eps_r:>5.2f}: max|err| = {np.abs(err_e).max()*1000:.3f} mV")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(z_atom_sorted, phi_qatk_atom_V[z_sort], 'k.-', ms=4, lw=2,
                 label='QATK reference')
    axes[0].plot(z_atom_sorted, phi_atom_V[z_sort], 'b.--', ms=3, lw=1,
                 label=r'Berk FEM $\rho=$ NdNa(z) $-$ EDD(x,y,z)')
    axes[0].plot(z_atom_sorted, phi_atom_V_no_EDD[z_sort], 'g:', lw=1,
                 label=r'Berk FEM $\rho=$ NdNa(z) only')
    axes[0].set_xlabel('z (Å)')
    axes[0].set_ylabel(r'$\phi$ (V)')
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[0].set_title("phi(z): direct QATK source vs Berkeley")

    axes[1].plot(z_atom_sorted, err_V * 1000, 'b.-', ms=4, lw=1,
                 label=f'NdNa-EDD: max {np.abs(err_V).max()*1000:.2f} mV')
    axes[1].plot(z_atom_sorted, err_no_EDD * 1000, 'g.-', ms=3, lw=1,
                 label=f'NdNa only: max {np.abs(err_no_EDD).max()*1000:.2f} mV')
    axes[1].axhline(0, color='k', ls=':', alpha=0.5)
    axes[1].set_xlabel('z (Å)')
    axes[1].set_ylabel(r'$\phi_{\rm Berk} - \phi_{\rm QATK}$ (mV)')
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    axes[1].set_title("Residual phi error (compare to 26 mV with Mulliken-Gaussian)")

    fig.tight_layout()
    out_png = OUT_DIR / "probe_fem_qatk_source.png"
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"\n  Plot -> {out_png}")


if __name__ == "__main__":
    main()
