"""Decisive FEM-source test: feed QATK's grid EDD + true doping into Berkeley FEM.

Setup matches the production SCF (poisson_si.PoissonFE3D, atom_to_fem_density
for NdNa, identical mesh/contact-axis), but the electron source `n_fn` is
not built from per-atom Mulliken-Gaussian smear -- it is the QATK
ElectronDifferenceDensity (EDD) interpolated from the QATK grid onto the
Berkeley DG0 cells.

If the resulting phi(z) matches phi_qatk_atom_V to ~mV (FEM discretization
floor), then:
  - the FEM solver itself is fine
  - the per-atom Mulliken -> Gaussian smear translator is the SOLE source
    of the boundary-spike + 26 mV bulk error

That gives a clean, definitive demonstration that the proper fix is to
replace the smear with a basis-function spatial expansion of the density
matrix (rho(r) = sum_ij P_ij phi_i(r) phi_j(r) - rho_neutral(r)).

Inputs (all already on disk in DFT_data/TB_pn_junction_2e19/):
    rho_qatk_grid_eA3.npy : 3D EDD on (qx, qy, qz) [shape (11,11,381)]
    phi_qatk_atom_V.npy   : QATK potential at each Si atom (target)
    central_coords_angstrom.npy : Si atomic positions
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

# Doping: QATK metadata says +/- 4.00390e-4 e/atom for n/p atoms (52 each)
N_ATOMS_HALF = 52


def main():
    print("=" * 78)
    print("FEM Poisson with QATK EDD (grid) as electron source + true doping")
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
    rho_qatk = np.load(DATA_DIR / "rho_qatk_grid_eA3.npy")     # e/A^3
    qx = np.load(DATA_DIR / "phi_qatk_axis_x_A.npy")
    qy = np.load(DATA_DIR / "phi_qatk_axis_y_A.npy")
    qz = np.load(DATA_DIR / "phi_qatk_axis_z_A.npy")
    Vbi = float(phi_qatk[-8:].mean() - phi_qatk[:8].mean())

    print(f"  n_atoms = {n_atoms}, n_orb = {n_orbitals} ({opa}/atom)")
    print(f"  QATK rho grid: shape {rho_qatk.shape}, "
          f"range [{rho_qatk.min():+.3e}, {rho_qatk.max():+.3e}] e/A^3")
    print(f"  Vbi (QATK) = {Vbi:.4f} V")
    print(f"  z range: atoms [{coords_orb[:,2].min():.2f},"
          f" {coords_orb[:,2].max():.2f}] A; "
          f"qz [{qz[0]:.2f}, {qz[-1]:.2f}] A")

    # ---- Build mesh ----
    # Match QATK's 2x2 transverse supercell (3.84 x 3.84) so the EDD
    # interpolation is done on a geometrically equivalent box. We then
    # tile the atomic positions 2x2 to fill it (so the doping smear
    # also matches the supercell extent).
    Lx = float(qx[-1] - qx[0])
    Ly = float(qy[-1] - qy[0])
    Lz = float(qz[-1] - qz[0]) * 1.001    # tiny pad
    mesh_res = (16, 16, 280)
    extent = np.array([Lx, Ly, Lz])
    print(f"  Mesh extent = {tuple(round(v,3) for v in extent)} A; "
          f"res = {mesh_res}")
    fem_mesh = build_device_box_spaces(extent, mesh_res)
    domain, Vspace, Qspace = fem_mesh.domain, fem_mesh.V, fem_mesh.Q

    # Tile atomic coordinates 2x in x and 2x in y so the doping smear
    # has the right per-volume density when smeared into a box 4x larger.
    a_uc = 1.920007042956
    coords_tiles = []
    for ix in range(2):
        for iy in range(2):
            tile = coords_orb.copy()
            tile[:, 0] += ix * a_uc
            tile[:, 1] += iy * a_uc
            coords_tiles.append(tile)
    coords_in_mesh = np.concatenate(coords_tiles, axis=0)
    coords_in_mesh[:, 2] -= qz[0]    # anchor qz origin at mesh z=0
    n_atoms_tiled = coords_in_mesh.shape[0]
    print(f"  tiled atoms: {n_atoms_tiled} ({coords_in_mesh.shape})")

    n_orbitals_tiled = n_orbitals * 4
    translator = AtomFEMTranslator(
        coords_in_mesh, domain, n_orbitals_tiled,
        orbs_per_atom=opa,
        physical_atom_volume_m3=float(data.metadata["atom_volume_angstrom3"]) * 1e-30,
        verbose=False)
    print(f"  Translator: sigma={translator.sigma:.3f} A, "
          f"atom_norm={translator.atom_density_norm:.3e}, "
          f"vol_corr={translator._volumetric_correction:.4f}")

    # ---- Doping per atom (signed) from metadata ----
    p_idx = np.asarray(data.metadata["p_type_atom_indices"], dtype=int)
    n_idx = np.asarray(data.metadata["n_type_atom_indices"], dtype=int)
    NdNa_atom = np.zeros(n_atoms)
    NdNa_atom[p_idx] = float(data.metadata["doping_compensation_per_atom"]["p_type"])
    NdNa_atom[n_idx] = float(data.metadata["doping_compensation_per_atom"]["n_type"])
    print(f"  NdNa_atom (per atom, single cell): "
          f"p_type={NdNa_atom[p_idx[0]]:+.3e}, "
          f"n_type={NdNa_atom[n_idx[0]]:+.3e}, "
          f"sum={NdNa_atom.sum():+.3e}")
    # Tile NdNa_atom 4x to match the 2x2 supercell tiling of atomic coords.
    NdNa_atom_tiled = np.tile(NdNa_atom, 4)
    print(f"  NdNa_atom_tiled: shape={NdNa_atom_tiled.shape}, "
          f"sum={NdNa_atom_tiled.sum():+.3e}")

    # ---- Setup Poisson with full source ----
    # Use the actual QATK phi values at the extension boundary atoms as
    # Dirichlet BCs so the comparison is apples-to-apples even when
    # QATK's gauge for `ElectrostaticDifferencePotential` differs by an
    # additive constant from BC_L=0/BC_R=Vbi.
    BC_L_V = float(phi_qatk[:8].mean())     # bulk-p side
    BC_R_V = float(phi_qatk[-8:].mean())    # bulk-n side
    print(f"  BC_L={BC_L_V:.4f} V (avg phi over leftmost 8 atoms), "
          f"BC_R={BC_R_V:.4f} V (rightmost 8)")
    poisson = PoissonFE3D(domain, Vspace, Qspace, translator,
                          eps_face=1e-6, anderson_depth=1, contact_axis=2)
    alpha = alpha_from_density_scale(
        length_unit_m=1.0e-10, density_scale_m3=1.0e24)
    BC_L = BC_L_V / V0
    BC_R = BC_R_V / V0
    poisson.make_problem(alpha, EPS_R, BC_L, BC_R, prefix="qedd_")

    # rho_fixed (DG0): per-atom AtomicCompensationCharge smeared by Gaussian
    # via Berkeley's atom_to_fem_density (matches QATK's actual convention).
    rho_fixed_cells = translator.atom_to_fem_density(NdNa_atom_tiled)
    print(f"  rho_fixed_cells: range [{rho_fixed_cells.min():+.3e}, "
          f"{rho_fixed_cells.max():+.3e}] (normalized)")

    # n_fn (DG0): QATK EDD interpolated to cell mids, with proper sign
    interp = RegularGridInterpolator(
        (qx, qy, qz), rho_qatk,
        method='linear', bounds_error=False, fill_value=0.0)
    cell_mids = translator.cell_mids
    # cell_mids are in mesh frame; mesh extent matches QATK grid
    # transverse extent (3.84 x 3.84). Anchor qz origin at mesh z=0.
    x_q = np.clip(cell_mids[:, 0], qx[0], qx[-1])
    y_q = np.clip(cell_mids[:, 1], qy[0], qy[-1])
    z_q = np.clip(cell_mids[:, 2] + qz[0], qz[0], qz[-1])
    pts = np.column_stack([x_q, y_q, z_q])
    edd_cells_eA3 = interp(pts)                        # e/A^3 (signed)
    # Convert e/A^3 to "stored" units of n_fn (density / density_scale_m3):
    # 1 e/A^3 = 1e30 e/m^3 -> stored = 1e30 / 1e24 = 1e6
    edd_cells_norm = edd_cells_eA3 * 1.0e6
    print(f"  edd_cells_norm: range [{edd_cells_norm.min():+.3e}, "
          f"{edd_cells_norm.max():+.3e}] (normalized)")

    # Berkeley source: rho_fixed - n_fn + p_fn => set n_fn = +EDD when EDD>0
    # represents excess electrons (which subtract from the source, giving
    # the correct -|e|*n_e contribution).
    poisson.set_density_inputs(
        n_cells=edd_cells_norm,
        p_cells=np.zeros_like(edd_cells_norm),
        J_cells=np.zeros_like(edd_cells_norm),
        rho_fixed_cells=rho_fixed_cells)

    # ---- Solve ----
    poisson.phi.x.array[:] = 0.0
    poisson.set_phi_uniform_ramp(BC_L, BC_R, axis=2)
    poisson.reset_anderson()
    poisson.anderson_step(1.0, max_step=None)
    phi_atom_V_tiled = poisson.get_phi_atom() * V0
    # First 104 atoms in the tiled array are the original Si atoms.
    phi_atom_V = phi_atom_V_tiled[:n_atoms]
    print(f"  Solve done. phi_atom range [{phi_atom_V.min():.4f}, "
          f"{phi_atom_V.max():.4f}] V")

    # Sort atoms by z for a clean plot
    z_atom = coords_orb[:, 2]
    order  = np.argsort(z_atom)
    z_s    = z_atom[order]
    phi_s  = phi_atom_V[order]
    qphi_s = phi_qatk[order]
    err    = phi_s - qphi_s
    err_mV = err * 1000.0

    print()
    print(f"  vs phi_qatk_atom_V (point-eval at atoms):")
    print(f"    max|phi_Berk - phi_QATK| = {np.abs(err).max()*1000:.3f} mV")
    print(f"    std|phi err|             = {err.std()*1000:.3f} mV")
    print(f"    bulk |err| (atoms 5..-5) = {np.abs(err[5:-5]).max()*1000:.3f} mV")
    print(f"    boundary err 0/-1        = {err[0]*1000:+.3f}, "
          f"{err[-1]*1000:+.3f} mV")

    # Also compare against the in-plane averaged QATK phi(z), interpolated to atom z.
    phi_qatk_zavg = np.load(DATA_DIR / "phi_qatk_z_avg_V.npy")    # (nz,)
    qphi_zavg_at_atoms = np.interp(z_atom, qz, phi_qatk_zavg)
    qphi_zavg_s = qphi_zavg_at_atoms[order]
    err_zavg = phi_s - qphi_zavg_s
    print(f"  vs phi_qatk_z_avg (in-plane averaged):")
    print(f"    max|phi_Berk - phi_QATK_zavg| = "
          f"{np.abs(err_zavg).max()*1000:.3f} mV")
    print(f"    std                            = "
          f"{err_zavg.std()*1000:.3f} mV")
    print(f"    bulk |err| (atoms 5..-5)        = "
          f"{np.abs(err_zavg[5:-5]).max()*1000:.3f} mV")
    print(f"    boundary err 0/-1               = "
          f"{err_zavg[0]*1000:+.3f}, {err_zavg[-1]*1000:+.3f} mV")

    # ---- Plot ----
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(z_s, qphi_s, "k.-", lw=1.5, ms=4, label="QATK phi(z)")
    axes[0].plot(z_s, phi_s, "C1.--", lw=1.0, ms=3,
                 label="Berkeley FEM(QATK_EDD + true doping)")
    axes[0].set_ylabel("phi (V)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[0].set_title(
        f"FEM solver test: source = QATK EDD grid + true doping ions\n"
        f"max |phi_err| = {np.abs(err).max()*1000:.2f} mV "
        f"(if << previous 26 mV from Mulliken-smear -> smearing is the bug)")

    axes[1].plot(z_s, err_mV, "C3.-", lw=1, ms=3)
    axes[1].axhline(0, color='k', lw=0.5, ls=":")
    axes[1].set_xlabel("z (A)")
    axes[1].set_ylabel("phi_err (mV)")
    axes[1].grid(alpha=0.3)
    axes[1].set_title(
        f"residual: bulk max = {np.abs(err[5:-5]).max()*1000:.2f} mV, "
        f"boundary = ({err[0]*1000:+.2f}, {err[-1]*1000:+.2f}) mV")

    fig.tight_layout()
    out = OUT_DIR / "fem_qatk_edd_correct.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"\n  Plot -> {out}")

    np.savez(OUT_DIR / "fem_qatk_edd_correct.npz",
             z=z_s, phi_qatk=qphi_s, phi_berk=phi_s, err_V=err)


if __name__ == "__main__":
    main()
