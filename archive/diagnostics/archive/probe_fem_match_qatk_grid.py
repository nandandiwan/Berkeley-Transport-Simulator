"""Match QATK's Hartree grid (11x11x381 over 3.84x3.84x141.2 A^3) and
re-test Berkeley's FEM Poisson with QATK's converged n_atom.

If the 26 mV bulk error drops dramatically, the issue is Berkeley's
mesh transverse extent / resolution (Berkeley uses 1.92x1.92 A^2,
4x4 transverse cells -- 1/4 of QATK's transverse periodic cell).

We replicate atom positions: tile each atom into the larger 3.84x3.84
unit cell using the 4 x-y translation copies of the original 1.92x1.92
cell.  Source charge gets divided by 4 to preserve total per-atom mass.
"""
from __future__ import annotations
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from atom_fem_translator import AtomFEMTranslator
from atomistic_device import atomistic_device_from_tb_data
from doping import doping_profile_to_atoms
from fem_mesh import build_device_box_spaces
from negf_functions import V0
from poisson_si import PoissonFE3D, alpha_from_density_scale
from si_data import doping_profile_from_tb_data, load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR = ROOT / "tests" / "diagnostics"
EPS_R = 11.7
CONCENTRATION_CM3 = 2.0e19


def solve_with_grid(coords_used, n_orbitals, orbs_per_atom, atom_vol_m3,
                    extent, mesh_res, n_qatk_atom, NdNa_atom, Vbi):
    fem_mesh = build_device_box_spaces(extent, mesh_res)
    domain = fem_mesh.domain
    V = fem_mesh.V
    Q = fem_mesh.Q
    translator = AtomFEMTranslator(
        coords_used, domain, n_orbitals,
        orbs_per_atom=orbs_per_atom,
        physical_atom_volume_m3=atom_vol_m3,
        verbose=False)
    poisson = PoissonFE3D(
        domain, V, Q, translator,
        eps_face=1e-6, anderson_depth=1, contact_axis=2)
    alpha = alpha_from_density_scale(
        length_unit_m=1.0e-10, density_scale_m3=1.0e24)
    BC_L = 0.0
    BC_R = Vbi / V0
    poisson.make_problem(alpha, EPS_R, BC_L, BC_R, prefix="qmatch_")
    n_zero = np.zeros_like(n_qatk_atom)
    n_neutral = 4.0 + NdNa_atom.astype(np.float64)
    n_input = n_qatk_atom.astype(np.float64) - n_neutral
    poisson.set_inputs_from_atoms(n_input, n_zero, n_zero, NdNa_atom)
    poisson.phi.x.array[:] = 0.0
    poisson.enforce_dirichlet_values()
    poisson.reset_anderson()
    poisson.anderson_step(1.0, max_step=None)
    return translator, poisson.get_phi_atom() * V0


def main():
    print("=" * 78)
    print("FEM grid topology test: match QATK's 11x11x381 over 3.84^2x141 A^3")
    print("=" * 78)

    data = load_pn_junction_data(DATA_DIR)
    device = atomistic_device_from_tb_data(data)
    phi_qatk_atom_V = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    n_qatk_atom = np.load(DATA_DIR / "mulliken_qatk_per_atom.npy")
    Vbi = float(phi_qatk_atom_V[-8:].mean() - phi_qatk_atom_V[:8].mean())
    profile = doping_profile_from_tb_data(data, concentration_cm3=CONCENTRATION_CM3)
    atom_volume_m3 = float(data.metadata["atom_volume_angstrom3"]) * 1e-30

    # Berkeley's existing setup
    extent_berk = device.extent.copy()
    coords_berk = device.coords_mesh.copy()
    n_atoms_berk = device.n_atoms

    # QATK's grid: 11x11x381
    qx = np.load(DATA_DIR / "phi_qatk_axis_x_A.npy")
    qy = np.load(DATA_DIR / "phi_qatk_axis_y_A.npy")
    qz = np.load(DATA_DIR / "phi_qatk_axis_z_A.npy")
    Lx_qatk = float(qx[-1] - qx[0])
    Ly_qatk = float(qy[-1] - qy[0])
    Lz_qatk = float(qz[-1] - qz[0])
    nx_qatk = int(qx.size)
    ny_qatk = int(qy.size)
    nz_qatk = int(qz.size)
    print(f"  QATK extent  = ({Lx_qatk:.3f}, {Ly_qatk:.3f}, {Lz_qatk:.3f}) A")
    print(f"  QATK grid    = ({nx_qatk}, {ny_qatk}, {nz_qatk})")
    print(f"  Berk extent  = {tuple(round(v, 3) for v in extent_berk)}")

    # Replicate the 1.92x1.92 atom cell into the 3.84x3.84 QATK cell.
    # 4 copies: (0,0), (Lx_qatk/2, 0), (0, Ly_qatk/2), (Lx_qatk/2, Ly_qatk/2)
    if abs(Lx_qatk - 2.0 * extent_berk[0]) < 0.05:
        shifts = [(0, 0), (Lx_qatk * 0.5, 0),
                  (0, Ly_qatk * 0.5), (Lx_qatk * 0.5, Ly_qatk * 0.5)]
        coords_qatk_cell = []
        atom_orig_idx = []
        for dx, dy in shifts:
            tile = coords_berk.copy()
            tile[:, 0] += dx
            tile[:, 1] += dy
            coords_qatk_cell.append(tile)
            atom_orig_idx.append(np.arange(n_atoms_berk))
        coords_qatk_cell = np.concatenate(coords_qatk_cell, axis=0)
        atom_orig_idx = np.concatenate(atom_orig_idx, axis=0)
        n_qatk_replicated = np.tile(n_qatk_atom, 4)
        NdNa_replicated = np.tile(
            doping_profile_to_atoms(
                profile, coords_berk + device.origin, atom_volume_m3), 4)
    else:
        print(f"  WARNING: extent mismatch! Falling back to Berk extent.")
        coords_qatk_cell = coords_berk
        atom_orig_idx = np.arange(n_atoms_berk)
        n_qatk_replicated = n_qatk_atom
        NdNa_replicated = doping_profile_to_atoms(
            profile, coords_berk + device.origin, atom_volume_m3)

    n_atoms_qatk_cell = len(coords_qatk_cell)
    print(f"  Replicated atoms in QATK transverse cell: {n_atoms_qatk_cell} "
          f"(={n_atoms_qatk_cell // n_atoms_berk}x original)")

    extent_qatk_cell = np.array([Lx_qatk, Ly_qatk, extent_berk[2]])

    z_atom = device.coords_mesh[:, 2] + device.origin[2]
    z_sort = np.argsort(z_atom)
    z_atom = z_atom[z_sort]
    phi_qatk_atom_V_sorted = phi_qatk_atom_V[z_sort]

    runs = [
        ("Berkeley original (4x4x280, 1.92^2)",
         coords_berk, n_atoms_berk * 10, 10, atom_volume_m3,
         extent_berk, (4, 4, 280), n_qatk_atom,
         doping_profile_to_atoms(profile, coords_berk + device.origin,
                                 atom_volume_m3)),
        ("Berkeley refined z (4x4x600)",
         coords_berk, n_atoms_berk * 10, 10, atom_volume_m3,
         extent_berk, (4, 4, 600), n_qatk_atom,
         doping_profile_to_atoms(profile, coords_berk + device.origin,
                                 atom_volume_m3)),
        ("QATK-cell coarse z (11x11x280)",
         coords_qatk_cell, n_atoms_qatk_cell * 10, 10, atom_volume_m3,
         extent_qatk_cell, (11, 11, 280), n_qatk_replicated, NdNa_replicated),
        ("QATK-cell fine z (11x11x381)",
         coords_qatk_cell, n_atoms_qatk_cell * 10, 10, atom_volume_m3,
         extent_qatk_cell, (11, 11, 381), n_qatk_replicated, NdNa_replicated),
    ]

    results = {}
    for label, coords, n_orb, opa, vol, ext, mres, nq, NdNa in runs:
        print(f"\n  === {label} ===")
        print(f"      mesh_res={mres}, extent={tuple(round(v,2) for v in ext)}")
        try:
            tr, phi_atom_V_full = solve_with_grid(
                coords, n_orb, opa, vol, ext, mres, nq, NdNa, Vbi)
            # If we replicated atoms, only take the first copy (the "original" 104)
            phi_atom_V = phi_atom_V_full[:n_atoms_berk]
            phi_atom_V_sorted = phi_atom_V[z_sort]
            err_V = phi_atom_V_sorted - phi_qatk_atom_V_sorted
            print(f"      max|err|={np.abs(err_V).max()*1000:.2f} mV; "
                  f"bulk |err| max (atoms 2..-2): "
                  f"{np.abs(err_V[2:-2]).max()*1000:.2f} mV; "
                  f"boundary atoms 0/-1: {err_V[0]*1000:+.2f}, "
                  f"{err_V[-1]*1000:+.2f} mV")
            results[label] = (phi_atom_V_sorted, err_V)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(f"      FAILED: {exc}")

    # plot
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    ax = axes[0]
    ax.plot(z_atom, phi_qatk_atom_V_sorted, 'k.-', ms=4, lw=2,
            label='QATK reference')
    for label, (phi, err) in results.items():
        ax.plot(z_atom, phi, '.--', ms=3, lw=0.8, label=label)
    ax.set_xlabel('z (Å)')
    ax.set_ylabel(r'$\phi$ per atom (V)')
    ax.set_title("FEM Poisson with QATK n(z), various meshes")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for label, (phi, err) in results.items():
        ax.plot(z_atom, err * 1000, '.-', ms=3, lw=0.8, label=label)
    ax.axhline(0, color='k', ls=':', alpha=0.5)
    ax.set_xlabel('z (Å)')
    ax.set_ylabel(r'$\phi_{\rm Berk} - \phi_{\rm QATK}$ (mV)')
    ax.set_title("phi error vs mesh choice")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_png = OUT_DIR / "probe_fem_match_qatk_grid.png"
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"\n  Plot -> {out_png}")


if __name__ == "__main__":
    main()
