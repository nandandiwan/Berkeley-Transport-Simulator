"""Decisive test: feed QATK's converged per-atom density through Berkeley's
FEM translator, solve Poisson, compare to QATK's converged phi(z).
Sweep sigma (Gaussian smear width) to see how the boundary spike depends
on it.

If the spike vanishes as sigma -> 0 (or uniform-cell-mass) and grows with
sigma, we've nailed the bug to the Gaussian-smear translator and can
replace it with trilinear interpolation / cloud-in-cell, mirroring QATK.

Output: per-atom phi(z) curves overlaid for {sigma=2.35, 1.0, 0.5, 0.2 A}
        and the QATK reference.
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
from si_data import doping_profile_from_tb_data
from fem_mesh import build_device_box_spaces
from negf_functions import V0
from poisson_si import PoissonFE3D, alpha_from_density_scale
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR = ROOT / "tests" / "diagnostics"

EPS_R = 11.7
MESH_RES = (4, 4, 280)
CONCENTRATION_CM3 = 2.0e19


def solve_with_sigma(sigma_A, n_qatk_atom, NdNa_atom, device, contact_axis,
                     atom_volume_m3, Vbi):
    """Build a fresh Poisson stack with a custom sigma and solve once."""
    fem_mesh = build_device_box_spaces(device.extent, MESH_RES)
    domain = fem_mesh.domain
    V = fem_mesh.V
    Q = fem_mesh.Q
    translator = AtomFEMTranslator(
        device.coords_mesh, domain, device.n_orbitals,
        orbs_per_atom=device.n_orbitals // device.n_atoms,
        physical_atom_volume_m3=atom_volume_m3,
        sigma=sigma_A, verbose=False)
    poisson = PoissonFE3D(
        domain, V, Q, translator,
        eps_face=1e-6, anderson_depth=1, contact_axis=contact_axis)
    alpha = alpha_from_density_scale(
        length_unit_m=1.0e-10, density_scale_m3=1.0e24)
    BC_L = 0.0
    BC_R = Vbi / V0
    poisson.make_problem(alpha, EPS_R, BC_L, BC_R, prefix=f"sig_{sigma_A:.2f}_")
    n_zero = np.zeros_like(NdNa_atom)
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
    print("FEM smear-sigma sweep: how does boundary spike depend on sigma?")
    print("=" * 78)

    data = load_pn_junction_data(DATA_DIR)
    device = atomistic_device_from_tb_data(data)
    contact_axis_raw = data.metadata.get("contact_axis", "z")
    contact_axis = {"x": 0, "y": 1, "z": 2}.get(
        str(contact_axis_raw), int(contact_axis_raw)
        if str(contact_axis_raw).isdigit() else 2)
    phi_qatk_atom_V = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    n_qatk_atom = np.load(DATA_DIR / "mulliken_qatk_per_atom.npy")
    Vbi = float(phi_qatk_atom_V[-8:].mean() - phi_qatk_atom_V[:8].mean())
    profile = doping_profile_from_tb_data(data, concentration_cm3=CONCENTRATION_CM3)
    atom_volume_m3 = float(data.metadata["atom_volume_angstrom3"]) * 1e-30

    # Build doping-per-atom and 4+NdNa neutral reference
    coords_dev = device.coords_mesh + device.origin
    NdNa_atom = doping_profile_to_atoms(profile, coords_dev, atom_volume_m3)
    n_neutral = 4.0 + NdNa_atom

    # The Poisson source we feed is "rho_input" = n_qatk_atom (the electron count
    # per atom from QATK). The PoissonFE3D internally computes
    # rho = NdNa - (n - (4 + NdNa)) = NdNa - n + 4 + NdNa = 4 + 2 NdNa - n
    # but only via separate set_inputs_from_atoms with NdNa.
    # Just feeding QATK's converged n_atom should yield Berkeley's best
    # reproduction of QATK phi.

    z_atom = device.coords_mesh[:, contact_axis] + device.origin[contact_axis]
    z_sort = np.argsort(z_atom)
    z_atom = z_atom[z_sort]
    n_qatk_sorted = n_qatk_atom[z_sort]

    sigmas = [2.35, 1.5, 1.0, 0.7, 0.5, 0.3]
    print(f"  Atom NN distance (median): ~2.35 Å (Si lattice)")
    print(f"  FEM mesh: {MESH_RES}")
    print(f"  Solving Poisson once per sigma with QATK's converged n_atom...")

    results = {}
    for sig in sigmas:
        try:
            tr, phi_atom_V = solve_with_sigma(
                sig, n_qatk_atom, NdNa_atom, device, contact_axis,
                atom_volume_m3, Vbi)
            phi_atom_V_sorted = phi_atom_V[z_sort]
            err_V = phi_atom_V_sorted - phi_qatk_atom_V[z_sort]
            print(f"  sigma={sig:>5.2f} A: max|phi - phi_QATK| = "
                  f"{np.abs(err_V).max()*1000:.2f} mV; "
                  f"boundary spike (atoms 0/last): "
                  f"{err_V[0]*1000:+.2f}, {err_V[-1]*1000:+.2f} mV; "
                  f"bulk |err| max: {np.abs(err_V[2:-2]).max()*1000:.2f} mV")
            results[sig] = (phi_atom_V_sorted, err_V)
        except Exception as exc:
            print(f"  sigma={sig:>5.2f} A: FAILED: {exc}")

    # ---- plot --------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    ax.plot(z_atom, phi_qatk_atom_V[z_sort], 'k.-', ms=4, lw=2,
            label='QATK (reference)')
    for sig in sigmas:
        if sig in results:
            ax.plot(z_atom, results[sig][0], '.--', ms=2, lw=0.8,
                    label=f'sigma={sig:.2f} Å')
    ax.set_xlabel('z (Å)')
    ax.set_ylabel(r'$\phi$ per atom (V)')
    ax.set_title("FEM Poisson with QATK exact n(z), sweep sigma")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    ax = axes[1]
    for sig in sigmas:
        if sig in results:
            err = results[sig][1] * 1000          # mV
            ax.plot(z_atom, err, '.-', ms=3, lw=0.8,
                    label=f'sigma={sig:.2f} Å')
    ax.axhline(0, color='k', ls=':', alpha=0.5)
    ax.set_xlabel('z (Å)')
    ax.set_ylabel(r'$\phi_{\rm Berk} - \phi_{\rm QATK}$ (mV)')
    ax.set_title("Boundary spike in phi-error vs sigma")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    fig.tight_layout()
    out_png = OUT_DIR / "probe_fem_smear_sigma.png"
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"\n  Plot -> {out_png}")


if __name__ == "__main__":
    main()
