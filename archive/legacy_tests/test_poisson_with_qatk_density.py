#!/usr/bin/env python3
"""Test 1: Feed QATK's converged n(z) into Berkeley's Poisson solver.

If phi flattens at electrodes -> problem is in our NEGF density.
If phi does NOT flatten -> problem is in our Poisson or BCs.
"""
from __future__ import annotations
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from atomistic_device import atomistic_device_from_tb_data
from fem_mesh import build_device_box_spaces
from poisson_si import PoissonFE3D
from atom_fem_translator import AtomFEMTranslator
from poisson_fem import poisson_alpha
from si_data import (
    doping_profile_from_tb_data,
    extension_atom_indices_from_metadata,
    lead_doping_per_atom_from_profile,
    lead_principal_layer_blocks_kresolved,
    load_pn_junction_data,
)
from doping import doping_profile_to_atoms
from lead_bulk_scf import solve_lead_bulk_scf

DATA = (_HERE.parent / "DFT_data" / "TB_pn_junction_2e19").resolve()
PLOTS_DIR = _HERE / "plots"
PLOTS_DIR.mkdir(exist_ok=True)


def main():
    print("=" * 60)
    print("TEST 1: Feed QATK rho_phys into Berkeley Poisson")
    print("=" * 60)

    data = load_pn_junction_data(DATA)
    device = atomistic_device_from_tb_data(data)
    contact_axis = data.contact_axis
    ef = float(data.fermi_level_eV)
    meta = data.metadata or {}

    coords_all = np.asarray(data.coords_all, dtype=float)
    n_atoms = coords_all.shape[0]
    orbs_per_atom = data.orbs_per_atom or 10
    n_orbitals = n_atoms * orbs_per_atom

    z_all = coords_all[:, contact_axis]
    order = np.argsort(z_all)
    z_sorted = z_all[order]

    # --- Load QATK reference data ---
    mulliken_q = np.load(DATA / "mulliken_qatk_per_atom.npy")
    phi_q_atom = np.load(DATA / "phi_qatk_atom_V.npy")

    # --- Doping ---
    profile = doping_profile_from_tb_data(data, concentration_cm3=2.0e19)
    atom_vol_A3 = meta.get("atom_volume_angstrom3")
    atom_volume_m3 = float(atom_vol_A3) * 1.0e-30
    NdNa_atom = doping_profile_to_atoms(profile, coords_all, atom_volume_m3)

    # --- Lead-bulk SCF to get Berkeley's endpoint Dirichlet BCs ---
    kres = lead_principal_layer_blocks_kresolved(data)
    kres_blocks, kweights = kres
    (H00_L, H01_L, H10_L, S00_L, S01_L, S10_L) = kres_blocks["L"]
    (H00_R, H01_R, H10_R, S00_R, S01_R, S10_R) = kres_blocks["R"]

    leads_NdNa = lead_doping_per_atom_from_profile(data, NdNa_atom)
    NdNa_L, NdNa_R = leads_NdNa

    bulk_L = solve_lead_bulk_scf(
        H00=H00_L, S00=S00_L, H01=H01_L, S01=S01_L,
        NdNa_per_atom=NdNa_L, mu_lead_eV=ef,
        n0_neutral_per_atom=None, orbs_per_atom=orbs_per_atom,
        phi_bracket=(-2.5, 2.5), side="L", kweights=kweights, n_kz=64)
    bulk_R = solve_lead_bulk_scf(
        H00=H00_R, S00=S00_R, H01=H01_R, S01=S01_R,
        NdNa_per_atom=NdNa_R, mu_lead_eV=ef,
        n0_neutral_per_atom=None, orbs_per_atom=orbs_per_atom,
        phi_bracket=(-2.5, 2.5), side="R", kweights=kweights, n_kz=64)

    phi_L_V = bulk_L.phi_bulk_V
    phi_R_V = bulk_R.phi_bulk_V
    V0 = 0.025852  # kT/q at 300K
    BC_L = phi_L_V / V0
    BC_R = phi_R_V / V0

    print(f"\nBerkeley lead-bulk: phi_L = {phi_L_V:+.5f} V, phi_R = {phi_R_V:+.5f} V")
    print(f"V_bi(Berkeley) = {phi_R_V - phi_L_V:.5f} V")
    print(f"V_bi(QATK) ~ {phi_q_atom[order[-1]] - phi_q_atom[order[0]]:.5f} V")

    # --- Build FEM mesh and translator ---
    mesh_resolution = (4, 4, 280)
    fem_mesh = build_device_box_spaces(device.extent, mesh_resolution)
    coords_mesh = device.coords_mesh

    tr = AtomFEMTranslator(
        coords_mesh, fem_mesh.domain, n_orbitals,
        orbs_per_atom=orbs_per_atom,
        length_unit_m=1e-10, density_scale_m3=1e24, verbose=False)

    alpha = poisson_alpha(1e-10, 1e24)
    eps_r = 11.7

    poisson = PoissonFE3D(
        fem_mesh.domain, fem_mesh.V, fem_mesh.Q, tr,
        anderson_depth=7, contact_axis=contact_axis)
    poisson.make_problem(alpha, eps_r, BC_L, BC_R)

    # --- Physical charge density ---
    # rho_phys = NdNa - (n_total - 4) electrons/atom
    # With n=p=J=0 and rho_fixed=rho_phys, the Poisson eqn becomes:
    #   -div(eps*grad(phi)) = alpha * rho_phys
    rho_qatk = NdNa_atom - (mulliken_q - 4.0)
    print(f"\nQATK rho_phys stats:")
    print(f"  max |rho|   = {np.abs(rho_qatk).max():.2e} e/atom")
    print(f"  L-ext mean  = {rho_qatk[order[:8]].mean():+.2e}")
    print(f"  R-ext mean  = {rho_qatk[order[-8:]].mean():+.2e}")
    print(f"  bulk-P (20:50) mean = {rho_qatk[order[20:50]].mean():+.2e}")
    print(f"  bulk-N (55:85) mean = {rho_qatk[order[55:85]].mean():+.2e}")

    # --- Solve Poisson with QATK rho_phys ---
    n_zero = np.zeros(n_atoms)
    poisson.set_inputs_from_atoms(n_zero, n_zero, n_zero, rho_qatk)
    junction_z = float(meta["junction_z_angstrom"]) - float(coords_all[:, contact_axis].min())
    poisson.set_phi_pn_step(BC_L, BC_R, junction_pos=junction_z, width=30.0,
                            axis=contact_axis)

    print("\nSolving Poisson with QATK rho_phys...")
    for i in range(200):
        dphi = poisson.solve_mixed_step(1.0, max_step=None)
        if dphi < 1e-10:
            print(f"  converged at iter {i+1}, |dphi| = {dphi:.2e}")
            break
    else:
        print(f"  max iter reached, |dphi| = {dphi:.2e}")

    phi_A = tr.fem_to_atom(poisson.phi) * V0  # Volts

    # --- Also solve with Berkeley's rho from latest SCF ---
    state = np.load(_HERE / "plots" / "iters" / "latest_state.npz", allow_pickle=True)
    n_us_perspin = np.asarray(state["n_atom"])
    NdNa_us = np.asarray(state["NdNa_atom"])
    # NdNa_us from state includes the neutral reference: NdNa_us = NdNa_doping + n0
    # The physical charge from Berkeley's perspective:
    # rho = NdNa_us - n_perspin (per half-spin channel)
    # Total rho_phys = NdNa_doping - (2*n_perspin - 4)
    # But NdNa_us in the state already has the n0 baked in (electron_reference model)
    # So: rho = NdNa_us - n_us_perspin (per-spin), which is the actual charge fed to Poisson
    rho_us = NdNa_us - n_us_perspin

    print(f"\nBerkeley rho (from SCF state) stats:")
    print(f"  max |rho| = {np.abs(rho_us).max():.2e}")
    print(f"  L-ext mean = {rho_us[order[:8]].mean():+.2e}")
    print(f"  R-ext mean = {rho_us[order[-8:]].mean():+.2e}")

    poisson.set_inputs_from_atoms(n_zero, n_zero, n_zero, rho_us)
    poisson.set_phi_pn_step(BC_L, BC_R, junction_pos=junction_z, width=30.0,
                            axis=contact_axis)
    print("\nSolving Poisson with Berkeley rho...")
    for i in range(200):
        dphi = poisson.solve_mixed_step(1.0, max_step=None)
        if dphi < 1e-10:
            print(f"  converged at iter {i+1}, |dphi| = {dphi:.2e}")
            break
    else:
        print(f"  max iter reached, |dphi| = {dphi:.2e}")

    phi_B = tr.fem_to_atom(poisson.phi) * V0

    # --- Test C: Use QATK's own endpoint BCs with QATK rho (control) ---
    phi_q_L = phi_q_atom[order[0]]
    phi_q_R = phi_q_atom[order[-1]]
    BC_L_q = phi_q_L / V0
    BC_R_q = phi_q_R / V0

    poisson_q = PoissonFE3D(
        fem_mesh.domain, fem_mesh.V, fem_mesh.Q, tr,
        anderson_depth=7, contact_axis=contact_axis)
    poisson_q.make_problem(alpha, eps_r, BC_L_q, BC_R_q)
    poisson_q.set_inputs_from_atoms(n_zero, n_zero, n_zero, rho_qatk)
    poisson_q.set_phi_pn_step(BC_L_q, BC_R_q, junction_pos=junction_z, width=30.0,
                              axis=contact_axis)
    print("\nSolving Poisson with QATK rho + QATK BCs (control)...")
    for i in range(200):
        dphi = poisson_q.solve_mixed_step(1.0, max_step=None)
        if dphi < 1e-10:
            print(f"  converged at iter {i+1}, |dphi| = {dphi:.2e}")
            break
    phi_C = tr.fem_to_atom(poisson_q.phi) * V0
    phi_C_s = phi_C[order] - phi_C[order[:8]].mean()

    # --- Test D: QATK rho + QATK BCs + eps_r=1 (QATK-style vacuum Poisson) ---
    poisson_d = PoissonFE3D(
        fem_mesh.domain, fem_mesh.V, fem_mesh.Q, tr,
        anderson_depth=7, contact_axis=contact_axis)
    poisson_d.make_problem(alpha, 1.0, BC_L_q, BC_R_q)  # eps_r = 1.0
    poisson_d.set_inputs_from_atoms(n_zero, n_zero, n_zero, rho_qatk)
    poisson_d.set_phi_pn_step(BC_L_q, BC_R_q, junction_pos=junction_z, width=30.0,
                              axis=contact_axis)
    print("\nSolving Poisson with QATK rho + QATK BCs + eps_r=1...")
    for i in range(200):
        dphi = poisson_d.solve_mixed_step(1.0, max_step=None)
        if dphi < 1e-10:
            print(f"  converged at iter {i+1}, |dphi| = {dphi:.2e}")
            break
    phi_D = tr.fem_to_atom(poisson_d.phi) * V0
    phi_D_s = phi_D[order] - phi_D[order[:8]].mean()

    # --- Plotting ---
    phi_q_s = phi_q_atom[order] - phi_q_atom[order[:8]].mean()
    phi_A_s = phi_A[order] - phi_A[order[:8]].mean()
    phi_B_s = phi_B[order] - phi_B[order[:8]].mean()

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    ax1, ax2 = axes

    ax1.plot(z_sorted, phi_q_s, "C3.-", ms=3, lw=1.5, label="QATK phi (reference)")
    ax1.plot(z_sorted, phi_A_s, "C0.--", ms=3, lw=1.5,
             label="Berkeley Poisson(QATK rho, Berk BCs)")
    ax1.plot(z_sorted, phi_C_s, "C4.--", ms=3, lw=1.5,
             label="Berkeley Poisson(QATK rho, QATK BCs) [CONTROL]")
    ax1.plot(z_sorted, phi_B_s, "C2.--", ms=3, lw=1.5,
             label="Berkeley Poisson(Berkeley rho, Berk BCs)")
    ax1.set_ylabel("phi (V), shifted to phi_L=0")
    ax1.set_title("Test 1: Poisson Solver with Fixed Charge Density")
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)

    ax2.plot(z_sorted, (phi_A_s - phi_q_s) * 1000, "C0.-", ms=3, lw=1.2,
             label="Poisson(QATK rho, Berk BCs) - QATK")
    ax2.plot(z_sorted, (phi_C_s - phi_q_s) * 1000, "C4.-", ms=3, lw=1.2,
             label="Poisson(QATK rho, QATK BCs) - QATK [CONTROL]")
    ax2.plot(z_sorted, (phi_B_s - phi_q_s) * 1000, "C2.-", ms=3, lw=1.2,
             label="Poisson(Berkeley rho, Berk BCs) - QATK")
    ax2.axhline(0, color="k", lw=0.5)
    ax2.set_xlabel("z (Angstrom)")
    ax2.set_ylabel("phi difference (mV)")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    out = PLOTS_DIR / "test1_poisson_qatk_density.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"\nPlot saved: {out}")

    # --- Results summary ---
    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"Poisson(QATK rho) vs QATK phi:")
    print(f"  max |diff| = {np.abs(phi_A_s - phi_q_s).max()*1000:.2f} mV")
    print(f"  RMS diff   = {np.sqrt(((phi_A_s - phi_q_s)**2).mean())*1000:.2f} mV")
    print(f"Poisson(Berkeley rho) vs QATK phi:")
    print(f"  max |diff| = {np.abs(phi_B_s - phi_q_s).max()*1000:.2f} mV")
    print(f"  RMS diff   = {np.sqrt(((phi_B_s - phi_q_s)**2).mean())*1000:.2f} mV")
    print(f"Poisson(QATK rho + QATK BCs, eps_r=11.7) vs QATK phi (CONTROL):")
    print(f"  max |diff| = {np.abs(phi_C_s - phi_q_s).max()*1000:.2f} mV")
    print(f"  RMS diff   = {np.sqrt(((phi_C_s - phi_q_s)**2).mean())*1000:.2f} mV")
    print(f"Poisson(QATK rho + QATK BCs, eps_r=1.0) vs QATK phi:")
    print(f"  max |diff| = {np.abs(phi_D_s - phi_q_s).max()*1000:.2f} mV")
    print(f"  RMS diff   = {np.sqrt(((phi_D_s - phi_q_s)**2).mean())*1000:.2f} mV")

    # Flatness check
    dphi_A = np.diff(phi_A_s) / np.diff(z_sorted)
    dphi_B = np.diff(phi_B_s) / np.diff(z_sorted)
    print(f"\nFlatness (dphi/dz, mV/A):")
    print(f"  Poisson(QATK rho) L-ext: {dphi_A[:7].mean()*1000:.4f}")
    print(f"  Poisson(QATK rho) R-ext: {dphi_A[-7:].mean()*1000:.4f}")
    print(f"  Poisson(Berk rho) L-ext: {dphi_B[:7].mean()*1000:.4f}")
    print(f"  Poisson(Berk rho) R-ext: {dphi_B[-7:].mean()*1000:.4f}")

    # Interpretation
    print(f"\n{'='*60}")
    print("INTERPRETATION:")
    max_diff_C = np.abs(phi_C_s - phi_q_s).max() * 1000
    max_diff_D = np.abs(phi_D_s - phi_q_s).max() * 1000
    max_diff_A = np.abs(phi_A_s - phi_q_s).max() * 1000
    if max_diff_C < 10:
        print(f"  eps_r=11.7 CONTROL matches QATK to {max_diff_C:.1f} mV -> Poisson CORRECT.")
    elif max_diff_D < 10:
        print(f"  eps_r=1.0 matches QATK to {max_diff_D:.1f} mV -> QATK uses eps_r=1!")
        print("  -> Berkeley should NOT use eps_r=11.7 for NEGF+Poisson (double-counts screening)")
    else:
        print(f"  eps_r=11.7: {max_diff_C:.1f} mV off | eps_r=1.0: {max_diff_D:.1f} mV off")
        print("  -> Poisson mismatch not explained by eps_r alone.")
        print("  -> May be FEM discretization, charge definition, or QATK DFT XC effects.")
    print()
    print(f"  Berkeley rho has L-ext residual: {rho_us[order[:8]].mean():+.2e}")
    print(f"    vs QATK L-ext residual:        {rho_qatk[order[:8]].mean():+.2e}")
    print(f"  This {abs(rho_us[order[:8]].mean()) / max(abs(rho_qatk[order[:8]].mean()), 1e-20):.0f}x larger Berkeley extension charge drives the non-flat phi.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
