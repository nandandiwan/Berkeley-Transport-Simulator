#!/usr/bin/env python3
"""Test k-resolved NEGF density: sum over transverse k-points.

Loads the full device H(k), S(k) and k-resolved self-energies, runs
`negf_density_si_contour` at each k-point, sums with BZ weights,
and compares the result to QATK's Mulliken population.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
DATA = (HERE.parent / "DFT_data" / "TB_pn_junction_2e19").resolve()

from si_data import (
    load_pn_junction_data,
    lead_principal_layer_blocks_kresolved,
)
from lead_bulk_scf import solve_lead_bulk_scf
from lead_self_energy import (
    build_two_terminal_sigma_fn,
    sancho_rubio_leads_from_device_blocks,
    SanchoRubioLead,
    TwoTerminalSanchoRubioLeads,
)
from negf_si import negf_density_si_contour
from negf_functions import V0, KT


def build_sr_sigma_fn_for_k(H_dev_k, S_dev_k, n_lead, E_grid):
    """Build Sancho-Rubio sigma_fn from one k-point's device H/S.

    Extracts lead principal-layer blocks from the endpoints of H_dev_k
    and constructs SR leads that support complex-energy evaluation.
    """
    leads = sancho_rubio_leads_from_device_blocks(
        E_grid, H_dev_k, S_dev_k, n_lead)
    return leads.sigma_fn()


def main():
    print("Loading data...")
    data = load_pn_junction_data(DATA)
    Ef = float(data.metadata["fermi_level_eV"])
    NdNa_R = float(data.metadata["doping_compensation_per_atom"]["n_type"])
    NdNa_L = float(data.metadata["doping_compensation_per_atom"]["p_type"])
    orbs_per_atom = data.orbs_per_atom or 10
    n_atoms = data.H_device.shape[0] // orbs_per_atom
    coords = np.asarray(data.coords_all)[:n_atoms]
    z = coords[:, 2]
    z_order = np.argsort(z)

    # Load k-resolved data
    H_k_stack = np.load(DATA / "H_device_kstack.npy")
    S_k_stack = np.load(DATA / "S_device_kstack.npy")
    E_grid = np.load(DATA / "Energy_grid_absolute.npy")
    kweights = np.load(DATA / "kweights_xy.npy")
    n_k = H_k_stack.shape[0]
    N_orb = H_k_stack.shape[1]

    # Lead orbital size from existing Sigma stack
    SL_gamma = np.load(DATA / "Sigma_L_stack.npy")
    n_lead = int(SL_gamma.shape[1])

    print(f"  n_k={n_k}, N_orb={N_orb}, n_atoms={n_atoms}, n_lead={n_lead}")
    print(f"  Ef={Ef:.6f} eV")
    print(f"  E_grid range: [{E_grid[0]:.3f}, {E_grid[-1]:.3f}] eV")

    # QATK reference
    phi_qatk = np.load(DATA / "phi_qatk_atom_V.npy").astype(float)
    mulliken_qatk = np.load(DATA / "mulliken_qatk_per_atom.npy").astype(float)

    # Lead-bulk SCF (k-resolved)
    kres = lead_principal_layer_blocks_kresolved(data)
    blocks, kw_leads = kres
    res_R = solve_lead_bulk_scf(
        H00=blocks['R'][0], S00=blocks['R'][3],
        H01=blocks['R'][1], S01=blocks['R'][4],
        NdNa_per_atom=NdNa_R, mu_lead_eV=Ef, KT_eV=KT,
        kweights=kw_leads, n_kz=64, side='R', orbs_per_atom=10)
    res_L = solve_lead_bulk_scf(
        H00=blocks['L'][0], S00=blocks['L'][3],
        H01=blocks['L'][1], S01=blocks['L'][4],
        NdNa_per_atom=NdNa_L, mu_lead_eV=Ef, KT_eV=KT,
        kweights=kw_leads, n_kz=64, side='L', orbs_per_atom=10)
    phi_L_b = res_L.phi_bulk_V
    phi_R_b = res_R.phi_bulk_V
    print(f"  phi_L_bulk={phi_L_b:+.4f} V, phi_R_bulk={phi_R_b:+.4f} V")

    # Re-reference QATK phi to Berkeley convention
    phi_re = phi_qatk + (phi_L_b - phi_qatk[z_order[:8]].mean())
    phi_orb = np.repeat(phi_re / V0, orbs_per_atom)

    # Contour parameters: use full valence band range
    E_min = -14.0
    E_max = Ef + 0.05

    # Run NEGF at each k-point and accumulate
    print(f"\nRunning k-resolved NEGF ({n_k} k-points)...")
    print(f"  Contour: E_min={E_min:.2f}, E_max={E_max:.4f}")
    n_orb_total = np.zeros(N_orb, dtype=float)

    for ik in range(n_k):
        print(f"  k {ik+1}/{n_k} (weight={kweights[ik]:.4f})...", end=" ",
              flush=True)
        sigma_fn_k = build_sr_sigma_fn_for_k(
            H_k_stack[ik], S_k_stack[ik], n_lead, E_grid)

        n_k_orb, _, _, _ = negf_density_si_contour(
            phi_orb=phi_orb,
            mu_L=Ef,
            mu_R=Ef,
            sigma_fn=sigma_fn_k,
            H_dev=H_k_stack[ik],
            S_dev=S_k_stack[ik],
            E_window=(E_min, E_max),
            eta=1e-3,
            contour_center=0.5 * (E_min + E_max),
            contour_radius=0.5 * (E_max - E_min),
            contour_points=128,
            mu_ref=Ef,
            energy_shift_L=phi_L_b,
            energy_shift_R=phi_R_b,
            equilibrium_method="upper_arc",
            n_workers=1,
            verbose=False,
        )
        n_orb_total += kweights[ik] * n_k_orb
        n_atom_k = 2 * n_k_orb.reshape(n_atoms, orbs_per_atom).sum(axis=1)
        print(f"sum(n_atom)={n_atom_k.sum():.2f}")

    # Convert to per-atom (spin-degenerate: multiply by 2)
    n_atom_ksum = 2 * n_orb_total.reshape(n_atoms, orbs_per_atom).sum(axis=1)

    # Also run Gamma-only for comparison (using Sancho-Rubio for consistency)
    print("\nRunning Gamma-only NEGF...")
    from si_data import load_sancho_rubio_leads_from_silicon_data
    sigma_fn_gamma = load_sancho_rubio_leads_from_silicon_data(DATA).sigma_fn()
    n_gamma_orb, _, _, _ = negf_density_si_contour(
        phi_orb=phi_orb,
        mu_L=Ef,
        mu_R=Ef,
        sigma_fn=sigma_fn_gamma,
        H_dev=data.H_device,
        S_dev=data.S_device,
        E_window=(E_min, E_max),
        eta=1e-3,
        contour_center=0.5 * (E_min + E_max),
        contour_radius=0.5 * (E_max - E_min),
        contour_points=128,
        mu_ref=Ef,
        energy_shift_L=phi_L_b,
        energy_shift_R=phi_R_b,
        equilibrium_method="upper_arc",
        n_workers=1,
        verbose=False,
    )
    n_atom_gamma = 2 * n_gamma_orb.reshape(n_atoms, orbs_per_atom).sum(axis=1)

    # Print comparison
    print("\n" + "=" * 80)
    print("Per-atom electron count (spin-degenerate)")
    print("=" * 80)
    print(f"{'atom':>5s} {'z(A)':>8s} {'QATK':>8s} {'k-sum':>8s} "
          f"{'Gamma':>8s} {'err_k':>8s} {'err_G':>8s}")
    print("-" * 80)
    for i in z_order:
        err_k = n_atom_ksum[i] - mulliken_qatk[i]
        err_g = n_atom_gamma[i] - mulliken_qatk[i]
        print(f"{i:5d} {z[i]:8.3f} {mulliken_qatk[i]:8.4f} "
              f"{n_atom_ksum[i]:8.4f} {n_atom_gamma[i]:8.4f} "
              f"{err_k:+8.4f} {err_g:+8.4f}")

    rms_k = np.sqrt(np.mean((n_atom_ksum - mulliken_qatk) ** 2))
    rms_g = np.sqrt(np.mean((n_atom_gamma - mulliken_qatk) ** 2))
    max_k = np.max(np.abs(n_atom_ksum - mulliken_qatk))
    max_g = np.max(np.abs(n_atom_gamma - mulliken_qatk))
    print("-" * 80)
    print(f"RMS error:  k-sum = {rms_k:.6f} e/atom,  Gamma = {rms_g:.6f} e/atom")
    print(f"Max error:  k-sum = {max_k:.6f} e/atom,  Gamma = {max_g:.6f} e/atom")
    print(f"Total:  QATK={mulliken_qatk.sum():.4f}  "
          f"k-sum={n_atom_ksum.sum():.4f}  Gamma={n_atom_gamma.sum():.4f}")

    # Save results for plotting
    np.savez(HERE / "plots" / "iters" / "k_resolved_negf_results.npz",
             z=z, z_order=z_order,
             n_atom_ksum=n_atom_ksum,
             n_atom_gamma=n_atom_gamma,
             mulliken_qatk=mulliken_qatk,
             rms_k=rms_k, rms_g=rms_g)

    # Plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    ax1.plot(z[z_order], mulliken_qatk[z_order], "k-", lw=2, label="QATK")
    ax1.plot(z[z_order], n_atom_ksum[z_order], "C0--", lw=1.5,
             label=f"k-sum (RMS={rms_k:.4f})")
    ax1.plot(z[z_order], n_atom_gamma[z_order], "C1:", lw=1.5,
             label=f"Gamma (RMS={rms_g:.4f})")
    ax1.set_ylabel("n (e/atom)")
    ax1.legend()
    ax1.set_title("k-resolved NEGF density vs QATK (at QATK phi)")
    ax1.grid(alpha=0.3)

    ax2.plot(z[z_order], (n_atom_ksum - mulliken_qatk)[z_order], "C0-",
             label="k-sum - QATK")
    ax2.plot(z[z_order], (n_atom_gamma - mulliken_qatk)[z_order], "C1-",
             label="Gamma - QATK")
    ax2.axhline(0, color="k", lw=0.5)
    ax2.set_xlabel("z (Angstrom)")
    ax2.set_ylabel("error (e/atom)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out_path = HERE / "plots" / "iters" / "k_resolved_negf_comparison.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"\nPlot saved: {out_path}")


if __name__ == "__main__":
    main()
