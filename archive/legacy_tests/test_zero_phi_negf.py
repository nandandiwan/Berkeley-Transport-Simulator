#!/usr/bin/env python3
"""Test the 'zero-phi' NEGF convention.

Runs k-resolved NEGF with phi_orb = 0 (no band shift in H_eff) and with
lead self-energies *also* unshifted. This is meant to match QATK's
convention where:

  - The local KS H matrix is already self-consistent for the LOCAL neutral
    bulk: when we apply phi as a rigid band shift we double-count the
    Hartree, since QATK's H_KS already absorbs the bulk-neutral V_H.
  - The doping signature (+-NdNa/atom) does NOT come from the NEGF
    integration; it is added separately to the Poisson source as
    AtomicCompensationCharge.

So in this test we check whether
    Mulliken_predict(z) = n_NEGF(z; phi=0) + NdNa_doping(z)
matches QATK's reported per-atom Mulliken in both bulks and at the
junction. If yes, then the right SCF convention is:

  * NEGF uses phi_e = (phi_total - phi_doping_potential) ~= 0 in the
    bulks and only non-zero in the depletion region.
  * Poisson sources include NdNa_doping as external charge.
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
from lead_self_energy import sancho_rubio_leads_from_device_blocks
from negf_si import negf_density_si_contour
from negf_functions import V0, KT


def build_sr_sigma_fn_for_k(H_dev_k, S_dev_k, n_lead, E_grid):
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

    H_k_stack = np.load(DATA / "H_device_kstack.npy")
    S_k_stack = np.load(DATA / "S_device_kstack.npy")
    E_grid = np.load(DATA / "Energy_grid_absolute.npy")
    kweights = np.load(DATA / "kweights_xy.npy")
    N_orb = H_k_stack.shape[1]
    SL_gamma = np.load(DATA / "Sigma_L_stack.npy")
    n_lead = int(SL_gamma.shape[1])

    # CLI option: pass --gamma to skip k summation (much faster smoke test)
    use_gamma_only = ("--gamma" in sys.argv)
    if use_gamma_only:
        H_k_stack = data.H_device[None, ...]
        S_k_stack = data.S_device[None, ...]
        kweights = np.array([1.0])
        print("  [--gamma] Using Gamma-only H_device (single k-point)")
    n_k = H_k_stack.shape[0]

    print(f"  n_k={n_k}, N_orb={N_orb}, n_atoms={n_atoms}, n_lead={n_lead}")
    print(f"  Ef={Ef:.6f} eV")
    print(f"  NdNa: L={NdNa_L:+.5f}, R={NdNa_R:+.5f}")

    mulliken_qatk = np.load(DATA / "mulliken_qatk_per_atom.npy").astype(float)

    # Build NdNa_doping per-atom array (in same convention as QATK Mulliken,
    # i.e. spin-summed per atom):
    NdNa_doping = np.zeros(n_atoms)
    # First half = p-type, second half = n-type per QATK's qatk_PN_junction.py
    NdNa_doping[: n_atoms // 2] = NdNa_L
    NdNa_doping[n_atoms // 2:] = NdNa_R
    print(f"  NdNa_doping range: [{NdNa_doping.min():+.5f}, "
          f"{NdNa_doping.max():+.5f}]")

    # Zero phi everywhere
    phi_orb_zero = np.zeros(N_orb, dtype=float)
    E_min = -14.0
    E_max = Ef + 0.05

    print(f"\nRunning k-resolved NEGF at phi=0, energy_shift=0 ({n_k} k-points)...")
    print(f"  Contour: E_min={E_min:.2f}, E_max={E_max:.4f}")
    n_orb_total = np.zeros(N_orb, dtype=float)

    for ik in range(n_k):
        print(f"  k {ik+1}/{n_k} (weight={kweights[ik]:.4f})...", end=" ",
              flush=True)
        sigma_fn_k = build_sr_sigma_fn_for_k(
            H_k_stack[ik], S_k_stack[ik], n_lead, E_grid)
        n_k_orb, _, _, _ = negf_density_si_contour(
            phi_orb=phi_orb_zero,
            mu_L=Ef,
            mu_R=Ef,
            sigma_fn=sigma_fn_k,
            H_dev=H_k_stack[ik],
            S_dev=S_k_stack[ik],
            E_window=(E_min, E_max),
            eta=1e-3,
            contour_center=0.5 * (E_min + E_max),
            contour_radius=0.5 * (E_max - E_min),
            contour_points=64,
            mu_ref=Ef,
            energy_shift_L=0.0,
            energy_shift_R=0.0,
            equilibrium_method="upper_arc",
            n_workers=1,
            verbose=False,
        )
        n_orb_total += kweights[ik] * n_k_orb
        n_atom_k = 2 * n_k_orb.reshape(n_atoms, orbs_per_atom).sum(axis=1)
        print(f"sum(n_atom)={n_atom_k.sum():.2f}")

    n_atom_NEGF = 2 * n_orb_total.reshape(n_atoms, orbs_per_atom).sum(axis=1)
    n_atom_predict = n_atom_NEGF + NdNa_doping

    print("\n" + "=" * 88)
    print("Per-atom electron count (spin-degenerate)")
    print("=" * 88)
    print(f"{'atom':>4s} {'z(A)':>7s} {'QATK_DM':>8s} {'n_NEGF':>8s} "
          f"{'NdNa':>9s} {'n+NdNa':>9s} {'err':>9s}")
    print("-" * 88)
    for i in z_order:
        err = n_atom_predict[i] - mulliken_qatk[i]
        marker = "  " if abs(err) < 0.001 else " *"
        print(f"{i:4d} {z[i]:7.2f} {mulliken_qatk[i]:8.5f} "
              f"{n_atom_NEGF[i]:8.5f} {NdNa_doping[i]:+9.5f} "
              f"{n_atom_predict[i]:9.5f} {err:+9.5f}{marker}")

    err = n_atom_predict - mulliken_qatk
    rms = float(np.sqrt(np.mean(err ** 2)))
    max_abs = float(np.max(np.abs(err)))
    interior = slice(4, n_atoms - 4)
    rms_int = float(np.sqrt(np.mean(err[interior] ** 2)))
    max_int = float(np.max(np.abs(err[interior])))

    print("-" * 88)
    print(f"FULL:     RMS={rms:.6f}  Max={max_abs:.6f}  e/atom")
    print(f"INTERIOR: RMS={rms_int:.6f}  Max={max_int:.6f}  e/atom "
          f"(atoms 4..{n_atoms-5})")
    print()
    print("Comparison with the current 'rigid band shift' convention "
          "(error ~35 me/atom):")
    print(f"  This test should give errors << 35 me/atom if the convention "
          "is correct.")

    # Save results
    out = HERE / "plots" / "iters" / "zero_phi_negf_results.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out,
             z=z, z_order=z_order,
             n_atom_NEGF=n_atom_NEGF,
             NdNa_doping=NdNa_doping,
             n_atom_predict=n_atom_predict,
             mulliken_qatk=mulliken_qatk,
             rms=rms, max_abs=max_abs,
             rms_int=rms_int, max_int=max_int)
    print(f"\nSaved: {out}")

    # Plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    ax1.plot(z[z_order], mulliken_qatk[z_order], "k-", lw=2,
             label="QATK Mulliken")
    ax1.plot(z[z_order], n_atom_predict[z_order], "C0--", lw=1.5,
             label=f"n_NEGF + NdNa (zero-phi)  RMS_int={rms_int*1e3:.2f} me")
    ax1.plot(z[z_order], n_atom_NEGF[z_order], "C2:", lw=1.0,
             label="n_NEGF (no NdNa)")
    ax1.set_ylabel("n per atom")
    ax1.legend(fontsize=9)
    ax1.set_title("Zero-phi NEGF + NdNa  vs  QATK Mulliken (no SCF, static)")
    ax1.grid(alpha=0.3)
    ax2.plot(z[z_order], (n_atom_predict - mulliken_qatk)[z_order] * 1e3,
             "C0-", lw=1.2, label="(n_NEGF + NdNa) - QATK [me/atom]")
    ax2.axhline(0, color="k", lw=0.5)
    ax2.set_xlabel("z (A)")
    ax2.set_ylabel("error (me/atom)")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plot_path = HERE / "plots" / "iters" / "zero_phi_negf_comparison.png"
    plt.savefig(plot_path, dpi=150)
    print(f"Plot: {plot_path}")


if __name__ == "__main__":
    main()
