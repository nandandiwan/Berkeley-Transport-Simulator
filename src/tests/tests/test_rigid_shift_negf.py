#!/usr/bin/env python3
"""Test: rigid-shift NEGF with QATK's phi vs zero-phi NEGF, both with matched
lead self-energies, evaluated against QATK's reported Mulliken populations.

The 700x improvement reported by ``test_zero_phi_negf.py`` was measured
against a *naive* rigid-shift baseline that left ``energy_shift_L =
energy_shift_R = 0`` while applying ``phi_qatk`` rigidly to the device.
This test compares three configurations on equal footing:

    A) zero-phi:        phi_orb = 0,   energy_shift = 0
    B) naive rigid:     phi_orb = phi_qatk,   energy_shift = 0
    C) matched rigid:   phi_orb = phi_qatk,
                        energy_shift_L = phi_L_qatk_avg (in V/eV),
                        energy_shift_R = phi_R_qatk_avg

Configuration (C) is QATK's actual convention (each electrode carries its
own DopingCompensationCharge whose self-consistent bulk potential ends up
shifting both H and Sigma_lead in lock-step). If (C) reproduces QATK's
Mulliken at the level of (A), we should switch the SCF to rigid-shift +
matched lead shifts and let NEGF provide the screening response that
zero-phi was missing.

Run with --gamma to skip k-summation for a quick smoke test.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
DATA = (HERE.parent / "DFT_data" / "TB_pn_junction_2e19").resolve()

from si_data import load_pn_junction_data
from lead_self_energy import sancho_rubio_leads_from_device_blocks
from negf_si import negf_density_si_contour
from negf_functions import V0


def build_sigma_fn_for_k(H_dev_k, S_dev_k, n_lead, E_grid):
    leads = sancho_rubio_leads_from_device_blocks(
        E_grid, H_dev_k, S_dev_k, n_lead)
    return leads.sigma_fn()


def run_one_config(label, phi_orb, energy_shift_L, energy_shift_R,
                    H_k_stack, S_k_stack, kweights, E_grid, Ef,
                    n_atoms, orbs_per_atom, NdNa_doping):
    n_k, N_orb = H_k_stack.shape[0], H_k_stack.shape[1]
    n_lead = N_orb  # placeholder; filled in below
    SL_gamma = np.load(DATA / "Sigma_L_stack.npy")
    n_lead = int(SL_gamma.shape[1])
    E_min, E_max = -14.0, Ef + 0.05
    n_orb_total = np.zeros(N_orb, dtype=float)
    for ik in range(n_k):
        sigma_fn_k = build_sigma_fn_for_k(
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
            contour_points=64,
            mu_ref=Ef,
            energy_shift_L=energy_shift_L,
            energy_shift_R=energy_shift_R,
            equilibrium_method="upper_arc",
            n_workers=1,
            verbose=False,
        )
        n_orb_total += kweights[ik] * n_k_orb
        print(f"  [{label}] k {ik+1}/{n_k}: weight={kweights[ik]:.4f}",
              flush=True)
    n_atom_NEGF = 2 * n_orb_total.reshape(n_atoms, orbs_per_atom).sum(axis=1)
    n_atom_predict = n_atom_NEGF + NdNa_doping
    return n_atom_NEGF, n_atom_predict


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

    use_gamma_only = ("--gamma" in sys.argv)
    if use_gamma_only:
        H_k_stack = data.H_device[None, ...]
        S_k_stack = data.S_device[None, ...]
        kweights = np.array([1.0])
        print("  [--gamma] single k-point smoke test")
    n_k = H_k_stack.shape[0]

    phi_qatk = np.load(DATA / "phi_qatk_atom_V.npy").astype(float)
    mulliken_qatk = np.load(DATA / "mulliken_qatk_per_atom.npy").astype(float)

    NdNa_doping = np.zeros(n_atoms)
    NdNa_doping[: n_atoms // 2] = NdNa_L
    NdNa_doping[n_atoms // 2:] = NdNa_R

    phi_orb_qatk = np.repeat(phi_qatk, orbs_per_atom) / V0
    phi_orb_zero = np.zeros(N_orb, dtype=float)

    phi_L_avg = float(phi_qatk[z_order[:8]].mean())
    phi_R_avg = float(phi_qatk[z_order[-8:]].mean())

    print(f"  n_k={n_k}, N_orb={N_orb}, n_atoms={n_atoms}, Ef={Ef:.4f} eV")
    print(f"  phi_qatk: L_avg={phi_L_avg:+.4f} V, R_avg={phi_R_avg:+.4f} V "
          f"(Vbi={phi_R_avg-phi_L_avg:+.4f} V)")
    print(f"  NdNa: L={NdNa_L:+.5f}, R={NdNa_R:+.5f}")

    print("\n--- A: zero-phi, no shifts ---")
    nA_NEGF, nA_pred = run_one_config(
        "A_zero", phi_orb_zero, 0.0, 0.0,
        H_k_stack, S_k_stack, kweights, E_grid, Ef,
        n_atoms, orbs_per_atom, NdNa_doping)

    print("\n--- B: rigid phi_qatk, no shifts (NAIVE baseline) ---")
    nB_NEGF, nB_pred = run_one_config(
        "B_naive", phi_orb_qatk, 0.0, 0.0,
        H_k_stack, S_k_stack, kweights, E_grid, Ef,
        n_atoms, orbs_per_atom, NdNa_doping)

    print(f"\n--- C: rigid phi_qatk, shifts L={phi_L_avg:+.4f}, "
          f"R={phi_R_avg:+.4f} (MATCHED) ---")
    nC_NEGF, nC_pred = run_one_config(
        "C_matched", phi_orb_qatk, phi_L_avg, phi_R_avg,
        H_k_stack, S_k_stack, kweights, E_grid, Ef,
        n_atoms, orbs_per_atom, NdNa_doping)

    interior = slice(4, n_atoms - 4)

    def stats(name, pred):
        err = pred - mulliken_qatk
        rms = float(np.sqrt(np.mean(err ** 2)))
        mx = float(np.max(np.abs(err)))
        rms_i = float(np.sqrt(np.mean(err[interior] ** 2)))
        mx_i = float(np.max(np.abs(err[interior])))
        print(f"  {name}:  RMS={rms*1e3:7.3f} me/atom  Max={mx*1e3:7.3f} me  "
              f"|  INT RMS={rms_i*1e3:7.3f} me  Max={mx_i*1e3:7.3f} me")
        return err

    print("\n" + "=" * 78)
    print("Mulliken vs QATK reference (per-atom electron count, spin-summed)")
    print("=" * 78)
    errA = stats("A zero-phi      ", nA_pred)
    errB = stats("B naive rigid   ", nB_pred)
    errC = stats("C matched rigid ", nC_pred)

    print("\nBulk averages:")
    p_slice = z_order[4:48]
    n_slice = z_order[56:100]
    for label, arr in [("QATK    ", mulliken_qatk),
                        ("A_zero  ", nA_pred),
                        ("B_naive ", nB_pred),
                        ("C_match ", nC_pred)]:
        print(f"  {label}: p-bulk avg={arr[p_slice].mean():.5f}  "
              f"n-bulk avg={arr[n_slice].mean():.5f}  "
              f"(n-p)={arr[n_slice].mean()-arr[p_slice].mean():+.5f}")

    out_dir = HERE / "plots" / "iters"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "rigid_shift_negf_compare.npz",
             z=z, z_order=z_order,
             phi_qatk=phi_qatk, mulliken_qatk=mulliken_qatk,
             nA_NEGF=nA_NEGF, nA_pred=nA_pred,
             nB_NEGF=nB_NEGF, nB_pred=nB_pred,
             nC_NEGF=nC_NEGF, nC_pred=nC_pred,
             phi_L_avg=phi_L_avg, phi_R_avg=phi_R_avg)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True)
    ax1, ax2 = axes
    ax1.plot(z[z_order], mulliken_qatk[z_order], "k-", lw=2.0, label="QATK Mulliken")
    ax1.plot(z[z_order], nA_pred[z_order], "C0--", lw=1.4,
             label=f"A zero-phi (RMS_int={np.sqrt(np.mean(errA[interior]**2))*1e3:.2f} me)")
    ax1.plot(z[z_order], nB_pred[z_order], "C1--", lw=1.0,
             label=f"B naive rigid (RMS_int={np.sqrt(np.mean(errB[interior]**2))*1e3:.2f} me)")
    ax1.plot(z[z_order], nC_pred[z_order], "C2--", lw=1.4,
             label=f"C matched rigid (RMS_int={np.sqrt(np.mean(errC[interior]**2))*1e3:.2f} me)")
    ax1.set_ylabel("Mulliken (e/atom, spin-summed)")
    ax1.set_title("Three NEGF configurations vs QATK Mulliken")
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)

    ax2.plot(z[z_order], errA[z_order] * 1e3, "C0-", lw=1.2, label="A zero-phi")
    ax2.plot(z[z_order], errB[z_order] * 1e3, "C1-", lw=1.0, label="B naive rigid")
    ax2.plot(z[z_order], errC[z_order] * 1e3, "C2-", lw=1.4, label="C matched rigid")
    ax2.axhline(0, color="k", lw=0.5)
    ax2.set_xlabel("z (A)")
    ax2.set_ylabel("error (me/atom)")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "rigid_shift_negf_compare.png", dpi=140)
    print(f"\nSaved: {out_dir / 'rigid_shift_negf_compare.png'}")


if __name__ == "__main__":
    main()
