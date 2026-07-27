#!/usr/bin/env python3
"""Test: stretch QATK phi shape to Berkeley's V_bi and see if boundaries clean up.

Hypothesis: Berkeley's lead-bulk SCF says V_bi=+1.233 V; QATK reports +1.111 V.
If we stretch QATK's phi(z) shape so the L/R extensions match Berkeley's
expected bulk values exactly, the boundary oscillations should disappear.

Three test cases:
  (A) Re-reference QATK phi (preserve V_bi=+1.111 V): boundaries off by 0.12 V on R
  (B) Stretch QATK phi to V_bi=+1.233 V: boundaries match exactly
  (C) Use phi from a step-function (only ext at phi_bulk, junction in middle)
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
    load_sancho_rubio_leads_from_silicon_data,
)
from lead_bulk_scf import solve_lead_bulk_scf
from negf_si import negf_density_si_contour
from negf_functions import V0, KT


def run_negf_at_phi(phi_atom, *, H, S, sigma_fn, Ef, n_atoms, orbs_per_atom,
                   energy_shift_L, energy_shift_R, label):
    print(f"\n--- {label} ---")
    phi_orb = np.repeat(phi_atom / V0, orbs_per_atom)
    res = negf_density_si_contour(
        phi_orb=phi_orb,
        mu_L=Ef, mu_R=Ef,
        sigma_fn=sigma_fn,
        H_dev=H, S_dev=S,
        E_window=(-14.0, Ef + 0.05),
        eta=1e-3,
        contour_center=0.5 * (-14.0 + Ef + 0.05),
        contour_radius=0.5 * (Ef + 0.05 - (-14.0)),
        contour_points=256,
        mu_ref=Ef,
        energy_shift_L=energy_shift_L,
        energy_shift_R=energy_shift_R,
        equilibrium_method="upper_arc",
        n_workers=16,
        verbose=False,
    )
    n_orb = res[0]
    return 2 * n_orb.reshape(n_atoms, orbs_per_atom).sum(axis=1)


def main():
    data = load_pn_junction_data(DATA)
    Ef = float(data.metadata["fermi_level_eV"])
    NdNa_R = float(data.metadata["doping_compensation_per_atom"]["n_type"])
    NdNa_L = float(data.metadata["doping_compensation_per_atom"]["p_type"])
    H, S = data.H_device, data.S_device
    orbs_per_atom = data.orbs_per_atom or 10
    n_atoms = H.shape[0] // orbs_per_atom
    coords = np.asarray(data.coords_all)[:n_atoms]
    z = coords[:, 2]
    z_order = np.argsort(z)

    phi_qatk = np.load(DATA / "phi_qatk_atom_V.npy").astype(float)
    mulliken_qatk = np.load(DATA / "mulliken_qatk_per_atom.npy").astype(float)
    phi_qatk_L = float(phi_qatk[z_order[:8]].mean())
    phi_qatk_R = float(phi_qatk[z_order[-8:]].mean())
    Vbi_qatk = phi_qatk_R - phi_qatk_L
    print(f"QATK: phi_L_avg={phi_qatk_L:+.4f}, phi_R_avg={phi_qatk_R:+.4f}, "
          f"V_bi={Vbi_qatk:+.4f}")

    # Berkeley lead-bulk SCF
    kres = lead_principal_layer_blocks_kresolved(data)
    blocks, kweights = kres
    res_R = solve_lead_bulk_scf(
        H00=blocks['R'][0], S00=blocks['R'][3],
        H01=blocks['R'][1], S01=blocks['R'][4],
        NdNa_per_atom=NdNa_R, mu_lead_eV=Ef, KT_eV=KT,
        kweights=kweights, n_kz=64, side='R', orbs_per_atom=10,
    )
    res_L = solve_lead_bulk_scf(
        H00=blocks['L'][0], S00=blocks['L'][3],
        H01=blocks['L'][1], S01=blocks['L'][4],
        NdNa_per_atom=NdNa_L, mu_lead_eV=Ef, KT_eV=KT,
        kweights=kweights, n_kz=64, side='L', orbs_per_atom=10,
    )
    phi_L_b = res_L.phi_bulk_V
    phi_R_b = res_R.phi_bulk_V
    Vbi_b = phi_R_b - phi_L_b
    print(f"Berkeley: phi_L_bulk={phi_L_b:+.4f}, phi_R_bulk={phi_R_b:+.4f}, "
          f"V_bi={Vbi_b:+.4f}")

    leads = load_sancho_rubio_leads_from_silicon_data(DATA)
    sigma_fn = leads.sigma_fn()

    # ---- Test A: Re-reference (preserve QATK V_bi) ----
    phi_A = phi_qatk + (phi_L_b - phi_qatk_L)
    n_A = run_negf_at_phi(
        phi_A, H=H, S=S, sigma_fn=sigma_fn, Ef=Ef,
        n_atoms=n_atoms, orbs_per_atom=orbs_per_atom,
        energy_shift_L=phi_L_b, energy_shift_R=phi_R_b,
        label="A: Re-reference (V_bi=QATK=+1.111, R-ext off by 0.12 V)")

    # ---- Test B: Stretch to Berkeley V_bi ----
    # phi(z) -> Berkeley: phi_L_b + (phi_qatk(z) - phi_qatk_L) * (V_bi_b / V_bi_qatk)
    scale = Vbi_b / Vbi_qatk
    phi_B = phi_L_b + (phi_qatk - phi_qatk_L) * scale
    n_B = run_negf_at_phi(
        phi_B, H=H, S=S, sigma_fn=sigma_fn, Ef=Ef,
        n_atoms=n_atoms, orbs_per_atom=orbs_per_atom,
        energy_shift_L=phi_L_b, energy_shift_R=phi_R_b,
        label=f"B: Stretch to Berkeley V_bi (scale={scale:.4f})")

    # ---- Compare ----
    print()
    print("=" * 78)
    print(f"{'region':>8s} | {'QATK':>8s} | {'A (re-ref)':>12s} | "
          f"{'B (stretch)':>14s}")
    masks = [
        ("L_ext", z < 11),
        ("P_bulk", (z > 12) & (z < 65)),
        ("N_bulk", (z > 75) & (z < 128)),
        ("R_ext", z > 128),
    ]
    for name, m in masks:
        qm = float(mulliken_qatk[m].mean())
        am = float(n_A[m].mean())
        bm = float(n_B[m].mean())
        print(f"{name:>8s} | {qm:>8.5f} | {am:>+12.5f} ({am-qm:+.5f}) | "
              f"{bm:>+12.5f} ({bm-qm:+.5f})")

    diff_A = n_A - mulliken_qatk
    diff_B = n_B - mulliken_qatk
    print()
    print(f"  A: ||diff||_inf = {np.max(np.abs(diff_A)):.4f}, "
          f"RMS = {np.sqrt(np.mean(diff_A**2)):.4f}, "
          f"sum = {n_A.sum():.3f}")
    print(f"  B: ||diff||_inf = {np.max(np.abs(diff_B)):.4f}, "
          f"RMS = {np.sqrt(np.mean(diff_B**2)):.4f}, "
          f"sum = {n_B.sum():.3f}")
    print(f"  QATK total = {mulliken_qatk.sum():.3f}")

    # Plot
    out_dir = HERE / "plots" / "test_vbi_stretch"
    out_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax = axes[0]
    ax.plot(z, phi_qatk, "o-", color="C0", alpha=0.7, label="QATK phi")
    ax.plot(z, phi_A, "s-", color="C1", alpha=0.7,
            label=f"A: re-ref (V_bi=+{Vbi_qatk:.3f})")
    ax.plot(z, phi_B, "^-", color="C2", alpha=0.7,
            label=f"B: stretch (V_bi=+{Vbi_b:.3f})")
    ax.axhline(phi_L_b, color="gray", linestyle=":", alpha=0.5,
               label=f"phi_L_bulk={phi_L_b:+.3f}")
    ax.axhline(phi_R_b, color="gray", linestyle=":", alpha=0.5,
               label=f"phi_R_bulk={phi_R_b:+.3f}")
    ax.set_ylabel("phi (V)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_title("phi profiles: re-referenced (A) vs Berkeley-V_bi-stretched (B)")

    ax = axes[1]
    ax.plot(z, mulliken_qatk, "s-", color="C0", alpha=0.7, label="QATK Mulliken")
    ax.plot(z, n_A, "o-", color="C1", alpha=0.7, label="A: Berkeley (re-ref)")
    ax.plot(z, n_B, "^-", color="C2", alpha=0.7,
            label="B: Berkeley (stretched)")
    ax.axhline(4.0, color="k", linestyle=":", alpha=0.5)
    ax.set_xlabel("z (A)")
    ax.set_ylabel("n / atom")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_title("Density: QATK vs Berkeley NEGF (two phi conventions)")
    plt.tight_layout()
    plt.savefig(out_dir / "comparison.png", dpi=120)
    print(f"  Saved plot: {out_dir/'comparison.png'}")


if __name__ == "__main__":
    main()
