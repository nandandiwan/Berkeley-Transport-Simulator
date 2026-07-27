#!/usr/bin/env python3
"""Test: use Berkeley's lead-bulk-SCF phi for Sigma shifts (not QATK's atom-phi).

The key insight from probe_lead_bulk_vs_qatk.py:
  - QATK reports phi_L=0, phi_R=+1.113 V (referenced to L bulk)
  - Berkeley's lead-bulk SCF says phi_L_bulk=-0.583, phi_R_bulk=+0.583 V
    (referenced to "neutral midgap")
  - V_bi (= phi_R - phi_L) is consistent: +1.113 vs +1.166 V

The Stage 4 baseline used QATK's atom phi as Sigma energy_shift, which is
inconsistent with Berkeley's bulk-lead bands. This test:
  1. Solves Berkeley's lead-bulk SCF -> phi_L_bulk_berkeley, phi_R_bulk_berkeley
  2. Re-references QATK's atom phi to Berkeley's convention by shifting:
       phi_orb_berkeley = phi_qatk - phi_qatk_L_avg + phi_L_bulk_berkeley
     so that phi_L_ext_avg matches Berkeley's expected bulk value.
  3. Uses Berkeley's bulk-SCF phi as energy_shift for Sigma.
  4. Runs Berkeley NEGF at this consistent phi profile.
  5. Compares to QATK Mulliken.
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


def main():
    print("=" * 72)
    print("Test: Berkeley lead-bulk-phi as energy_shift, with re-referenced phi_orb")
    print("=" * 72)

    data = load_pn_junction_data(DATA)
    Ef = float(data.metadata["fermi_level_eV"])
    NdNa_R = float(data.metadata["doping_compensation_per_atom"]["n_type"])
    NdNa_L = float(data.metadata["doping_compensation_per_atom"]["p_type"])
    H = data.H_device
    S = data.S_device
    orbs_per_atom = data.orbs_per_atom or 10
    n_atoms = H.shape[0] // orbs_per_atom
    coords = np.asarray(data.coords_all, dtype=float)[:n_atoms]
    z_atom = coords[:, 2]
    z_order = np.argsort(z_atom)

    phi_qatk = np.load(DATA / "phi_qatk_atom_V.npy").astype(float)
    mulliken_qatk = np.load(DATA / "mulliken_qatk_per_atom.npy").astype(float)
    phi_qatk_L_avg = float(phi_qatk[z_order[:8]].mean())
    phi_qatk_R_avg = float(phi_qatk[z_order[-8:]].mean())
    print(f"  Ef                    = {Ef:+.4f} eV")
    print(f"  QATK phi_L_avg        = {phi_qatk_L_avg:+.4f} V")
    print(f"  QATK phi_R_avg        = {phi_qatk_R_avg:+.4f} V")
    print(f"  QATK V_bi             = {phi_qatk_R_avg-phi_qatk_L_avg:+.4f} V")
    print()

    # Berkeley's lead-bulk SCF
    print("-" * 72)
    print("Solving Berkeley's lead-bulk SCF...")
    kres = lead_principal_layer_blocks_kresolved(data)
    blocks, kweights = kres
    H00_R, H01_R, _, S00_R, S01_R, _ = blocks["R"]
    H00_L, H01_L, _, S00_L, S01_L, _ = blocks["L"]

    res_R = solve_lead_bulk_scf(
        H00=H00_R, S00=S00_R, H01=H01_R, S01=S01_R,
        NdNa_per_atom=NdNa_R, mu_lead_eV=Ef, KT_eV=KT,
        kweights=kweights, n_kz=64, side="R", orbs_per_atom=10,
    )
    res_L = solve_lead_bulk_scf(
        H00=H00_L, S00=S00_L, H01=H01_L, S01=S01_L,
        NdNa_per_atom=NdNa_L, mu_lead_eV=Ef, KT_eV=KT,
        kweights=kweights, n_kz=64, side="L", orbs_per_atom=10,
    )
    phi_L_berkeley = res_L.phi_bulk_V
    phi_R_berkeley = res_R.phi_bulk_V
    Vbi_berkeley = phi_R_berkeley - phi_L_berkeley
    print(f"  Berkeley phi_L_bulk   = {phi_L_berkeley:+.4f} V")
    print(f"  Berkeley phi_R_bulk   = {phi_R_berkeley:+.4f} V")
    print(f"  Berkeley V_bi         = {Vbi_berkeley:+.4f} V")
    print(f"  V_bi consistency      = "
          f"{Vbi_berkeley - (phi_qatk_R_avg-phi_qatk_L_avg):+.4f} V "
          f"(should be ~0)")
    print()

    # Re-reference QATK's atom phi to Berkeley's convention.
    # We anchor the L extension to Berkeley's phi_L_bulk:
    #   phi_berkeley[i] = phi_qatk[i] - phi_qatk_L_avg + phi_L_berkeley
    phi_offset = phi_L_berkeley - phi_qatk_L_avg
    phi_berkeley_atom = phi_qatk + phi_offset
    print(f"  phi_offset (subtracted from QATK phi) = {-phi_offset:+.4f} V")
    print(f"  phi_berkeley_L_avg = "
          f"{phi_berkeley_atom[z_order[:8]].mean():+.4f} V "
          f"(matches Berkeley phi_L_bulk = {phi_L_berkeley:+.4f}? {'YES' if abs(phi_berkeley_atom[z_order[:8]].mean() - phi_L_berkeley) < 1e-6 else 'NO'})")
    print(f"  phi_berkeley_R_avg = "
          f"{phi_berkeley_atom[z_order[-8:]].mean():+.4f} V "
          f"(close to Berkeley phi_R_bulk = {phi_R_berkeley:+.4f}? "
          f"diff={abs(phi_berkeley_atom[z_order[-8:]].mean() - phi_R_berkeley):.4f})")
    print()

    # Run Berkeley NEGF.
    print("-" * 72)
    print("Running Berkeley NEGF at consistent phi profile...")
    leads = load_sancho_rubio_leads_from_silicon_data(DATA)
    sigma_fn = leads.sigma_fn()

    phi_orb = np.repeat(phi_berkeley_atom / V0, orbs_per_atom)
    E_min = -14.0
    E_max = Ef + 0.05
    contour_center = 0.5 * (E_min + E_max)
    contour_radius = 0.5 * (E_max - E_min)
    eta = 1e-3

    res = negf_density_si_contour(
        phi_orb=phi_orb,
        mu_L=Ef, mu_R=Ef,
        sigma_fn=sigma_fn,
        H_dev=H, S_dev=S,
        E_window=(E_min, E_max),
        eta=eta,
        contour_center=contour_center,
        contour_radius=contour_radius,
        contour_points=256,
        mu_ref=Ef,
        energy_shift_L=phi_L_berkeley,
        energy_shift_R=phi_R_berkeley,
        equilibrium_method="upper_arc",
        n_workers=16,
        verbose=False,
    )
    n_orb = res[0]
    n_atom_perspin = n_orb.reshape(n_atoms, orbs_per_atom).sum(axis=1)
    n_atom_total = 2 * n_atom_perspin

    # Compare regions vs QATK
    print()
    print("Regional comparison (Berkeley * 2 vs QATK Mulliken):")
    print(f"  {'region':>8s} | {'Berkeley':>10s} | {'QATK':>10s} | "
          f"{'diff':>10s}")
    masks = [
        ("L_ext", z_atom < 11),
        ("P_bulk", (z_atom > 12) & (z_atom < 65)),
        ("N_bulk", (z_atom > 75) & (z_atom < 128)),
        ("R_ext", z_atom > 128),
    ]
    for name, m in masks:
        nb = float(n_atom_total[m].mean())
        nq = float(mulliken_qatk[m].mean())
        print(f"  {name:>8s} | {nb:>10.5f} | {nq:>10.5f} | {nb-nq:>+10.5f}")
    print()
    diff = n_atom_total - mulliken_qatk
    print(f"  Total Berkeley electrons: {n_atom_total.sum():.3f}")
    print(f"  Total QATK     electrons: {mulliken_qatk.sum():.3f}")
    print(f"  ||diff||_inf  = {np.max(np.abs(diff)):.4f}")
    print(f"  ||diff||_RMS  = {np.sqrt(np.mean(diff**2)):.4f}")
    print(f"  ||diff||_mean = {diff.mean():+.4f}")

    # Save for plotting
    out = HERE / "plots" / "test_berkeley_phi_shift"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "n_atom_berkeley.npy", n_atom_total)
    np.save(out / "n_atom_qatk.npy", mulliken_qatk)
    np.save(out / "phi_berkeley_atom.npy", phi_berkeley_atom)
    np.save(out / "phi_qatk_atom.npy", phi_qatk)
    np.save(out / "z_atom.npy", z_atom)

    # Plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax = axes[0]
    ax.plot(z_atom, phi_qatk, "o-", label="QATK phi", color="C0", alpha=0.6)
    ax.plot(z_atom, phi_berkeley_atom, "s-", label="Berkeley phi (re-ref)",
            color="C1", alpha=0.6)
    ax.axhline(phi_L_berkeley, color="r", linestyle=":",
               label=f"phi_L_bulk_B={phi_L_berkeley:+.3f}")
    ax.axhline(phi_R_berkeley, color="r", linestyle=":",
               label=f"phi_R_bulk_B={phi_R_berkeley:+.3f}")
    ax.set_ylabel("phi (V)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title("Re-referenced phi profile (= QATK phi shifted to Berkeley convention)")

    ax = axes[1]
    ax.plot(z_atom, n_atom_total, "o-", label="Berkeley NEGF *2",
            color="C1", alpha=0.6)
    ax.plot(z_atom, mulliken_qatk, "s-", label="QATK Mulliken",
            color="C0", alpha=0.6)
    ax.axhline(4.0, color="k", linestyle=":", alpha=0.5, label="neutral=4")
    ax.set_xlabel("z (A)")
    ax.set_ylabel("n / atom")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title("Density: Berkeley NEGF (re-ref phi) vs QATK Mulliken")
    plt.tight_layout()
    plt.savefig(out / "comparison.png", dpi=120)
    print(f"  Saved plot: {out/'comparison.png'}")


if __name__ == "__main__":
    main()
