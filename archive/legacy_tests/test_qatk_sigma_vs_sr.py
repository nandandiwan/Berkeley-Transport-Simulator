#!/usr/bin/env python3
"""Test: use QATK's exact Sigma where available, Berkeley's Sancho-Rubio elsewhere.

QATK saves Sigma_L_stack / Sigma_R_stack on a 401-point energy grid spanning
roughly [Ef-4, Ef+4] eV. Outside this range, Sigma decays toward zero (no
states in the lead) so Berkeley's Sancho-Rubio is fine for the deep
valence band.

Hypothesis: if Berkeley's Sancho-Rubio Sigma is even slightly different
from QATK's exact one, the boundary atoms (which couple to the lead via
Sigma) will mis-occupy. A hybrid Sigma should pin down whether the
boundary spikes come from a Sancho-Rubio mismatch.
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


def make_hybrid_sigma_fn(sigma_qatk_L, sigma_qatk_R, E_grid_qatk, sigma_sr_fn,
                          *, label="hybrid"):
    """Sigma_fn that returns QATK's Sigma in [E_min, E_max] and SR's outside.

    Useful values are linearly interpolated; outside the QATK range we fall
    back to Sancho-Rubio (which is itself robust to deep complex z).
    """
    E_min = float(np.min(np.real(E_grid_qatk)))
    E_max = float(np.max(np.real(E_grid_qatk)))

    def _interp(E_real, lead):
        idx = np.clip(np.searchsorted(E_grid_qatk, E_real), 1,
                      E_grid_qatk.size - 1)
        E_lo, E_hi = E_grid_qatk[idx - 1], E_grid_qatk[idx]
        frac = (E_real - E_lo) / max(E_hi - E_lo, 1e-30)
        stack = sigma_qatk_L if str(lead).upper() == "L" else sigma_qatk_R
        return ((1.0 - frac) * stack[idx - 1] + frac * stack[idx]
                ).astype(np.complex128)

    def sigma_fn(E_query, lead):
        E_real = float(np.real(E_query))
        if E_min <= E_real <= E_max and abs(np.imag(E_query)) < 0.05:
            # QATK's saved Sigma is for real E only with small eta. For our
            # deep-contour complex z (Im z > 0.05 eV), the Sancho-Rubio
            # iteration is robust; use it.
            return _interp(E_real, lead)
        return sigma_sr_fn(E_query, lead)

    return sigma_fn


def run_negf_at_phi(phi_atom, *, H, S, sigma_fn, Ef, n_atoms, orbs_per_atom,
                   energy_shift_L, energy_shift_R, n_workers=16, label=""):
    print(f"  [{label}] starting NEGF...")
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
        n_workers=n_workers,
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

    # Berkeley lead-bulk SCF
    kres = lead_principal_layer_blocks_kresolved(data)
    blocks, kweights = kres
    res_R = solve_lead_bulk_scf(
        H00=blocks['R'][0], S00=blocks['R'][3],
        H01=blocks['R'][1], S01=blocks['R'][4],
        NdNa_per_atom=NdNa_R, mu_lead_eV=Ef, KT_eV=KT,
        kweights=kweights, n_kz=64, side='R', orbs_per_atom=10)
    res_L = solve_lead_bulk_scf(
        H00=blocks['L'][0], S00=blocks['L'][3],
        H01=blocks['L'][1], S01=blocks['L'][4],
        NdNa_per_atom=NdNa_L, mu_lead_eV=Ef, KT_eV=KT,
        kweights=kweights, n_kz=64, side='L', orbs_per_atom=10)
    phi_L_b = res_L.phi_bulk_V
    phi_R_b = res_R.phi_bulk_V
    print(f"Berkeley lead-bulk SCF: phi_L={phi_L_b:+.4f}, phi_R={phi_R_b:+.4f}")
    print(f"QATK reported:          phi_L={phi_qatk_L:+.4f}, phi_R={phi_qatk_R:+.4f}")

    # Re-referenced QATK phi
    phi_re = phi_qatk + (phi_L_b - phi_qatk_L)

    # Sancho-Rubio sigma_fn
    leads = load_sancho_rubio_leads_from_silicon_data(DATA)
    sigma_sr = leads.sigma_fn()

    # QATK exact Sigma (real-axis grid)
    sigma_qatk_L = np.load(DATA / "Sigma_L_stack.npy")
    sigma_qatk_R = np.load(DATA / "Sigma_R_stack.npy")
    E_grid_qatk = np.load(DATA / "Energy_grid_absolute.npy")
    print(f"QATK Sigma E range: [{E_grid_qatk.min():+.3f}, "
          f"{E_grid_qatk.max():+.3f}] eV")

    # Hybrid sigma_fn
    sigma_hybrid = make_hybrid_sigma_fn(
        sigma_qatk_L, sigma_qatk_R, E_grid_qatk, sigma_sr)

    # The hybrid sigma_fn doesn't use energy_shift natively (it uses raw
    # interpolation on QATK's grid in absolute energy). For QATK's saved
    # Sigma, the "shift" is built-in (= computed at QATK's converged lead
    # phi). So energy_shift = 0 for QATK part. But we must use phi_qatk
    # directly (not re-referenced) so the H_eff and Sigma are in the same
    # frame.
    print()
    print("=" * 72)
    print("Run 1: SR Sigma + re-ref phi (= our 'good' bulk-match config)")
    print("=" * 72)
    n_sr = run_negf_at_phi(
        phi_re, H=H, S=S, sigma_fn=sigma_sr, Ef=Ef,
        n_atoms=n_atoms, orbs_per_atom=orbs_per_atom,
        energy_shift_L=phi_L_b, energy_shift_R=phi_R_b,
        label="SR-rerefphi")

    print()
    print("=" * 72)
    print("Run 2: QATK Sigma + QATK phi (no shift, no re-ref)")
    print("=" * 72)
    # QATK's Sigma is at QATK's lead phi already. To use it with H_dev,
    # we need to apply QATK's phi to H_dev (no re-reference, no Sigma shift).
    n_qatk = run_negf_at_phi(
        phi_qatk, H=H, S=S, sigma_fn=sigma_hybrid, Ef=Ef,
        n_atoms=n_atoms, orbs_per_atom=orbs_per_atom,
        energy_shift_L=0.0, energy_shift_R=0.0,
        label="QATK-Sigma+QATK-phi")

    # Compare
    print()
    print("=" * 78)
    print(f"{'region':>8s} | {'QATK_Mu':>10s} | {'SR (rerefphi)':>15s} | "
          f"{'QATK_Sigma+QATK_phi':>22s}")
    masks = [
        ("L_ext", z < 11),
        ("L_dep", (z > 11) & (z < 65)),
        ("N_dep", (z > 75) & (z < 128)),
        ("R_ext", z > 128),
    ]
    for name, m in masks:
        qm = float(mulliken_qatk[m].mean())
        sm = float(n_sr[m].mean())
        hm = float(n_qatk[m].mean())
        print(f"{name:>8s} | {qm:>10.5f} | {sm:>+15.5f} ({sm-qm:+.5f}) | "
              f"{hm:>+22.5f} ({hm-qm:+.5f})")
    print()
    print(f"Total electrons:  Berkeley_SR={n_sr.sum():.3f}, "
          f"QATK_Sigma={n_qatk.sum():.3f}, QATK_Mulliken={mulliken_qatk.sum():.3f}")

    # Plot
    out_dir = HERE / "plots" / "test_qatk_sigma"
    out_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(z, mulliken_qatk, "s-", color="C0", alpha=0.7, label="QATK Mulliken")
    ax.plot(z, n_sr, "o-", color="C1", alpha=0.7,
            label="Berkeley NEGF (SR Sigma + re-ref phi)")
    ax.plot(z, n_qatk, "^-", color="C2", alpha=0.7,
            label="Berkeley NEGF (QATK Sigma + QATK phi)")
    ax.axhline(4.0, color="k", linestyle=":", alpha=0.5)
    ax.set_xlabel("z (A)")
    ax.set_ylabel("n / atom")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    ax.set_title("Density vs QATK Mulliken: Sancho-Rubio vs QATK exact Sigma")
    plt.tight_layout()
    plt.savefig(out_dir / "comparison.png", dpi=120)
    print(f"Saved plot: {out_dir/'comparison.png'}")


if __name__ == "__main__":
    main()
