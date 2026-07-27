#!/usr/bin/env python3
"""Test where the boundary spike comes from:
  (1) Real-axis quadrature with Berkeley Sancho-Rubio Sigma
  (2) Upper-arc with Berkeley Sancho-Rubio Sigma (= our current setup)
  (3) Real-axis with QATK saved Sigma (=0 outside [-3.4, +4.6])
If (1) has no spike but (2) does -> upper-arc bug. If (3) cleans it -> SR bug.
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


def make_qatk_sigma_fn(data_dir):
    """Return sigma_fn that uses QATK saved Sigma in [-3.4, +4.6], else 0."""
    sL = np.load(data_dir / "Sigma_L_stack.npy")
    sR = np.load(data_dir / "Sigma_R_stack.npy")
    Eg = np.load(data_dir / "Energy_grid_absolute.npy")
    n = sL.shape[1]

    def sigma_fn(E_query, lead):
        E_real = float(np.real(E_query))
        if E_real < Eg[0] or E_real > Eg[-1]:
            return np.zeros((n, n), dtype=np.complex128)
        idx = np.clip(np.searchsorted(Eg, E_real), 1, Eg.size - 1)
        E_lo, E_hi = Eg[idx - 1], Eg[idx]
        frac = (E_real - E_lo) / max(E_hi - E_lo, 1e-30)
        stack = sL if str(lead).upper() == "L" else sR
        return ((1.0 - frac) * stack[idx - 1] + frac * stack[idx]
                ).astype(np.complex128)
    return sigma_fn


def run(label, *, phi_atom, sigma_fn, Ef, energy_shift_L, energy_shift_R,
        method, H, S, n_atoms, orbs_per_atom, contour_points=256,
        E_min=-14.0, E_max=None):
    if E_max is None:
        E_max = Ef + 0.05
    print(f"\n=== {label} ===")
    phi_orb = np.repeat(phi_atom / V0, orbs_per_atom)

    common = dict(
        phi_orb=phi_orb,
        mu_L=Ef, mu_R=Ef,
        sigma_fn=sigma_fn,
        H_dev=H, S_dev=S,
        E_window=(E_min, E_max),
        eta=1e-3,
        contour_points=contour_points,
        mu_ref=Ef,
        energy_shift_L=energy_shift_L,
        energy_shift_R=energy_shift_R,
        n_workers=16,
        verbose=False,
    )
    if method == "upper_arc":
        common.update(dict(
            contour_center=0.5 * (E_min + E_max),
            contour_radius=0.5 * (E_max - E_min),
            equilibrium_method="upper_arc",
        ))
    else:
        # Real-axis: explicit grid
        n_pts = 2048
        E_re = np.linspace(E_min, Ef + 10 * KT, n_pts)
        dE = E_re[1] - E_re[0]
        fd = 1.0 / (1.0 + np.exp((E_re - Ef) / KT))
        weights = dE * fd
        contour_E = E_re.astype(np.complex128) + 1j * 1e-3
        common.update(dict(
            contour_center=0.0, contour_radius=1.0,
            equilibrium_method="real_axis",
            contour_E=contour_E,
            contour_weights=weights,
        ))
    res = negf_density_si_contour(**common)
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
    phi_L_b, phi_R_b = res_L.phi_bulk_V, res_R.phi_bulk_V
    print(f"phi_L_b = {phi_L_b:+.4f}, phi_R_b = {phi_R_b:+.4f}")

    # Re-referenced QATK phi (in Berkeley's convention)
    phi_re = phi_qatk + (phi_L_b - phi_qatk[z_order[:8]].mean())

    # Sigma functions
    sigma_sr = load_sancho_rubio_leads_from_silicon_data(DATA).sigma_fn()
    sigma_qatk = make_qatk_sigma_fn(DATA)

    # ---- Run all 4 configurations ----
    results = {}

    results["1_SR_uparc"] = run(
        "(1) SR Sigma + upper-arc contour (current setup)",
        phi_atom=phi_re, sigma_fn=sigma_sr, Ef=Ef,
        energy_shift_L=phi_L_b, energy_shift_R=phi_R_b,
        method="upper_arc", H=H, S=S,
        n_atoms=n_atoms, orbs_per_atom=orbs_per_atom)

    results["2_SR_realaxis"] = run(
        "(2) SR Sigma + real-axis quadrature",
        phi_atom=phi_re, sigma_fn=sigma_sr, Ef=Ef,
        energy_shift_L=phi_L_b, energy_shift_R=phi_R_b,
        method="real_axis", H=H, S=S,
        n_atoms=n_atoms, orbs_per_atom=orbs_per_atom)

    # For QATK Sigma, contour energy can only span [-3.4, +4.6] = QATK saved range.
    # Truncating contour to QATK range means we LOSE valence band states below
    # -3.4 eV, which causes undercount. So this is a "boundary diagnostic" only.
    Eg_qatk = np.load(DATA / "Energy_grid_absolute.npy")
    E_min_qatk = float(Eg_qatk.min())
    E_max_qatk = Ef + 0.05
    print(f"\nNote: QATK Sigma range = [{Eg_qatk.min():.3f}, {Eg_qatk.max():.3f}] eV")
    print(f"      Truncating contour to that range (will undercount VB)")

    results["3_QATK_uparc_truncated"] = run(
        "(3) QATK Sigma + upper-arc contour [QATK range only, undercounts VB]",
        phi_atom=phi_re, sigma_fn=sigma_qatk, Ef=Ef,
        energy_shift_L=phi_L_b, energy_shift_R=phi_R_b,
        method="upper_arc", H=H, S=S,
        n_atoms=n_atoms, orbs_per_atom=orbs_per_atom,
        E_min=E_min_qatk, E_max=E_max_qatk)

    results["4_QATK_realaxis_truncated"] = run(
        "(4) QATK Sigma + real-axis quadrature [QATK range only]",
        phi_atom=phi_re, sigma_fn=sigma_qatk, Ef=Ef,
        energy_shift_L=phi_L_b, energy_shift_R=phi_R_b,
        method="real_axis", H=H, S=S,
        n_atoms=n_atoms, orbs_per_atom=orbs_per_atom,
        E_min=E_min_qatk, E_max=E_max_qatk)

    print("\n" + "=" * 90)
    print(f"{'config':>30s} | atom 0 | atom 51 | atom 95 | atom 103 | "
          f"L_ext | N_bulk | R_ext | TOTAL")
    print("-" * 90)
    print(f"{'QATK Mulliken':>30s} | "
          f"{mulliken_qatk[z_order[0]]:>6.3f} | "
          f"{mulliken_qatk[z_order[51]]:>7.3f} | "
          f"{mulliken_qatk[z_order[95]]:>7.3f} | "
          f"{mulliken_qatk[z_order[103]]:>8.3f} | "
          f"{mulliken_qatk[z<11].mean():>5.3f} | "
          f"{mulliken_qatk[(z>75)&(z<128)].mean():>6.3f} | "
          f"{mulliken_qatk[z>128].mean():>5.3f} | "
          f"{mulliken_qatk.sum():>6.2f}")
    for label, n in results.items():
        print(f"{label:>30s} | "
              f"{n[z_order[0]]:>6.3f} | "
              f"{n[z_order[51]]:>7.3f} | "
              f"{n[z_order[95]]:>7.3f} | "
              f"{n[z_order[103]]:>8.3f} | "
              f"{n[z<11].mean():>5.3f} | "
              f"{n[(z>75)&(z<128)].mean():>6.3f} | "
              f"{n[z>128].mean():>5.3f} | "
              f"{n.sum():>6.2f}")

    # Plot
    out = HERE / "plots" / "test_method_vs_sigma"
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for label, n in results.items():
        axes[0].plot(z, n, "o-", alpha=0.6, label=label, markersize=4)
        axes[1].plot(z, n - mulliken_qatk, "o-", alpha=0.6, label=label,
                    markersize=4)
    axes[0].plot(z, mulliken_qatk, "ks-", alpha=0.4, label="QATK Mulliken")
    axes[0].axhline(4.0, color="gray", linestyle=":", alpha=0.5)
    axes[1].axhline(0.0, color="k", linestyle="-", alpha=0.5)
    axes[0].set_ylabel("n / atom")
    axes[1].set_ylabel("Berkeley - QATK")
    axes[1].set_xlabel("z (A)")
    for ax in axes:
        ax.legend(fontsize=8, loc="best")
        ax.grid(True, alpha=0.3)
    axes[0].set_title("Boundary spike diagnostic: method × Sigma source")
    plt.tight_layout()
    plt.savefig(out / "comparison.png", dpi=120)
    print(f"\nSaved plot: {out/'comparison.png'}")


if __name__ == "__main__":
    main()
