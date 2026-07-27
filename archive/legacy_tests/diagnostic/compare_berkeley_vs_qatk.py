#!/usr/bin/env python3
"""Compare Berkeley SCF state against the QATK reference.

Loads the latest Berkeley SCF state from ``plots/iters/latest_state.npz``
(updated by ``_build_snapshot_callback``) and the QATK reference data,
then plots the per-atom n_total and rho_phys on the same axes in the
same convention so the agreement (or lack of it) is unambiguous.

This is a post-mortem analysis tool: it does not re-run the NEGF; it
simply plots what's saved on disk.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parents[2]
DATA = (HERE.parent / "DFT_data" / "TB_pn_junction_2e19").resolve()
PLOTS = HERE / "plots"


def main():
    state_path = PLOTS / "iters" / "latest_state.npz"
    if not state_path.exists():
        print(f"  ERROR: {state_path} not found. Run silicon_pn_equilibrium.py "
              f"first (the snapshot callback writes it on every iter).")
        return 1

    data = np.load(state_path, allow_pickle=True)
    iter_n = int(data["iter"])
    residual = float(data["residual"])
    charge = float(data["charge"])
    phi_us_V = np.asarray(data["phi_atom_V"], dtype=float)
    n_us_perspin = np.asarray(data["n_atom"], dtype=float)
    NdNa_atom_used = np.asarray(data["NdNa_atom"], dtype=float)
    z_atom = np.asarray(data["z_atom"], dtype=float)

    # Berkeley uses per-spin densities in the SCF. To compare with QATK
    # Mulliken (total over both spins) multiply by 2.
    n_us_total = 2.0 * n_us_perspin

    # ---- QATK reference -----------------------------------------------
    coords = np.load(DATA / "central_coords_angstrom.npy")
    z_q = coords[:, 2]
    z_match = np.argsort(z_q)
    mulliken_q = np.load(DATA / "mulliken_qatk_per_atom.npy")[z_match]
    z_q_sorted = z_q[z_match]

    metadata = json.loads((DATA / "metadata.json").read_text())
    qatk_log = json.loads((DATA / "qatk_log_metadata.json").read_text())
    z_junc = float(metadata["junction_z_angstrom"])
    V_bi_qatk = float(qatk_log["Vbi_estimate_V"])
    NdNa_P = float(metadata["doping_compensation_per_atom"]["p_type"])
    NdNa_N = float(metadata["doping_compensation_per_atom"]["n_type"])

    # NdNa per atom from the same junction split QATK uses.
    NdNa_phys = np.where(z_q_sorted < z_junc, NdNa_P, NdNa_N)

    # ---- Load QATK phi(z) (from qatk_extract_potential.py) -----------
    phi_q_atom_path = DATA / "phi_qatk_atom_V.npy"
    phi_q_zavg_path = DATA / "phi_qatk_z_avg_V.npy"
    phi_q_axisz_path = DATA / "phi_qatk_axis_z_A.npy"
    has_qatk_phi = (phi_q_atom_path.exists() and phi_q_zavg_path.exists()
                    and phi_q_axisz_path.exists())
    if has_qatk_phi:
        phi_q_atom = np.load(phi_q_atom_path)[z_match]
        phi_q_zavg = np.load(phi_q_zavg_path)
        phi_q_axisz = np.load(phi_q_axisz_path)
        # QATK convention: phi(z=0) ~ 0 in the L electrode, phi(z=L) ~ V_bi
        # in the R electrode. We use phi_q_atom directly.
        V_bi_qatk = float(phi_q_zavg[-1] - phi_q_zavg[0])
    else:
        phi_q_atom = None
        phi_q_zavg = None
        phi_q_axisz = None

    # rho_phys = NdNa_doping - (n_total - 4)
    rho_us = NdNa_phys - (n_us_total[z_match] - 4.0)
    rho_qatk = NdNa_phys - (mulliken_q - 4.0)

    # ---- Print summary -------------------------------------------------
    V_bi_us = float(phi_us_V.max() - phi_us_V.min())
    print("=" * 72)
    print(f"Berkeley iter {iter_n}  (|dphi|={residual:.3e}, |rho|_FEM={charge:.3e})")
    print("=" * 72)
    print(f"  V_bi (Berkeley)             : {V_bi_us:.4f} V")
    print(f"  V_bi (QATK)                 : {V_bi_qatk:.4f} V "
          f"(diff = {V_bi_us - V_bi_qatk:+.4f} V, "
          f"{(V_bi_us - V_bi_qatk)/V_bi_qatk*100:+.1f}%)")
    if 'phi_q_atom' in dir() and phi_q_atom is not None:
        # Per-atom phi diff in same convention (phi_L=0).
        phi_q_qconv_tmp = phi_q_atom - float(phi_q_atom[:8].mean())
        phi_us_qconv_tmp = phi_us_V[z_match] - float(phi_us_V[:8].mean())
        diff = phi_us_qconv_tmp - phi_q_qconv_tmp
        print(f"  |phi_us - phi_QATK| max     : {np.abs(diff).max()*1000:.1f} mV")
        print(f"  |phi_us - phi_QATK| RMS     : {np.sqrt((diff**2).mean())*1000:.1f} mV")
    print()
    bulk_P = (z_q_sorted > 12) & (z_q_sorted < 65)
    bulk_N = (z_q_sorted > 75) & (z_q_sorted < 128)
    print(f"  {'region':>22}  {'Berkeley n-4':>14}   {'QATK n-4':>14}  "
          f"{'NdNa target':>12}")
    print("  " + "-" * 72)
    print(f"  {'bulk-P (z=12-65)':>22}  "
          f"{(n_us_total[z_match][bulk_P] - 4).mean():>+14.5e}   "
          f"{(mulliken_q[bulk_P] - 4).mean():>+14.5e}  "
          f"{NdNa_P:>+12.4e}")
    print(f"  {'bulk-N (z=75-128)':>22}  "
          f"{(n_us_total[z_match][bulk_N] - 4).mean():>+14.5e}   "
          f"{(mulliken_q[bulk_N] - 4).mean():>+14.5e}  "
          f"{NdNa_N:>+12.4e}")
    print()
    print(f"  {'region':>22}  {'Berkeley rho_phys':>18}   "
          f"{'QATK rho_phys':>15}")
    print("  " + "-" * 72)
    print(f"  {'bulk-P':>22}  "
          f"{rho_us[bulk_P].mean():>+18.5e}   "
          f"{rho_qatk[bulk_P].mean():>+15.5e}")
    print(f"  {'bulk-N':>22}  "
          f"{rho_us[bulk_N].mean():>+18.5e}   "
          f"{rho_qatk[bulk_N].mean():>+15.5e}")
    print(f"  {'max|rho| device':>22}  "
          f"{np.max(np.abs(rho_us)):>+18.5e}   "
          f"{np.max(np.abs(rho_qatk)):>+15.5e}")

    # ---- Plot ----------------------------------------------------------
    fig, axes = plt.subplots(
        3, 1, figsize=(11, 11), sharex=True, constrained_layout=True)
    ax_phi, ax_n, ax_rho = axes

    # PHI: shift Berkeley to QATK convention (phi_L=0 V) so they overlap.
    # The Berkeley pn_step initial guess sets phi_L_bulk_V (negative),
    # phi_R_bulk_V (positive). QATK reports phi_L=0, phi_R=+V_bi. So we
    # subtract Berkeley's leftmost-atom phi from the whole profile.
    phi_L_us = float(phi_us_V[:8].mean())
    phi_us_qconv = phi_us_V[z_match] - phi_L_us
    ax_phi.plot(z_q_sorted, phi_us_qconv, "C2.-", ms=4,
                label=f"Berkeley phi (V_bi={V_bi_us:.3f} V) "
                      f"[shifted to phi_L=0]")
    if has_qatk_phi:
        # phi_q_atom is already at z_q_sorted ordering. Apply the same
        # shift to put it at phi_L=0 (it should already be ~0).
        phi_q_qconv = phi_q_atom - float(phi_q_atom[:8].mean())
        ax_phi.plot(z_q_sorted, phi_q_qconv, "C3.-", ms=4,
                    label=f"QATK phi (V_bi={V_bi_qatk:.3f} V)")
        # Also plot the in-plane average for context (continuous profile).
        if phi_q_zavg is not None and phi_q_axisz is not None:
            ax_phi.plot(phi_q_axisz,
                        phi_q_zavg - float(phi_q_zavg[0]),
                        "C3-", lw=0.8, alpha=0.4,
                        label="QATK phi_z_avg (in-plane avg)")
    else:
        ax_phi.axhline(0.0, color="C0", lw=1.0, ls="--",
                       label="QATK phi_L = 0 V (atom phi not exported)")
        ax_phi.axhline(V_bi_qatk, color="C3", lw=1.0, ls="--",
                       label=f"QATK phi_R = +{V_bi_qatk:.3f} V")
    ax_phi.axvline(z_junc, color="gray", lw=0.5, ls="--")
    ax_phi.set_ylabel("phi (V)")
    ax_phi.set_title(
        f"Berkeley iter {iter_n} vs QATK reference (Si PN @ 2e19 cm^-3)")
    ax_phi.legend(fontsize=8, loc="center right")
    ax_phi.grid(alpha=0.25)

    # N: per-atom Mulliken (n_total) -- both Berkeley and QATK
    ax_n.plot(z_q_sorted, n_us_total[z_match], "C2.-", ms=4,
              label="Berkeley n_total (2 * per-spin)")
    ax_n.plot(z_q_sorted, mulliken_q, "C3.-", ms=4,
              label="QATK Mulliken")
    ax_n.axhline(4.0, color="k", lw=0.5, alpha=0.4)
    ax_n.axhline(4.0 + NdNa_N, color="C7", lw=0.6, ls=":",
                 label=f"4 +/- |NdNa| (target plateaus)")
    ax_n.axhline(4.0 + NdNa_P, color="C7", lw=0.6, ls=":")
    ax_n.axvline(z_junc, color="gray", lw=0.5, ls="--")
    ax_n.set_ylabel("n_total Mulliken (e/atom)")
    ax_n.legend(fontsize=9, loc="center right")
    ax_n.grid(alpha=0.25)
    # zoom: most of the action is within +/- 1e-3 of 4.0 for QATK,
    # but Berkeley may overshoot heavily. Auto-detect range.
    n_range = max(np.abs(n_us_total - 4).max(),
                  np.abs(mulliken_q - 4).max(), 1e-3) * 1.2
    ax_n.set_ylim(4.0 - n_range, 4.0 + n_range)

    # RHO_PHYS: NdNa - (n - 4); same convention for both
    ax_rho.plot(z_q_sorted, rho_us, "C2.-", ms=4,
                label="Berkeley rho_phys = NdNa - (n - 4)")
    ax_rho.plot(z_q_sorted, rho_qatk, "C3.-", ms=4,
                label="QATK rho_phys")
    ax_rho.axhline(0.0, color="k", lw=0.5, alpha=0.4)
    ax_rho.axhline(+NdNa_N, color="C7", lw=0.5, ls=":",
                   label=f"+/- NdNa (= +/-{NdNa_N:.1e})")
    ax_rho.axhline(NdNa_P, color="C7", lw=0.5, ls=":")
    ax_rho.axvline(z_junc, color="gray", lw=0.5, ls="--")
    ax_rho.set_xlabel("z (A)")
    ax_rho.set_ylabel("rho_phys (e/atom)")
    ax_rho.legend(fontsize=9, loc="center right")
    ax_rho.grid(alpha=0.25)

    out = PLOTS / "compare_berkeley_vs_qatk_now.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"\n  saved -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
