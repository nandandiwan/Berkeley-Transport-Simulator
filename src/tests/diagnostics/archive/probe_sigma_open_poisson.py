#!/usr/bin/env python3
"""Compare Dirichlet vs Σ-based Robin open Poisson contacts (Case B frozen n).

Run::

    PYTHONPATH=device_sims negf_env/bin/python -u \\
        device_sims/diagnostics/probe_sigma_open_poisson.py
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

from case_b_reference import solve_case_b
from poisson_open_bc import (
    gamma_trace_at_ef,
    robin_contacts_from_data,
    sigma_screening_length_angstrom,
)
from si_data import (
    device_central_region_partitions,
    load_pn_junction_data,
    lead_principal_layer_blocks_kresolved,
)

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR = ROOT / "tests" / "diagnostics" / "plots"
OUT_PNG = OUT_DIR / "dirichlet_vs_robin_sigma.png"


def _print(label, r):
    e = r.errors
    print(f"\n{label}  [{r.contact_mode}]")
    print(f"  L ext   max={e['L_ext_max_mV']:6.2f} mV  slope={r.slope_L_mV_A:+.2f} mV/Å")
    print(f"  scatter max={e['scatter_max_mV']:6.2f} mV")
    print(f"  R ext   max={e['R_ext_max_mV']:6.2f} mV  slope={r.slope_R_mV_A:+.2f} mV/Å")
    print(f"  global  max={e['global_max_mV']:6.2f} mV")


def main():
    print("=" * 72)
    print("Poisson contact BC comparison — Case B frozen n")
    print("=" * 72)

    data = load_pn_junction_data(str(DATA_DIR))
    phi_q = __import__("numpy").load(DATA_DIR / "phi_qatk_atom_V.npy")
    Vbi = float(phi_q[-8:].mean() - phi_q[:8].mean())
    kres = lead_principal_layer_blocks_kresolved(data)
    if kres:
        blocks, kw = kres
        Ef = float(data.fermi_level_eV)
        gL = gamma_trace_at_ef(blocks["L"], phi_bulk_V=0.0, Ef_eV=Ef, kweights=kw)
        gR = gamma_trace_at_ef(blocks["R"], phi_bulk_V=Vbi, Ef_eV=Ef, kweights=kw)
        print(f"\n  Tr(Γ(E_F)) L/R : {gL:.4f} / {gR:.4f} eV")
        print(f"  L_σ            : {sigma_screening_length_angstrom(gL):.2f} / "
              f"{sigma_screening_length_angstrom(gR):.2f} Å")
        rL, rR = robin_contacts_from_data(
            data, phi_L_V=0.0, phi_R_V=Vbi, mode="sigma")
        print(f"  Robin g L/R    : {rL.conductance:.3f} / {rR.conductance:.3f}")

    r_dir = solve_case_b(DATA_DIR, contact_mode="dirichlet")
    r_rob = solve_case_b(DATA_DIR, contact_mode="robin_sigma")
    r_deb = solve_case_b(DATA_DIR, contact_mode="robin_debye")
    r_pin = solve_case_b(DATA_DIR, contact_mode="dirichlet", extension_bc_width=8)

    _print("Hard Dirichlet (bare)", r_dir)
    _print("Robin σ open", r_rob)
    _print("Robin Debye open", r_deb)
    _print("Interior pin W=8 (legacy)", r_pin)

    _save_comparison_plot(data, r_dir, r_rob)


def _save_comparison_plot(data, r_dir, r_rob) -> None:
    parts = device_central_region_partitions(data)
    order = np.argsort(r_dir.z_atom)
    z = r_dir.z_atom[order]
    phi_q = r_dir.phi_qatk_atom_V[order]
    phi_dir = r_dir.phi_atom_V[order]
    phi_rob = r_rob.phi_atom_V[order]
    err_dir = (phi_dir - phi_q) * 1e3
    err_rob = (phi_rob - phi_q) * 1e3

    L, S, R = parts.left_extension_atoms, parts.scattering_atoms, parts.right_extension_atoms
    regions = ["L ext", "scatter", "R ext", "global"]
    keys = ["L_ext_max_mV", "scatter_max_mV", "R_ext_max_mV", "global_max_mV"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0, 0]
    ax.plot(z, phi_q, "k-", lw=2.2, label="QATK φ")
    ax.plot(z, phi_dir, "C3--", lw=1.3, label="Hard Dirichlet")
    ax.plot(z, phi_rob, "C0-", lw=1.3, label="Robin σ open")
    ax.axvspan(z[L[0]], z[L[-1]], alpha=0.07, color="C0")
    ax.axvspan(z[R[0]], z[R[-1]], alpha=0.07, color="C1")
    ax.set_ylabel("φ (V)")
    ax.set_title("φ(z): frozen QATK n, Case B")
    ax.legend(fontsize=9, loc="best")
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    x = np.arange(len(regions))
    w = 0.35
    ax.bar(x - w / 2, [r_dir.errors[k] for k in keys], w,
           label="Dirichlet", color="C3")
    ax.bar(x + w / 2, [r_rob.errors[k] for k in keys], w,
           label="Robin σ", color="C0")
    ax.set_xticks(x, regions)
    ax.set_ylabel("max |φ − φ_QATK| (mV)")
    ax.set_title("Regional errors vs QATK")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 0]
    ax.plot(z, err_dir, "C3--", lw=1.2, ms=3,
            label=f"Dirichlet (max {r_dir.errors['global_max_mV']:.1f} mV)")
    ax.plot(z, err_rob, "C0-", lw=1.2, ms=3,
            label=f"Robin σ (max {r_rob.errors['global_max_mV']:.1f} mV)")
    ax.axhline(0, color="k", lw=0.4)
    ax.axvspan(z[L[0]], z[L[-1]], alpha=0.07, color="C0")
    ax.axvspan(z[R[0]], z[R[-1]], alpha=0.07, color="C1")
    ax.set_xlabel("z (Å)")
    ax.set_ylabel("φ − φ_QATK (mV)")
    ax.set_title("Residual along device")
    ax.legend(fontsize=9, loc="best")
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    zL = z[L][np.argsort(z[L])]
    ax.plot(zL, err_dir[L][np.argsort(z[L])], "C3o-", ms=5, lw=1.2,
            label=f"L ext  slope {r_dir.slope_L_mV_A:+.2f} mV/Å")
    ax.plot(zL, err_rob[L][np.argsort(z[L])], "C0o-", ms=5, lw=1.2,
            label=f"L ext  slope {r_rob.slope_L_mV_A:+.2f} mV/Å")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("z (Å)")
    ax.set_ylabel("Δφ (mV)")
    ax.set_title("Left extension zoom")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.suptitle(
        "Poisson contacts: hard Dirichlet vs Σ-based Robin open (Case B)\n"
        f"Dirichlet global {r_dir.errors['global_max_mV']:.1f} mV  ·  "
        f"Robin σ {r_rob.errors['global_max_mV']:.1f} mV  ·  "
        f"|Δφ| between paths {np.max(np.abs(phi_dir - phi_rob))*1e3:.1f} mV",
        fontsize=11,
    )
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot -> {OUT_PNG}")


if __name__ == "__main__":
    main()
