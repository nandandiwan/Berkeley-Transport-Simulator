#!/usr/bin/env python3
"""Extension-region φ: interior Dirichlet vs physical bulk buffer layers.

QATK does not interior-pin φ.  Compare:

  1. bare Case B (no fix)
  2. interior extension BC W=8 (legacy Berkeley workaround)
  3. +8 bulk Si layers per face with bulk n and NdNa (QATK-aligned)

Run::

    PYTHONPATH=device_sims negf_env/bin/python -u \\
        device_sims/diagnostics/probe_extension_phi_flatness.py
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

from case_b_reference import save_case_b_reference, solve_case_b
from si_data import device_central_region_partitions, load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR = ROOT / "tests" / "diagnostics" / "plots"
REF_PATH = ROOT / "tests" / "diagnostics" / "references" / "case_b_production.npz"


def _print_errors(label: str, r) -> None:
    e = r.errors
    extra = ""
    if r.bulk_buffer_layers > 0:
        extra = f"  bulk buffer={r.bulk_buffer_layers}/side"
    elif r.extension_bc_width > 0:
        extra = f"  ext BC W={r.extension_bc_width}"
    print(f"\n{label}{extra}")
    print(f"  L ext   max={e['L_ext_max_mV']:6.2f} mV  "
          f"slope Berk={r.slope_L_mV_A:+.2f}  QATK={r.slope_L_qatk_mV_A:+.2f} mV/Å")
    print(f"  scatter max={e['scatter_max_mV']:6.2f} mV")
    print(f"  R ext   max={e['R_ext_max_mV']:6.2f} mV  "
          f"slope Berk={r.slope_R_mV_A:+.2f}  QATK={r.slope_R_qatk_mV_A:+.2f} mV/Å")
    print(f"  global  max={e['global_max_mV']:6.2f} mV")


def main():
    print("=" * 72)
    print("Extension φ flatness — Case B (no interior pin vs bulk buffer)")
    print("=" * 72)

    data = load_pn_junction_data(str(DATA_DIR))
    parts = device_central_region_partitions(data)

    r0 = solve_case_b(
        DATA_DIR, extension_bc_width=0, bulk_buffer_layers=0)
    r_bc = solve_case_b(
        DATA_DIR, extension_bc_width=8, bulk_buffer_layers=0)
    r_buf = solve_case_b(
        DATA_DIR, extension_bc_width=0, bulk_buffer_layers=8)

    _print_errors("Bare Case B (QATK-like: no interior pin)", r0)
    _print_errors("Interior extension BC W=8 (legacy)", r_bc)
    _print_errors("Physical bulk buffer +8 layers/side", r_buf)

    ref_path = save_case_b_reference(
        DATA_DIR, REF_PATH,
        contact_mode="robin_sigma", extension_bc_width=0)
    print(f"\nSaved Case B reference -> {ref_path}")

    order = np.argsort(r_buf.z_atom)
    z = r_buf.z_atom[order]
    phi_q = r_buf.phi_qatk_atom_V[order]
    phi_no = r0.phi_atom_V[order]
    phi_bc = r_bc.phi_atom_V[order]
    phi_buf = r_buf.phi_atom_V[order]

    L = parts.left_extension_atoms
    R = parts.right_extension_atoms

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0, 0]
    ax.plot(z, phi_q, "k-", lw=2, label="QATK φ")
    ax.plot(z, phi_no, "C3--", lw=1.0, alpha=0.8, label="bare")
    ax.plot(z, phi_bc, "C1:", lw=1.2, label="interior BC W=8")
    ax.plot(z, phi_buf, "C0-", lw=1.2, label="bulk buffer +8")
    ax.axvspan(z[L[0]], z[L[-1]], alpha=0.08, color="C0")
    ax.axvspan(z[R[0]], z[R[-1]], alpha=0.08, color="C1")
    ax.set_ylabel("φ (V)")
    ax.set_title("φ(z) on QATK central region")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    regions = ["L ext", "scatter", "R ext", "global"]
    keys = ["L_ext_max_mV", "scatter_max_mV", "R_ext_max_mV", "global_max_mV"]
    x = np.arange(len(regions))
    w = 0.25
    ax.bar(x - w, [r0.errors[k] for k in keys], w, label="bare", color="C3")
    ax.bar(x, [r_bc.errors[k] for k in keys], w, label="int BC W=8", color="C1")
    ax.bar(x + w, [r_buf.errors[k] for k in keys], w, label="bulk +8", color="C0")
    ax.set_xticks(x, regions)
    ax.set_ylabel("max |φ − φ_QATK| (mV)")
    ax.set_title("Regional errors")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 0]
    zL = z[L][np.argsort(z[L])]
    ax.plot(zL, (phi_no - r0.phi_qatk_atom_V)[L][np.argsort(z[L])] * 1e3,
            "C3o-", ms=4, label="bare")
    ax.plot(zL, (phi_buf - r_buf.phi_qatk_atom_V)[L][np.argsort(z[L])] * 1e3,
            "C0o-", ms=4, label="bulk +8")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("z (Å)")
    ax.set_ylabel("Δφ (mV)")
    ax.set_title("Left extension")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    zR = z[R][np.argsort(z[R])]
    ax.plot(zR, (phi_no - r0.phi_qatk_atom_V)[R][np.argsort(z[R])] * 1e3,
            "C3s-", ms=4, label="bare")
    ax.plot(zR, (phi_buf - r_buf.phi_qatk_atom_V)[R][np.argsort(z[R])] * 1e3,
            "C0s-", ms=4, label="bulk +8")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("z (Å)")
    ax.set_ylabel("Δφ (mV)")
    ax.set_title("Right extension")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.suptitle(
        "Extension fixes without QATK-style interior φ pin\n"
        f"L ext {r0.errors['L_ext_max_mV']:.1f}→{r_buf.errors['L_ext_max_mV']:.1f} mV, "
        f"R ext {r0.errors['R_ext_max_mV']:.1f}→{r_buf.errors['R_ext_max_mV']:.1f} mV "
        f"(bulk buffer +8/side)",
        fontsize=11,
    )
    fig.tight_layout()
    out = OUT_DIR / "case_b_extension_flatness.png"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot -> {out}")


if __name__ == "__main__":
    main()
