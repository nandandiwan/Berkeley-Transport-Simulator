#!/usr/bin/env python3
"""Fit DM spatial calibration and compare all source modes vs QATK phi.

Run::

    PYTHONPATH=device_sims negf_env/bin/python -u \\
        device_sims/diagnostics/probe_dm_spatial_best_match.py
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

from atom_fem_translator import AtomFEMTranslator
from atomistic_device import atomistic_device_from_tb_data
from case_b_reference import solve_case_b
from dm_spatial_rho import (
    CALIBRATION_REF,
    compare_dm_spatial_to_qatk_edd,
    fit_calibration_to_qatk_edd,
    load_calibration,
)
from fem_mesh import build_device_box_spaces
from region_errors import device_partitions, phi_errors_by_region
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR = ROOT / "tests" / "diagnostics" / "plots"
OUT_PNG = OUT_DIR / "dm_spatial_best_match.png"


def _fit_if_needed(data, device, *, refit: bool = False):
    if CALIBRATION_REF.is_file() and not refit and load_calibration() is not None:
        print(f"  Using saved calibration -> {CALIBRATION_REF}")
        return
    print("  Fitting DM spatial calibration vs QATK EDD (production mesh z=280)...")
    atom_vol = float(data.metadata["atom_volume_angstrom3"]) * 1.0e-30
    opa = int(data.orbs_per_atom or 10)
    fem = build_device_box_spaces(device.extent, (4, 4, 280))
    tr = AtomFEMTranslator(
        device.coords_mesh, fem.domain, device.n_orbitals,
        orbs_per_atom=opa, physical_atom_volume_m3=atom_vol, verbose=False)
    coords = np.load(DATA_DIR / "central_coords_angstrom.npy")
    fit_calibration_to_qatk_edd(
        DATA_DIR, tr, coords, device_origin=device.origin,
        orbs_per_atom=opa, maxiter=50, save_path=CALIBRATION_REF, verbose=True)


def main():
    print("=" * 72)
    print("DM spatial best-match probe (fit + phi comparison)")
    print("=" * 72)

    data = load_pn_junction_data(str(DATA_DIR))
    device = atomistic_device_from_tb_data(data)
    parts = device_partitions(data)

    _fit_if_needed(data, device, refit=False)

    modes = [
        ("gaussian", "Gaussian smear"),
        ("qatk_edd", "QATK grid EDD"),
        ("dm_hybrid", "Hybrid (orbital + bond)"),
        ("dm_calibrated", "DM calibrated"),
        ("dm_spatial", "DM spatial raw"),
    ]

    results = []
    for mode, label in modes:
        print(f"\n  Solving Case B  source_mode={mode} ...")
        r = solve_case_b(DATA_DIR, contact_mode="dirichlet", source_mode=mode)
        e = phi_errors_by_region(r.phi_atom_V, r.phi_qatk_atom_V, parts)
        results.append((mode, label, r, e))
        print(f"    global max = {e.global_max_mV:.2f} mV  "
              f"L slope = {r.slope_L_mV_A:+.2f}  R slope = {r.slope_R_mV_A:+.2f}")

    best = min(results, key=lambda x: x[3].global_max_mV)
    print(f"\n  Best phi match: {best[1]}  ({best[3].global_max_mV:.2f} mV)")

    # EDD source error for calibrated vs QATK
    atom_vol = float(data.metadata["atom_volume_angstrom3"]) * 1.0e-30
    opa = int(data.orbs_per_atom or 10)
    fem = build_device_box_spaces(device.extent, (4, 4, 280))
    tr = AtomFEMTranslator(
        device.coords_mesh, fem.domain, device.n_orbitals,
        orbs_per_atom=opa, physical_atom_volume_m3=atom_vol, verbose=False)
    if load_calibration() is not None:
        edd_stats = compare_dm_spatial_to_qatk_edd(
            DATA_DIR, tr, device_origin=device.origin, orbs_per_atom=opa)
        print(f"  Calibrated EDD vs QATK grid: max={edd_stats['max_eA3']:.3e} "
              f"rms={edd_stats['rms_eA3']:.3e} e/A^3")

    order = np.argsort(best[2].z_atom)
    z = best[2].z_atom[order]
    phi_q = best[2].phi_qatk_atom_V[order]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0, 0]
    ax.plot(z, phi_q, "k-", lw=2, label="QATK")
    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    for (mode, label, r, e), c in zip(results, colors):
        lw = 2.0 if mode == best[0] else 1.0
        ax.plot(z, r.phi_atom_V[order], color=c, lw=lw,
                label=f"{label} ({e.global_max_mV:.1f} mV)")
    ax.set_ylabel("phi (V)")
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    x = np.arange(len(results))
    ax.bar(x, [e.global_max_mV for _, _, _, e in results], color=colors)
    ax.set_xticks(x, [m for m, _ in modes], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("max |dphi| (mV)")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 0]
    for (mode, label, r, e), c in zip(results, colors):
        ax.plot(z, (r.phi_atom_V - r.phi_qatk_atom_V)[order] * 1e3,
                color=c, lw=1, label=label)
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("z (A)")
    ax.set_ylabel("dphi (mV)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    L = parts.left_extension_atoms
    zL = z[L][np.argsort(z[L])]
    for (mode, label, r, e), c in zip(results, colors):
        errL = (r.phi_atom_V - r.phi_qatk_atom_V)[L][np.argsort(z[L])] * 1e3
        ax.plot(zL, errL, color=c, lw=1.2, label=f"{label[:12]} {r.slope_L_mV_A:+.1f}")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("z (A)")
    ax.set_ylabel("L ext dphi (mV)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    fig.suptitle(
        f"Best: {best[1]}  global {best[3].global_max_mV:.1f} mV",
        fontsize=11,
    )
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot -> {OUT_PNG}")


if __name__ == "__main__":
    main()
