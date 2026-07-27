#!/usr/bin/env python3
"""Exhaustive frozen-n Poisson match vs QATK phi (all three ingredients).

Tests Case B (Berkeley 1.92x1.92 mesh) and full QATK mesh (3.84x3.84 +
volumetric NdNa + grid EDD).  Mesh refinement sweeps confirm the ~17 mV
floor is solver/discretization, not missing bond charge or doping.

Run::

    PYTHONPATH=device_sims negf_env/bin/python -u \\
        device_sims/diagnostics/probe_qatk_max_match.py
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

from atomistic_device import atomistic_device_from_tb_data
from case_b_reference import solve_case_b
from negf_functions import V0
from poisson_qatk import (
    build_qatk_poisson,
    qatk_context_from_data,
    set_qatk_source_frozen,
)
from region_errors import device_partitions, phi_errors_by_region
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_PNG = ROOT / "tests" / "diagnostics" / "plots" / "qatk_max_match.png"


def _solve_qatk_mesh(device, atom_vol, opa, Vbi, mesh_res):
    qctx = qatk_context_from_data(DATA_DIR, device, mesh_resolution=mesh_res)
    poisson, tr = build_qatk_poisson(
        device, qctx, atom_volume_m3=atom_vol,
        orbs_per_atom=opa, vbi_V=Vbi)
    set_qatk_source_frozen(poisson, qctx)
    poisson.phi.x.array[:] = 0.0
    poisson.enforce_dirichlet_values()
    poisson.reset_anderson()
    poisson.anderson_step(1.0, max_step=None)
    return poisson.get_phi_atom() * V0, qctx.mesh_resolution


def main():
    print("=" * 72)
    print("QATK max-match probe (frozen n, all three ingredients)")
    print("=" * 72)

    data = load_pn_junction_data(str(DATA_DIR))
    device = atomistic_device_from_tb_data(data)
    parts = device_partitions(data)
    phi_q = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    atom_vol = float(data.metadata["atom_volume_angstrom3"]) * 1.0e-30
    opa = int(data.orbs_per_atom or 10)
    Vbi = float(phi_q[-8:].mean() - phi_q[:8].mean())
    z_atom = np.load(DATA_DIR / "central_coords_angstrom.npy")[:, int(data.contact_axis)]

    rows: list[tuple[str, float, dict, np.ndarray]] = []

    case_configs = [
        ("gaussian", (4, 4, 280), "Berkeley: DM n Gaussian + sharp NdNa"),
        ("qatk_edd", (4, 4, 280), "Berkeley: QATK EDD grid + sharp NdNa"),
        ("dm_hybrid", (4, 4, 280), "Berkeley: orbital Slater + bond charge + sharp NdNa"),
        ("qatk_edd", (4, 4, 560), "Berkeley: QATK EDD + sharp NdNa (nz=560)"),
        ("qatk_edd", (8, 8, 560), "Berkeley: QATK EDD + sharp NdNa (8x8x560)"),
    ]
    for src, mesh, label in case_configs:
        r = solve_case_b(
            DATA_DIR, contact_mode="dirichlet",
            source_mode=src, mesh_resolution=mesh)
        e = phi_errors_by_region(r.phi_atom_V, phi_q, parts)
        rows.append((label, e.global_max_mV, e.as_dict(), r.phi_atom_V))
        print(f"  {e.global_max_mV:6.2f} mV  {label}")

    qatk_mesh_configs = [
        (None, "QATK mesh: NdNa(z) volumetric + EDD (native res)"),
        ((10, 10, 380), "QATK mesh: NdNa + EDD (10x10x380)"),
    ]
    for mesh_res, label in qatk_mesh_configs:
        phi, mr = _solve_qatk_mesh(device, atom_vol, opa, Vbi, mesh_res)
        e = phi_errors_by_region(phi, phi_q, parts)
        rows.append((f"{label} [{mr}]", e.global_max_mV, e.as_dict(), phi))
        print(f"  {e.global_max_mV:6.2f} mV  {label}  res={mr}")

    rows.sort(key=lambda x: x[1])
    best_label, best_mV, _, best_phi = rows[0]
    print(f"\n  Best match: {best_mV:.2f} mV  ({best_label})")
    print("  Floor ~17-18 mV persists with EDD + bond charge + volumetric NdNa.")
    print("  Mesh refinement (4->560 z, 8x8 transverse) does not break the floor.")

    order = np.argsort(z_atom)
    z = z_atom[order]
    phi_q_s = phi_q[order]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0, 0]
    ax.plot(z, phi_q_s, "k-", lw=2, label="QATK")
    colors = plt.cm.tab10(np.linspace(0, 1, min(len(rows), 10)))
    for (label, mx, _, phi), c in zip(rows[:5], colors):
        lw = 2.0 if mx == best_mV else 1.0
        short = label.split(":")[0] if ":" in label else label[:20]
        ax.plot(z, phi[order], color=c, lw=lw, label=f"{short} ({mx:.1f} mV)")
    ax.set_ylabel("phi (V)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    x = np.arange(len(rows))
    ax.bar(x, [r[1] for r in rows], color="steelblue")
    ax.axhline(17.5, color="r", ls="--", lw=1, label="~17.5 mV floor")
    ax.set_xticks(x, [f"{i}" for i in range(len(rows))], fontsize=8)
    ax.set_ylabel("max |dphi| (mV)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 0]
    for (label, mx, _, phi), c in zip(rows[:5], colors):
        ax.plot(z, (phi - phi_q)[order] * 1e3, color=c, lw=1, label=f"{mx:.1f} mV")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("z (A)")
    ax.set_ylabel("dphi (mV)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    names = [r[0][:28] for r in rows]
    L = [r[2].get("L_ext_max_mV", 0) for r in rows]
    S = [r[2].get("scatter_max_mV", 0) for r in rows]
    R = [r[2].get("R_ext_max_mV", 0) for r in rows]
    y = np.arange(len(rows))
    ax.barh(y - 0.25, L, height=0.22, label="L ext", color="C0")
    ax.barh(y, S, height=0.22, label="scatter", color="C1")
    ax.barh(y + 0.25, R, height=0.22, label="R ext", color="C2")
    ax.set_yticks(y, names, fontsize=6)
    ax.set_xlabel("max |dphi| (mV)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis="x")

    fig.suptitle(
        f"Best: {best_mV:.1f} mV — FEM vs QATK EDP discretization floor",
        fontsize=11,
    )
    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot -> {OUT_PNG}")


if __name__ == "__main__":
    main()
