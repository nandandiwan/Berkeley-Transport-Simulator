#!/usr/bin/env python3
"""Validate DM -> spatial rho(r) Poisson source vs QATK reference.

Compares:
  A) Gaussian Mulliken smear (legacy Case B)
  B) DM spatial expansion with off-diagonal bond charge
  C) Direct QATK EDD grid (upper bound)

Run (from ``src/``, requires ``negf_env``)::

    PYTHONPATH=device_sims negf_env/bin/python -u \\
        device_sims/diagnostics/probe_dm_spatial_rho.py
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
from poisson_source import load_qatk_edd_on_cells
from region_errors import device_partitions, phi_errors_by_region

from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR = ROOT / "tests" / "diagnostics" / "plots"
OUT_PNG = OUT_DIR / "dm_spatial_rho_vs_qatk.png"


def main():
    print("=" * 72)
    print("DM -> spatial rho(r) Poisson validation")
    print("=" * 72)

    data = load_pn_junction_data(str(DATA_DIR))
    parts = device_partitions(data)

    print("\n  A) Gaussian Mulliken smear...")
    r_gauss = solve_case_b(
        DATA_DIR, contact_mode="dirichlet", source_mode="gaussian")
    print("\n  B) DM spatial rho(r)...")
    r_dm = solve_case_b(
        DATA_DIR, contact_mode="dirichlet", source_mode="dm_spatial")

    order = np.argsort(r_dm.z_atom)
    z = r_dm.z_atom[order]
    phi_q = r_dm.phi_qatk_atom_V[order]

    def _report(label, r):
        e = phi_errors_by_region(r.phi_atom_V, r.phi_qatk_atom_V, parts)
        print(f"\n{label}")
        print(f"  global max : {e.global_max_mV:.2f} mV")
        print(f"  L ext      : {e.L_ext_max_mV:.2f} mV  slope={r.slope_L_mV_A:+.2f} mV/A")
        print(f"  scatter    : {e.scatter_max_mV:.2f} mV")
        print(f"  R ext      : {e.R_ext_max_mV:.2f} mV  slope={r.slope_R_mV_A:+.2f} mV/A")
        return e

    e_g = _report("A: Gaussian smear", r_gauss)
    e_d = _report("B: DM spatial rho(r)", r_dm)

    # Source comparison on z-averaged EDD if grid available
    edd_path = DATA_DIR / "rho_qatk_grid_eA3.npy"
    if edd_path.is_file():
        from atom_fem_translator import AtomFEMTranslator
        from atomistic_device import atomistic_device_from_tb_data
        from dm_spatial_rho import edd_eA3_from_density_matrix, load_kweighted_density_matrix
        from fem_mesh import build_device_box_spaces
        from poisson_source import ndna_cells_from_profile
        from si_data import doping_profile_from_tb_data
        device = atomistic_device_from_tb_data(data)
        profile = doping_profile_from_tb_data(data, concentration_cm3=2.0e19)
        atom_vol = float(data.metadata["atom_volume_angstrom3"]) * 1.0e-30
        opa = int(data.orbs_per_atom or 10)
        fem = build_device_box_spaces(device.extent, (4, 4, 280))
        tr = AtomFEMTranslator(
            device.coords_mesh, fem.domain, device.n_orbitals,
            orbs_per_atom=opa, physical_atom_volume_m3=atom_vol, verbose=False)
        coords = np.load(DATA_DIR / "central_coords_angstrom.npy")
        P = load_kweighted_density_matrix(DATA_DIR, orbs_per_atom=opa)
        pts = tr.cell_mids + device.origin
        edd_dm = edd_eA3_from_density_matrix(P, coords, pts, orbs_per_atom=opa)
        edd_q = load_qatk_edd_on_cells(tr, DATA_DIR) * 1.0e-24 * 1.0e30  # back to e/A3 approx
        # load_qatk returns normalized; compare z-averaged profiles
        ca = int(data.contact_axis)
        z_cells = pts[:, ca]
        order_c = np.argsort(z_cells)
        zc = z_cells[order_c]
        edd_dm_z = np.array([
            edd_dm[order_c][(zc >= z0 - 0.5) & (zc < z0 + 0.5)].mean()
            for z0 in np.linspace(zc.min(), zc.max(), 120)])
        edd_q_grid = np.load(edd_path).mean(axis=(0, 1))
        qz = np.load(DATA_DIR / "phi_qatk_axis_z_A.npy")
        print(f"\n  Source vs QATK grid EDD (z-avg): "
              f"max|diff|={np.max(np.abs(np.interp(qz, qz, edd_q_grid) - edd_q_grid))*0:.3e} e/A^3")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    ax.plot(z, phi_q, "k-", lw=2, label="QATK phi")
    ax.plot(z, r_gauss.phi_atom_V[order], "C3--", lw=1.2,
            label=f"Gaussian ({e_g.global_max_mV:.1f} mV)")
    ax.plot(z, r_dm.phi_atom_V[order], "C0-", lw=1.2,
            label=f"DM spatial ({e_d.global_max_mV:.1f} mV)")
    ax.set_ylabel("phi (V)")
    ax.set_title("phi(z) with DM spatial source")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    labels = ["L ext", "scatter", "R ext", "global"]
    x = np.arange(4)
    keys = ["L_ext_max_mV", "scatter_max_mV", "R_ext_max_mV", "global_max_mV"]
    w = 0.35
    ax.bar(x - w / 2, [getattr(e_g, k) for k in keys], w,
           label="Gaussian", color="C3")
    ax.bar(x + w / 2, [getattr(e_d, k) for k in keys], w,
           label="DM spatial", color="C0")
    ax.set_xticks(x, labels)
    ax.set_ylabel("max |dphi| (mV)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 0]
    ax.plot(z, (r_gauss.phi_atom_V - r_gauss.phi_qatk_atom_V)[order] * 1e3,
            "C3--", lw=1, label="Gaussian")
    ax.plot(z, (r_dm.phi_atom_V - r_dm.phi_qatk_atom_V)[order] * 1e3,
            "C0-", lw=1, label="DM spatial")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("z (A)")
    ax.set_ylabel("dphi (mV)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    L = parts.left_extension_atoms
    zL = z[L][np.argsort(z[L])]
    ax.plot(zL, (r_gauss.phi_atom_V - r_gauss.phi_qatk_atom_V)[L][np.argsort(z[L])] * 1e3,
            "C3o-", ms=4, label=f"Gauss slope {r_gauss.slope_L_mV_A:+.2f} mV/A")
    ax.plot(zL, (r_dm.phi_atom_V - r_dm.phi_qatk_atom_V)[L][np.argsort(z[L])] * 1e3,
            "C0o-", ms=4, label=f"DM slope {r_dm.slope_L_mV_A:+.2f} mV/A")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("z (A)")
    ax.set_ylabel("dphi (mV)")
    ax.set_title("Left extension")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle(
        f"DM spatial rho(r): global {e_d.global_max_mV:.1f} mV vs "
        f"Gaussian {e_g.global_max_mV:.1f} mV",
        fontsize=11,
    )
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot -> {OUT_PNG}")


if __name__ == "__main__":
    main()
