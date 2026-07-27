#!/usr/bin/env python3
"""Compare PN junction bare-H SCF: Dirichlet vs right Neumann Poisson BC.

Run::

    PYTHONPATH=device_sims negf_env/bin/python -u \\
        device_sims/diagnostics/probe_pn_scf_neumann_right.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from bare_h_equilibrium_scf import BareHEquilibriumSCF, BareHEquilibriumSCFConfig
from region_errors import device_partitions, phi_errors_by_region, phi_slope_mV_per_angstrom
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
REF_DIR = ROOT / "tests" / "diagnostics" / "pn_2e19_qatk"
OUT_PNG = ROOT / "tests" / "diagnostics" / "plots" / "pn_scf_neumann_right.png"


def _run(contact_mode: str, *, max_iter: int = 25):
    cfg = BareHEquilibriumSCFConfig(
        data_dir=DATA_DIR,
        reference_dir=REF_DIR,
        sigma_dir=REF_DIR,
        concentration_cm3=2.0e19,
        poisson_mode="fem3d",
        poisson_formulation="berkeley",
        poisson_contact_mode=contact_mode,
        max_iter=max_iter,
        tol=1.0e-5,
        charge_tol=1.0e-4,
        use_spill_in=True,
        verbose=True,
    )
    t0 = time.time()
    result = BareHEquilibriumSCF(cfg).run()
    return result, time.time() - t0


def main():
    print("=" * 72)
    print("PN 2e19 bare-H SCF: Dirichlet vs right Neumann")
    print("=" * 72)

    data = load_pn_junction_data(str(DATA_DIR))
    parts = device_partitions(data)
    z_atom = np.load(DATA_DIR / "central_coords_angstrom.npy")[:, int(data.contact_axis)]
    phi_q = np.load(REF_DIR / "phi_qatk_atom_V.npy")
    n_q = np.load(REF_DIR / "mulliken_qatk_per_atom.npy")
    Vbi_q = float(phi_q[-8:].mean() - phi_q[:8].mean())

    runs = []
    for mode, label in [
        ("dirichlet", "Dirichlet both faces"),
        ("dirichlet_neumann", "Dirichlet L + Neumann R"),
    ]:
        print(f"\n--- {label} ({mode}) ---")
        result, elapsed = _run(mode)
        phi = result.phi_atom_V
        n = result.n_atom
        err_phi = phi_errors_by_region(phi, phi_q, parts)
        err_n = (n - n_q) * 1e3
        Vbi = float(phi[-8:].mean() - phi[:8].mean())
        phi_R = float(phi[-8:].mean())
        runs.append(dict(
            mode=mode, label=label, result=result, elapsed=elapsed,
            phi=phi, n=n, err_phi=err_phi, err_n=err_n,
            Vbi=Vbi, phi_R=phi_R,
            slope_L=phi_slope_mV_per_angstrom(
                phi, z_atom, parts.left_extension_atoms),
            slope_R=phi_slope_mV_per_angstrom(
                phi, z_atom, parts.right_extension_atoms),
            n_iters=len(result.history["residual"]),
        ))
        print(f"  converged in {runs[-1]['n_iters']} iters / {elapsed:.1f}s")
        print(f"  Vbi (ext mean)   = {Vbi:+.4f} V  (QATK {Vbi_q:+.4f} V)")
        print(f"  phi_R bulk mean  = {phi_R:+.4f} V  (QATK {phi_q[-8:].mean():+.4f} V)")
        print(f"  max|dphi| vs QATK= {err_phi.global_max_mV:.2f} mV")
        print(f"  max|dn| vs QATK  = {np.max(np.abs(err_n)):.4f} me/atom")

    order = np.argsort(z_atom)
    z = z_atom[order]

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    ax = axes[0]
    ax.plot(z, phi_q[order], "k-", lw=2, label=f"QATK phi (Vbi={Vbi_q:.3f} V)")
    colors = ["C0", "C1"]
    for r, c in zip(runs, colors):
        ax.plot(z, r["phi"][order], color=c, lw=1.5,
                label=f"{r['label']}  Vbi={r['Vbi']:.3f} V")
    ax.set_ylabel("phi (V)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("Bare-H equilibrium SCF — right Neumann experiment")

    ax = axes[1]
    for r, c in zip(runs, colors):
        ax.plot(z, r["err_n"][order], color=c, lw=1.2,
                label=f"{r['label']}  max={np.max(np.abs(r['err_n'])):.2f} me")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_ylabel("dn vs QATK (me/atom)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    for r, c in zip(runs, colors):
        dphi = (r["phi"] - phi_q)[order] * 1e3
        ax.plot(z, dphi, color=c, lw=1.2,
                label=f"{r['label']}  max={r['err_phi'].global_max_mV:.1f} mV")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("z (A)")
    ax.set_ylabel("dphi vs QATK (mV)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot -> {OUT_PNG}")


if __name__ == "__main__":
    main()
