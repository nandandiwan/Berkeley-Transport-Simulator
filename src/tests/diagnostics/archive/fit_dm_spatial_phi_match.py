#!/usr/bin/env python3
"""Fit DM-spatial translator vs QATK phi(z) using frozen QATK density matrix.

Run (from ``src/``, requires ``negf_env``)::

    PYTHONPATH=. negf_env/bin/python -u \\
        tests/diagnostics/fit_dm_spatial_phi_match.py [--refit]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import tests._paths  # noqa: F401

ROOT = tests._paths.ROOT

from atom_fem_translator import AtomFEMTranslator
from atomistic_device import atomistic_device_from_tb_data
from doping import doping_profile_to_atoms
from dm_spatial_rho import (
    CALIBRATION_REF,
    fit_calibration_to_qatk_edd,
    fit_calibration_to_qatk_phi,
    load_calibration,
)
from fem_mesh import build_device_box_spaces
from negf_functions import V0
from poisson_si import PoissonFE3D, alpha_from_density_scale
from poisson_source import ndna_cells_from_profile
from si_data import doping_profile_from_tb_data, load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_PLOT = ROOT / "tests" / "diagnostics" / "plots" / "dm_spatial_phi_fit.png"


def _build_poisson(data, device, *, nz=280):
    atom_vol = float(data.metadata["atom_volume_angstrom3"]) * 1.0e-30
    opa = int(data.orbs_per_atom or 10)
    ca = {"x": 0, "y": 1, "z": 2}.get(
        str(data.metadata.get("contact_axis", "z")), 2)
    fem = build_device_box_spaces(device.extent, (4, 4, nz))
    tr = AtomFEMTranslator(
        device.coords_mesh, fem.domain, device.n_orbitals,
        orbs_per_atom=opa, physical_atom_volume_m3=atom_vol, verbose=False)
    profile = doping_profile_from_tb_data(data, concentration_cm3=2.0e19)
    NdNa_atom = doping_profile_to_atoms(
        profile, tr.coords + device.origin, atom_vol)
    NdNa_cells = ndna_cells_from_profile(
        profile, tr, np.asarray(device.origin))
    phi_q = __import__("numpy").load(DATA_DIR / "phi_qatk_atom_V.npy")
    Vbi = float(phi_q[-8:].mean() - phi_q[:8].mean())
    poisson = PoissonFE3D(
        fem.domain, fem.V, fem.Q, tr,
        eps_face=1e-6, anderson_depth=0, contact_axis=ca)
    alpha = alpha_from_density_scale()
    poisson.make_problem(alpha, 11.7, 0.0, Vbi / V0, prefix="dm_phi_fit_")
    coords = __import__("numpy").load(DATA_DIR / "central_coords_angstrom.npy")
    return tr, poisson, coords, phi_q, NdNa_cells, opa, device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refit", action="store_true",
                        help="Re-run EDD + phi fits even if calibration exists.")
    parser.add_argument("--maxiter-edd", type=int, default=40)
    parser.add_argument("--maxiter-phi", type=int, default=30)
    args = parser.parse_args()

    print("=" * 72)
    print("DM spatial translator fit: QATK DM -> phi(z) / n(z) match")
    print("=" * 72)

    data = load_pn_junction_data(str(DATA_DIR))
    device = atomistic_device_from_tb_data(data)
    tr, poisson, coords, phi_q, NdNa_cells, opa, device = _build_poisson(
        data, device)

    if args.refit or not CALIBRATION_REF.is_file():
        print("\n  Stage 1: fit vs QATK grid EDD ...")
        fit_calibration_to_qatk_edd(
            DATA_DIR, tr, coords, device_origin=device.origin,
            orbs_per_atom=opa, maxiter=args.maxiter_edd,
            save_path=CALIBRATION_REF, verbose=True)
    else:
        print(f"\n  Using saved EDD calibration -> {CALIBRATION_REF}")

    warm = load_calibration()
    print("\n  Stage 2: refine vs QATK phi(z) (frozen DM Poisson) ...")
    calib = fit_calibration_to_qatk_phi(
        DATA_DIR, tr, poisson, coords,
        phi_qatk_atom_V=phi_q,
        NdNa_cells=NdNa_cells,
        device_origin=device.origin,
        orbs_per_atom=opa,
        contact_exclude_atoms=8,
        maxiter=args.maxiter_phi,
        save_path=CALIBRATION_REF,
        warm_start=warm,
        verbose=True,
    )

    phi_fit = poisson.get_phi_atom() * V0
    err = (phi_fit - phi_q) * 1e3
    import numpy as np
    order = np.argsort(tr.coords[:, 2] + device.origin[2])
    z = tr.coords[:, 2][order] + device.origin[2]

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        axes[0].plot(z, phi_q[order], "k-", lw=2, label="QATK")
        axes[0].plot(z, phi_fit[order], "C0.-", ms=3,
                     label=f"DM spatial fit (max {np.max(np.abs(err)):.1f} mV)")
        axes[0].set_ylabel(r"$\phi$ (V)")
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        axes[1].plot(z, err[order], "C1.-", ms=3)
        axes[1].axhline(0, color="k", lw=0.4)
        axes[1].set_xlabel("z (Å)")
        axes[1].set_ylabel(r"$\Delta\phi$ (mV)")
        axes[1].grid(alpha=0.3)
        OUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(OUT_PLOT, dpi=140)
        plt.close(fig)
        print(f"\n  Plot -> {OUT_PLOT}")
    except Exception as exc:
        print(f"\n  (plot skipped: {exc})")

    print(f"\n  Saved calibration -> {CALIBRATION_REF}")
    print(f"  diag={calib.diag_scale:.4f}  offdiag={calib.offdiag_scale:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
