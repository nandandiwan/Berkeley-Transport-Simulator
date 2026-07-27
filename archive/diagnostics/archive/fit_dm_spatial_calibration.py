#!/usr/bin/env python3
"""Fit and save DM spatial Slater calibration vs QATK grid EDD.

Run::

    PYTHONPATH=device_sims negf_env/bin/python -u \\
        device_sims/diagnostics/fit_dm_spatial_calibration.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from atom_fem_translator import AtomFEMTranslator
from atomistic_device import atomistic_device_from_tb_data
from dm_spatial_rho import CALIBRATION_REF, fit_calibration_to_qatk_edd
from fem_mesh import build_device_box_spaces
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"


def main():
    data = load_pn_junction_data(str(DATA_DIR))
    device = atomistic_device_from_tb_data(data)
    atom_vol = float(data.metadata["atom_volume_angstrom3"]) * 1.0e-30
    opa = int(data.orbs_per_atom or 10)
    fem = build_device_box_spaces(device.extent, (4, 4, 280))
    tr = AtomFEMTranslator(
        device.coords_mesh, fem.domain, device.n_orbitals,
        orbs_per_atom=opa, physical_atom_volume_m3=atom_vol, verbose=False)
    coords = __import__("numpy").load(DATA_DIR / "central_coords_angstrom.npy")
    print(f"Fitting on production mesh -> {CALIBRATION_REF}")
    fit_calibration_to_qatk_edd(
        DATA_DIR, tr, coords, device_origin=device.origin,
        orbs_per_atom=opa, maxiter=40, save_path=CALIBRATION_REF, verbose=True)


if __name__ == "__main__":
    main()
