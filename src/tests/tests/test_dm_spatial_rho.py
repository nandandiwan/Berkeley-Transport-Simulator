"""Tests for DM -> spatial rho(r) Poisson source."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "DFT_data" / "TB_pn_junction_2e19"

pytestmark = pytest.mark.skipif(
    not (DATA / "density_matrix_kstack.npy").is_file(),
    reason="QATK DM export not present",
)


def test_kweighted_dm_trace():
    from qatk_density import load_kweighted_density_matrix

    P = load_kweighted_density_matrix(DATA)
    assert P.shape == (1040, 1040)
    assert np.allclose(P, P.T, atol=1.0e-10)
    assert abs(np.trace(P) - 416.0) < 0.01


def test_dm_spatial_charge_conservation():
    from atom_fem_translator import AtomFEMTranslator
    from atomistic_device import atomistic_device_from_tb_data
    from dm_spatial_rho import load_dm_edd_on_cells
    from fem_mesh import build_device_box_spaces
    from qatk_density import load_qatk_mulliken_from_dm
    from si_data import load_pn_junction_data

    data = load_pn_junction_data(str(DATA))
    device = atomistic_device_from_tb_data(data)
    atom_vol = float(data.metadata["atom_volume_angstrom3"]) * 1.0e-30
    opa = int(data.orbs_per_atom or 10)
    fem = build_device_box_spaces(device.extent, (4, 4, 80))
    tr = AtomFEMTranslator(
        device.coords_mesh, fem.domain, device.n_orbitals,
        orbs_per_atom=opa, physical_atom_volume_m3=atom_vol, verbose=False)
    n_dm, _ = load_qatk_mulliken_from_dm(DATA, orbs_per_atom=opa)
    n_cells = load_dm_edd_on_cells(
        DATA, tr, device_origin=device.origin, orbs_per_atom=opa)
    vol = tr.cell_volumes_m3 * tr._volumetric_correction
    total = float(np.sum(n_cells * tr.density_scale_m3 * vol))
    assert abs(total - float(np.sum(n_dm - 4.0))) < 1.0e-10
