"""Tests for bare-H equilibrium SCF against the intrinsic QATK reference."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
DATA_DIR = ROOT / "DFT_data" / "TB_pn_junction_0"
REF_DIR = HERE / "diagnostics" / "intrinsic_qatk"

pytestmark = pytest.mark.skipif(
    not (DATA_DIR / "H_bare_kstack.npy").is_file()
    or not (REF_DIR / "mulliken_qatk_per_atom.npy").is_file()
    or not (REF_DIR / "qatk_sigma_L.npy").is_file(),
    reason="intrinsic bare-H / QATK reference data not present",
)


@pytest.mark.slow
def test_intrinsic_bare_h_scf_has_contact_floor_without_embed():
    """Bare H only: expect ~0.07 me/atom contact spike vs QATK (no H_embed)."""
    from bare_h_equilibrium_scf import BareHEquilibriumSCF, BareHEquilibriumSCFConfig

    cfg = BareHEquilibriumSCFConfig(
        data_dir=DATA_DIR,
        reference_dir=REF_DIR,
        sigma_dir=REF_DIR,
        geometry_dir=ROOT / "DFT_data" / "TB_pn_junction_2e19",
        concentration_cm3=0.0,
        poisson_mode="flat",
        max_iter=3,
        verbose=False,
    )
    result = BareHEquilibriumSCF(cfg).run()
    n_qatk = np.load(REF_DIR / "mulliken_qatk_per_atom.npy")
    err_me = (result.n_atom - n_qatk) * 1e3
    assert np.max(np.abs(err_me)) > 0.04
    assert abs(err_me[0]) > 0.04 or abs(err_me[-1]) > 0.04


def test_qatk_dm_matches_api_mulliken():
    from qatk_density import compare_dm_to_api_mulliken

    data_dir = ROOT / "DFT_data" / "TB_pn_junction_2e19"
    if not (data_dir / "density_matrix_kstack.npy").is_file():
        pytest.skip("no QATK DM export")
    stats = compare_dm_to_api_mulliken(data_dir)
    # QATK API Mulliken vs Re diag(P@S) differ by ~0.4 me in the export bundle.
    assert stats["max_me"] < 0.5
