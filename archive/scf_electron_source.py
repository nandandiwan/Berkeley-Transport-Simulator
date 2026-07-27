"""Map SCF NEGF density output to FEM Poisson electron source cells."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from dm_spatial_rho import (
    edd_fem_cells_from_dm,
    edd_fem_cells_hybrid_qatk,
    load_calibration,
)
from poisson_source import electron_cells_from_atoms


def electron_cells_for_poisson_mode(
    mode: str,
    translator,
    density_dict: dict,
    *,
    n_neutral_atom: np.ndarray,
    data_dir: Path | str,
    atom_coords: np.ndarray,
    device_origin: np.ndarray,
    orbs_per_atom: int = 10,
    bond_charge_cells: np.ndarray | None = None,
    slater_zeta_per_A: float = 0.8,
    slater_n_quantum: int = 3,
    dm_orb_weights: np.ndarray | None = None,
    dm_basis=None,
    dm_mesh_cache=None,
    dm_spatial_variant: str = "calibrated",
) -> np.ndarray:
    """Return Berkeley-normalized DG0 electron deviation on FEM cells."""
    mode = str(mode).lower()
    n_atom = np.asarray(density_dict["n_atom"], dtype=np.float64)

    if mode == "dm_spatial":
        variant = str(dm_spatial_variant).lower()
        if variant in ("hybrid", "bond", "hybrid_orbital"):
            return edd_fem_cells_hybrid_qatk(
                translator, data_dir,
                device_origin=np.asarray(device_origin, dtype=np.float64),
                orbs_per_atom=int(orbs_per_atom),
                diagonal="orbital",
            )
        P_kw = density_dict.get("P_kw")
        if P_kw is None:
            raise ValueError("dm_spatial mode requires density_dict['P_kw']")
        use_cal = variant not in ("full", "raw", "spatial")
        calib = load_calibration() if use_cal else None
        return edd_fem_cells_from_dm(
            translator,
            np.asarray(P_kw, dtype=np.complex128),
            np.asarray(atom_coords, dtype=np.float64),
            device_origin=np.asarray(device_origin, dtype=np.float64),
            orbs_per_atom=int(orbs_per_atom),
            calibration=calib,
            use_saved_calibration=False,
            orb_weights=dm_orb_weights,
            basis=dm_basis,
            mesh_cache=dm_mesh_cache,
        )

    return electron_cells_from_atoms(
        translator,
        n_atom,
        n_neutral_atom,
        smear="slater" if mode == "slater" else "gaussian",
        bond_charge_cells=bond_charge_cells,
        slater_zeta_per_A=slater_zeta_per_A,
        slater_n_quantum=slater_n_quantum,
    )
