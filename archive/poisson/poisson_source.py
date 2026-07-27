"""Poisson source builders for the AtomFEMTranslator + 3D FEM path.

Berkeley's Poisson equation (``poisson_fem.PoissonFEM``) uses::

    -div(eps grad phi) = alpha * (rho_fixed - n + p)

with normalized DG0 cell densities. For QATK cross-checks the converged
source is ``rho_fixed = NdNa(r)`` and ``n = EDD(r)`` (electron difference
density). Per-atom Mulliken counts enter through Gaussian/Slater smearing
or through a static bond-charge correction derived from QATK's grid EDD.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from doping import DopingProfile, doping_profile_to_cells


def qatk_grid_axes(extent_angstrom: np.ndarray, grid_shape: tuple[int, ...]):
    """Cell-centred QATK-style axes for a uniform grid over ``extent``."""
    extent = np.asarray(extent_angstrom, dtype=float)
    nx, ny, nz = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))
    xs = (np.arange(nx) + 0.5) * (extent[0] / nx)
    ys = (np.arange(ny) + 0.5) * (extent[1] / ny)
    zs = (np.arange(nz) + 0.5) * (extent[2] / nz)
    return xs, ys, zs


def sample_qatk_edd_on_fem_cells(
    translator,
    edd_grid_eA3: np.ndarray,
    extent_angstrom: np.ndarray,
    *,
    density_scale_m3: float = 1.0e24,
) -> np.ndarray:
    """Interpolate QATK ``ElectronDifferenceDensity`` onto FEM cell midpoints.

    Returns Berkeley-normalized DG0 values (physical e/m^3 divided by
    ``density_scale_m3``). The QATK grid is periodically tiled in x/y so
    cell midpoints outside the primitive xy cell map correctly.
    """
    edd_grid = np.asarray(edd_grid_eA3, dtype=np.float64)
    extent = np.asarray(extent_angstrom, dtype=float)
    nx, ny, nz = edd_grid.shape
    xs, ys, zs = qatk_grid_axes(extent, (nx, ny, nz))
    xs_tile = np.concatenate([xs, xs + extent[0]])
    ys_tile = np.concatenate([ys, ys + extent[1]])
    edd_tile = np.tile(edd_grid, (2, 2, 1))
    interp = RegularGridInterpolator(
        (xs_tile, ys_tile, zs), edd_tile,
        bounds_error=False, fill_value=0.0, method="linear")
    pts = np.asarray(translator.cell_mids, dtype=float).copy()
    pts[:, 0] = np.mod(pts[:, 0], extent[0])
    pts[:, 1] = np.mod(pts[:, 1], extent[1])
    edd_eA3 = interp(pts)
    return edd_eA3 * 1.0e30 / density_scale_m3


def load_qatk_edd_on_cells(
    translator,
    data_dir: Path | str,
    *,
    density_scale_m3: float = 1.0e24,
) -> np.ndarray:
    """Load ``rho_qatk_grid_eA3.npy`` and sample onto ``translator`` cells."""
    data_dir = Path(data_dir)
    edd_grid = np.load(data_dir / "rho_qatk_grid_eA3.npy")
    md = json.load(open(data_dir / "metadata.json", encoding="utf-8"))
    extent = np.asarray(md["device_extent_angstrom"], dtype=float)
    return sample_qatk_edd_on_fem_cells(
        translator, edd_grid, extent, density_scale_m3=density_scale_m3)


def ndna_cells_from_profile(
    profile: DopingProfile,
    translator,
    device_origin: np.ndarray,
    *,
    density_scale_m3: float = 1.0e24,
) -> np.ndarray:
    """Sharp QATK-style NdNa(r) evaluated on FEM cell centres."""
    cell_coords = translator.cell_mids + np.asarray(device_origin, dtype=float)
    return doping_profile_to_cells(
        profile, cell_coords, density_scale_m3=density_scale_m3)


def build_bond_charge_cells(
    translator,
    n_qatk_atom: np.ndarray,
    n_neutral_atom: np.ndarray,
    edd_cells_normalized: np.ndarray,
    *,
    smear_fn=None,
) -> np.ndarray:
    """Static bond-charge field: ``EDD_grid - Gauss(n_qatk - n_neutral)``.

    When Berkeley NEGF reproduces QATK Mulliken, adding this to the
    per-iteration Gaussian smear of ``(n - n_neutral)`` makes the Poisson
    source identical to direct QATK EDD injection.
    """
    if smear_fn is None:
        smear_fn = translator.atom_to_fem_density
    n_diff_qatk = np.asarray(n_qatk_atom, dtype=float) - np.asarray(
        n_neutral_atom, dtype=float)
    smear_qatk = smear_fn(n_diff_qatk)
    return np.asarray(edd_cells_normalized, dtype=float) - smear_qatk


def build_qatk_bond_charge_cells(
    translator,
    data_dir: Path | str,
    n_qatk_atom: np.ndarray,
    n_neutral_atom: np.ndarray,
    *,
    smear: str = "gaussian",
    slater_zeta_per_A: float = 0.8,
    slater_n_quantum: int = 3,
) -> np.ndarray:
    """Static bond-charge field: ``EDD_grid - smear(n_qatk - n_neutral)``."""
    edd_cells = load_qatk_edd_on_cells(translator, data_dir)
    if str(smear).lower() == "slater":
        smear_fn = lambda v: translator.atom_to_fem_density_slater(
            v, signed=True,
            zeta_per_A=float(slater_zeta_per_A),
            n_quantum=int(slater_n_quantum))
    else:
        smear_fn = translator.atom_to_fem_density
    return build_bond_charge_cells(
        translator, n_qatk_atom, n_neutral_atom, edd_cells, smear_fn=smear_fn)


def electron_cells_from_dm_spatial(
    translator,
    data_dir: Path | str,
    *,
    atom_coords: np.ndarray | None = None,
    device_origin: np.ndarray | None = None,
    orbs_per_atom: int = 10,
    density_scale_m3: float = 1.0e24,
    mode: str = "full",
    **kwargs,
) -> np.ndarray:
    """DM -> spatial rho(r) electron source on DG0 cells.

    Modes
    -----
    ``full`` / ``spatial`` : DM expansion with off-diagonal bond charge.
    ``orbital`` / ``diag`` : per-orbital Slater smear only.
    ``calibrated``         : fitted Slater scales vs QATK grid EDD.
    ``hybrid``             : orbital smear + static QATK bond-charge residual.
    ``qatk`` / ``qatk_edd`` : direct QATK grid EDD (best frozen-n match).
    """
    from dm_spatial_rho import (
        edd_fem_cells_hybrid_qatk,
        edd_fem_cells_qatk,
        load_dm_edd_on_cells,
        load_dm_orbital_edd_on_cells,
    )

    m = str(mode).lower()
    if m in ("qatk", "qatk_edd", "edd"):
        return edd_fem_cells_qatk(data_dir, translator)
    if m in ("hybrid", "bond", "hybrid_orbital"):
        return edd_fem_cells_hybrid_qatk(
            translator, data_dir, device_origin=device_origin,
            orbs_per_atom=orbs_per_atom, diagonal="orbital")
    if m in ("hybrid_gauss", "hybrid_gaussian"):
        return edd_fem_cells_hybrid_qatk(
            translator, data_dir, device_origin=device_origin,
            orbs_per_atom=orbs_per_atom, diagonal="gaussian")
    if m in ("orbital", "diag", "diagonal"):
        return load_dm_orbital_edd_on_cells(
            data_dir, translator, orbs_per_atom=orbs_per_atom)
    if m in ("calibrated", "calib"):
        return load_dm_edd_on_cells(
            data_dir, translator,
            atom_coords=atom_coords,
            device_origin=device_origin,
            orbs_per_atom=orbs_per_atom,
            density_scale_m3=density_scale_m3,
            use_saved_calibration=True,
            **kwargs,
        )
    return load_dm_edd_on_cells(
        data_dir, translator,
        atom_coords=atom_coords,
        device_origin=device_origin,
        orbs_per_atom=orbs_per_atom,
        density_scale_m3=density_scale_m3,
        use_saved_calibration=False,
        **kwargs,
    )


def electron_cells_from_atoms(
    translator,
    n_atom: np.ndarray,
    n_neutral_atom: np.ndarray,
    *,
    smear: str = "gaussian",
    bond_charge_cells: np.ndarray | None = None,
    slater_zeta_per_A: float = 0.8,
    slater_n_quantum: int = 3,
) -> np.ndarray:
    """Map per-atom electron deviation ``(n - n_neutral)`` to DG0 cells."""
    n_input = np.asarray(n_atom, dtype=float) - np.asarray(
        n_neutral_atom, dtype=float)
    if smear == "gaussian":
        n_cells = translator.atom_to_fem_density(n_input)
    elif smear == "slater":
        n_cells = translator.atom_to_fem_density_slater(
            n_input, signed=True,
            zeta_per_A=slater_zeta_per_A, n_quantum=slater_n_quantum)
    else:
        raise ValueError(f"unknown smear {smear!r}")
    if bond_charge_cells is not None:
        n_cells = n_cells + np.asarray(bond_charge_cells, dtype=float)
    return n_cells
