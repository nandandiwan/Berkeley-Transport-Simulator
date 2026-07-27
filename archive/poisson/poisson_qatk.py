"""QATK-matched 3D Poisson setup for Berkeley FEM.

QATK solves Poisson for the *ElectrostaticDifferencePotential* using a
3D source built from:

    rho(r) = NdNa_alpha(z) + ElectronDifferenceDensity(x, y, z)

(in QATK's sign convention; Berkeley's FEM stores this as a single
``rho_fixed`` cell field with ``n = p = 0``, or equivalently
``rho_fixed = NdNa``, ``n = EDD``).

Compared to the legacy Berkeley path (per-atom Mulliken counts smeared by
a Gaussian onto a 1.92 x 1.92 A^2 transverse mesh), the QATK path:

  * uses the QATK transverse supercell (typically 3.84 x 3.84 A^2)
  * places NdNa as a volumetric alpha-doping step in e/A^3 (not atom smear)
  * samples ``ElectronDifferenceDensity`` from QATK's 11 x 11 x 381 grid

**EDD injection** (for live SCF): each iteration still smears the *current*
Berkeley Mulliken deviation ``(n - n_neutral)``, but adds a static
*bond-charge* correction

    bond_charge = EDD_QATK_grid - Gauss(n_QATK_ref - n_neutral)

so that when NEGF reproduces the QATK reference Mulliken, the Poisson
source matches direct EDD grid injection. When NEGF differs, only the
smooth Mulliken deviation changes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from atom_fem_translator import AtomFEMTranslator
from doping import doping_profile_to_atoms
from fem_mesh import build_device_box_spaces
from poisson_si import PoissonFE3D, alpha_from_density_scale


@dataclass
class QATKPoissonContext:
    """Geometry + grid metadata for a QATK-aligned FEM box."""

    extent_angstrom: np.ndarray
    mesh_resolution: tuple[int, int, int]
    qx: np.ndarray
    qy: np.ndarray
    qz: np.ndarray
    shift_xy: tuple[float, float]
    coords_mesh: np.ndarray
    contact_axis: int
    ndna_p_eA3: float
    ndna_n_eA3: float
    slab_p: tuple[float, float]
    slab_n: tuple[float, float]
    data_dir: Path | None = None


def _load_qatk_axes(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    qx = np.load(data_dir / "phi_qatk_axis_x_A.npy")
    qy = np.load(data_dir / "phi_qatk_axis_y_A.npy")
    qz = np.load(data_dir / "phi_qatk_axis_z_A.npy")
    return qx.astype(float), qy.astype(float), qz.astype(float)


def ndna_volumetric_eA3(
    z: np.ndarray,
    *,
    slab_p: tuple[float, float],
    slab_n: tuple[float, float],
    ndna_p_eA3: float,
    ndna_n_eA3: float,
) -> np.ndarray:
    """QATK alpha-doping volumetric NdNa(z) in e/A^3."""
    z = np.asarray(z, dtype=float)
    out = np.zeros_like(z)
    in_p = (z >= slab_p[0]) & (z < slab_p[1])
    in_n = (z >= slab_n[0]) & (z < slab_n[1])
    out[in_p] = ndna_p_eA3
    out[in_n] = ndna_n_eA3
    return out


def qatk_context_from_data(
    data_dir: Path | str,
    device,
    *,
    mesh_resolution: tuple[int, int, int] | None = None,
) -> QATKPoissonContext:
    """Build QATK grid context from exported axes + metadata."""
    data_dir = Path(data_dir)
    md = json.load(open(data_dir / "metadata.json", encoding="utf-8"))
    qx, qy, qz = _load_qatk_axes(data_dir)
    extent = np.array([qx[-1] - qx[0], qy[-1] - qy[0], qz[-1] - qz[0]],
                        dtype=float)
    if mesh_resolution is None:
        mesh_resolution = (max(10, qx.size - 1), max(10, qy.size - 1),
                           max(280, qz.size - 1))
    atom_vol_A3 = float(md["atom_volume_angstrom3"])
    comp = md["doping_compensation_per_atom"]
    p_per = float(comp["p_type"])
    n_per = float(comp["n_type"])
    slabs = md["doping_slabs_angstrom"]
    axis_name = str(md.get("contact_axis", "z")).lower()
    contact_axis = {"x": 0, "y": 1, "z": 2}.get(axis_name, 2)
    coords = np.asarray(device.coords_mesh, dtype=float).copy()
    shift_x = (extent[0] - device.extent[0]) / 2.0
    shift_y = (extent[1] - device.extent[1]) / 2.0
    coords[:, 0] += shift_x
    coords[:, 1] += shift_y
    return QATKPoissonContext(
        extent_angstrom=extent,
        mesh_resolution=tuple(int(x) for x in mesh_resolution),
        qx=qx, qy=qy, qz=qz,
        shift_xy=(float(shift_x), float(shift_y)),
        coords_mesh=coords,
        contact_axis=contact_axis,
        ndna_p_eA3=p_per / atom_vol_A3,
        ndna_n_eA3=n_per / atom_vol_A3,
        slab_p=(float(slabs["p_type"][0]), float(slabs["p_type"][1])),
        slab_n=(float(slabs["n_type"][0]), float(slabs["n_type"][1])),
        data_dir=data_dir,
    )


def build_qatk_poisson(
    device,
    ctx: QATKPoissonContext,
    *,
    atom_volume_m3: float,
    orbs_per_atom: int,
    vbi_V: float,
    eps_r: float = 11.7,
    bc_left_V: float = 0.0,
    bc_right_V: float | None = None,
    prefix: str = "qatk_poisson_",
) -> tuple[PoissonFE3D, AtomFEMTranslator]:
    """Create FEM Poisson + translator on the QATK-aligned mesh."""
    fem = build_device_box_spaces(ctx.extent_angstrom, ctx.mesh_resolution)
    tr = AtomFEMTranslator(
        ctx.coords_mesh, fem.domain, device.n_orbitals,
        orbs_per_atom=orbs_per_atom,
        physical_atom_volume_m3=atom_volume_m3,
        verbose=False,
    )
    poisson = PoissonFE3D(
        fem.domain, fem.V, fem.Q, tr,
        eps_face=1e-6, anderson_depth=0,
        contact_axis=ctx.contact_axis,
    )
    if bc_right_V is None:
        bc_right_V = float(vbi_V)
    alpha = alpha_from_density_scale(
        length_unit_m=1.0e-10, density_scale_m3=1.0e24)
    from negf_functions import V0
    poisson.make_problem(
        alpha, eps_r, bc_left_V / V0, bc_right_V / V0, prefix=prefix)
    return poisson, tr


def _cell_points_qatk_frame(
    translator,
    ctx: QATKPoissonContext,
) -> np.ndarray:
    """Map FEM cell midpoints into QATK grid coordinates (A)."""
    cell_mids = np.asarray(translator.cell_mids, dtype=float)
    sx, sy = ctx.shift_xy
    period_x = float(ctx.qx[-1] - ctx.qx[0])
    period_y = float(ctx.qy[-1] - ctx.qy[0])
    x_q = np.mod(cell_mids[:, 0] - sx, period_x) + ctx.qx[0]
    y_q = np.mod(cell_mids[:, 1] - sy, period_y) + ctx.qy[0]
    z_q = np.clip(cell_mids[:, 2], ctx.qz[0], ctx.qz[-1])
    return np.column_stack([x_q, y_q, z_q])


def sample_edd_grid_on_cells(
    translator,
    ctx: QATKPoissonContext,
    edd_grid_eA3: np.ndarray,
) -> np.ndarray:
    """Interpolate EDD (e/A^3) onto FEM cell centres."""
    edd_grid = np.asarray(edd_grid_eA3, dtype=np.float64)
    interp = RegularGridInterpolator(
        (ctx.qx, ctx.qy, ctx.qz), edd_grid,
        method="linear", bounds_error=False, fill_value=0.0)
    return interp(_cell_points_qatk_frame(translator, ctx))


def edd_cells_normalized(
    translator,
    ctx: QATKPoissonContext,
    edd_eA3: np.ndarray,
    *,
    density_scale_m3: float = 1.0e24,
) -> np.ndarray:
    """Convert e/A^3 samples to Berkeley DG0 stored units."""
    return np.asarray(edd_eA3, dtype=float) * 1.0e30 / density_scale_m3


def ndna_cells_normalized(
    translator,
    ctx: QATKPoissonContext,
    *,
    density_scale_m3: float = 1.0e24,
) -> np.ndarray:
    """QATK volumetric NdNa(z) on FEM cells (Berkeley stored units)."""
    z_cells = translator.cell_mids[:, ctx.contact_axis]
    ndna_eA3 = ndna_volumetric_eA3(
        z_cells,
        slab_p=ctx.slab_p, slab_n=ctx.slab_n,
        ndna_p_eA3=ctx.ndna_p_eA3, ndna_n_eA3=ctx.ndna_n_eA3,
    )
    return ndna_eA3 * 1.0e30 / density_scale_m3


def load_qatk_edd_cells_normalized(
    translator,
    ctx: QATKPoissonContext,
) -> np.ndarray:
    """Load ``rho_qatk_grid_eA3.npy`` and sample onto FEM cells."""
    if ctx.data_dir is None:
        raise ValueError("QATKPoissonContext.data_dir required")
    edd = np.load(ctx.data_dir / "rho_qatk_grid_eA3.npy")
    return edd_cells_normalized(
        translator, ctx, sample_edd_grid_on_cells(translator, ctx, edd))


def rho_total_qatk_normalized(
    translator,
    ctx: QATKPoissonContext,
    *,
    edd_cells: np.ndarray | None = None,
) -> np.ndarray:
    """Combined QATK source ``NdNa - EDD`` in Berkeley stored units."""
    ndna = ndna_cells_normalized(translator, ctx)
    if edd_cells is None:
        edd_cells = load_qatk_edd_cells_normalized(translator, ctx)
    return ndna - np.asarray(edd_cells, dtype=float)


def set_qatk_source_frozen(
    poisson: PoissonFE3D,
    ctx: QATKPoissonContext,
    *,
    edd_cells: np.ndarray | None = None,
) -> np.ndarray:
    """Set ``rho_fixed = NdNa - EDD``, ``n = p = J = 0`` (validation mode)."""
    rho = rho_total_qatk_normalized(
        poisson.tr, ctx, edd_cells=edd_cells)
    z = np.zeros(poisson.tr.n_cells, dtype=np.float64)
    poisson.set_density_inputs(
        n_cells=z, p_cells=z, J_cells=z, rho_fixed_cells=rho)
    return rho


def build_bond_charge_cells(
    translator,
    ctx: QATKPoissonContext,
    n_qatk_atom: np.ndarray,
    n_neutral_atom: np.ndarray,
    *,
    smear: str = "gaussian",
) -> np.ndarray:
    """Static bond-charge field for EDD injection mode."""
    edd = load_qatk_edd_cells_normalized(translator, ctx)
    n_diff = np.asarray(n_qatk_atom, dtype=float) - np.asarray(
        n_neutral_atom, dtype=float)
    if smear == "gaussian":
        smear_fn = translator.atom_to_fem_density
    elif smear == "slater":
        smear_fn = translator.atom_to_fem_density_slater
    else:
        raise ValueError(f"unknown smear {smear!r}")
    return edd - smear_fn(n_diff)


def set_qatk_source_scf(
    poisson: PoissonFE3D,
    ctx: QATKPoissonContext,
    n_atom: np.ndarray,
    n_neutral_atom: np.ndarray,
    *,
    bond_charge_cells: np.ndarray | None = None,
    smear: str = "gaussian",
    J_atom: np.ndarray | None = None,
) -> None:
    """Live SCF source: sharp NdNa + Mulliken smear + optional bond charge."""
    n_input = np.asarray(n_atom, dtype=float) - np.asarray(
        n_neutral_atom, dtype=float)
    if smear == "gaussian":
        smear_fn = poisson.tr.atom_to_fem_density
    elif smear == "slater":
        smear_fn = poisson.tr.atom_to_fem_density_slater
    else:
        raise ValueError(f"unknown smear {smear!r}")
    n_cells = smear_fn(n_input)
    if bond_charge_cells is not None:
        n_cells = n_cells + np.asarray(bond_charge_cells, dtype=float)
    rho_fixed = ndna_cells_normalized(poisson.tr, ctx)
    z = np.zeros(poisson.tr.n_cells, dtype=np.float64)
    if J_atom is None:
        J_cells = z
    else:
        J_cells = smear_fn(J_atom, signed=False)
    poisson.set_density_inputs(
        n_cells=n_cells, p_cells=z.copy(), J_cells=J_cells,
        rho_fixed_cells=rho_fixed,
    )


def qatk_data_available(data_dir: Path | str) -> bool:
    data_dir = Path(data_dir)
    needed = (
        "rho_qatk_grid_eA3.npy",
        "phi_qatk_axis_x_A.npy",
        "phi_qatk_axis_y_A.npy",
        "phi_qatk_axis_z_A.npy",
    )
    return all((data_dir / f).is_file() for f in needed)
