"""Density matrix -> spatial charge density for Poisson.

Builds a real-space electron density from the k-weighted QATK density
matrix using Bassani sp3d5s* Slater-type orbitals (Cartesian angular
parts + shell-dependent radial factors):

    rho(r) = sum_{ij} Re(P_ij) phi_i(r) phi_j(r)

and the Poisson electron source (EDD-like deviation)

    n(r) = rho(r) - rho_neutral(r)

Off-diagonal (bond-charge) terms are included for atom pairs within a
finite cutoff. Orbital amplitudes are renormalized on the FEM mesh so
integrated charge matches the Mulliken projection of ``P``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from qatk_density import load_kweighted_density_matrix, load_qatk_mulliken_from_dm

# Bassani sp3d5s* ordering within each atom.
BASSANI_ORBITAL_LABELS = (
    "s", "px", "py", "pz", "dxy", "dyz", "dzx", "dx2y2", "dz2", "s*",
)

# Neutral valence occupations (spin-summed, 4 e/atom total).
NEUTRAL_ORB_OCC = np.array(
    [2.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    dtype=np.float64,
)

# Clementi-Roetti exponents (1/Bohr) -> converted to 1/Ang in module init.
_ZETA_BOHR = (1.6345, 1.4284, 1.0, 0.8)
_N_QN = (3, 3, 3, 4)
_SHELL_INDEX = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2, 3], dtype=int)

CALIBRATION_REF = (
    Path(__file__).resolve().parent
    / "tests" / "diagnostics" / "references" / "dm_spatial_calibration.npz"
)


@dataclass
class DMSpatialCalibration:
    """Fitted Slater / bond-charge scales vs QATK grid EDD."""

    shell_zeta_scale: np.ndarray = field(
        default_factory=lambda: np.ones(4, dtype=np.float64))
    offdiag_scale: float = 1.0
    diag_scale: float = 1.0

    def scaled_basis(self, base: SlaterBasisParams | None = None) -> SlaterBasisParams:
        base = base or default_slater_basis_params()
        z = np.asarray(self.shell_zeta_scale, dtype=np.float64)
        zeta = tuple(float(base.zeta_per_A[i]) * float(z[i]) for i in range(4))
        return SlaterBasisParams(
            zeta_per_A=zeta,
            n_quantum=base.n_quantum,
            shell_index=base.shell_index.copy(),
            orb_norm=base.orb_norm.copy(),
        )


def save_calibration(calib: DMSpatialCalibration, path: Path | str | None = None) -> Path:
    path = Path(path or CALIBRATION_REF)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        shell_zeta_scale=np.asarray(calib.shell_zeta_scale, dtype=np.float64),
        offdiag_scale=float(calib.offdiag_scale),
        diag_scale=float(calib.diag_scale),
    )
    return path


def load_calibration(path: Path | str | None = None) -> DMSpatialCalibration | None:
    path = Path(path or CALIBRATION_REF)
    if not path.is_file():
        return None
    d = np.load(path)
    return DMSpatialCalibration(
        shell_zeta_scale=np.asarray(d["shell_zeta_scale"], dtype=np.float64),
        offdiag_scale=float(d["offdiag_scale"]),
        diag_scale=float(d["diag_scale"]),
    )


@dataclass(frozen=True)
class SlaterBasisParams:
    """Radial + angular parameters for one Bassani Si atom."""

    zeta_per_A: tuple[float, float, float, float]
    n_quantum: tuple[int, int, int, int]
    shell_index: np.ndarray
    orb_norm: np.ndarray  # L2 scale (reference grid)


def _integrate_orbital_sq(orb_local: int, basis: SlaterBasisParams) -> float:
    """int |phi_orb_local(r)|^2 d^3r on a reference Cartesian grid."""
    n = 48
    L = 10.0
    xs = np.linspace(-L, L, n)
    XX, YY, ZZ = np.meshgrid(xs, xs, xs, indexing="ij")
    pts = np.stack([XX.ravel(), YY.ravel(), ZZ.ravel()], axis=1)
    dv = (2.0 * L / n) ** 3
    phi = evaluate_atom_orbitals_at_points(
        np.zeros((1, 3)), 0, pts, basis=basis, orbs_per_atom=10)
    return float(np.sum(phi[orb_local] ** 2) * dv)


def default_slater_basis_params() -> SlaterBasisParams:
    bohr_to_A = 0.529177249
    zeta_A = tuple(z / bohr_to_A for z in _ZETA_BOHR)
    n_qn = tuple(int(n) for n in _N_QN)
    basis = SlaterBasisParams(
        zeta_per_A=zeta_A,
        n_quantum=n_qn,
        shell_index=_SHELL_INDEX.copy(),
        orb_norm=np.ones(10, dtype=np.float64),
    )
    orb_norm = np.zeros(10, dtype=np.float64)
    for o in range(10):
        integral = _integrate_orbital_sq(o, basis)
        orb_norm[o] = 1.0 / np.sqrt(max(integral, 1.0e-30))
    return SlaterBasisParams(
        zeta_per_A=zeta_A,
        n_quantum=n_qn,
        shell_index=_SHELL_INDEX.copy(),
        orb_norm=orb_norm,
    )


def _angular_factor(orb_local: int, dx, dy, dz, r):
    """Real Cartesian angular part (dimensionless)."""
    orb_local = int(orb_local)
    tiny = 1.0e-14
    safe = r > tiny
    inv_r = np.where(safe, 1.0 / r, 0.0)
    inv_r2 = inv_r * inv_r
    if orb_local == 0:
        return np.ones_like(r)
    if orb_local == 1:
        return np.where(safe, dx * inv_r, 0.0)
    if orb_local == 2:
        return np.where(safe, dy * inv_r, 0.0)
    if orb_local == 3:
        return np.where(safe, dz * inv_r, 0.0)
    if orb_local == 4:
        return np.where(safe, dx * dy * inv_r2, 0.0)
    if orb_local == 5:
        return np.where(safe, dy * dz * inv_r2, 0.0)
    if orb_local == 6:
        return np.where(safe, dz * dx * inv_r2, 0.0)
    if orb_local == 7:
        return np.where(safe, (dx * dx - dy * dy) * inv_r2, 0.0)
    if orb_local == 8:
        return np.where(safe, (3.0 * dz * dz - r * r) * inv_r2, 0.0)
    if orb_local == 9:
        return np.ones_like(r)
    raise ValueError(f"invalid orbital index {orb_local}")


def _radial_factor(orb_local: int, r, basis: SlaterBasisParams):
    sh = int(basis.shell_index[orb_local])
    n = int(basis.n_quantum[sh])
    zeta = float(basis.zeta_per_A[sh])
    return np.power(r, max(n - 1, 0)) * np.exp(-zeta * np.asarray(r, dtype=np.float64))


def evaluate_atom_orbitals_at_points(
    atom_coords: np.ndarray,
    atom_index: int,
    points: np.ndarray,
    *,
    basis: SlaterBasisParams | None = None,
    orbs_per_atom: int = 10,
    orb_scales: np.ndarray | None = None,
) -> np.ndarray:
    """Return ``(orbs_per_atom, n_points)`` basis values in 1/A^(3/2)."""
    basis = basis or default_slater_basis_params()
    opa = int(orbs_per_atom)
    pts = np.asarray(points, dtype=np.float64)
    d = pts - np.asarray(atom_coords[atom_index], dtype=np.float64)
    r = np.linalg.norm(d, axis=1)
    dx, dy, dz = d.T
    out = np.zeros((opa, pts.shape[0]), dtype=np.float64)
    scales = (np.ones(opa) if orb_scales is None
              else np.asarray(orb_scales, dtype=np.float64))
    for o in range(opa):
        ang = _angular_factor(o, dx, dy, dz, r)
        rad = _radial_factor(o, r, basis)
        out[o] = scales[o] * basis.orb_norm[o] * ang * rad
    return out


def _mesh_orbital_weights(
    translator,
    atom_coords: np.ndarray,
    *,
    basis: SlaterBasisParams | None = None,
    orbs_per_atom: int = 10,
) -> np.ndarray:
    """Per-orbital factors so int_mesh |phi_i|^2 dV = 1 for each orbital."""
    basis = basis or default_slater_basis_params()
    opa = int(orbs_per_atom)
    n_atoms = len(atom_coords)
    vol = translator.cell_volumes_m3 * translator._volumetric_correction
    pts = np.asarray(translator.cell_mids, dtype=np.float64)
    weights = np.ones(n_atoms * opa, dtype=np.float64)
    for a in range(n_atoms):
        phi = evaluate_atom_orbitals_at_points(
            atom_coords, a, pts, basis=basis, orbs_per_atom=opa)
        for o in range(opa):
            idx = a * opa + o
            norm_sq = float(np.sum(phi[o] ** 2 * vol))
            if norm_sq > 0.0:
                weights[idx] = 1.0 / np.sqrt(norm_sq)
    return weights


@dataclass
class DMSpatialMeshCache:
    """Precomputed neighbor lists for DM spatial rho (reused each SCF iter)."""

    neighbors: list
    atom_coords: np.ndarray
    pair_cutoff_A: float = 3.9
    atom_window_A: float | None = None

    @classmethod
    def from_coords(
        cls,
        atom_coords: np.ndarray,
        *,
        pair_cutoff_A: float = 3.9,
        atom_window_A: float | None = None,
    ) -> DMSpatialMeshCache:
        coords = np.asarray(atom_coords, dtype=np.float64)
        aw = (float(pair_cutoff_A) + 2.0
              if atom_window_A is None else float(atom_window_A))
        return cls(
            _atom_neighbor_lists(coords, pair_cutoff_A=pair_cutoff_A),
            coords, float(pair_cutoff_A), aw)


def _atom_neighbor_lists(
    atom_coords: np.ndarray,
    *,
    pair_cutoff_A: float,
) -> list[list[int]]:
    tree = cKDTree(np.asarray(atom_coords, dtype=np.float64))
    n_atoms = len(atom_coords)
    neighbors: list[list[int]] = [[] for _ in range(n_atoms)]
    for a, b in tree.query_pairs(float(pair_cutoff_A)):
        neighbors[a].append(b)
        neighbors[b].append(a)
    return neighbors


def rho_eA3_from_density_matrix(
    P: np.ndarray,
    atom_coords: np.ndarray,
    points: np.ndarray,
    *,
    orbs_per_atom: int = 10,
    pair_cutoff_A: float = 3.9,
    basis: SlaterBasisParams | None = None,
    orb_weights: np.ndarray | None = None,
    cell_chunk: int = 512,
    atom_window_A: float | None = None,
    diag_scale: float = 1.0,
    offdiag_scale: float = 1.0,
    include_ondiag: bool = True,
    include_offdiag: bool = True,
    mesh_cache: DMSpatialMeshCache | None = None,
) -> np.ndarray:
    """Evaluate ``sum_ij Re(P_ij) phi_i phi_j`` at ``points`` (e/A^3)."""
    P = np.real(np.asarray(P, dtype=np.complex128))
    if mesh_cache is not None:
        coords = mesh_cache.atom_coords
        neighbors = mesh_cache.neighbors
        if atom_window_A is None:
            atom_window_A = mesh_cache.atom_window_A
    else:
        coords = np.asarray(atom_coords, dtype=np.float64)
        neighbors = _atom_neighbor_lists(coords, pair_cutoff_A=pair_cutoff_A)
        if atom_window_A is None:
            atom_window_A = pair_cutoff_A + 2.0
    pts = np.asarray(points, dtype=np.float64)
    opa = int(orbs_per_atom)
    n_atoms = coords.shape[0]
    n_orb = n_atoms * opa
    if P.shape != (n_orb, n_orb):
        raise ValueError(f"P shape {P.shape} != ({n_orb}, {n_orb})")

    basis = basis or default_slater_basis_params()
    if orb_weights is None:
        orb_weights = np.ones(n_orb, dtype=np.float64)
    offsets = np.arange(0, n_orb, opa)

    rho = np.zeros(pts.shape[0], dtype=np.float64)
    tree = cKDTree(coords)

    for i0 in range(0, pts.shape[0], int(cell_chunk)):
        i1 = min(i0 + int(cell_chunk), pts.shape[0])
        chunk = pts[i0:i1]
        rho_chunk = np.zeros(i1 - i0, dtype=np.float64)

        near_atoms = tree.query_ball_point(chunk, r=float(atom_window_A))
        active = sorted({a for lst in near_atoms for a in lst})

        phi_cache: dict[int, np.ndarray] = {}
        for a in active:
            scales = orb_weights[a * opa:(a + 1) * opa]
            phi_cache[a] = evaluate_atom_orbitals_at_points(
                coords, a, chunk, basis=basis, orbs_per_atom=opa,
                orb_scales=scales)

        for a in active:
            ia = offsets[a]
            Pa = P[ia:ia + opa, ia:ia + opa]
            phi_a = phi_cache[a]
            if include_ondiag:
                rho_chunk += float(diag_scale) * np.einsum(
                    "ij,ip,jp->p", Pa, phi_a, phi_a)

            if not include_offdiag:
                continue
            for b in neighbors[a]:
                if b not in phi_cache or b < a:
                    continue
                ib = offsets[b]
                Pab = P[ia:ia + opa, ib:ib + opa]
                phi_b = phi_cache[b]
                rho_chunk += 2.0 * float(offdiag_scale) * np.einsum(
                    "ij,ip,jp->p", Pab, phi_a, phi_b)

        rho[i0:i1] = rho_chunk

    return rho


def neutral_density_matrix(
    n_atoms: int,
    *,
    orbs_per_atom: int = 10,
    neutral_occ: np.ndarray | None = None,
) -> np.ndarray:
    """Diagonal neutral-atom density matrix (spin-summed occupations)."""
    opa = int(orbs_per_atom)
    n_orb = n_atoms * opa
    occ = np.asarray(
        neutral_occ if neutral_occ is not None else NEUTRAL_ORB_OCC,
        dtype=np.float64,
    )
    if occ.shape != (opa,):
        raise ValueError(f"neutral_occ shape {occ.shape} != ({opa},)")
    P0 = np.zeros((n_orb, n_orb), dtype=np.float64)
    for a in range(n_atoms):
        i0 = a * opa
        P0[i0:i0 + opa, i0:i0 + opa] = np.diag(occ)
    return P0


def edd_eA3_from_density_matrix(
    P: np.ndarray,
    atom_coords: np.ndarray,
    points: np.ndarray,
    *,
    orbs_per_atom: int = 10,
    neutral_occ: np.ndarray | None = None,
    orb_weights: np.ndarray | None = None,
    diag_scale: float = 1.0,
    offdiag_scale: float = 1.0,
    **kwargs,
) -> np.ndarray:
    """Electron difference density ``rho(P) - rho(P_neutral)`` in e/A^3."""
    n_atoms = len(atom_coords)
    P0 = neutral_density_matrix(
        n_atoms, orbs_per_atom=orbs_per_atom, neutral_occ=neutral_occ)
    kw = dict(kwargs)
    sc = dict(
        diag_scale=diag_scale, offdiag_scale=offdiag_scale,
        orbs_per_atom=orbs_per_atom, orb_weights=orb_weights)
    rho = rho_eA3_from_density_matrix(P, atom_coords, points, **sc, **kw)
    rho0 = rho_eA3_from_density_matrix(P0, atom_coords, points, **sc, **kw)
    return rho - rho0


def _cells_to_berkeley_units(
    edd_eA3: np.ndarray,
    translator,
    *,
    density_scale_m3: float = 1.0e24,
) -> np.ndarray:
    vol = translator.cell_volumes_m3 * translator._volumetric_correction
    scale = float(density_scale_m3)
    return np.asarray(edd_eA3, dtype=np.float64) * 1.0e30 / scale


def _renormalize_edd_to_mulliken(
    edd_eA3: np.ndarray,
    translator,
    target_total_e: float,
) -> np.ndarray:
    """Scale EDD so the mesh integral matches the Mulliken excess charge."""
    vol_A3 = translator.cell_volumes_m3 / 1.0e-30
    vol_A3 = vol_A3 * translator._volumetric_correction
    total = float(np.sum(edd_eA3 * vol_A3))
    if abs(total) < 1.0e-30:
        return edd_eA3
    return edd_eA3 * (float(target_total_e) / total)


def edd_fem_cells_from_dm_orbital(
    translator,
    n_orb: np.ndarray,
    *,
    neutral_occ: np.ndarray | None = None,
    density_scale_m3: float = 1.0e24,
) -> np.ndarray:
    """Diagonal DM path: per-orbital Slater smear of ``(n_orb - n_orb^0)``."""
    occ = np.asarray(
        neutral_occ if neutral_occ is not None else NEUTRAL_ORB_OCC,
        dtype=np.float64)
    opa = occ.shape[0]
    n_atoms = len(n_orb) // opa
    occ_orb = np.tile(occ, n_atoms)
    return translator.atom_to_fem_density_per_orbital(
        np.asarray(n_orb, dtype=np.float64) - occ_orb)


def load_dm_orbital_edd_on_cells(
    data_dir: Path | str,
    translator,
    *,
    orbs_per_atom: int = 10,
) -> np.ndarray:
    """Per-orbital Slater smear from QATK DM Mulliken (no bond charge)."""
    _, n_orb = load_qatk_mulliken_from_dm(
        data_dir, orbs_per_atom=orbs_per_atom)
    return edd_fem_cells_from_dm_orbital(translator, n_orb)


def edd_fem_cells_from_dm(
    translator,
    P: np.ndarray,
    atom_coords: np.ndarray,
    *,
    device_origin: np.ndarray | None = None,
    density_scale_m3: float = 1.0e24,
    orbs_per_atom: int = 10,
    renormalize_charge: bool = True,
    calibration: DMSpatialCalibration | None = None,
    use_saved_calibration: bool = True,
    **kwargs,
) -> np.ndarray:
    """Sample DM-derived EDD onto FEM DG0 cell centres (Berkeley units)."""
    origin = np.zeros(3) if device_origin is None else np.asarray(
        device_origin, dtype=np.float64)
    points = np.asarray(translator.cell_mids, dtype=float) + origin
    calib = calibration
    if calib is None and use_saved_calibration:
        calib = load_calibration()
    if calib is None:
        calib = DMSpatialCalibration()
    basis = kwargs.pop("basis", None)
    if basis is None:
        basis = calib.scaled_basis(default_slater_basis_params())
    orb_weights = kwargs.pop("orb_weights", None)
    if orb_weights is None:
        orb_weights = _mesh_orbital_weights(
            translator, atom_coords, basis=basis, orbs_per_atom=orbs_per_atom)
    edd_eA3 = edd_eA3_from_density_matrix(
        P, atom_coords, points, orbs_per_atom=orbs_per_atom,
        orb_weights=orb_weights, basis=basis,
        diag_scale=calib.diag_scale, offdiag_scale=calib.offdiag_scale,
        **kwargs)
    if renormalize_charge:
        opa = int(orbs_per_atom)
        n_orb = P.shape[0]
        n_atoms = n_orb // opa
        n_atom = np.array([
            float(np.real(np.trace(
                P[a * opa:(a + 1) * opa, a * opa:(a + 1) * opa])))
            for a in range(n_atoms)])
        target = float(np.sum(n_atom - 4.0))
        edd_eA3 = _renormalize_edd_to_mulliken(edd_eA3, translator, target)
    return _cells_to_berkeley_units(
        edd_eA3, translator, density_scale_m3=density_scale_m3)


def edd_fem_cells_hybrid_qatk(
    translator,
    data_dir: Path | str,
    *,
    device_origin: np.ndarray | None = None,
    orbs_per_atom: int = 10,
    diagonal: str = "orbital",
) -> np.ndarray:
    """Per-orbital DM smear + static QATK bond-charge residual.

    At the QATK reference state this reproduces the QATK grid EDD exactly::

        n = EDD_orbital + (EDD_QATK - EDD_orbital)

    ``diagonal='gaussian'`` uses legacy atom Gaussian smear instead.
    """
    from poisson_source import load_qatk_edd_on_cells

    data_dir = Path(data_dir)
    _, n_orb = load_qatk_mulliken_from_dm(
        data_dir, orbs_per_atom=orbs_per_atom)
    n_atom, _ = load_qatk_mulliken_from_dm(data_dir, orbs_per_atom=orbs_per_atom)
    if str(diagonal).lower().startswith("gauss"):
        edd_diag = translator.atom_to_fem_density(n_atom - 4.0)
    else:
        edd_diag = edd_fem_cells_from_dm_orbital(translator, n_orb)
    edd_q = load_qatk_edd_on_cells(translator, data_dir)
    return edd_diag + (edd_q - edd_diag)


def edd_fem_cells_qatk(data_dir: Path | str, translator) -> np.ndarray:
    """Direct QATK grid EDD on FEM cells (best frozen-n match)."""
    from poisson_source import load_qatk_edd_on_cells

    return load_qatk_edd_on_cells(translator, Path(data_dir))


def _edd_berkeley_cells(
    translator,
    P: np.ndarray,
    atom_coords: np.ndarray,
    *,
    device_origin: np.ndarray | None = None,
    orbs_per_atom: int = 10,
    calibration: DMSpatialCalibration | None = None,
    **kwargs,
) -> np.ndarray:
    return edd_fem_cells_from_dm(
        translator, P, atom_coords,
        device_origin=device_origin,
        orbs_per_atom=orbs_per_atom,
        calibration=calibration,
        **kwargs)


def fit_calibration_to_qatk_edd(
    data_dir: Path | str,
    translator,
    atom_coords: np.ndarray,
    *,
    device_origin: np.ndarray | None = None,
    orbs_per_atom: int = 10,
    maxiter: int = 60,
    save_path: Path | str | None = None,
    verbose: bool = True,
) -> DMSpatialCalibration:
    """Fit shell zeta + diag/offdiag scales to QATK grid EDD on FEM cells."""
    from poisson_source import load_qatk_edd_on_cells

    data_dir = Path(data_dir)
    P = load_kweighted_density_matrix(data_dir, orbs_per_atom=orbs_per_atom)
    target = load_qatk_edd_on_cells(translator, data_dir)
    n_eval = [0]

    def objective(x: np.ndarray) -> float:
        n_eval[0] += 1
        calib = DMSpatialCalibration(
            shell_zeta_scale=np.exp(x[:4]),
            diag_scale=float(np.exp(x[4])),
            offdiag_scale=float(np.exp(x[5])),
        )
        pred = _edd_berkeley_cells(
            translator, P, atom_coords,
            device_origin=device_origin, orbs_per_atom=orbs_per_atom,
            calibration=calib)
        diff = pred - target
        rms = float(np.sqrt(np.mean(diff ** 2)))
        if verbose and n_eval[0] % 10 == 1:
            print(f"    calib eval {n_eval[0]:3d}: rms={rms:.4e} "
                  f"max={np.max(np.abs(diff)):.4e}")
        return rms

    x0 = np.zeros(6, dtype=np.float64)
    res = minimize(objective, x0, method="Nelder-Mead",
                   options={"maxiter": int(maxiter), "xatol": 1e-3, "fatol": 1e-8})
    calib = DMSpatialCalibration(
        shell_zeta_scale=np.exp(res.x[:4]),
        diag_scale=float(np.exp(res.x[4])),
        offdiag_scale=float(np.exp(res.x[5])),
    )
    if verbose:
        print(f"  fit done: rms={res.fun:.4e}  nit={res.nit}  "
              f"offdiag={calib.offdiag_scale:.3f}  diag={calib.diag_scale:.3f}")
        print(f"  shell zeta scales: {calib.shell_zeta_scale}")
    save_calibration(calib, save_path)
    return calib


def fit_calibration_to_qatk_phi(
    data_dir: Path | str,
    translator,
    poisson,
    atom_coords: np.ndarray,
    *,
    phi_qatk_atom_V: np.ndarray,
    NdNa_cells: np.ndarray,
    device_origin: np.ndarray | None = None,
    orbs_per_atom: int = 10,
    contact_exclude_atoms: int = 8,
    maxiter: int = 40,
    save_path: Path | str | None = None,
    verbose: bool = True,
    warm_start: DMSpatialCalibration | None = None,
) -> DMSpatialCalibration:
    """Fit DM-spatial calibration by frozen QATK DM -> Poisson phi(z) match.

    Uses the converged QATK density matrix (not SCF-updated ``P``) and
    adjusts Slater/bond-charge scales until ``max|phi - phi_QATK|`` in the
  bulk (excluding ``contact_exclude_atoms`` at each face) is minimized.
    """
    from negf_functions import V0

    data_dir = Path(data_dir)
    P = load_kweighted_density_matrix(data_dir, orbs_per_atom=orbs_per_atom)
    phi_q = np.asarray(phi_qatk_atom_V, dtype=np.float64)
    z_cells = np.zeros(translator.n_cells, dtype=np.float64)
    rho_fixed = np.asarray(NdNa_cells, dtype=np.float64)
    w = max(0, int(contact_exclude_atoms))
    n_eval = [0]

    def _phi_for_calib(calib: DMSpatialCalibration) -> np.ndarray:
        n_cells = _edd_berkeley_cells(
            translator, P, atom_coords,
            device_origin=device_origin, orbs_per_atom=orbs_per_atom,
            calibration=calib, renormalize_charge=True)
        poisson.set_density_inputs(
            n_cells=n_cells, p_cells=z_cells, J_cells=z_cells,
            rho_fixed_cells=rho_fixed)
        poisson.phi.x.array[:] = 0.0
        poisson.enforce_dirichlet_values()
        poisson.reset_anderson()
        poisson.anderson_step(1.0, max_step=None)
        return poisson.get_phi_atom() * V0

    def objective(x: np.ndarray) -> float:
        n_eval[0] += 1
        calib = DMSpatialCalibration(
            shell_zeta_scale=np.exp(x[:4]),
            diag_scale=float(np.exp(x[4])),
            offdiag_scale=float(np.exp(x[5])),
        )
        phi = _phi_for_calib(calib)
        err = phi - phi_q
        bulk = err[w:-w] if (w > 0 and 2 * w < len(err)) else err
        mx = float(np.max(np.abs(bulk)))
        if verbose and n_eval[0] % 5 == 1:
            print(f"    phi-fit eval {n_eval[0]:3d}: bulk max={mx*1e3:.2f} mV")
        return mx

    if warm_start is not None:
        x0 = np.log(np.concatenate([
            np.asarray(warm_start.shell_zeta_scale, dtype=np.float64),
            [warm_start.diag_scale, warm_start.offdiag_scale],
        ]))
    elif (saved := load_calibration()) is not None:
        x0 = np.log(np.concatenate([
            np.asarray(saved.shell_zeta_scale, dtype=np.float64),
            [saved.diag_scale, saved.offdiag_scale],
        ]))
    else:
        x0 = np.zeros(6, dtype=np.float64)

    res = minimize(
        objective, x0, method="Nelder-Mead",
        options={"maxiter": int(maxiter), "xatol": 1e-3, "fatol": 1e-6})
    calib = DMSpatialCalibration(
        shell_zeta_scale=np.exp(res.x[:4]),
        diag_scale=float(np.exp(res.x[4])),
        offdiag_scale=float(np.exp(res.x[5])),
    )
    phi_final = _phi_for_calib(calib)
    err = phi_final - phi_q
    bulk = err[w:-w] if (w > 0 and 2 * w < len(err)) else err
    if verbose:
        print(f"  phi-fit done: bulk max={float(np.max(np.abs(bulk)))*1e3:.2f} mV  "
              f"global max={float(np.max(np.abs(err)))*1e3:.2f} mV  nit={res.nit}")
        print(f"  offdiag={calib.offdiag_scale:.3f}  diag={calib.diag_scale:.3f}")
        print(f"  shell zeta scales: {calib.shell_zeta_scale}")
    save_calibration(calib, save_path)
    return calib


def load_dm_edd_on_cells(
    data_dir: Path | str,
    translator,
    *,
    atom_coords: np.ndarray | None = None,
    orbs_per_atom: int = 10,
    device_origin: np.ndarray | None = None,
    density_scale_m3: float = 1.0e24,
    calibration: DMSpatialCalibration | None = None,
    use_saved_calibration: bool = True,
    **kwargs,
) -> np.ndarray:
    """Load QATK DM and return EDD on ``translator`` cells."""
    data_dir = Path(data_dir)
    P = load_kweighted_density_matrix(data_dir, orbs_per_atom=orbs_per_atom)
    if atom_coords is None:
        atom_coords = np.load(data_dir / "central_coords_angstrom.npy")
    cal = calibration
    if cal is None and use_saved_calibration:
        cal = load_calibration()
    return edd_fem_cells_from_dm(
        translator, P, atom_coords,
        device_origin=device_origin,
        density_scale_m3=density_scale_m3,
        orbs_per_atom=orbs_per_atom,
        calibration=cal,
        use_saved_calibration=False,
        **kwargs,
    )


def compare_dm_spatial_to_qatk_edd(
    data_dir: Path | str,
    translator,
    *,
    atom_coords: np.ndarray | None = None,
    device_origin: np.ndarray | None = None,
    orbs_per_atom: int = 10,
) -> dict[str, float]:
    """Return max/rms difference vs QATK grid EDD on FEM cells (e/A^3)."""
    from poisson_source import load_qatk_edd_on_cells

    data_dir = Path(data_dir)
    n_dm = load_dm_edd_on_cells(
        data_dir, translator, atom_coords=atom_coords,
        device_origin=device_origin, orbs_per_atom=orbs_per_atom)
    n_q = load_qatk_edd_on_cells(translator, data_dir)
    diff = np.asarray(n_dm, dtype=float) - np.asarray(n_q, dtype=float)
    return {
        "max_stored": float(np.max(np.abs(diff))),
        "rms_stored": float(np.sqrt(np.mean(diff ** 2))),
        "max_eA3": float(np.max(np.abs(diff)) * 1.0e-6),
        "rms_eA3": float(np.sqrt(np.mean(diff ** 2)) * 1.0e-6),
    }
