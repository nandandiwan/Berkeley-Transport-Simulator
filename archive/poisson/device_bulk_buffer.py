"""Physical bulk-buffer layers outside the QATK central region.

QATK does not interior-pin φ in the electrode extensions; instead the
central region includes equivalent bulk electrode slabs and the Poisson
problem is solved on that geometry with Dirichlet contacts at the outer
faces only.

Berkeley's FEM box terminates at the atomic surface, which leaves too
little bulk for φ to flatten in the extension zones.  This module appends
``n_layers`` lattice periods of bulk Si on each transport face, assigns
bulk ``NdNa`` and bulk LCN ``n = 4 + NdNa`` there, and extends the FEM
mesh accordingly — no interior Dirichlet planes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from doping import DopingBox, DopingProfile


@dataclass(frozen=True)
class BulkBufferBuild:
    """Extended atom list with left/right bulk buffer slabs."""

    coords_abs: np.ndarray
    origin: np.ndarray
    coords_mesh: np.ndarray
    extent: np.ndarray
    original_atom_indices: np.ndarray
    left_buffer_indices: np.ndarray
    right_buffer_indices: np.ndarray
    dz_A: float
    n_layers: int

    @property
    def n_atoms(self) -> int:
        return int(self.coords_abs.shape[0])

    @property
    def n_original(self) -> int:
        return int(self.original_atom_indices.size)


def _layer_period(coords: np.ndarray, contact_axis: int) -> int:
    """Detect the xy/z repeat period at one Si NW face (typically 4)."""
    z = coords[:, contact_axis]
    order = np.argsort(z)
    dz = float(np.median(np.diff(np.sort(z))))
    tol = max(0.05 * dz, 1.0e-3)
    for period in range(1, 9):
        if period >= len(order) // 2:
            break
        ok = True
        for k in range(period, min(2 * period, len(order) - 1)):
            ia = order[k]
            ib = order[k - period]
            if abs(z[ia] - z[ib] - period * dz) > tol:
                ok = False
                break
            if np.max(np.abs(
                    coords[ia] - coords[ib]
                    - np.array([0.0, 0.0, period * dz]))) > tol:
                ok = False
                break
        if ok:
            return period
    return 4


def _extrapolate_face(
    coords: np.ndarray,
    contact_axis: int,
    *,
    n_layers: int,
    side: str,
) -> np.ndarray:
    ca = int(contact_axis)
    z = coords[:, ca]
    order = np.argsort(z)
    dz = float(np.median(np.diff(np.sort(z))))
    period = _layer_period(coords, ca)
    if side == "left":
        templates = coords[order[:period]]
        z0 = float(np.min(templates[:, ca]))
        out = []
        for k in range(1, n_layers + 1):
            atom = templates[(period - (k % period)) % period].copy()
            atom[ca] = z0 - k * dz
            out.append(atom)
        return np.asarray(out, dtype=float)
    if side == "right":
        templates = coords[order[-period:]]
        z0 = float(np.max(templates[:, ca]))
        out = []
        for k in range(1, n_layers + 1):
            atom = templates[k % period].copy()
            atom[ca] = z0 + k * dz
            out.append(atom)
        return np.asarray(out, dtype=float)
    raise ValueError(f"side must be 'left' or 'right', got {side!r}")


def build_bulk_buffer_extension(
    coords_abs: np.ndarray,
    contact_axis: int,
    *,
    n_layers: int = 8,
) -> BulkBufferBuild:
    """Append ``n_layers`` bulk lattice atoms on each transport face."""
    coords_abs = np.asarray(coords_abs, dtype=float)
    n_layers = max(0, int(n_layers))
    if n_layers == 0:
        origin = coords_abs.min(axis=0)
        return BulkBufferBuild(
            coords_abs=coords_abs,
            origin=origin,
            coords_mesh=coords_abs - origin,
            extent=coords_abs.max(axis=0) - origin,
            original_atom_indices=np.arange(coords_abs.shape[0], dtype=int),
            left_buffer_indices=np.zeros(0, dtype=int),
            right_buffer_indices=np.zeros(0, dtype=int),
            dz_A=float(np.median(np.diff(np.sort(coords_abs[:, contact_axis])))),
            n_layers=0,
        )

    left = _extrapolate_face(coords_abs, contact_axis, n_layers=n_layers, side="left")
    right = _extrapolate_face(coords_abs, contact_axis, n_layers=n_layers, side="right")
    extended = np.vstack([left, coords_abs, right])
    n_orig = coords_abs.shape[0]
    origin = extended.min(axis=0)
    left_idx = np.arange(n_layers, dtype=int)
    orig_idx = np.arange(n_layers, n_layers + n_orig, dtype=int)
    right_idx = np.arange(n_layers + n_orig, n_layers + n_orig + n_layers, dtype=int)
    dz = float(np.median(np.diff(np.sort(coords_abs[:, int(contact_axis)]))))
    return BulkBufferBuild(
        coords_abs=extended,
        origin=origin,
        coords_mesh=extended - origin,
        extent=extended.max(axis=0) - origin,
        original_atom_indices=orig_idx,
        left_buffer_indices=left_idx,
        right_buffer_indices=right_idx,
        dz_A=dz,
        n_layers=n_layers,
    )


def bulk_ndna_on_extended(
    NdNa_original: np.ndarray,
    build: BulkBufferBuild,
    parts,
) -> np.ndarray:
    """Assign left/right bulk ``NdNa`` to buffer atoms from extension means."""
    NdNa = np.zeros(build.n_atoms, dtype=float)
    NdNa[build.original_atom_indices] = np.asarray(NdNa_original, dtype=float)
    ndna_L = float(np.mean(NdNa_original[parts.left_extension_atoms]))
    ndna_R = float(np.mean(NdNa_original[parts.right_extension_atoms]))
    NdNa[build.left_buffer_indices] = ndna_L
    NdNa[build.right_buffer_indices] = ndna_R
    return NdNa


def bulk_n_on_extended(
    n_original: np.ndarray,
    NdNa_ext: np.ndarray,
    build: BulkBufferBuild,
) -> np.ndarray:
    """Original ``n`` plus bulk LCN ``n = 4 + NdNa`` on buffer atoms."""
    n = np.zeros(build.n_atoms, dtype=float)
    n[build.original_atom_indices] = np.asarray(n_original, dtype=float)
    buf = np.concatenate([build.left_buffer_indices, build.right_buffer_indices])
    n[buf] = 4.0 + NdNa_ext[buf]
    return n


def bulk_buffer_dirichlet_bcs(
    build: BulkBufferBuild,
    contact_axis: int,
    *,
    bc_left_V0: float,
    bc_right_V0: float,
) -> tuple[tuple, ...]:
    """Pin φ to bulk values only in the *added* buffer slabs (not in the CR)."""
    if build.n_layers <= 0:
        return ()
    ca = int(contact_axis)
    z_lo = float(np.min(build.coords_mesh[build.original_atom_indices, ca]))
    z_hi = float(np.max(build.coords_mesh[build.original_atom_indices, ca]))
    return (
        (lambda x, _ax=ca, _z=z_lo: x[_ax] < _z - 1.0e-6, float(bc_left_V0)),
        (lambda x, _ax=ca, _z=z_hi: x[_ax] > _z + 1.0e-6, float(bc_right_V0)),
    )


def bulk_n_cell_mask(
    build: BulkBufferBuild,
    translator,
    contact_axis: int,
) -> np.ndarray:
    """FEM cells whose centres lie in the left/right bulk buffer slabs."""
    ca = int(contact_axis)
    z_cells = np.asarray(translator.cell_mids, dtype=float)[:, ca]
    z_cells_abs = z_cells + float(build.origin[ca])
    z_orig_lo = float(np.min(build.coords_abs[build.original_atom_indices, ca]))
    z_orig_hi = float(np.max(build.coords_abs[build.original_atom_indices, ca]))
    left_buf = build.left_buffer_indices
    right_buf = build.right_buffer_indices
    z_buf_lo = float(np.min(build.coords_abs[left_buf, ca])) if left_buf.size else z_orig_lo
    z_buf_hi = float(np.max(build.coords_abs[right_buf, ca])) if right_buf.size else z_orig_hi
    return (z_cells_abs < z_orig_lo - 1.0e-6) | (z_cells_abs > z_orig_hi + 1.0e-6)


def zero_source_n_cells_in_buffers(
    n_cells: np.ndarray,
    NdNa_cells: np.ndarray,
    build: BulkBufferBuild,
    translator,
    contact_axis: int,
) -> np.ndarray:
    """Enforce ``rho = NdNa - n = 0`` in bulk buffer cells (no Gaussian leak)."""
    n_cells = np.asarray(n_cells, dtype=float).copy()
    buf = bulk_n_cell_mask(build, translator, contact_axis)
    n_cells[buf] = np.asarray(NdNa_cells, dtype=float)[buf]
    return n_cells


def extend_doping_profile_for_buffers(
    profile: DopingProfile,
    build: BulkBufferBuild,
    contact_axis: int,
) -> DopingProfile:
    """Widen p/n slabs to cover left/right bulk buffer atoms."""
    if build.n_layers <= 0:
        return profile
    ca = int(contact_axis)
    left_z = float(np.min(build.coords_abs[build.left_buffer_indices, ca]))
    right_z = float(np.max(build.coords_abs[build.right_buffer_indices, ca]))
    boxes = []
    for box in profile.boxes:
        bmin = list(box.bounds_min)
        bmax = list(box.bounds_max)
        if box.concentration < 0:
            bmin[ca] = min(float(bmin[ca]), left_z)
        if box.concentration > 0:
            bmax[ca] = max(float(bmax[ca]), right_z)
        boxes.append(DopingBox(tuple(bmin), tuple(bmax), box.concentration))
    return DopingProfile(boxes)
