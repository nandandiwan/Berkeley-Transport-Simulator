"""Generic FEM mesh/space construction helpers for device simulations."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FEMDeviceMesh:
    domain: object
    V: object
    Q: object
    extent: np.ndarray
    resolution: tuple[int, ...]


def extent_from_coords(coords, dim=None):
    """Return coordinate span for 2D/3D device coordinates."""
    coords = np.asarray(coords, dtype=float)
    if coords.ndim != 2:
        raise ValueError("coords must have shape (N, dim)")
    if dim is None:
        dim = coords.shape[1]
    if dim not in (2, 3):
        raise ValueError("dim must be 2 or 3")
    if coords.shape[1] < dim:
        raise ValueError(f"coords has only {coords.shape[1]} columns for dim={dim}")
    return coords[:, :dim].max(axis=0) - coords[:, :dim].min(axis=0)


def build_device_box_spaces(
    extent,
    resolution,
    *,
    comm=None,
    potential_element=("Lagrange", 1),
    source_element=("DG", 0),
):
    """Build a rectangular 2D/3D FEM mesh with standard potential/source spaces.

    ``extent`` is measured in the caller's mesh coordinate units, usually
    Angstrom for the current atomistic-to-FEM bridge.
    """
    from dolfinx import fem, mesh
    from mpi4py import MPI

    if comm is None:
        comm = MPI.COMM_WORLD

    extent = np.asarray(extent, dtype=float)
    if extent.ndim != 1 or extent.size not in (2, 3):
        raise ValueError("extent must be a length-2 or length-3 vector")
    if np.any(extent <= 0.0):
        raise ValueError("all extent entries must be positive")

    resolution = tuple(int(x) for x in resolution)
    if len(resolution) != extent.size:
        raise ValueError("resolution length must match extent dimension")
    if any(x <= 0 for x in resolution):
        raise ValueError("all resolution entries must be positive")

    if extent.size == 2:
        domain = mesh.create_rectangle(
            comm,
            [[0.0, 0.0], extent.tolist()],
            list(resolution),
            cell_type=mesh.CellType.triangle,
        )
    else:
        domain = mesh.create_box(
            comm,
            [[0.0, 0.0, 0.0], extent.tolist()],
            list(resolution),
            cell_type=mesh.CellType.tetrahedron,
        )

    V = fem.functionspace(domain, potential_element)
    Q = fem.functionspace(domain, source_element)
    return FEMDeviceMesh(domain=domain, V=V, Q=Q, extent=extent,
                         resolution=resolution)
