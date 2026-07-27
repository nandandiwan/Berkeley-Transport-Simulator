"""Generic atomistic-device input containers.

This module is intentionally device-agnostic: it knows about matrices,
coordinates, material regions, and mesh extents, but not about silicon-specific
orbital filters or a particular NEGF density implementation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from material_regions import permittivity_from_regions


@dataclass(frozen=True)
class AtomisticDevice:
    """Hamiltonian/geometry bundle for atomistic NEGF-Poisson devices."""

    H: np.ndarray
    S: np.ndarray | None
    coords: np.ndarray
    elements: np.ndarray | None = None
    coordinate_unit: str = "angstrom"
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        H = np.asarray(self.H)
        if H.ndim != 2 or H.shape[0] != H.shape[1]:
            raise ValueError("H must be a square matrix")

        S = None if self.S is None else np.asarray(self.S)
        if S is not None and S.shape != H.shape:
            raise ValueError(f"S shape {S.shape} must match H shape {H.shape}")

        coords = np.asarray(self.coords, dtype=float)
        if coords.ndim != 2 or coords.shape[1] not in (2, 3):
            raise ValueError("coords must have shape (N_atoms, 2|3)")
        if coords.shape[0] == 0:
            raise ValueError("coords must contain at least one atom")

        elements = None if self.elements is None else np.asarray(self.elements)
        if elements is not None and len(elements) != coords.shape[0]:
            raise ValueError(
                f"elements length {len(elements)} must match atom count "
                f"{coords.shape[0]}")

        object.__setattr__(self, "H", H)
        object.__setattr__(self, "S", S)
        object.__setattr__(self, "coords", coords)
        object.__setattr__(self, "elements", elements)

    @property
    def n_orbitals(self):
        return int(self.H.shape[0])

    @property
    def n_atoms(self):
        return int(self.coords.shape[0])

    @property
    def dim(self):
        return int(self.coords.shape[1])

    @property
    def origin(self):
        return self.coords.min(axis=0)

    @property
    def coords_mesh(self):
        return self.coords - self.origin

    @property
    def extent(self):
        return self.coords.max(axis=0) - self.origin

    def require_overlap(self):
        if self.S is None:
            raise ValueError("device does not include an overlap matrix")
        return self.S

    def material_permittivity(self, cell_points, default_eps_r, regions):
        """Return a DG0-ready permittivity array for this device mesh."""
        return permittivity_from_regions(
            cell_points, default_eps_r, regions)

    def as_metadata(self):
        meta = {
            "n_atoms": self.n_atoms,
            "n_orbitals": self.n_orbitals,
            "dim": self.dim,
            "coordinate_unit": self.coordinate_unit,
            "extent": tuple(float(x) for x in self.extent),
        }
        meta.update(dict(self.metadata))
        return meta


def atomistic_device_from_tb_data(data, *, metadata=None):
    """Build a generic atomistic device from ``QuantumATKTBData``."""
    extra = {}
    if data.metadata:
        extra.update(dict(data.metadata))
    if data.is_pn_junction:
        extra.setdefault("source", "QuantumATK Si PN junction")
    else:
        extra.setdefault("source", "QuantumATK Si nanowire")
    if data.fermi_level_eV is not None:
        extra.setdefault("fermi_level_eV", data.fermi_level_eV)
    if metadata:
        extra.update(dict(metadata))
    return AtomisticDevice(
        H=data.H_device,
        S=data.S_device,
        coords=data.coords_all,
        elements=data.elements,
        coordinate_unit="angstrom",
        metadata=extra,
    )


def atomistic_device_from_silicon_data(data, *, metadata=None):
    """Backward-compatible alias for ``atomistic_device_from_tb_data``."""
    return atomistic_device_from_tb_data(data, metadata=metadata)


def load_atomistic_device_npz(path):
    """Load a generic atomistic device from an ``.npz`` file.

    Required arrays:
        ``H`` or ``H_device``
        ``coords`` or ``coords_all``

    Optional arrays:
        ``S`` or ``S_device``
        ``elements``
        ``coordinate_unit`` as a scalar string
        ``metadata_json`` as a JSON object string
    """
    path = Path(path).resolve()
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        H_key = "H" if "H" in keys else "H_device"
        coords_key = "coords" if "coords" in keys else "coords_all"
        if H_key not in keys:
            raise KeyError("atomistic device npz must contain 'H' or 'H_device'")
        if coords_key not in keys:
            raise KeyError(
                "atomistic device npz must contain 'coords' or 'coords_all'")

        S = None
        if "S" in keys:
            S = data["S"]
        elif "S_device" in keys:
            S = data["S_device"]

        elements = data["elements"] if "elements" in keys else None
        coordinate_unit = "angstrom"
        if "coordinate_unit" in keys:
            coordinate_unit = str(np.asarray(data["coordinate_unit"]).item())

        metadata = {}
        if "metadata_json" in keys:
            raw = str(np.asarray(data["metadata_json"]).item())
            metadata = json.loads(raw)
        metadata.setdefault("source", str(path))

        return AtomisticDevice(
            H=data[H_key],
            S=S,
            coords=data[coords_key],
            elements=elements,
            coordinate_unit=coordinate_unit,
            metadata=metadata,
        )


def save_atomistic_device_npz(path, device):
    """Save an ``AtomisticDevice`` using the generic interchange keys."""
    path = Path(path)
    arrays = {
        "H": device.H,
        "coords": device.coords,
        "coordinate_unit": np.asarray(device.coordinate_unit),
        "metadata_json": np.asarray(json.dumps(dict(device.metadata))),
    }
    if device.S is not None:
        arrays["S"] = device.S
    if device.elements is not None:
        arrays["elements"] = device.elements
    np.savez(path, **arrays)
