"""Generic device-simulation setup helpers.

These helpers keep the high-level simulation bookkeeping out of device-specific
wrappers: atomistic geometry, FEM mesh sizing, material regions, bias, density
integration, and optional transport integration are resolved in one place.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from atomistic_device import AtomisticDevice
from contacts import setup_two_terminal_bias
from device_config import (
    ChargeReferenceOptions,
    DensityIntegrationPlan,
    DensityIntegrationSpec,
    EnergyGridSpec,
    NEGFOptions,
    TransportIntegrationPlan,
    TransportIntegrationSpec,
)
from doping import DopingProfile
from fem_mesh import build_device_box_spaces
from material_regions import BoxRegion, permittivity_from_regions


AXIS_NAMES = {"x": 0, "y": 1, "z": 2}


def parse_material_boxes(entries, dim):
    """Parse CLI-style material boxes into ``BoxRegion`` objects."""
    if not entries:
        return ()
    regions = []
    expected = 2 + 2 * int(dim)
    for entry in entries:
        if len(entry) != expected:
            raise ValueError(
                "--material-box expects NAME EPS and lo/hi bounds for each "
                f"axis ({expected} values for dim={dim}), got {len(entry)}")
        name = entry[0]
        value = float(entry[1])
        values = [float(x) for x in entry[2:]]
        bounds = tuple(
            (values[2 * axis], values[2 * axis + 1])
            for axis in range(dim)
        )
        regions.append(BoxRegion(name=name, bounds=bounds, value=value))
    return tuple(regions)


@dataclass(frozen=True)
class DirichletPlane:
    """Axis-aligned electrostatic Dirichlet plane in mesh coordinates."""

    name: str
    voltage: float
    axis: int
    coordinate: float
    atol: float = 1.0e-6

    def __post_init__(self):
        axis = int(self.axis)
        if axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1, or 2")
        if self.atol < 0.0:
            raise ValueError("atol must be nonnegative")
        object.__setattr__(self, "axis", axis)
        object.__setattr__(self, "voltage", float(self.voltage))
        object.__setattr__(self, "coordinate", float(self.coordinate))
        object.__setattr__(self, "atol", float(self.atol))

    def selector(self):
        axis = self.axis
        coordinate = self.coordinate
        atol = self.atol

        def _select(x):
            return np.isclose(x[axis], coordinate, atol=atol)

        return _select

    def normalized_bc(self, potential_scale_V):
        return self.selector(), self.voltage / float(potential_scale_V)

    def as_metadata(self):
        return {
            "name": self.name,
            "voltage": self.voltage,
            "axis": self.axis,
            "coordinate": self.coordinate,
            "atol": self.atol,
        }


@dataclass(frozen=True)
class DirichletSlab:
    """Axis-aligned Dirichlet slab pinning all FEM dofs in [lo, hi]."""

    name: str
    voltage: float
    axis: int
    lo: float
    hi: float
    atol: float = 1.0e-6

    def __post_init__(self):
        axis = int(self.axis)
        if axis not in (0, 1, 2):
            raise ValueError("axis must be 0, 1, or 2")
        if self.atol < 0.0:
            raise ValueError("atol must be nonnegative")
        if self.lo > self.hi:
            raise ValueError("DirichletSlab.lo must be <= hi")
        object.__setattr__(self, "axis", axis)
        object.__setattr__(self, "voltage", float(self.voltage))
        object.__setattr__(self, "lo", float(self.lo))
        object.__setattr__(self, "hi", float(self.hi))
        object.__setattr__(self, "atol", float(self.atol))

    def selector(self):
        axis = self.axis
        lo = self.lo
        hi = self.hi
        atol = self.atol

        def _select(x):
            return (x[axis] >= lo - atol) & (x[axis] <= hi + atol)

        return _select

    def normalized_bc(self, potential_scale_V):
        return self.selector(), self.voltage / float(potential_scale_V)

    def as_metadata(self):
        return {
            "name": self.name,
            "voltage": self.voltage,
            "axis": self.axis,
            "lo": self.lo,
            "hi": self.hi,
            "atol": self.atol,
        }


def _parse_axis(axis):
    try:
        return int(axis)
    except ValueError:
        key = str(axis).lower()
        if key not in AXIS_NAMES:
            raise ValueError("axis must be x, y, z, 0, 1, or 2") from None
        return AXIS_NAMES[key]


def parse_dirichlet_planes(entries, dim):
    """Parse CLI-style gate/contact planes into ``DirichletPlane`` objects."""
    if not entries:
        return ()
    planes = []
    for entry in entries:
        if len(entry) not in (4, 5):
            raise ValueError(
                "--dirichlet-plane expects NAME VOLTAGE AXIS COORD [ATOL]")
        axis = _parse_axis(entry[2])
        if axis >= int(dim):
            raise ValueError(f"axis {axis} is invalid for dim={dim}")
        atol = float(entry[4]) if len(entry) == 5 else 1.0e-6
        planes.append(DirichletPlane(
            name=entry[0],
            voltage=float(entry[1]),
            axis=axis,
            coordinate=float(entry[3]),
            atol=atol,
        ))
    return tuple(planes)


@dataclass(frozen=True)
class LeadBulkBC:
    """Converged bulk-lead boundary condition for one electrode.

    ``phi_V`` is the rigid potential set as the Dirichlet contact value (in
    volts).  ``n_bulk_orb`` is the per-orbital electron count returned by the
    lead-bulk SCF; the orbitals belonging to ``extension_atom_indices`` are
    pinned to these values inside the device SCF (electrode-constraint = ON).
    """

    side: str
    phi_V: float
    n_bulk_orb: np.ndarray
    extension_atom_indices: np.ndarray
    metadata: dict | None = None

    def __post_init__(self):
        side = str(self.side).upper()
        if side not in ("L", "R"):
            raise ValueError("LeadBulkBC.side must be 'L' or 'R'")
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "phi_V", float(self.phi_V))
        object.__setattr__(
            self, "n_bulk_orb", np.asarray(self.n_bulk_orb, dtype=float))
        object.__setattr__(
            self, "extension_atom_indices",
            np.asarray(self.extension_atom_indices, dtype=int))

    def as_metadata(self):
        meta = {
            "side": self.side,
            "phi_V": self.phi_V,
            "n_extension_atoms": int(self.extension_atom_indices.size),
            "n_bulk_orb_total": float(np.sum(self.n_bulk_orb)),
        }
        if self.metadata:
            meta.update(self.metadata)
        return meta


@dataclass(frozen=True)
class ResolvedDeviceSetup:
    """Concrete grids, bias, and metadata for one device simulation."""

    device: AtomisticDevice
    bias: object
    density_plan: DensityIntegrationPlan
    transport_plan: TransportIntegrationPlan | None = None

    def as_metadata(self):
        meta = {
            "device_metadata": self.device.as_metadata(),
        }
        meta.update(self.bias.as_metadata())
        meta.update(self.density_plan.as_metadata())
        if self.transport_plan is not None:
            meta.update(self.transport_plan.as_metadata())
        return meta


@dataclass(frozen=True)
class DeviceSimulationSpec:
    """Reusable setup for atomistic NEGF-Poisson device simulations."""

    device: AtomisticDevice
    mesh_resolution: tuple[int, ...]
    Ef: float
    V_bias: float = 0.0
    bias_convention: str = "right_drop"
    contact_axis: int = 0
    eps_r: float = 11.7
    material_regions: tuple = ()
    electrostatic_boundaries: tuple = ()
    negf: NEGFOptions = field(default_factory=NEGFOptions)
    charge: ChargeReferenceOptions = field(default_factory=ChargeReferenceOptions)
    density_integration: DensityIntegrationSpec = field(
        default_factory=DensityIntegrationSpec)
    density_reference: str = "equilibrium"
    transport_integration: TransportIntegrationSpec | None = None
    doping: DopingProfile | None = None
    poisson_bc: str = "dirichlet"
    lead_bulk_bcs: tuple[LeadBulkBC, ...] = ()

    def __post_init__(self):
        mesh_resolution = tuple(int(x) for x in self.mesh_resolution)
        if len(mesh_resolution) != self.device.dim:
            raise ValueError(
                "mesh_resolution length must match device coordinate dimension")
        if any(x <= 0 for x in mesh_resolution):
            raise ValueError("mesh_resolution entries must be positive")
        object.__setattr__(self, "mesh_resolution", mesh_resolution)
        contact_axis = int(self.contact_axis)
        if contact_axis < 0 or contact_axis >= self.device.dim:
            raise ValueError("contact_axis must be valid for the device dimension")
        object.__setattr__(self, "contact_axis", contact_axis)

        self.negf.validate()
        self.charge.validate(density_mode=self.negf.density_mode)
        if self.poisson_bc not in {"dirichlet", "neumann", "lead_bulk"}:
            raise ValueError(
                "poisson_bc must be 'dirichlet', 'neumann', or 'lead_bulk'")
        if self.lead_bulk_bcs:
            sides = {bc.side for bc in self.lead_bulk_bcs}
            if not sides <= {"L", "R"} or len(sides) != len(self.lead_bulk_bcs):
                raise ValueError(
                    "lead_bulk_bcs entries must have unique sides in {L, R}")

    def resolve(self, E_cache, *, compute_transport=False):
        """Resolve bias and energy integration plans from the cached grid."""
        bias = setup_two_terminal_bias(
            self.Ef, self.V_bias, self.bias_convention)
        density_plan = self.density_integration.build(
            E_cache,
            self.Ef,
            bias.mu_L,
            bias.mu_R,
            self.negf.density_mode,
            self.density_reference,
        )

        transport_plan = None
        if compute_transport:
            transport_spec = self.transport_integration
            if transport_spec is None:
                transport_spec = TransportIntegrationSpec(
                    energy_grid=EnergyGridSpec(
                        n_points=len(density_plan.E_density),
                    )
                )
            transport_plan = transport_spec.build(
                E_cache, self.Ef, bias.mu_L, bias.mu_R)

        return ResolvedDeviceSetup(
            device=self.device,
            bias=bias,
            density_plan=density_plan,
            transport_plan=transport_plan,
        )

    def build_mesh(self, **kwargs):
        """Build the rectangular FEM mesh/spaces for this device."""
        return build_device_box_spaces(
            self.device.extent, self.mesh_resolution, **kwargs)

    def eps_r_for_cells(self, cell_points):
        """Return scalar or cell-wise relative permittivity for Poisson."""
        if not self.material_regions:
            return float(self.eps_r)
        return permittivity_from_regions(
            np.asarray(cell_points, dtype=float),
            self.eps_r,
            self.material_regions,
        )

    def doping_setup(self, atom_coords, atom_volume_m3):
        """Return per-atom NdNa array from the doping profile, or None."""
        if self.doping is None:
            return None
        from doping import doping_profile_to_atoms
        return doping_profile_to_atoms(self.doping, atom_coords, atom_volume_m3)

    def extra_dirichlet_bcs(self, potential_scale_V):
        """Return normalized extra Dirichlet BCs for Poisson."""
        return tuple(
            boundary.normalized_bc(potential_scale_V)
            for boundary in self.electrostatic_boundaries
        )

    def lead_bulk_bc_by_side(self, side: str) -> LeadBulkBC | None:
        """Return the configured ``LeadBulkBC`` for ``side`` or ``None``."""
        side_key = str(side).upper()
        for bc in self.lead_bulk_bcs:
            if bc.side == side_key:
                return bc
        return None

    def as_metadata(self):
        return {
            "mesh_resolution": tuple(self.mesh_resolution),
            "contact_axis": int(self.contact_axis),
            "default_eps_r": float(self.eps_r),
            "material_regions": tuple(
                getattr(region, "name", str(region))
                for region in self.material_regions
            ),
            "electrostatic_boundaries": tuple(
                getattr(boundary, "name", str(boundary))
                for boundary in self.electrostatic_boundaries
            ),
            "poisson_bc": str(self.poisson_bc),
            "lead_bulk_bcs": tuple(
                bc.as_metadata() for bc in self.lead_bulk_bcs),
        }
