"""Generic configuration helpers for NEGF-Poisson device simulations."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from energy_integration import SemicircleContour


POPULATION_MODELS = ("mulliken", "diagonal")
DENSITY_MODES = ("full", "delta_reference")
CHARGE_MODELS = ("electron_reference", "electron_hole")
DENSITY_REFERENCE_MODES = ("equilibrium", "source", "drain", "lower", "upper")
INTEGRATION_STRATEGIES = ("real_axis", "equilibrium_contour")


@dataclass(frozen=True)
class EnergyGridSpec:
    """Select an integration grid from a cached/reference energy grid."""

    n_points: int | None = None
    energy_window: tuple[float, float] | None = None
    fermi_window: float | None = None

    @property
    def has_window(self):
        return self.energy_window is not None or self.fermi_window is not None

    def resolve_window(self, Ef):
        if self.energy_window is not None and self.fermi_window is not None:
            raise ValueError("use either energy_window or fermi_window, not both")
        if self.fermi_window is None:
            return self.energy_window
        if self.fermi_window <= 0.0:
            raise ValueError("fermi_window must be positive")
        Ef = float(Ef)
        return (Ef - float(self.fermi_window), Ef + float(self.fermi_window))

    def select(self, E_cache, Ef, *, energy_window=None):
        E_grid = np.asarray(E_cache, dtype=float)
        if E_grid.ndim != 1:
            raise ValueError("E_cache must be a one-dimensional energy grid")
        if E_grid.size == 0:
            raise ValueError("E_cache must not be empty")

        if energy_window is not None and self.has_window:
            raise ValueError(
                "energy_window override cannot be combined with a configured "
                "energy_window or fermi_window")
        window = energy_window if energy_window is not None else self.resolve_window(Ef)
        if window is not None:
            e_min, e_max = map(float, window)
            if e_min >= e_max:
                raise ValueError("energy window must satisfy E_MIN < E_MAX")
            mask = (E_grid >= e_min) & (E_grid <= e_max)
            E_grid = E_grid[mask]
            if E_grid.size == 0:
                raise ValueError("energy window selects no cache energies")

        n_points = self.n_points
        if n_points is None or n_points <= 0 or n_points >= E_grid.size:
            return E_grid
        idx = np.linspace(0, E_grid.size - 1, int(n_points), dtype=int)
        return E_grid[idx]


def _energy_range(E_grid):
    E_grid = np.asarray(E_grid, dtype=float)
    if E_grid.size == 0:
        return None
    return (float(np.min(E_grid)), float(np.max(E_grid)))


def _bias_window(mu_L, mu_R, margin):
    if margin is None:
        return None
    margin = float(margin)
    if margin < 0.0:
        raise ValueError("bias-window margin must be nonnegative")
    lo = min(float(mu_L), float(mu_R)) - margin
    hi = max(float(mu_L), float(mu_R)) + margin
    return lo, hi


@dataclass(frozen=True)
class DensityIntegrationPlan:
    """Resolved energy grid and metadata for a density evaluation."""

    strategy: str
    density_mode: str
    density_reference: str
    mu_ref: float
    E_density: np.ndarray
    notes: tuple[str, ...] = ()
    contour_E: np.ndarray | None = None
    contour_weights: np.ndarray | None = None
    contour_metadata: dict | None = None

    def as_metadata(self):
        metadata = {
            "integration_strategy": self.strategy,
            "density_reference": self.density_reference,
            "mu_ref": float(self.mu_ref),
            "density_energy_points": int(len(self.E_density)),
            "density_energy_range": _energy_range(self.E_density),
            "integration_notes": tuple(self.notes),
        }
        if self.contour_metadata is not None:
            metadata.update(dict(self.contour_metadata))
        return metadata


@dataclass(frozen=True)
class ContourIntegrationSpec:
    """Equilibrium-density contour selection.

    The implemented Si contour path uses an upper-half-plane deformation of
    the zero-temperature occupied real-axis integral. Its upper real-energy
    edge is clipped at the density reference chemical potential so it includes
    occupied states without intentionally including empty conduction states.
    """

    n_points: int = 32
    energy_window: tuple[float, float] | None = None
    fermi_window: float = 8.0

    def resolve_window(self, Ef):
        if self.energy_window is not None:
            e_min, e_max = map(float, self.energy_window)
        else:
            if self.fermi_window <= 0.0:
                raise ValueError("contour fermi_window must be positive")
            Ef = float(Ef)
            e_min, e_max = Ef - float(self.fermi_window), Ef
        Ef = float(Ef)
        e_max = min(e_max, Ef)
        if e_min >= e_max:
            raise ValueError("contour energy window must satisfy E_MIN < E_MAX")
        return e_min, e_max

    def build(self, Ef):
        e_min, e_max = self.resolve_window(Ef)
        contour = SemicircleContour(e_min, e_max, self.n_points)
        points, weights = contour.points_and_weights()
        metadata = contour.as_metadata()
        metadata["contour_type"] = "upper_semicircle_occupied_arc"
        return points, weights, metadata


@dataclass(frozen=True)
class DensityIntegrationSpec:
    """User-facing density-integration selection.

    ``"real_axis"`` evaluates the requested density directly on the real
    energy grid. ``"equilibrium_contour"`` evaluates the occupied equilibrium
    part on a complex contour and keeps the real-axis grid for the finite-bias
    correction.
    """

    energy_grid: EnergyGridSpec = field(default_factory=EnergyGridSpec)
    strategy: str = "real_axis"
    delta_window_margin: float | None = 1.0
    contour: ContourIntegrationSpec = field(default_factory=ContourIntegrationSpec)

    def build(self, E_cache, Ef, mu_L, mu_R, density_mode, density_reference):
        if self.strategy not in INTEGRATION_STRATEGIES:
            raise ValueError(
                f"integration strategy must be one of {INTEGRATION_STRATEGIES}")
        mu_ref = resolve_density_reference(density_reference, Ef, mu_L, mu_R)
        window_override = None
        notes = []
        contour_E = None
        contour_weights = None
        contour_metadata = None
        if self.strategy == "real_axis":
            notes.extend([
                "real_axis_density_grid",
                "replace_equilibrium_part_with_contour_for_production_bias",
            ])
        elif self.strategy == "equilibrium_contour":
            contour_E, contour_weights, contour_metadata = self.contour.build(mu_ref)
            notes.extend([
                "equilibrium_contour_requested",
                "requires_complex_energy_self_energies",
                "real_axis_window_for_nonequilibrium_correction",
            ])
        if density_mode == "delta_reference":
            if self.strategy == "real_axis":
                notes.append("delta_density_added_to_neutral_background")
            else:
                notes.append(
                    "contour_returns_absolute_density_with_real_axis_delta")
            if not self.energy_grid.has_window:
                window_override = _bias_window(
                    mu_L, mu_R, self.delta_window_margin)
                if window_override is not None:
                    notes.append("auto_delta_reference_bias_window")

        E_density = self.energy_grid.select(
            E_cache, Ef, energy_window=window_override)
        return DensityIntegrationPlan(
            strategy=self.strategy,
            density_mode=density_mode,
            density_reference=density_reference,
            mu_ref=mu_ref,
            E_density=E_density,
            notes=tuple(notes),
            contour_E=contour_E,
            contour_weights=contour_weights,
            contour_metadata=contour_metadata,
        )


@dataclass(frozen=True)
class TransportIntegrationPlan:
    """Resolved real-axis energy grid for Landauer transport."""

    E_transport: np.ndarray
    notes: tuple[str, ...] = ()

    def as_metadata(self):
        return {
            "transport_energy_points": int(len(self.E_transport)),
            "transport_energy_range": _energy_range(self.E_transport),
            "transport_notes": tuple(self.notes),
        }


@dataclass(frozen=True)
class TransportIntegrationSpec:
    """User-facing transport-grid selection."""

    energy_grid: EnergyGridSpec = field(default_factory=EnergyGridSpec)
    bias_window_margin: float | None = 0.25

    def build(self, E_cache, Ef, mu_L=None, mu_R=None):
        window_override = None
        notes = []
        if (
            not self.energy_grid.has_window
            and mu_L is not None
            and mu_R is not None
        ):
            window_override = _bias_window(
                mu_L, mu_R, self.bias_window_margin)
            if window_override is not None:
                notes.append("auto_contact_bias_window")
        return TransportIntegrationPlan(
            E_transport=self.energy_grid.select(
                E_cache, Ef, energy_window=window_override),
            notes=tuple(notes),
        )


@dataclass(frozen=True)
class NEGFOptions:
    """Common NEGF density options shared by device-specific wrappers."""

    eta: float = 1.0e-3
    population_model: str = "mulliken"
    density_mode: str = "full"
    n_workers: int = 1

    def validate(self):
        if self.eta <= 0.0:
            raise ValueError("eta must be positive")
        if self.population_model not in POPULATION_MODELS:
            raise ValueError(
                f"population_model must be one of {POPULATION_MODELS}")
        if self.density_mode not in DENSITY_MODES:
            raise ValueError(f"density_mode must be one of {DENSITY_MODES}")
        if self.n_workers < 1:
            raise ValueError("n_workers must be at least 1")
        return self


@dataclass(frozen=True)
class ChargeReferenceOptions:
    """Common fixed-background/source-term options."""

    charge_model: str = "electron_reference"
    neutralize_initial_charge: bool = True

    def validate(self, density_mode="full"):
        if self.charge_model not in CHARGE_MODELS:
            raise ValueError(f"charge_model must be one of {CHARGE_MODELS}")
        if density_mode == "delta_reference" and self.charge_model != "electron_reference":
            raise ValueError(
                "density_mode='delta_reference' requires "
                "charge_model='electron_reference'")
        return self


def resolve_density_reference(mode, Ef, mu_L, mu_R):
    """Return the chemical potential used as the density reference.

    ``"equilibrium"`` means the zero-bias Fermi level used to build the
    neutral fixed background. ``"source"`` and ``"drain"`` are aliases for the
    left and right contact chemical potentials. ``"lower"``/``"upper"`` are
    useful for comparing against the common NEGF equilibrium-plus-window split.
    """
    if mode not in DENSITY_REFERENCE_MODES:
        raise ValueError(
            f"density_reference must be one of {DENSITY_REFERENCE_MODES}")
    if mode == "equilibrium":
        return float(Ef)
    if mode == "source":
        return float(mu_L)
    if mode == "drain":
        return float(mu_R)
    if mode == "lower":
        return float(min(mu_L, mu_R))
    return float(max(mu_L, mu_R))
