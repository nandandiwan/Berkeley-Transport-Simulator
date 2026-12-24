"""Solver choices for :class:`bts.Device`: basis, scattering, leads, SCF."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .electrons.scf import SCFOptions
from .electrons.roughness import SurfaceRoughness


@dataclass(frozen=True)
class DeformationPotential:
    """Local phonons and optional correlated elastic surface roughness in SCBA.

    ``elastic`` and ``optical`` are the coupling strengths in eV^2 per site (acoustic
    phonons in the elastic, equipartition limit; one dispersionless optical phonon of
    ``phonon_energy`` eV).  Only the broadening part of the retarded self-energy is kept.
    Phonons extend into the leads, which are re-neutralized. Each ``roughness``
    entry describes an independent interface in the device and uses the full
    elastic retarded and lesser self-energies.
    """

    elastic: float = 0.
    optical: float = 0.
    phonon_energy: float = 0.
    energy_step: float | None = None      # eV; default phonon_energy / 20
    tail: float = 8.                      # grid extent beyond the chemical potentials, in kT
    carrier_energy: float | None = None   # carriers above this come from the SCBA grid; default mid-gap
    iterations_per_scf: int = 8
    tolerance: float = 1e-5
    roughness: tuple[SurfaceRoughness, ...] = ()

    def physics(self):
        step = self.energy_step if self.energy_step is not None else (self.phonon_energy/20 or None)
        return dict(elastic=self.elastic, optical=self.optical, phonon_energy=self.phonon_energy,
                    broadening_only=True, energy_step=step, tail=self.tail,
                    pad=self.phonon_energy, lead_scattering=True, roughness=self.roughness)


@dataclass(frozen=True)
class ModeSpace:
    """Window mode space: a basis exact for the bands inside an energy window, with the
    unphysical branches removed from it (Mil'nikov et al., PRB 85, 035317; Huang et al.,
    arXiv:1710.08064).  One basis, built at zero potential, serves every cell and bias.

    ``carriers="both"`` covers the gap and ``margin`` (eV) on each side of it; ``margin``
    is a number or ``(below the valence edge, above the conduction edge)``.
    ``carriers="electrons"`` (``"holes"``) covers ``margin`` into the conduction (valence)
    band and ``gap_depth`` into the gap (default: up to 0.2 eV from the other band edge),
    which is what a unipolar device needs and leaves the rank for a wider margin; the
    other band then only responds linearly, through the response kernel.  The window must
    reach well past mid-gap: the projected bands below it are not controlled, and one
    near the neutral chemical potential fills and empties with the potential.  Carriers must stay inside the window everywhere: the margin has to
    reach from the lowest band edge in the device to the top of the energies that carry
    charge or current (drain bias + barrier above the source + thermal tail).

    ``tunnelling=False`` uses the window basis for transmission and scattering as well;
    otherwise transmission uses a basis extended to the evanescent states of the whole gap
    (band-to-band tunnelling; ``carriers="both"`` only).  Bases and the response kernel are
    cached in ``cache``; ``window``, ``tunnelling`` and ``response`` also accept prebuilt objects.
    """

    margin: float | tuple = .2
    carriers: str = "both"
    gap_depth: float | None = None
    response_points: int = 16
    response_cutoff: int = 6
    cache: Path | None = None
    window: object = field(default=None, repr=False)
    tunnelling: object = field(default=None, repr=False)
    response: object = field(default=None, repr=False)

    def __post_init__(self):
        if self.carriers not in ("both", "electrons", "holes"):
            raise ValueError('carriers must be "both", "electrons" or "holes"')

    def energy_window(self, valence_edge, conduction_edge):
        """``(low, high, tag)``: the window for a gap and the name it is cached under."""
        if self.carriers == "both":
            below, above = (float(x) for x in np.broadcast_to(np.asarray(self.margin, float), (2,)))
            tag = f"m{below:.3f}" if below == above else f"m{below:.3f}_{above:.3f}"
            return valence_edge-below, conduction_edge+above, tag
        gap = conduction_edge-valence_edge
        margin = float(self.margin)
        depth = gap-.2 if self.gap_depth is None else min(float(self.gap_depth), gap-.05)
        if self.carriers == "electrons":
            return conduction_edge-depth, conduction_edge+margin, f"e{margin:.3f}_g{depth:.3f}"
        return valence_edge-margin, valence_edge+depth, f"h{margin:.3f}_g{depth:.3f}"


@dataclass(frozen=True)
class LeadOptions:
    """Bulk-lead self-consistency: each lead is a neutral periodic wire with its doping.

    ``potential="fixed"`` holds each lead at its bulk potential, so the bias is the
    potential difference between the lead faces.  ``"floating"`` lets each lead shift
    rigidly (bands and potential together, chemical potential fixed by the bias) until
    its end cell of the device carries the bulk lead charge; a ballistic device then
    takes up part of the bias as a shift of the leads.

    ``"neumann"`` floats the full source and drain face potentials with zero
    normal displacement. A Dirichlet gate anchors Poisson. Bias sets the
    reservoir Fermi levels and NEGF supplies the end-cell populations.

    ``"reservoir"`` also floats the device faces. Its semi-infinite electronic
    electrodes and their charge tails retain their neutral bulk profiles at
    the applied voltages. The finite source and drain extensions can bend.

    ``charge_model="device"`` uses the same reduced charge model as the device
    when running mode space, including its deep polarization. The default ``"full"``
    retains full-basis bulk leads for comparison with existing reference results.
    """

    potential: str = "fixed"
    momenta: int = 120
    mixing: float = .05
    tolerance: float = 1e-5
    max_iterations: int = 40
    charge_model: str = "full"

    def __post_init__(self):
        if self.potential not in ("fixed", "floating", "neumann", "reservoir"):
            raise ValueError("unknown lead potential model")
        if self.charge_model not in ("full", "device"):
            raise ValueError('lead charge_model must be "full" or "device"')


@dataclass(frozen=True)
class Solver:
    """``basis``: ``"full"`` or ``"mode_space"``; ``scattering``: ``None`` or a phonon model.

    Scattering in the full basis is available for uniform real wires (it is the
    reference for mode space and costs the cube of the cell size).
    """

    basis: str = "full"
    scattering: DeformationPotential | None = None
    scf: SCFOptions = field(default_factory=SCFOptions)
    mode_space: ModeSpace = field(default_factory=ModeSpace)
    leads: LeadOptions = field(default_factory=LeadOptions)
    workers: int = 16
    contour: dict = field(default_factory=dict)   # poles, arc_points, line_points, window_points, window_tolerance
    eta: float = 1e-5                     # eV, imaginary part of the energy on the real axis
    transmission_points: int = 601        # at least this many energies for the current integral
    energy_step: float = 1e-3             # eV, largest step of that grid
    bias_step: float | None = .05         # V; a solve without ``initial`` ramps the bias in such steps
    newton: bool = False                  # Newton-preconditioned mixing (Device._newton_preconditioner)
    verify_charge: bool = False           # require the opposite reservoir reference to satisfy Poisson too
    predictor_order: int | None = None    # Gauss points per band interval for an initial ballistic SCF
    nonlinear_screen: bool = False        # local carrier predictor for the Poisson update

    def __post_init__(self):
        if self.basis not in ("full", "mode_space"):
            raise ValueError('basis must be "full" or "mode_space"')
        if self.nonlinear_screen and (self.newton or self.scf.mixing.method == "krylov"):
            raise ValueError("nonlinear screening replaces the linear Newton preconditioner")
        if self.bias_step is not None and (not np.isfinite(self.bias_step) or self.bias_step < 0):
            raise ValueError("bias_step must be nonnegative and finite, or None")
        if self.predictor_order is not None:
            if not isinstance(self.predictor_order, int) or self.predictor_order < 2:
                raise ValueError("predictor_order must be an integer >= 2")
            if self.scattering is not None or self.contour.get("window_tolerance") is None:
                raise ValueError("the predictor needs ballistic transport with an adaptive final charge tolerance")
