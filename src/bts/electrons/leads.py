"""Self-consistent periodic bulk leads.

Each lead is an infinite neutral wire: Bloch-state filling at a trial potential, with
the chemical potential set by charge neutrality (including the doping), coupled to the
Poisson equation on one periodic cell.  A periodic cell cannot be neutralized by
shifting the potential (the mean of a periodic potential is arbitrary), so neutrality
fixes the chemical potential and Poisson fixes the shape of the potential.  The
built-in potential of a device is then the difference of its leads' chemical potentials.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from .scf import _diis_step


@dataclass(frozen=True)
class Lead:
    """Bulk lead in its own potential gauge (zero mean on the Poisson grid)."""

    potential: np.ndarray = field(repr=False)          # V, per site of the lead cell
    population: np.ndarray = field(repr=False)         # electrons per site
    mu: float                                          # eV, neutrality chemical potential
    potential_grid: np.ndarray = field(repr=False)     # V on the lead-cell Poisson grid
    spacing: np.ndarray                                # angstrom
    converged: bool = True
    iterations: int = 0
    history: tuple = field(default=(), repr=False)

    @classmethod
    def load(cls, path):
        with np.load(path) as saved:
            return cls(saved["phi"].copy(), saved["n"].copy(), float(saved["mu"]),
                       saved["phi_grid"].copy(), saved["spacing_A"].copy(),
                       bool(saved["converged"]) if "converged" in saved else True,
                       int(saved["iterations"]) if "iterations" in saved else 0)

    def save(self, path):
        np.savez_compressed(path, phi=self.potential, n=self.population, mu=self.mu,
                            phi_grid=self.potential_grid, spacing_A=self.spacing,
                            converged=self.converged, iterations=self.iterations)


def _electron_count(energies, weights, mu, kt, degeneracy):
    occupation = 1/(1+np.exp(np.clip((energies-mu)/kt, -40., 40.)))
    return degeneracy*float(np.dot(weights, occupation))


def neutrality_mu(energies, weights, electrons, kt, degeneracy=2, tolerance=1e-13):
    """Chemical potential at which the states ``energies`` (with ``weights``) hold
    ``electrons``; bisection on a monotonic function."""
    lo, hi = float(energies.min()-5), float(energies.max()+5)
    count = lambda mu: _electron_count(energies, weights, mu, kt, degeneracy)-electrons
    f_lo = count(lo)
    if f_lo*count(hi) > 0:
        raise RuntimeError("the requested filling is outside the capacity of the bands")
    while hi-lo > tolerance:
        mid = .5*(lo+hi)
        if mid == lo or mid == hi:
            break
        f_mid = count(mid)
        if f_mid == 0:
            return mid
        if f_mid*f_lo > 0:
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return .5*(lo+hi)


def bulk_population(onsite, coupling, channel_weights, rows_per_site, potential, electrons, kt, *,
                    momenta=100, degeneracy=2, workers=1):
    """Neutral band filling of the periodic wire at a site ``potential`` (V).

    ``onsite`` and ``coupling`` are (channels, n, n).  Returns the chemical potential and
    the electrons per site.
    """
    onsite, coupling = np.asarray(onsite, complex), np.asarray(coupling, complex)
    weights = np.asarray(channel_weights, float)
    weights = weights/weights.sum()
    rows = np.asarray(rows_per_site, int)
    offsets = np.r_[0, np.cumsum(rows)[:-1]]
    shift = np.diag(np.repeat(np.asarray(potential, float), rows))
    phases = np.exp(2j*np.pi*np.arange(momenta)/momenta)
    jobs = [(h, w, weight, phase) for h, w, weight in zip(onsite, coupling, weights) for phase in phases]

    def diagonalize(job):
        h, w, weight, phase = job
        energies, vectors = np.linalg.eigh(h-shift+w*phase+w.conj().T*phase.conjugate())
        return energies, np.add.reduceat(np.abs(vectors)**2, offsets, axis=0), weight/momenta

    with ThreadPoolExecutor(max(1, min(int(workers), 32, len(jobs)))) as pool:
        spectra, projections, state_weights = zip(*pool.map(diagonalize, jobs))
    energies, state_weights = np.asarray(spectra), np.asarray(state_weights)
    mu = neutrality_mu(energies.ravel(), np.broadcast_to(state_weights[:, None], energies.shape).ravel(),
                       electrons, kt, degeneracy)
    occupation = degeneracy/(1+np.exp(np.clip((energies-mu)/kt, -500, 500)))*state_weights[:, None]
    return mu, np.einsum("kab,kb->a", np.asarray(projections), occupation)


def solve_bulk_lead(onsite, coupling, channel_weights, rows_per_site, positions, neutral, doping,
                    widths, *, nodes, spacing, cell_length, kt, degeneracy=2, momenta=120, mixing=.05,
                    tolerance=1e-5, charge_tolerance=1e-4, max_iterations=40, history=12, step_limit=.15,
                    permittivity=1., workers=1, initial=None, verbose=False, population_model=None,
                    periodic_axes=(), transverse_axes=None):
    """Self-consistent bulk lead on a Poisson cell periodic along transport.

    ``positions`` are the sites of one cell with ``0 <= z < cell_length``; ``nodes`` and
    ``spacing`` describe the transverse grid (shared with the device).
    ``population_model(phi, electrons)`` optionally supplies a consistent reduced
    reservoir; it returns its neutrality chemical potential and site populations.
    """
    from ..electrostatics.poisson import FEMPoisson

    nz = max(int(round(cell_length/float(spacing[2]))), 8)
    spacing = np.array([float(spacing[0]), float(spacing[1]), cell_length/nz])
    poisson = FEMPoisson((int(nodes[0]), int(nodes[1]), nz), spacing, positions, contact_axis=None,
                         periodic_axes=(*periodic_axes, 2), widths=widths, lam_TF=0, smear="gauss", readback="point",
                         epsilon_r=permittivity, transverse_axes=transverse_axes)
    neutral, doping = np.asarray(neutral, float), np.asarray(doping, float)
    potential = np.zeros(len(positions)) if initial is None else np.asarray(initial, float).copy()
    electrons = float(np.sum(neutral+doping))
    records, diis = [], []
    converged = False
    for iteration in range(max_iterations):
        started = perf_counter()
        if population_model is None:
            mu, population = bulk_population(onsite, coupling, channel_weights, rows_per_site, potential,
                                             electrons, kt, momenta=momenta, degeneracy=degeneracy,
                                             workers=workers)
        else:
            mu, population = population_model(potential, electrons)
        source = population-neutral-doping
        net = float(source.sum())
        solved = poisson.solve(source)
        step = solved.phi_atom-potential
        residual = float(np.abs(step).max())
        records.append(dict(iteration=iteration, residual=residual, mu=float(mu), net_charge=net,
                            seconds=perf_counter()-started))
        if verbose:
            print(f"    bulk lead it {iteration:3d} residual {residual:.3e} V net charge {net:+.2e}",
                  flush=True)
        if residual < tolerance and abs(net) < charge_tolerance:
            converged = True
            break
        if iteration < max_iterations-1:
            base, direction = _diis_step(diis, potential, step, history)
            update = base+mixing*direction-potential
            largest = float(np.abs(update).max())
            if largest > step_limit:
                update *= step_limit/largest
            potential = potential+update
    return Lead(potential, population, float(mu), solved.phi_grid, spacing, converged,
                len(records), tuple(records))
