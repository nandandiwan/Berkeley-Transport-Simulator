"""Ballistic NEGF in the full basis of a :class:`bts.Structure` (any cells, any channels).

Signs: ``energy_shift`` is added to the row energies of each site (eV); populations are
electrons per site.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, field, replace
from time import perf_counter

import numpy as np

from .._runtime import single_threaded_blas
from ..greens import broadening, lead_self_energies, population_nodes, retarded
from ..greens.quadrature import band_thresholds, bias_integral, threshold_grid
from ..greens.recursion import right_injection


@dataclass(frozen=True)
class Population:
    population: np.ndarray                      # electrons per site, flattened
    current_integral_eV: float | None           # int T (f_L - f_R) dE, per spin
    seconds: float
    energies: np.ndarray | None = field(default=None, repr=False)
    transmission: np.ndarray | None = field(default=None, repr=False)
    scattering: dict | None = field(default=None, repr=False)
    integration: dict | None = field(default=None, repr=False)


class FullDevice:
    def __init__(self, structure, *, thermal_energy, eta=1e-5, workers=1):
        self.structure = structure
        self.kt, self.eta, self.workers = float(thermal_energy), float(eta), int(workers)
        rows = structure.rows_per_site
        self.row_site = np.repeat(np.arange(len(rows)), rows)
        self.starts = np.concatenate([[0], np.cumsum(rows)[:-1]])
        self.layers, self.sites = structure.cells, structure.sites_per_cell
        # rigorous lower bound of the spectrum of a Hermitian block-tridiagonal matrix
        uniform = structure.is_uniform()
        cells = range(1) if uniform else range(self.layers)
        lowest = min(np.linalg.eigvalsh(h[i])[0] for h in structure.onsite for i in cells)
        reach = max(np.linalg.norm(w[i], 2) for w in structure.coupling
                    for i in (range(1) if uniform else range(self.layers-1)))
        self.band_min = float(lowest-2*reach)
        # energies per chunk: bounded memory for large blocks
        self.chunk = int(np.clip(4e6//structure.block_size**2, 1, 48))

    def _map(self, function, items):
        if self.workers <= 1 or len(items) == 1:
            return [function(i) for i in items]
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(function, items))

    def _chunks(self, n):
        return [slice(a, min(a+self.chunk, n)) for a in range(0, n, self.chunk)]

    def _shape(self, energy_shift):
        shift = np.asarray(energy_shift, float)
        if shift.size != self.layers*self.sites or not np.all(np.isfinite(shift)):
            raise ValueError("energy_shift needs one finite value per site")
        return shift.reshape(self.layers, self.sites)

    def _channel(self, channel, shift):
        structure = self.structure
        rows = shift[:, self.row_site]
        onsite = [np.asarray(h, complex)+np.diag(r) for h, r in zip(structure.onsite[channel], rows)]
        return onsite, [np.asarray(w, complex) for w in structure.coupling[channel]]

    def _evaluate(self, shift, zc, wc, energies, wr, reservoir_shifts=None):
        """Channel-summed row populations (layers, rows) and T(E)."""
        structure = self.structure
        z = np.concatenate([zc, energies+1j*self.eta])
        nc, index = len(zc), np.arange(len(zc)+len(energies))
        rows = np.zeros((self.layers, structure.block_size))
        transmission = np.zeros(len(energies))
        for channel, weight in enumerate(structure.channels.weights):
            onsite, coupling = self._channel(channel, shift)
            leads = (onsite[0], onsite[-1]) if reservoir_shifts is None else tuple(
                structure.onsite[channel, i] + np.diag(np.asarray(v)[self.row_site])
                for i, v in zip((0, -1), reservoir_shifts))

            def part(sl):
                idx = index[sl]
                contour = idx < nc
                sigma_l, sigma_r = lead_self_energies(z[sl], *leads, coupling[0], coupling[-1])
                J = np.zeros((self.layers, structure.block_size), complex)
                rho = np.zeros((self.layers, structure.block_size))
                T = np.zeros(len(idx))
                if contour.any():
                    G = retarded(z[sl][contour], onsite, coupling, sigma_l[contour], sigma_r[contour])
                    J += np.array([np.einsum("e,eii->i", wc[idx[contour]], g) for g in G])
                real = ~contour
                if real.any():
                    gam_l, gam_r = broadening(sigma_l[real]), broadening(sigma_r[real])
                    column = right_injection(z[sl][real], onsite, coupling, sigma_l[real], sigma_r[real])
                    T[real] = np.einsum("eil,eil->e", gam_l@column[0]@gam_r, column[0].conj()).real
                    rho += np.array([np.einsum("e,eij,eij->i", wr[idx[real]-nc], c@gam_r, c.conj()).real
                                     for c in column])
                return J, rho, T
            parts = self._map(part, self._chunks(len(z)))
            J = sum(p[0] for p in parts)
            rows += weight*(sum(p[1] for p in parts)-J.imag/np.pi)
            transmission += weight*np.concatenate([p[2] for p in parts])[nc:]
        return rows, transmission

    @single_threaded_blas
    def population(self, mu_left, mu_right, energy_shift, *, poles=12, arc_points=96, line_points=48,
                   window_points=2001, tail=None, window_tolerance=None, reference="left",
                   reservoir_shifts=None, predictor_order=None):
        """Contour plus bias correction, referenced to either reservoir.

        Agreement between ``reference="left"`` and ``"right"`` tests numerical
        broadening and integration; it is not guaranteed for isolated bound states.
        """
        started = perf_counter()
        shift = self._shape(energy_shift)
        if reference not in ("left", "right"):
            raise ValueError('reference must be "left" or "right"')
        if reference == "right":
            reverse = copy(self)
            reverse.structure = replace(self.structure, onsite=self.structure.onsite[:, ::-1],
                                         coupling=self.structure.coupling[:, ::-1].conj().swapaxes(-1, -2),
                                         positions=None)
            result = reverse.population(mu_right, mu_left, shift[::-1], poles=poles, arc_points=arc_points,
                                         line_points=line_points, window_points=window_points, tail=tail,
                                         window_tolerance=window_tolerance, predictor_order=predictor_order,
                                         reservoir_shifts=None if reservoir_shifts is None else reservoir_shifts[::-1])
            current = None if result.current_integral_eV is None else -result.current_integral_eV
            return replace(result, population=result.population.reshape(self.layers, self.sites)[::-1].ravel(),
                           current_integral_eV=current, seconds=perf_counter()-started)
        lowest_shift = min(float(shift.min()), 0.)
        if reservoir_shifts is not None:
            lowest_shift = min(lowest_shift, float(np.min(reservoir_shifts)))
        zc, wc, energies, wr = population_nodes(
            mu_left, mu_right, self.kt, self.band_min+lowest_shift-2., poles=poles,
            arc_points=arc_points, line_points=line_points, window_points=window_points,
            tail=12. if tail is None else tail)
        adaptive = window_tolerance is not None and mu_left != mu_right
        if predictor_order is not None and mu_left != mu_right:
            if adaptive:
                raise ValueError("a fixed predictor grid and adaptive tolerance are mutually exclusive")
            ends = shift[[0, -1]] if reservoir_shifts is None else reservoir_shifts
            def thresholds(low, high):
                edges = []
                for onsite, coupling in zip(self.structure.onsite, self.structure.coupling):
                    for end, v in zip((0, -1), ends):
                        h = onsite[end] + np.diag(np.asarray(v)[self.row_site])
                        edges.extend(band_thresholds(h, coupling[end], low, high))
                return edges
            energies, wr = threshold_grid(mu_left, mu_right, self.kt, tail or 24., predictor_order, thresholds)
        if adaptive:
            energies = wr = np.zeros(0)
        rows, transmission = self._evaluate(shift, zc, wc, energies, wr, reservoir_shifts)
        population = self.structure.degeneracy*np.add.reduceat(rows, self.starts, axis=1)
        current, integration = None, None
        if adaptive:
            def spectral(energy):
                empty = np.zeros(0)
                rho, t = self._evaluate(shift, empty.astype(complex), empty,
                                        np.array([energy]), np.ones(1), reservoir_shifts)
                sites = self.structure.degeneracy*np.add.reduceat(rho, self.starts, axis=1)
                return sites, t[0]

            correction, current, integration = bias_integral(
                spectral, mu_left, mu_right, self.kt, tolerance=window_tolerance,
                workers=self.workers, tail=tail,
                population_bound=self.structure.degeneracy*max(self.structure.rows_per_site),
                transmission_bound=self.structure.block_size)
            population += correction.reshape(population.shape)
        elif len(energies):
            current = float(-2*np.pi*np.dot(wr, transmission))
        return Population(population.ravel(), current, perf_counter()-started,
                          energies if len(energies) else None, transmission if len(energies) else None,
                          integration=integration)

    @single_threaded_blas
    def transmission(self, energies, energy_shift, *, reservoir_shifts=None):
        """Channel-weighted transmission per spin."""
        energies = np.asarray(energies, float)
        empty = np.zeros(0)
        return self._evaluate(self._shape(energy_shift), empty.astype(complex), empty, energies,
                              np.zeros(len(energies)), reservoir_shifts)[1]
