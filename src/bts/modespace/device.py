"""Window mode-space NEGF for a homogeneous wire with site-diagonal potential.

Charge model (all terms from the same tight-binding Hamiltonian)::

    N(v) = N_neutral + [N_ms(v) - N_ms(0; mu_neutral)] + chi_deep * v  (+ offset)

``N_ms`` is the nonlinear mode-space population (contour for the reference
reservoir plus the real-axis bias window), the bracket is the core-charge
approximation of Jeon and Shin (J. Comput. Electron. 22, 1167 (2023)), and
``chi_deep`` restores the linear polarization of the states outside the window
(:mod:`bts.modespace.response`).  ``offset`` is an optional defect correction
measured with a full-space evaluation.

Signs follow :class:`bts.BlockDevice`: ``energy_shift`` is added to the
orbital energies (eV), populations are electrons per site.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from scipy.constants import elementary_charge, h as planck

from .._runtime import single_threaded_blas
from ..electrons.scattering import SCBA, ModeSites, equilibrium_wire
from ..greens import fermi, population_nodes, retarded, surface_green
from ..greens.quadrature import band_thresholds, bias_integral, threshold_grid
from ..greens.recursion import integrated_injection, right_injection, transmission
from .basis import bloch_hamiltonian
from .split import split_population


@dataclass(frozen=True)
class ModePopulation:
    population: np.ndarray                 # flat (layers*sites,), electrons
    current_integral_eV: float | None      # int T (fL - fR) dE per spin
    seconds: float
    energies: np.ndarray | None = field(default=None, repr=False)
    transmission: np.ndarray | None = field(default=None, repr=False)
    scattering: dict | None = field(default=None, repr=False)
    integration: dict | None = field(default=None, repr=False)
    split_delta_n: np.ndarray | None = field(default=None, repr=False)


class WindowModeDevice:
    """Repeated cell ``(h0, w)`` projected on a :class:`WindowBasis` ``U``."""

    @single_threaded_blas
    def __init__(self, h0, w, U, orbitals_per_site, n_layers, *, neutral_population,
                 neutral_mu, thermal_energy, deep_response=None, eta=1e-5, degeneracy=2,
                 workers=1, contact_cache=None):
        U = np.asarray(U)
        self.U, self.modes, self.layers = U, U.shape[1], int(n_layers)
        self.h0 = U.conj().T@h0@U
        self.w = U.conj().T@w@U
        self.wd = self.w.conj().T
        self.orbitals_per_site = np.asarray(orbitals_per_site, int)
        self.starts = np.concatenate([[0], np.cumsum(self.orbitals_per_site)])
        if self.starts[-1] != U.shape[0]:
            raise ValueError("orbitals_per_site does not match the basis rows")
        self.sites = len(self.orbitals_per_site)
        # A wide ribbon can have several GiB of site projectors. Fill them in place.
        self.P = np.empty((self.sites, self.modes, self.modes), dtype=U.dtype)
        for projector, a, b in zip(self.P, self.starts[:-1], self.starts[1:]):
            np.matmul(U[a:b].conj().T, U[a:b], out=projector)
        self.eta, self.degeneracy, self.workers = float(eta), degeneracy, int(workers)
        self.kt = float(thermal_energy)
        self.neutral = np.asarray(neutral_population, float).reshape(self.sites)
        self.neutral_mu = float(neutral_mu)
        self.deep = deep_response
        self.offset = None
        momenta = np.linspace(0, np.pi, 17)
        bands = np.array([np.linalg.eigvalsh(bloch_hamiltonian(self.h0, self.w, k)) for k in momenta])
        self.band_min = float(bands[:, 0].min())
        self.conduction_edge = float(bands[bands > self.neutral_mu].min()) if np.any(bands > self.neutral_mu) else self.neutral_mu
        self._threshold_key = None
        self._lead_cache_by_grid = {}
        self.contact_cache = None if contact_cache is None else Path(contact_cache)
        self._reverse = None
        self._reference = None

    @property
    def reference(self):
        """Mode-space population of the neutral wire; computed on first use
        (transmission-only work never needs it)."""
        if self._reference is None:
            flat = np.zeros((self.layers, self.sites))
            self._reference = self._mode_population(flat, self.neutral_mu, self.neutral_mu)[0][self.layers//2]
        return self._reference

    # -- operators --------------------------------------------------------------------
    def hamiltonians(self, shift):
        projected = shift @ self.P.reshape(self.sites, -1)
        return self.h0[None]+projected.reshape(-1, self.modes, self.modes)

    def _map(self, function, items):
        if self.workers <= 1 or len(items) == 1:
            return [function(i) for i in items]
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(function, items))

    def _chunks(self, n, size=48):
        size = min(size, max(1, (n + self.workers - 1) // self.workers))
        return [slice(a, min(a+size, n)) for a in range(0, n, size)]

    def lead_self_energies(self, z, hs, *, grid="population"):
        """Cache fixed reservoirs in memory and optionally across validation runs."""
        inputs = (z, hs[0], hs[-1], self.w)
        key = tuple((a.shape, a.dtype.str, a.tobytes()) for a in inputs)
        cached = self._lead_cache_by_grid.get(grid)
        if cached is not None and cached[0] == key:
            return cached[1]
        path = None
        if self.contact_cache is not None:
            digest = sha256(b"bts-surface-v1")
            for shape, dtype, data in key:
                digest.update(str((shape, dtype)).encode())
                digest.update(data)
            path = self.contact_cache / (digest.hexdigest()+".npz")
        if path is not None and path.exists():
            with np.load(path) as stored:
                sigma = stored["left"], stored["right"]
            if any(a.shape != (len(z), self.modes, self.modes) or not np.isfinite(a).all()
                   for a in sigma):
                raise ValueError(f"invalid contact data in {path}")
        else:
            def part(sl):
                gl = surface_green(z[sl], hs[0], self.wd, self.w)
                gr = surface_green(z[sl], hs[-1], self.w, self.wd)
                return self.wd@gl@self.w, self.w@gr@self.wd
            # Decimation keeps several dense blocks live and runs until the
            # slowest energy in a batch converges. Keep large cells separate.
            batch = max(1, min(48, (2 << 20) // (16*self.modes**2)))
            parts = self._map(part, self._chunks(len(z), size=batch))
            sigma = tuple(np.concatenate(v) for v in zip(*parts))
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=path.parent, delete=False) as f:
                    np.savez(f, left=sigma[0], right=sigma[1])
                Path(f.name).replace(path)
        self._lead_cache_by_grid[grid] = key, sigma
        return sigma

    # -- quadrature -------------------------------------------------------------------
    def _nodes(self, mu_left, mu_right, shift_min, poles, arc_points, line_points,
               window_points, tail):
        return population_nodes(mu_left, mu_right, self.kt, self.band_min+min(shift_min, 0.)-2.,
                                poles=poles, arc_points=arc_points, line_points=line_points,
                                window_points=window_points, tail=tail)

    def _mode_population(self, shift, mu_left, mu_right, *, poles=12, arc_points=96,
                         line_points=48, window_points=2001, tail=None, window_tolerance=None,
                         reservoir_shifts=None, predictor_order=None, active_tail=None, device_eta=None,
                         spatial_basis=None, reverse_chain=False, bias_edges=None):
        """Ballistic mode-space populations (layers, sites) and T(E) on the window."""
        hs = self.hamiltonians(shift)
        leads = hs if reservoir_shifts is None else self.hamiltonians(np.asarray(reservoir_shifts))
        lowest_shift = float(np.min(shift))
        if reservoir_shifts is not None:
            # Keep the contour below the spectrum and reuse bulk self-energies across SCF steps.
            lowest_shift = np.floor(min(lowest_shift, float(np.min(reservoir_shifts))))
        zc, wc, energies, wr = self._nodes(mu_left, mu_right, lowest_shift, poles,
                                           arc_points, line_points, window_points, 12. if tail is None else tail)
        if device_eta is None:
            device_eta = self.eta
        if not np.isfinite(device_eta) or device_eta < 0:
            raise ValueError("device_eta must be finite and nonnegative")
        adaptive = window_tolerance is not None and mu_left != mu_right
        if spatial_basis is not None and adaptive:
            raise ValueError("spatial reduction requires a fixed energy quadrature")
        if bias_edges is not None and predictor_order is None:
            raise ValueError("explicit bias_edges require a fixed predictor_order")
        def thresholds(low, high):
            if bias_edges is not None:
                edges = np.asarray(bias_edges, float)
                if edges.ndim != 1 or not np.isfinite(edges).all():
                    raise ValueError("bias_edges must be finite energies in eV")
                return edges[(edges > low) & (edges < high)]
            key = (low, high, leads[0].tobytes(), leads[-1].tobytes(), self.w.tobytes())
            if self._threshold_key != key:
                self._thresholds = (band_thresholds(leads[0], self.w, low, high)
                                    + band_thresholds(leads[-1], self.w, low, high))
                self._threshold_key = key
            return self._thresholds

        if predictor_order is not None and mu_left != mu_right:
            if adaptive:
                raise ValueError("a fixed predictor grid and adaptive tolerance are mutually exclusive")
            energies, wr = threshold_grid(mu_left, mu_right, self.kt, tail or 24., predictor_order, thresholds)
        if adaptive:
            energies = np.zeros(0)
        z = np.concatenate([zc, energies+1j*self.eta])
        nc = len(zc)
        sigma_l, sigma_r = self.lead_self_energies(z, leads)
        # The contacts still require a retarded regulator for the surface solve.
        z[nc:] = energies+1j*device_eta
        if active_tail is not None:
            if predictor_order is None or active_tail <= 0 or not np.isfinite(active_tail):
                raise ValueError("active_tail needs a fixed predictor grid and a positive thermal cutoff")
            # Keep the original nodes and lead cache for the final, full-grid solve.
            stop = np.searchsorted(energies, max(mu_left, mu_right)+active_tail*self.kt)
            z, energies, wr = z[:nc+stop], energies[:stop], wr[:stop]
        hopping = np.asarray(self.w, dtype=complex)
        links = [hopping]*(self.layers-1)
        # Keep each worker's chain of transfer blocks small for wide devices.
        batch = max(1, (64 << 20)//(16*self.layers*self.modes**2))

        def part(sl):
            rho = np.zeros(hs.shape, complex)
            transmission = []
            for start in range(sl.start, sl.stop, batch):
                stop = min(start+batch, sl.stop)
                if start < nc:
                    c = slice(start, min(nc, stop))
                    diagonal = retarded(z[c], hs, links, sigma_l[c], sigma_r[c])
                    for i, g in enumerate(diagonal):
                        j = np.einsum("e,eij->ij", wc[c], g)
                        rho[i] += (1j/(2*np.pi))*(j-j.conj().T)
                    del diagonal
                if stop > nc:
                    r = slice(max(nc, start), stop)
                    weights = wr[r.start-nc:r.stop-nc]
                    correction, t = integrated_injection(z[r], weights, hs, links, sigma_l[r], sigma_r[r])
                    rho += correction
                    transmission.extend(t)
            return rho, transmission

        separate = spatial_basis is not None and len(energies) > 0
        count = nc if separate else len(z)
        parts = self._map(part, self._chunks(count, size=count))
        rho = sum(p[0] for p in parts)
        density = rho.real if np.isrealobj(self.P) else rho
        population = self.degeneracy*np.einsum("lij,sji->ls", density, self.P, optimize=True).real
        transmission = np.concatenate([p[1] for p in parts])
        if separate:
            physical = slice(None, None, -1 if reverse_chain else 1)
            chain = spatial_basis.project(shift[physical], hs[physical], energies.max(), reverse=reverse_chain)
            correction, transmission = chain.integrate(self, z[nc:], wr, sigma_l[nc:], sigma_r[nc:])
            population += correction
        current, self._integration = None, None
        if adaptive:
            def spectral(energy):
                point = np.array([energy+1j*self.eta])
                gl = surface_green(point, leads[0], self.wd, self.w)
                gr = surface_green(point, leads[-1], self.w, self.wd)
                left, right = self.wd@gl@self.w, self.w@gr@self.wd
                gam_l = 1j*(left-left.conj().swapaxes(-1, -2))
                gam_r = 1j*(right-right.conj().swapaxes(-1, -2))
                column = right_injection(point, hs, [self.w]*(self.layers-1), left, right)
                a = np.array([(c@gam_r@c.conj().swapaxes(-1, -2))[0] for c in column])
                sites = self.degeneracy*np.einsum("lij,sji->ls", a, self.P, optimize=True).real
                t = float(np.trace(gam_l[0]@a[0]).real)
                return sites, t

            correction, current, self._integration = bias_integral(
                spectral, mu_left, mu_right, self.kt, tolerance=window_tolerance,
                workers=self.workers, tail=tail,
                population_bound=self.degeneracy*max(self.orbitals_per_site),
                transmission_bound=self.modes,
                thresholds=thresholds if reservoir_shifts is not None else None)
            population += correction.reshape(population.shape)
        elif len(energies):
            current = float(-2*np.pi*np.dot(wr, transmission))
        return population, energies, transmission, current

    # -- public API -------------------------------------------------------------------
    @single_threaded_blas
    def bulk_population(self, potential, electrons=None, *, momenta=120):
        """Periodic lead with the device charge and polarization model.

        Omit ``electrons`` for the filled-band reference at the neutral chemical potential.

        This is a local reduced Bloch solve, not a fit to a full-device solution.
        ``potential`` is electrostatic potential in V, as in the bulk lead solver.
        """
        from ..electrons.leads import neutrality_mu

        shift = -np.asarray(potential, float).reshape(self.sites)
        h = self.h0+np.einsum("s,sij->ij", shift, self.P)
        baseline = self.neutral-self.reference
        if self.deep is not None:
            baseline = baseline+self.deep.apply(shift[None])[0]
        if self.offset is not None:
            raise ValueError("a device-specific charge offset cannot define a periodic reservoir")

        def sample(k):
            energy, vectors = np.linalg.eigh(h+self.w*np.exp(1j*k)+self.wd*np.exp(-1j*k))
            sites = np.add.reduceat(np.abs(self.U@vectors)**2, self.starts[:-1], axis=0)
            return energy, sites

        energies, projections = zip(*self._map(sample, 2*np.pi*np.arange(momenta)/momenta))
        energies = np.asarray(energies)
        mu = self.neutral_mu
        if electrons is not None:
            mu = neutrality_mu(energies.ravel(), np.full(energies.size, 1/momenta),
                               electrons-float(baseline.sum()), self.kt, self.degeneracy)
        occupation = self.degeneracy*fermi(energies, mu, self.kt)/momenta
        return mu, baseline+np.einsum("ksm,km->s", projections, occupation, optimize=True)

    def _shape(self, energy_shift):
        shift = np.asarray(energy_shift, float)
        if shift.size != self.layers*self.sites or not np.all(np.isfinite(shift)):
            raise ValueError("energy_shift needs one finite value per site")
        return shift.reshape(self.layers, self.sites)

    @single_threaded_blas
    def population(self, mu_left, mu_right, energy_shift, *, scattering=None, reference="left", **quadrature):
        """Site populations with one or two ballistic reservoir references.

        A spatial_basis reduces only the fixed-grid real-axis correction. With
        predictor_order, bias_edges can supply precomputed interval splits in eV.
        With reference="split", supply an interior split_cell and bias_grid=(E, dE)
        in eV. Cells before split_cell use left equilibrium, the rest use right.
        States isolated from both leads inherit the local reference occupation.
        """
        started = perf_counter()
        shift = self._shape(energy_shift)
        if reference not in ("left", "right", "split"):
            raise ValueError('reference must be "left", "right" or "split"')
        if scattering is not None and reference != "left":
            raise ValueError("reservoir-reference checks apply to ballistic charge, not SCBA")
        spatial = quadrature.get("spatial_basis")
        if spatial is not None and (spatial.device is not self or scattering is not None):
            raise ValueError("spatial_basis must belong to this device and requires ballistic transport")
        options = {} if scattering is None else dict(scattering)
        gap_energy = options.pop("gap_energy", None)
        reference_mus = (mu_left, mu_right) if gap_energy is None else (gap_energy, gap_energy)
        if reference == "split":
            mode, energies, transmission, current = split_population(
                self, shift, mu_left, mu_right, **quadrature)
            integration = None
        elif reference == "left":
            mode, energies, transmission, current = self._mode_population(shift, *reference_mus, **quadrature)
            integration = self._integration
        else:
            if self._reverse is None:
                self._reverse = copy(self)
                self._reverse.w, self._reverse.wd = self.wd, self.w
                self._reverse._lead_cache_by_grid = {}
            reverse = self._reverse
            reversed_options = dict(quadrature)
            if reversed_options.get("reservoir_shifts") is not None:
                reversed_options["reservoir_shifts"] = quadrature["reservoir_shifts"][::-1]
            mode, energies, transmission, current = reverse._mode_population(
                shift[::-1], mu_right, mu_left, reverse_chain=True, **reversed_options)
            mode = mode[::-1]
            current = None if current is None else -current
            integration = reverse._integration
        population = self.neutral[None]+mode-self.reference[None]
        if self.deep is not None:
            ends = quadrature.get("reservoir_shifts")
            polarization = self.deep.apply(shift) if ends is None else self.deep.apply(shift, ends)
            population += polarization
        if self.offset is not None:
            population = population+self.offset
        details = None
        if scattering is not None:
            if quadrature.get("reservoir_shifts") is not None:
                options["reservoir_shifts"] = quadrature["reservoir_shifts"]
            details = self.scatter(mu_left, mu_right, shift, **options)
            correction = details.pop("population_correction")
            if gap_energy is None:
                population = population+correction
            else:
                # The contour supplies the filled states, SCBA the carriers. No ballistic
                # bias integral is needed: it would cancel identically in this expression.
                population = population+details["conduction_population"]
            current = details["current_integral_eV"]
        return ModePopulation(population.ravel(), current, perf_counter()-started,
                              energies if len(energies) else None,
                              transmission if len(energies) else None, details, integration)

    @single_threaded_blas
    def transmission(self, energies, energy_shift, *, reservoir_shifts=None, device_eta=None):
        """Caroli transmission with independent broadening inside the device."""
        shift = self._shape(energy_shift)
        hs = self.hamiltonians(shift)
        leads = hs if reservoir_shifts is None else self.hamiltonians(np.asarray(reservoir_shifts))
        eta = self.eta if device_eta is None else device_eta
        if not np.isfinite(eta) or eta < 0:
            raise ValueError("device_eta must be finite and nonnegative")
        energy = np.asarray(energies, float)
        z = energy+1j*self.eta
        links = [self.w]*(self.layers-1)

        def part(sl):
            gl = surface_green(z[sl], leads[0], self.wd, self.w)
            gr = surface_green(z[sl], leads[-1], self.w, self.wd)
            return transmission(energy[sl]+1j*eta, hs, links,
                                self.wd@gl@self.w, self.w@gr@self.wd)
        # The recursion stores two columns of dense blocks per energy.
        batch = max(1, min(48, (128 << 20)//(32*self.layers*self.modes**2)))
        return np.concatenate(self._map(part, self._chunks(len(z), size=batch)))

    def amperes(self, current_integral_eV):
        """Convert an energy integral of T (eV, per spin) to amperes."""
        return self.degeneracy*elementary_charge**2/planck*current_integral_eV

    # -- electron-phonon scattering ---------------------------------------------------
    @single_threaded_blas
    def scatter(self, mu_left, mu_right, energy_shift, *, elastic=0., optical=0.,
                phonon_energy=0., site_mask=None, energy_step=None, tail=12., pad=None,
                tolerance=1e-5, max_iterations=100, mixing=1., callback=None,
                broadening_only=False, warm_start=False, lead_scattering=False, roughness=(),
                reservoir_shifts=None):
        """SCBA in mode space at a fixed potential.

        Returns currents and the population correction (scattered minus
        ballistic lesser density on the same grid).  ``site_mask`` selects the
        scattering sites of a cell (default: sites with more than one orbital);
        they must have equal orbital counts.  ``warm_start`` begins from the
        self-energies at matching energies of the previous call. The upper cutoff
        can change as the barrier moves during SCF.
        ``lead_scattering`` gives the leads the same scattering as the wire (each lead a
        uniform wire in equilibrium, :func:`equilibrium_wire`); with ballistic leads the
        scattering changes the equilibrium charge of the doped regions next to them.
        """
        shift = self._shape(energy_shift)
        hs = self.hamiltonians(shift)
        if energy_step is None:
            energy_step = phonon_energy/round(phonon_energy/2e-3) if optical else 2e-3
        pad = (2*phonon_energy if optical else 0.) if pad is None else pad
        lo = min(mu_left, mu_right)-tail*self.kt-pad
        # up to the top of the conduction-band barrier as well: in the off state the
        # current flows over a barrier far above both chemical potentials
        top = self.conduction_edge+float(shift.mean(1).max())
        hi = max(max(mu_left, mu_right)+tail*self.kt, top+12*self.kt)+pad
        energies = lo+energy_step*np.arange(int(np.ceil((hi-lo)/energy_step))+1)
        z = energies+1j*self.eta

        leads = hs if reservoir_shifts is None else self.hamiltonians(np.asarray(reservoir_shifts))
        sigma_l, sigma_r = self.lead_self_energies(z, leads, grid="scattering")
        interfaces = [face.project(self.P, self.layers, self.U) for face in roughness]
        interfaces = [(corr, vertex) for corr, vertex in interfaces if np.any(vertex)]
        if site_mask is None:
            site_mask = self.orbitals_per_site > 1
        chosen = np.where(site_mask)[0]
        sizes = set(self.orbitals_per_site[chosen])
        if (elastic or optical) and len(sizes) != 1:
            raise ValueError("scattering sites must have equal orbital counts")
        site = None
        if elastic or optical:
            blocks = np.array([self.U[self.starts[s]:self.starts[s+1]] for s in chosen])
            site = ModeSites(blocks).compact()
        sites = [site]*self.layers
        common = dict(workers=self.workers)
        ballistic_leads = sigma_l, sigma_r
        if lead_scattering and (elastic or optical):
            physics = dict(elastic=elastic, optical=optical, phonon_energy=phonon_energy,
                           broadening_only=broadening_only)
            sigma_l = self._lead_wire(leads[0], sites[0], energies, mu_left, physics)["left"]
            sigma_r = self._lead_wire(leads[-1], sites[0], energies, mu_right, physics)["right"]
        ballistic = SCBA(hs, self.w, *ballistic_leads, [None]*self.layers, energies,
                         mu_left, mu_right, self.kt, **common).run()
        solver = SCBA(hs, self.w, sigma_l, sigma_r, sites, energies, mu_left, mu_right, self.kt,
                      elastic=elastic, optical=optical, phonon_energy=phonon_energy,
                      broadening_only=broadening_only, interfaces=interfaces, **common)
        key = (float(energies[0]), float(energy_step), elastic, optical, phonon_energy,
               broadening_only, tuple(chosen), bool(lead_scattering), tuple(roughness))
        saved = getattr(self, "_scatter_state", None)
        if warm_start and saved is not None and saved[0] == key:
            def match(x):
                if x is None or len(x) == len(energies):
                    return x
                # Reuse only the common prefix. New energies start with zero scattering.
                restored = np.zeros((len(energies), *x.shape[1:]), dtype=x.dtype)
                n = min(len(x), len(energies))
                restored[:n] = x[:n]
                return restored

            solver.sig_r = [match(x) for x in saved[1]]
            solver.sig_l = [match(x) for x in saved[2]]
            self._scatter_state = saved = None
        solver.run(tolerance=tolerance, max_iterations=max_iterations, mixing=mixing, callback=callback)
        if warm_start:
            self._scatter_state = (key, solver.sig_r, solver.sig_l)
        correction = self.degeneracy*np.einsum(
            "lij,sji->ls", solver.rho_lesser-ballistic.rho_lesser, self.P, optimize=True).real
        currents = solver.currents()
        conduction = self.degeneracy*np.einsum("lij,sji->ls", solver.rho_lesser, self.P, optimize=True).real
        return dict(population_correction=correction, conduction_population=conduction,
                    current_integral_eV=currents["left"],
                    ballistic_current_integral_eV=ballistic.currents()["left"], currents=currents,
                    converged=solver.converged, iterations=len(solver.history),
                    roughness_iterations=solver.roughness_iterations,
                    change=solver.history[-1]["change"] if solver.history else 0.,
                    history=solver.history, energies=energies, left_spectrum=solver.iL.copy(),
                    right_spectrum=solver.iR.copy(), layer_spectrum=solver.J.copy(),
                    ballistic_spectrum=ballistic.iL.copy(), lesser_trace=solver.lesser_trace.copy())

    def _lead_wire(self, h, site, energies, mu, physics):
        """Cached :func:`equilibrium_wire` for a lead with layer Hamiltonian ``h``."""
        key = (h.tobytes(), energies.tobytes(), float(mu), tuple(sorted(physics.items())))
        cache = self.__dict__.setdefault("_lead_cache", {})
        if key not in cache:
            if len(cache) > 8:
                cache.clear()
            cache[key] = equilibrium_wire(h, self.w, site, energies, mu, self.kt, self.eta,
                                          workers=self.workers, **physics)
        return cache[key]

    @single_threaded_blas
    def scattering_neutral_mu(self, mu, lead_energy_shift, *, elastic=0., optical=0., phonon_energy=0.,
                              broadening_only=False, energy_step=None, tail=12., pad=None,
                              site_mask=None, bracket=.04, **_):
        """Chemical potential at which the uniform lead *with* scattering holds the same
        charge as the ballistic lead at ``mu`` (the doped, neutral lead).

        Scattering changes the density of states, hence the charge at fixed chemical
        potential; a contact that scatters like the wire must be re-neutralized.
        """
        from scipy.optimize import brentq
        h = self.h0+np.einsum("s,sij->ij", np.asarray(lead_energy_shift, float).ravel(), self.P)
        if energy_step is None:
            energy_step = phonon_energy/round(phonon_energy/2e-3) if optical else 2e-3
        pad = (2*phonon_energy if optical else 0.) if pad is None else pad
        lo, hi = mu-bracket-tail*self.kt-pad, mu+bracket+tail*self.kt+pad
        energies = lo+energy_step*np.arange(int(np.ceil((hi-lo)/energy_step))+1)
        if site_mask is None:
            site_mask = self.orbitals_per_site > 1
        chosen = np.where(site_mask)[0]
        site = ModeSites(np.array([self.U[self.starts[s]:self.starts[s+1]] for s in chosen]))
        physics = dict(elastic=elastic, optical=optical, phonon_energy=phonon_energy,
                       broadening_only=broadening_only)
        # charge of the ballistic lead from its bands (a grid integral is not converged at
        # the 1D band edges); only states above the bottom of the grid count
        momenta = (np.arange(600)+.5)*np.pi/600
        bands = np.array([np.linalg.eigvalsh(h+self.w*np.exp(1j*k)+self.wd*np.exp(-1j*k)) for k in momenta])
        occupied = np.where(bands > lo, fermi(bands, mu, self.kt), 0.)
        target = self.degeneracy*float(occupied.sum()/len(momenta))
        state = [None]

        def charge(m, p):
            wire = equilibrium_wire(h, self.w, site, energies, m, self.kt, self.eta,
                                    workers=self.workers, initial=state[0] if p is physics else None, **p)
            if p is physics:
                state[0] = wire["state"]
            return self.degeneracy*float(np.trace(wire["rho"]).real)
        at_mu = charge(mu, physics)
        shifted = brentq(lambda m: charge(m, physics)-target, mu-bracket, mu+bracket, xtol=2e-6)
        return float(shifted), dict(ballistic_electrons_per_cell=target,
                                    charge_change_at_fixed_mu=at_mu-target)

    # -- self-consistency -------------------------------------------------------------
    def scf(self, initial_energy_shift, poisson_map, mu_left, mu_right, *, options=None,
            scattering=None, iteration_callback=None, **quadrature):
        """Coupled reduced-model/Poisson solve with the package SCF driver."""
        from ..electrons.scf import SCFOptions, solve_coupled_scf

        def evaluate(shift):
            return self.population(mu_left, mu_right, shift, scattering=scattering, **quadrature)
        return solve_coupled_scf(np.asarray(initial_energy_shift, float).ravel(), evaluate,
                                 poisson_map, options=options or SCFOptions(),
                                 iteration_callback=iteration_callback)

    def set_offset(self, full_population, mu_left, mu_right, energy_shift, **quadrature):
        """Defect correction: make the model reproduce a full-space population at one field."""
        self.offset = None
        model = self.population(mu_left, mu_right, energy_shift, **quadrature).population
        self.offset = (np.asarray(full_population, float).ravel()-model).reshape(self.layers, self.sites)
        return float(np.abs(self.offset).max())
