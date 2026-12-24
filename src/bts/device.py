"""User-facing device: a :class:`Structure`, its doping, charge model and electrostatics.

``Device.solve(bias, solver=Solver(...))`` runs the calculation the solver describes.
Sign conventions: ``potential`` is the electrostatic potential in volts at each site;
the energy added to the rows of a site is ``-potential`` (electron basis).  The left
lead's chemical potential is fixed; the right lead sits ``bias`` below it.
"""
import hashlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.constants import Boltzmann, elementary_charge, h as planck

from .electrons.leads import Lead, solve_bulk_lead
from .electrons.scf import solve_coupled_scf
from .solver import Solver
from .structure import Gaussian, Structure


@dataclass(frozen=True)
class Electrostatics:
    """Poisson problem around the structure, described by geometry.

    ``spacing`` is the target mesh spacing and ``size`` the transverse box ``(Lx, Ly)``
    in angstrom; site positions must lie inside it (default: the same vacuum on both
    sides of the structure).  ``dielectrics`` and ``gates`` are lists of
    :class:`Dielectric` and :class:`Gate` on arbitrary regions. LeadOptions selects the
    electrostatic condition on the transport faces. Other ungated outer faces have
    zero normal field. The mesh is a regular box, so curved regions are resolved to the
    mesh spacing.
    """

    spacing: float = .37
    size: tuple | None = None
    dielectrics: tuple = ()
    gates: tuple = ()
    lead_work_function: float | None = None       # eV, of the left lead; pairs with Gate.work_function
    periodic_axes: tuple = ()                     # periodic transverse axes (0 or 1)

    def __post_init__(self):
        object.__setattr__(self, "dielectrics", tuple(self.dielectrics))
        object.__setattr__(self, "gates", tuple(self.gates))
        periodic = tuple(sorted(set(self.periodic_axes)))
        if any(axis not in (0, 1) for axis in periodic):
            raise ValueError("device periodic axes must be transverse")
        if periodic and self.size is None:
            raise ValueError("periodic electrostatics needs explicit transverse cell lengths")
        object.__setattr__(self, "periodic_axes", periodic)
        names = [gate.name for gate in self.gates]
        if len(set(names)) != len(names) or {"source", "drain"} & set(names):
            raise ValueError("gates need distinct names other than source and drain")

    def grid(self, structure):
        """Transverse node counts and spacings, and nodes per cell along transport."""
        positions = structure.positions
        if positions is None or structure.cell_length is None:
            raise ValueError("electrostatics needs site positions and the cell length")
        size = (positions[:, :2].max(0)+positions[:, :2].min(0) if self.size is None
                else np.asarray(self.size, float))
        cells = np.maximum(np.rint(size/self.spacing).astype(int), 1)
        nz = max(int(round(structure.cell_length/self.spacing)), 8)
        if self.periodic_axes:
            cells[list(self.periodic_axes)] = np.maximum(cells[list(self.periodic_axes)], 2)
        nodes = cells+1
        nodes[list(self.periodic_axes)] -= 1
        return nodes, np.array([*(size/cells), structure.cell_length/nz]), nz

    def permittivity(self, offset=0.):
        """Relative permittivity as a function of mesh coordinates (z shifted by ``offset``)."""
        if not self.dielectrics:
            return 1.

        def value(x):
            x = np.array(x[:3], float)
            x[2] += offset
            result = np.ones(x.shape[1])
            for dielectric in self.dielectrics:
                result[np.asarray(dielectric.region(x), bool)] = dielectric.permittivity
            return result
        return value

    def gate_values(self, gate):
        """Dirichlet value of each gate (V) for a gate voltage (number or ``{name: volts}``)."""
        if not self.gates:
            if gate is not None:
                raise ValueError("a gate voltage was given but the electrostatics has no gate")
            return {}
        voltages = gate if isinstance(gate, dict) else {g.name: gate or 0. for g in self.gates}
        if set(voltages)-{g.name for g in self.gates}:
            raise ValueError("unknown gate name")
        values = {}
        for g in self.gates:
            offset = 0.
            if g.work_function is not None:
                if self.lead_work_function is None:
                    raise ValueError("Gate.work_function needs Electrostatics.lead_work_function")
                offset = self.lead_work_function-g.work_function
            values[g.name] = float(voltages.get(g.name, 0.))+offset
        return values


@dataclass(frozen=True)
class Result:
    """Outcome of :meth:`Device.solve`."""

    bias: float
    potential: np.ndarray = field(repr=False)          # V per site
    population: np.ndarray | None = field(repr=False)  # electrons per site
    current: float                                     # A
    energies: np.ndarray = field(repr=False)           # eV
    transmission: np.ndarray = field(repr=False)       # ballistic, at ``potential``
    mu_left: float = 0.
    mu_right: float = 0.
    converged: bool = True
    iterations: int = 0
    seconds: float = 0.
    history: tuple = field(default=(), repr=False)
    details: dict = field(default_factory=dict, repr=False)
    gate: object = None

    @property
    def energy_shift(self):
        return -self.potential


def _digest(*arrays):
    key = hashlib.sha256()
    for array in arrays:
        key.update(np.ascontiguousarray(array).tobytes())
    return key.hexdigest()[:16]


class Device:
    def __init__(self, structure: Structure, *, doping=None, charge_model=None,
                 electrostatics: Electrostatics | None = None, temperature=300., leads=None):
        """``doping``: donors minus acceptors in electrons per site (array or function of
        the positions).  ``leads``: optional precomputed ``(left, right)`` :class:`Lead`."""
        self.structure = structure
        if callable(doping):
            doping = doping(structure.positions)
        self.doping = (np.zeros(structure.n_sites) if doping is None
                       else np.asarray(doping, float).reshape(structure.n_sites))
        self.charge_model = Gaussian(3.) if charge_model is None else charge_model
        self.electrostatics = electrostatics
        self.temperature = float(temperature)
        self.thermal_energy = Boltzmann*self.temperature/elementary_charge
        self._leads = None if leads is None else tuple(leads)
        self._lead_charge_model = None
        self._poisson = None
        self.last_poisson = None
        self._poisson_contacts = None
        self._floating = None
        self._mode = {}

    # -- small helpers ----------------------------------------------------------------
    def amperes(self, current_integral_eV):
        return self.structure.degeneracy*elementary_charge**2/planck*current_integral_eV

    def _fermi(self, energies, mu):
        return .5*(1-np.tanh((energies-mu)/(2*self.thermal_energy)))

    def _integrate(self, energies, transmission, mu_left, mu_right):
        window = transmission*(self._fermi(energies, mu_left)-self._fermi(energies, mu_right))
        return self.amperes(float(np.sum(.5*(window[1:]+window[:-1])*np.diff(energies))))

    def _cell(self, index):
        count = self.structure.sites_per_cell
        return slice(0, count) if index == 0 else slice(-count, None)

    # -- leads ------------------------------------------------------------------------
    def leads(self, solver=None):
        """Self-consistent bulk leads ``(left, right)``; solved once and kept."""
        solver = solver or Solver()
        charge_model = solver.leads.charge_model if solver.basis == "mode_space" else "full"
        if self._leads is not None:
            if self._lead_charge_model is not None and charge_model != self._lead_charge_model:
                raise ValueError("changing the reservoir charge model requires a new Device")
            if not all(lead.converged for lead in self._leads):
                raise RuntimeError("a supplied bulk lead did not converge")
            return self._leads
        structure, options, statics = self.structure, solver.leads, self.electrostatics
        if structure.neutral_population is None:
            raise ValueError("lead self-consistency needs the neutral population")
        nodes, spacing, _ = statics.grid(structure)
        widths = self.charge_model.site_widths(structure)
        population_model = None
        if solver.basis == "mode_space" and options.charge_model == "device":
            model = self._mode_device(solver)
            population_model = lambda phi, electrons: model.bulk_population(
                phi, electrons, momenta=options.momenta)
        solved = []
        for index in (0, -1):
            section = self._cell(index)
            if (solved and not statics.dielectrics
                    and np.array_equal(self.doping[section], self.doping[self._cell(0)])
                    and np.array_equal(structure.onsite[:, -1], structure.onsite[:, 0])
                    and np.array_equal(structure.coupling[:, -1], structure.coupling[:, 0])
                    and np.array_equal(widths[section], widths[self._cell(0)])
                    and np.allclose(structure.positions[section]-[0., 0.,
                                    (structure.cells-1)*structure.cell_length],
                                    structure.positions[self._cell(0)], rtol=0., atol=1e-10)):
                solved.append(solved[0])
                continue
            offset = (0 if index == 0 else structure.cells-1)*structure.cell_length
            coords = structure.positions[section].copy()
            coords[:, 2] -= offset
            lead = solve_bulk_lead(
                structure.onsite[:, index], structure.coupling[:, index], structure.channels.weights,
                structure.rows_per_site, coords, structure.neutral_population, self.doping[section],
                widths[section], nodes=nodes, spacing=spacing, cell_length=structure.cell_length,
                kt=self.thermal_energy, degeneracy=structure.degeneracy, momenta=options.momenta,
                mixing=options.mixing, tolerance=options.tolerance,
                max_iterations=options.max_iterations, permittivity=statics.permittivity(offset),
                workers=min(solver.workers, 32), population_model=population_model,
                periodic_axes=statics.periodic_axes)
            if not lead.converged:
                raise RuntimeError("a bulk lead did not converge")
            solved.append(lead)
        self._leads = tuple(solved)
        self._lead_charge_model = charge_model
        return self._leads

    # -- Poisson ----------------------------------------------------------------------
    def _lead_response(self, lead, index):
        """Electrons per eV that the lead cell gains when its bands move down rigidly."""
        structure, kt = self.structure, self.thermal_energy
        shift = np.repeat(-lead.potential, structure.rows_per_site)
        total = 0.
        for channel, weight in enumerate(structure.channels.weights):
            h = structure.onsite[channel, index]+np.diag(shift)
            w = structure.coupling[channel, index]
            for k in (np.arange(48)+.5)*np.pi/48:
                x = (np.linalg.eigvalsh(h+w*np.exp(1j*k)+w.conj().T*np.exp(-1j*k))-lead.mu)/kt
                total += weight*np.sum(.25/np.cosh(np.clip(.5*x, -40, 40))**2)/kt/48
        return structure.degeneracy*total

    def _poisson_map(self, left, right, span, boundary_potential, gate=None, floating=None, *, neumann=False,
                     bulk_reservoir=False):
        """Map population to site energy shift with reservoir charge spill-in.

        Neumann faces have zero normal displacement. Each end site's charge
        continues periodically across its face as the potential updates.

        ``floating`` (a dictionary that receives the evaluated ``shift``) lets each lead
        move rigidly: the faces follow the end cells, and each end cell is moved by its
        charge error divided by the lead response until it holds the bulk lead charge.
        """
        structure = self.structure
        count, cells = structure.sites_per_cell, structure.cells
        contact_model = "neumann" if neumann else ("floating" if floating is not None else "fixed")
        if bulk_reservoir:
            contact_model = "reservoir"
        if contact_model != self._poisson_contacts:
            self._poisson = self._screening_columns = None
            self._poisson_contacts = contact_model
        if self._poisson is None:
            from .electrostatics.poisson import DirichletBoundary, FEMPoisson

            nz, spacing = left.potential_grid.shape[2], left.spacing
            period = nz*spacing[2]
            shape = (*left.potential_grid.shape[:2], cells*nz+1)
            widths = self.charge_model.site_widths(structure)
            statics = self.electrostatics
            gates = [DirichletBoundary(g.name, g.region, 0., interior=True) for g in statics.gates]
            if neumann and not gates:
                raise ValueError("Neumann contacts require a Dirichlet gate for this Poisson iteration")
            backend = FEMPoisson(shape, spacing, structure.positions, widths=widths, periodic_axes=statics.periodic_axes,
                                 lam_TF=0, readback="point", epsilon_r=statics.permittivity(),
                                 boundaries=gates, contact_axis=None if neumann else 2)

            def face(lead, z):
                t = (z/spacing[2]) % nz
                i = int(np.floor(t))
                grid = lead.potential_grid
                return (1-(t-i))*grid[:, :, i]+(t-i)*grid[:, :, (i+1) % nz]
            if not neumann:
                backend.set_contact_profiles(face(left, 0), face(right, (shape[2]-1)*spacing[2]))
            neutral = np.tile(structure.neutral_population, cells)
            sources = [lead.population-structure.neutral_population-self.doping[self._cell(i)]
                       for lead, i in ((left, 0), (right, -1))]
            repeats = int(np.ceil(4.5*widths.max()/period))+1
            ghost_coords, ghost_sources, ghost_widths = [], [], []
            for source, index, sign in ((sources[0], 0, -1), (sources[1], -1, 1)):
                for j in range(1, repeats+1):
                    coords = structure.positions[self._cell(index)].copy()
                    coords[:, 2] += sign*j*period
                    ghost_coords.append(coords)
                    ghost_sources.append(source)
                    ghost_widths.append(widths[self._cell(index)])
            ends = np.arange(structure.n_sites)
            repeat_sites = (np.r_[np.tile(ends[:count], repeats), np.tile(ends[-count:], repeats)]
                            if neumann and not bulk_reservoir else None)
            backend.extend_contact_charge(np.concatenate(ghost_coords), np.concatenate(ghost_sources),
                                          repeats*nz, np.concatenate(ghost_widths), repeat_sites=repeat_sites)
            self._poisson = (backend, neutral, sources)
        backend, neutral, sources = self._poisson
        gate_values = self.electrostatics.gate_values(gate)

        if floating is not None and "response" not in floating:
            floating["response"] = (self._lead_response(left, 0), self._lead_response(right, -1))
            floating["target"] = (left.population.sum(), right.population.sum())

        def poisson(state):
            source = state.population-neutral-self.doping
            if neumann:
                self.last_poisson = backend.solve_unpreconditioned(source, boundary_values=gate_values)
                return -self.last_poisson.phi_atom
            source[:count], source[-count:] = sources
            if floating is None:
                solved = backend.solve_unpreconditioned(source, span, boundary_values=gate_values)
                self.last_poisson = solved
                phi = solved.phi_atom.copy()
                phi[:count], phi[-count:] = boundary_potential[:count], boundary_potential[-count:]
                return -phi
            # rigid potential offsets of the two leads, read from the end cells
            ends = slice(None, count), slice(-count, None)
            offset = [float(np.mean(-floating["shift"][end]-boundary_potential[end])) for end in ends]
            solved = backend.solve_unpreconditioned(
                source, span+offset[1]-offset[0],
                boundary_values={name: value-offset[0] for name, value in gate_values.items()})
            self.last_poisson = solved
            phi = solved.phi_atom+offset[0]
            floating["offset"] = tuple(offset)
            floating["charge_error"] = tuple(
                float(state.population[end].sum()-target) for end, target in zip(ends, floating["target"]))
            for end, shift, error, response in zip(ends, offset, floating["charge_error"],
                                                   floating["response"]):
                # too many electrons: raise the lead's bands (lower its potential)
                phi[end] = boundary_potential[end]+shift-error/response
            return -phi
        return poisson

    def _conduction_weights(self):
        """Share of each site of a cell in the conduction states within 0.1 eV of the edge."""
        if getattr(self, "_site_weights", None) is None:
            structure, kt = self.structure, self.thermal_energy
            starts = np.concatenate([[0], np.cumsum(structure.rows_per_site)])
            edge = self._conduction_edge()
            weights = np.zeros(structure.sites_per_cell)
            for channel, channel_weight in enumerate(structure.channels.weights):
                h, w = structure.cell(channel)
                for k in np.linspace(0, np.pi, 33):
                    energy, vectors = np.linalg.eigh(h+w*np.exp(1j*k)+w.conj().T*np.exp(-1j*k))
                    near = (energy >= edge-1e-6) & (energy < edge+.1)
                    if near.any():
                        density = (np.abs(vectors[:, near])**2*np.exp(-(energy[near]-edge)/kt)).sum(1)
                        weights += channel_weight*np.add.reduceat(density, starts[:-1])
            self._site_weights = weights/weights.sum()
        return self._site_weights

    def _screening(self, poisson, population):
        """Columns ``k_c``: change of the Poisson potential (site energy shifts) when one
        electron, spread over cell ``c`` like the conduction states, is added."""
        structure = self.structure
        count, cells = structure.sites_per_cell, structure.cells
        weights = self._conduction_weights()
        cached = getattr(self, "_screening_columns", None)
        if cached is None or cached.shape != (structure.n_sites, cells):
            class State:
                def __init__(self, population):
                    self.population = population
            kept = dict(self._floating) if self._floating is not None else None   # trial solves overwrite it
            base = poisson(State(population))
            columns = np.zeros((structure.n_sites, cells))
            for cell in (range(cells) if self._poisson_contacts in ("neumann", "reservoir") else range(1, cells-1)):
                trial = population.copy()
                trial[cell*count:(cell+1)*count] += weights
                columns[:, cell] = poisson(State(trial))-base
            if kept is not None:
                self._floating.update(kept)
            self._screening_columns = columns
        return self._screening_columns

    def _lead_bands(self, lead):
        """Bloch energies of the self-consistent left lead, ``(channel weights, energies)``."""
        if getattr(self, "_lead_band_table", None) is None:
            structure = self.structure
            shift = np.repeat(-lead.potential, structure.rows_per_site)
            energies = []
            for channel in range(len(structure.channels.weights)):
                h = structure.onsite[channel, 0]+np.diag(shift)
                w = structure.coupling[channel, 0]
                energies.append([np.linalg.eigvalsh(h+w*np.exp(1j*k)+w.conj().T*np.exp(-1j*k))
                                 for k in (np.arange(64)+.5)*np.pi/64])
            self._lead_band_table = (structure.channels.weights, np.array(energies))
        return self._lead_band_table

    def _preconditioner(self, solver, model, poisson, mu_left, mu_right):
        if solver.newton:
            return self._newton_preconditioner(poisson, mu_left, mu_right)
        if not solver.nonlinear_screen:
            return None

        from .electrons.screening import NonlinearPredictor

        backend, neutral, _ = self._poisson
        stiffness, p, deposit = backend.screening_matrices()
        if self._poisson_contacts in ("fixed", "floating"):
            # The existing contact update owns the two end cells.
            free = np.ones(len(neutral))
            free[self._cell(0)] = free[self._cell(-1)] = 0.
            p = p.multiply(free[:, None]).tocsr()
            deposit = deposit.multiply(free).tocsr()
            deposit.eliminate_zeros()
            p.eliminate_zeros()
        deep = getattr(model, "deep", None)
        ends = solver.contour.get("reservoir_shifts")
        occupied = None if deep is None else deep.projected_screening(deposit, fixed_reservoirs=ends is not None)
        predictor = NonlinearPredictor(stiffness, p, self.thermal_energy, deposition=deposit, occupied=occupied)
        offset = getattr(model, "offset", None)
        reference = neutral if offset is None else neutral + offset.ravel()

        def direction(shift, residual, obs):
            mobile = obs.population - reference
            if deep is not None:
                mobile -= deep.apply(shift.reshape(self.structure.cells, -1), ends).ravel()
            return predictor.step(residual, mobile)
        return direction

    def _newton_preconditioner(self, poisson, mu_left, mu_right):
        """Newton step for the Poisson fixed point with a local model of the carrier response.

        Each cell is treated as a piece of the bulk left lead shifted rigidly by its
        (conduction-weighted) average energy shift ``v_c``; its states moving to the right
        are filled at ``mu_left`` and those moving to the left at ``mu_right``, so
        ``dn_c/dv_c = -D_c`` with ``D_c = g(mu_left - v_c)/2 + g(mu_right - v_c)/2`` and
        ``g`` the thermally broadened density of states of the lead (electrons per eV), and
        at least ``|n_c|/kT`` for the ``n_c`` carriers the cell holds.
        This is the quasi-Fermi-level predictor of nonlinear-Poisson solvers (Trellakis et
        al., J. Appl. Phys. 81, 7880 (1997)) in its ballistic form.  The step solves
        ``(I + K D W^T) step = residual`` exactly (Woodbury identity), with ``K`` the
        potential of one conduction electron per cell, computed once. Neumann contact
        cells participate in this screening update. Fixed and rigid-offset leads
        handle their end-cell response through the boundary model.
        """
        structure, kt = self.structure, self.thermal_energy
        count, cells = structure.sites_per_cell, structure.cells
        weights = self._conduction_weights()
        left = self._leads[0]
        channel_weights, bands = self._lead_bands(left)
        reference = -left.potential@weights                           # lead cell average shift
        neutral = np.tile(structure.neutral_population, cells)

        def density_of_states(mu):
            x = np.clip((bands[None]-mu[:, None, None, None])/(2*kt), -40, 40)
            per_channel = (.25/np.cosh(x)**2/kt).sum((-1, -2))/bands.shape[1]
            return structure.degeneracy*per_channel@channel_weights

        def precondition(potential, residual, observables):
            population = np.asarray(observables.population, float)
            columns = self._screening(poisson, population)
            average = potential.reshape(cells, count)@weights-reference
            d = .5*(density_of_states(mu_left-average)+density_of_states(mu_right-average))
            # where the local picture fails (short cells, tunnelling) the carriers present
            # still respond at least like a nondegenerate gas: |n_c| / kT
            d = np.maximum(d, np.abs((population-neutral).reshape(cells, count).sum(1))/kt)
            if self._poisson_contacts not in ("neumann", "reservoir"):
                d[0] = d[-1] = 0.
            small = np.eye(cells)+np.einsum("csk,s->ck", columns.reshape(cells, count, -1), weights)*d[None, :]
            return residual-columns@(d*np.linalg.solve(small, residual.reshape(cells, count)@weights))
        return precondition

    @property
    def poisson_backend(self):
        """The finite-element Poisson solver, once a solve has built it."""
        return None if self._poisson is None else self._poisson[0]

    # -- quantum models ---------------------------------------------------------------
    def _neutral_mu(self):
        structure = self.structure
        if structure.neutral_mu is not None:
            return structure.neutral_mu
        return float(np.mean(structure.band_edges()))

    def _mode_device(self, solver, *, tunnelling=False):
        """Window (charge) or tunnelling (transmission) mode-space model."""
        if solver.basis == "full":
            return self._identity_device(solver)
        options = solver.mode_space
        if options.tunnelling is False or options.carriers != "both":
            tunnelling = False
        key = (tunnelling, options.margin, options.carriers, options.gap_depth, solver.workers, solver.eta)
        if key in self._mode:
            return self._mode[key]
        from .modespace import (ResponseKernel, WindowBasis, WindowModeDevice, build_tunnelling_basis,
                                build_window_basis, deep_response, static_response)

        structure, options = self.structure, solver.mode_space
        h, w = self._real_cell()
        cache = None if options.cache is None else Path(options.cache)
        edges = structure.band_edges()
        low, high, tag = options.energy_window(*edges)
        tag = f"{_digest(h, w)}_{tag}"

        def cached(name, build, pack, unpack):
            path = None if cache is None else cache/f"{name}_{tag}.npz"
            if path is not None and path.exists():
                with np.load(path, allow_pickle=True) as saved:
                    return unpack(saved)
            value = build()
            if path is not None:
                cache.mkdir(parents=True, exist_ok=True)
                np.savez(path, **pack(value))
            return value
        pack_basis = lambda b: dict(U=b.U, window=b.window, band_error=b.band_error,
                                    history=np.array(b.history, dtype=object))
        unpack_basis = lambda s: WindowBasis(s["U"], tuple(s["window"]), float(s["band_error"]), 0,
                                             tuple(s["history"]))
        window = options.window or cached(
            "window", lambda: build_window_basis(h, w, (low, high)),
            pack_basis, unpack_basis)
        mu, kt = self._neutral_mu(), self.thermal_energy
        if tunnelling:
            basis = options.tunnelling or cached(
                "tunnelling", lambda: build_tunnelling_basis(h, w, window, edges, max_added=300,
                                                             workers=solver.workers),
                pack_basis, unpack_basis)
            kernel = None
        else:
            basis = window

            def response():
                nk = options.response_points
                path = None if cache is None else cache/f"chi_{_digest(h, w)}_nk{nk}.npy"
                if path is not None and path.exists():
                    full = np.load(path)
                else:
                    full = static_response(h, w, structure.rows_per_site, nk, mu=mu, thermal_energy=kt)
                    if path is not None:
                        cache.mkdir(parents=True, exist_ok=True)
                        np.save(path, full)
                return deep_response(h, w, structure.rows_per_site, basis.U, mu=mu, thermal_energy=kt,
                                     nk=nk, cutoff=options.response_cutoff, full_chi_q=full)[0]
            kernel = options.response or cached(
                "response", response, lambda k: dict(cells=np.array(k.cells), kernel=k.kernel),
                lambda s: ResponseKernel(tuple(s["cells"]), s["kernel"]))
        device = WindowModeDevice(h, w, basis.U, structure.rows_per_site, structure.cells,
                                  neutral_population=structure.neutral_population, neutral_mu=mu,
                                  thermal_energy=kt, deep_response=kernel, eta=solver.eta,
                                  degeneracy=structure.degeneracy, workers=solver.workers)
        device.basis = basis
        device.conduction_edge = edges[1]           # of the full bands (projected ones can hold spurious states below the window)
        self._mode[key] = device
        return device

    def _real_cell(self):
        structure = self.structure
        if structure.onsite.shape[0] != 1 or not structure.is_uniform():
            raise NotImplementedError("this needs a uniform wire with a single channel")
        h, w = structure.cell()
        if np.abs(h.imag).max() > 1e-12 or np.abs(w.imag).max() > 1e-12:
            raise NotImplementedError("this needs a real Hamiltonian")
        if structure.neutral_population is None:
            raise ValueError("this needs the neutral population")
        return h.real.copy(), w.real.copy()

    def _identity_device(self, solver):
        """The mode-space model with the identity as its basis: the full-basis reference
        for scattering (uniform real wires)."""
        key = ("identity", solver.workers, solver.eta)
        if key not in self._mode:
            from .modespace import WindowModeDevice

            structure = self.structure
            h, w = self._real_cell()
            self._mode[key] = WindowModeDevice(
                h, w, np.eye(len(h)), structure.rows_per_site, structure.cells,
                neutral_population=structure.neutral_population, neutral_mu=self._neutral_mu(),
                thermal_energy=self.thermal_energy, eta=solver.eta, degeneracy=structure.degeneracy,
                workers=solver.workers)
        return self._mode[key]

    def _full_device(self, solver):
        key = ("full", solver.workers, solver.eta)
        if key not in self._mode:
            from .electrons.full import FullDevice

            self._mode[key] = FullDevice(self.structure, thermal_energy=self.thermal_energy,
                                         eta=solver.eta, workers=solver.workers)
        return self._mode[key]

    # -- observables at a fixed potential ---------------------------------------------
    def bands(self, points=65):
        """Lead bands: ``(k * cell_length, energies)``."""
        return self.structure.bands(points)

    def transmission(self, energies, potential=None, solver=None, *, bias=None):
        """Ballistic transmission per spin. A Result supplies both the site field and bias."""
        solver = solver or Solver()
        if isinstance(potential, Result):
            if bias is not None and bias != potential.bias:
                raise ValueError("the supplied bias disagrees with the result")
            bias, potential = potential.bias, potential.potential
        energies = np.asarray(energies, float)
        shift = np.zeros(self.structure.n_sites) if potential is None else -np.asarray(potential, float).ravel()
        electrodes = None
        if solver.leads.potential == "reservoir":
            if self._leads is None and self.electrostatics is None:
                raise ValueError("reservoir transmission needs converged bulk leads or electrostatics")
            left, right = self.leads(solver)
            electrodes = (-left.potential, -right.potential - (right.mu-left.mu + (bias or 0.)))
        model = self._mode_device(solver, tunnelling=True) if solver.basis == "mode_space" else self._full_device(solver)
        return model.transmission(energies, shift, reservoir_shifts=electrodes)

    def _window(self, mu_left, mu_right, solver, shift=None):
        """Energies for the current integral: from 12 kT below the lower chemical potential
        to 12 kT above the higher one or above the top of the conduction-band barrier
        (the lead conduction edge plus the largest cell-averaged energy shift), whichever is
        higher, with a step of at most ``solver.energy_step``."""
        kt = self.thermal_energy
        low, high = min(mu_left, mu_right)-12*kt, max(mu_left, mu_right)+12*kt
        if shift is not None and self.structure.neutral_population is not None:
            top = self._conduction_edge()+float(np.max(np.reshape(shift, (self.structure.cells, -1)).mean(1)))
            high = max(high, top+12*kt)
        points = max(solver.transmission_points, int(np.ceil((high-low)/solver.energy_step))+1)
        return np.linspace(low, high, points)

    def _conduction_edge(self):
        if not hasattr(self, "_edges"):
            self._edges = self.structure.band_edges()
        return self._edges[1]

    # -- solve ------------------------------------------------------------------------
    def _response_evaluator(self, model, solver, mu_left, mu_right):
        if solver.predictor_order is None or solver.scf.mixing.method != "krylov" or mu_left == mu_right:
            return None
        options = dict(solver.contour, predictor_order=solver.predictor_order)
        options.pop("window_tolerance")
        return self._evaluator(lambda field: model.population(mu_left, mu_right, field, **options))

    def _reservoir_ramp(self, bias, gate, solver, previous, callback):
        """Continue from an accepted field, halving the voltage increment after a failed SCF."""
        started = perf_counter()
        inner = replace(solver, bias_step=None)
        if previous is None:
            previous = self.solve(0., gate=gate, solver=inner, callback=callback)
            if not previous.converged:
                raise RuntimeError("reservoir bias continuation failed at equilibrium")
        step = solver.bias_step
        older = None
        attempts = []
        while previous.bias != bias:
            delta = bias-previous.bias
            target = bias if abs(delta) <= step else previous.bias+np.copysign(step, delta)
            trial = self.solve(target, gate=gate, solver=inner, initial=self._continued(previous, target, older),
                               callback=callback)
            attempts.append(dict(bias_V=target, converged=trial.converged))
            if trial.converged:
                older, previous = previous, trial
                step = min(2*step, solver.bias_step)
            else:
                step = .5*abs(target-previous.bias)
                if step < solver.bias_step/32:
                    if target == bias:
                        previous = trial
                        break
                    raise RuntimeError(f"reservoir bias continuation stalled at {target:g} V; "
                                       f"last accepted bias {previous.bias:g} V")
        return replace(previous, seconds=perf_counter()-started,
                       details=dict(previous.details, bias_continuation=attempts))

    def solve(self, bias=0., *, gate=None, solver=None, initial=None, potential=None,
              fermi_level=None, callback=None):
        """Solve at ``bias`` volts, with ``gate`` volts on the gates (a number, or a
        dictionary by gate name).

        With electrostatics this is the self-consistent NEGF-Poisson solution between
        self-consistent bulk leads; ``initial`` (a :class:`Result` or a site potential)
        replaces the linear starting guess.  Without electrostatics the calculation runs
        at the fixed site ``potential`` (default zero) with the left chemical potential
        ``fermi_level``.
        """
        solver = solver or Solver()
        started = perf_counter()
        if not np.isfinite(bias):
            raise ValueError("bias must be finite")
        if solver.scattering is not None and (solver.leads.potential == "reservoir" or solver.scf.mixing.method == "krylov"):
            raise ValueError("independent reservoirs and Newton–Krylov currently support ballistic transport")
        if self.electrostatics is None:
            return self._solve_fixed(bias, solver, potential, fermi_level, started)
        structure = self.structure
        if (solver.leads.potential == "reservoir" and solver.bias_step and bias != 0
                and (initial is None or isinstance(initial, Result) and initial.converged and initial.bias != bias)):
            return self._reservoir_ramp(bias, gate, solver, initial, callback)
        if initial is None and solver.bias_step and abs(bias) > solver.bias_step*(1+1e-9):
            # a cold start at a large bias can settle on a second, starved-source solution
            # of the ballistic problem: walk up from a small bias instead
            steps = int(np.ceil(abs(bias)/solver.bias_step-1e-9))
            older = None
            for step in range(1, steps):
                previous = self.solve(bias*step/steps, gate=gate, solver=solver,
                                      initial=initial, callback=callback)
                if not previous.converged:
                    raise RuntimeError(f"bias ramp did not converge at {previous.bias:g} V; "
                                       "solve that point before continuing")
                initial = self._continued(previous, bias*(step+1)/steps, older)
                older = previous
        left, right = self.leads(solver)
        span = right.mu-left.mu+bias
        mu_left, mu_right = left.mu, left.mu-bias
        if solver.leads.potential == "reservoir" and "reference" not in solver.contour:
            end_doping = [self.doping[self._cell(i)].sum() for i in (0, -1)]
            drain_reference = (bias > 0 and min(end_doping) > 0) or (bias < 0 and max(end_doping) < 0)
            solver = replace(solver, contour=dict(solver.contour, reference="right" if drain_reference else "left"))
        predictor = None
        if solver.predictor_order is not None and bias != 0:
            coarse = dict(solver.contour, predictor_order=solver.predictor_order)
            coarse.pop("window_tolerance")
            warm_solver = replace(solver, predictor_order=None, contour=coarse, verify_charge=False, bias_step=None)
            def record_predictor(state):
                record = dict(state.history[-1], charge_stage="predictor")
                callback(replace(state, history=(*state.history[:-1], record)))
            warm = self.solve(bias, gate=gate, solver=warm_solver, initial=initial,
                              callback=record_predictor if callback is not None else None)
            predictor = dict(iterations=warm.iterations, residual_V=warm.history[-1]["poisson_residual"],
                             seconds=warm.seconds, order=solver.predictor_order)
            initial = warm.potential
        fraction = np.linspace(0., 1., structure.cells)[:, None]
        ramp = ((1-fraction)*left.potential+fraction*(right.potential+span)).ravel()
        floating = {} if solver.leads.potential == "floating" else None
        bulk_reservoir = solver.leads.potential == "reservoir"
        neumann = solver.leads.potential in ("neumann", "reservoir")
        if bulk_reservoir:
            solver = replace(solver, contour=dict(solver.contour, reservoir_shifts=(-left.potential, -right.potential-span)))
        poisson = self._poisson_map(left, right, span, ramp, gate, floating, neumann=neumann,
                                    bulk_reservoir=bulk_reservoir)
        start = -ramp
        if initial is not None:
            start = -np.asarray(getattr(initial, "potential", initial), float).ravel().copy()
        if initial is not None and not neumann:
            count = structure.sites_per_cell
            for end in (slice(None, count), slice(-count, None)):
                offset = np.mean(start[end]+ramp[end]) if floating is not None else 0.
                start[end] = -ramp[end]+offset
        self._floating = floating
        if solver.basis == "mode_space" or solver.scattering is not None:
            result = self._solve_reduced(bias, solver, start, poisson, mu_left, mu_right, callback, started)
        else:
            model = self._full_device(solver)
            state = solve_coupled_scf(
                start, self._evaluator(lambda shift: model.population(mu_left, mu_right, shift,
                                                                      **solver.contour)),
                poisson, options=solver.scf, iteration_callback=callback,
                response_evaluate=self._response_evaluator(model, solver, mu_left, mu_right),
                preconditioner=self._preconditioner(solver, model, poisson, mu_left, mu_right))
            shift = state.evaluated_potential
            energies = self._window(mu_left, mu_right, solver, shift)
            transmission = model.transmission(energies, shift, reservoir_shifts=solver.contour.get("reservoir_shifts"))
            integration = state.observables.integration
            current = (self.amperes(state.observables.current_integral_eV) if integration is not None
                       else self._integrate(energies, transmission, mu_left, mu_right))
            result = Result(bias, -shift, state.observables.population,
                            current, energies,
                            transmission, mu_left, mu_right, bool(state.converged), len(state.history),
                            perf_counter()-started, state.history,
                            dict(charge_integration=integration))
        if floating is not None:
            result.details.update(lead_offsets_V=floating.get("offset"),
                                  lead_charge_errors=floating.get("charge_error"))
        if neumann:
            ends = [self._cell(0), self._cell(-1)]
            result.details["neumann_contacts"] = dict(
                mean_end_potential_V=[float(result.potential[end].mean()) for end in ends],
                excess_electrons_vs_bulk=[float((result.population[end]-lead.population).sum())
                                          for end, lead in zip(ends, (left, right))])
            if bulk_reservoir:
                steps = [result.potential[end]-bulk for end, bulk in zip(ends, (left.potential, right.potential+span))]
                result.details["neumann_contacts"].update(
                    mean_device_minus_electrode_V=[float(v.mean()) for v in steps],
                    max_abs_device_minus_electrode_V=[float(np.abs(v).max()) for v in steps])
        if solver.verify_charge and solver.scattering is None and result.converged:
            result = self._verify_charge_reference(result, solver, poisson)
        if predictor is not None:
            result.details["charge_predictor"] = predictor
        return replace(result, gate=gate, seconds=perf_counter()-started)

    def _verify_charge_reference(self, result, solver, poisson):
        """Reject a ballistic fixed point that depends on the reservoir reference."""
        model = self._mode_device(solver) if solver.basis == "mode_space" else self._full_device(solver)
        options = dict(solver.contour)
        options["reference"] = "right" if options.get("reference", "left") == "left" else "left"
        other = model.population(result.mu_left, result.mu_right, -result.potential, **options)
        primary_field = self.last_poisson
        try:
            residual = float(np.max(abs(poisson(other)+result.potential)))
        finally:
            self.last_poisson = primary_field
        conv = solver.scf.convergence
        tolerance = min(conv.potential_tolerance, conv.poisson_tolerance
                        if conv.poisson_tolerance is not None else conv.potential_tolerance)
        report = dict(reference=options["reference"], eta_eV=solver.eta,
                      population_difference=float(np.max(abs(other.population-result.population))),
                      poisson_residual_V=residual, tolerance_V=tolerance, passed=residual < tolerance)
        return replace(result, converged=result.converged and report["passed"],
                       details=dict(result.details, charge_reference=report))

    def _evaluator(self, evaluate):
        """``evaluate`` that also records the evaluated shift for floating leads."""
        def wrapped(shift):
            if self._floating is not None:
                self._floating["shift"] = shift.copy()
            return evaluate(shift)
        return wrapped

    def _solve_fixed(self, bias, solver, potential, fermi_level, started):
        structure = self.structure
        if solver.leads.potential == "reservoir":
            if self._leads is None:
                raise ValueError("a fixed-potential reservoir solve needs precomputed bulk leads")
            left, _ = self.leads(solver)
            if fermi_level is not None and not np.isclose(left.mu, fermi_level, atol=1e-12, rtol=0):
                raise ValueError("the Fermi level must match the supplied source reservoir")
            fermi_level = left.mu
        mu_left = float(self._neutral_mu() if fermi_level is None else fermi_level)
        mu_right = mu_left-bias
        phi = np.zeros(structure.n_sites) if potential is None else np.asarray(potential, float).ravel()
        energies = self._window(mu_left, mu_right, solver, -phi)
        transmission = self.transmission(energies, phi, solver, bias=bias)
        current, details = self._integrate(energies, transmission, mu_left, mu_right), {}
        if solver.scattering is not None:
            model = self._mode_device(solver, tunnelling=True)
            scattered = model.scatter(mu_left, mu_right, -phi, **solver.scattering.physics(),
                                      tolerance=solver.scattering.tolerance, max_iterations=120)
            details = dict(ballistic_current=current, scattering=scattered)
            current = model.amperes(scattered["current_integral_eV"])
        return Result(bias, phi, None, current, energies, transmission, mu_left, mu_right,
                      converged=solver.scattering is None or bool(scattered["converged"]),
                      seconds=perf_counter()-started, details=details)

    def _solve_reduced(self, bias, solver, start, poisson, mu_left, mu_right, callback, started):
        model = self._mode_device(solver)
        transport = self._mode_device(solver, tunnelling=True)
        phonons = solver.scattering
        details, scattering = {}, None
        lead_mu_left, lead_mu_right = mu_left, mu_right
        shape = (self.structure.cells, -1)
        if phonons is not None:
            physics = phonons.physics()
            reservoirs = solver.contour.get("reservoir_shifts")
            lead_shifts = start.reshape(shape) if reservoirs is None else np.asarray(reservoirs)
            if reservoirs is not None:
                physics["reservoir_shifts"] = reservoirs
            carrier_energy = self._neutral_mu() if phonons.carrier_energy is None else phonons.carrier_energy
            # A finite-window lesser-density difference applies to either carrier sign.
            has_phonons = bool(phonons.elastic or phonons.optical)
            has_roughness = any(face.rms and np.any(face.sensitivity) for face in phonons.roughness)
            gap = carrier_energy if has_phonons and not has_roughness else None
            feedback = dict(physics, warm_start=True, gap_energy=gap)
            scattering = dict(feedback, max_iterations=phonons.iterations_per_scf, tolerance=phonons.tolerance)
            model._scatter_state = None
            # a scattering lead holds its doping charge at a slightly different Fermi level
            if has_phonons:
                lead_mu_left, lead = model.scattering_neutral_mu(mu_left, lead_shifts[0], **physics)
                lead_mu_right = lead_mu_left-bias
                if not np.allclose(lead_shifts[-1]+bias, lead_shifts[0], rtol=0, atol=1e-9):
                    lead_mu_right = model.scattering_neutral_mu(mu_right, lead_shifts[-1], **physics)[0]
                details.update(lead_fermi_shift=lead_mu_left-mu_left, lead=lead)
            model.scatter(lead_mu_left, lead_mu_right, start, **physics, warm_start=True,
                          tolerance=1e-4, max_iterations=80)
        state = solve_coupled_scf(
            start, self._evaluator(lambda shift: model.population(
                lead_mu_left, lead_mu_right, shift, scattering=scattering, **solver.contour)),
            poisson, options=solver.scf, iteration_callback=callback,
            response_evaluate=self._response_evaluator(model, solver, lead_mu_left, lead_mu_right),
            preconditioner=self._preconditioner(solver, model, poisson, lead_mu_left, lead_mu_right))
        shift = state.evaluated_potential.copy()
        energies = self._window(mu_left, mu_right, solver, shift)
        lead_options = {k: solver.contour[k] for k in ("reservoir_shifts",) if k in solver.contour}
        transmission = transport.transmission(energies, shift, **lead_options)
        current = self._integrate(energies, transmission, mu_left, mu_right)
        integration = getattr(state.observables, "integration", None)
        if transport is model and integration is not None:
            current = self.amperes(state.observables.current_integral_eV)
        details.update(
            charge_integration=integration,
            ballistic_current=current,
            ballistic_current_window_basis=current if transport is model else self._integrate(
                energies, model.transmission(energies, shift, **lead_options), mu_left, mu_right),
            ranks=(model.modes, transport.modes))
        if solver.basis == "mode_space":
            low, high = model.basis.window
            details["band_window"] = dict(
                zero_field_eV=[float(low), float(high)],
                upper_headroom_kT=float((high+shift.min()-max(mu_left, mu_right))/self.thermal_energy),
                lower_headroom_kT=float((min(mu_left, mu_right)-low-shift.max())/self.thermal_energy))
        population, converged = state.observables.population, bool(state.converged)
        if phonons is not None:
            audited = self._evaluator(lambda v: model.population(
                lead_mu_left, lead_mu_right, v, scattering=dict(
                    feedback, tolerance=phonons.tolerance, max_iterations=120), **solver.contour))(shift)
            population, final = audited.population, audited.scattering
            residual = float(np.max(np.abs(poisson(audited)-shift)))
            conv = solver.scf.convergence
            tolerance = min(conv.potential_tolerance, conv.poisson_tolerance
                            if conv.poisson_tolerance is not None else conv.potential_tolerance)
            fine = final if transport is model else transport.scatter(
                lead_mu_left, lead_mu_right, shift, **physics,
                tolerance=phonons.tolerance, max_iterations=120)
            converged = (converged and bool(final["converged"]) and bool(fine["converged"])
                         and residual < tolerance)
            current = transport.amperes(fine["current_integral_eV"])
            details.update(
                audited_poisson_residual_V=residual,
                scattered_current_window_basis=model.amperes(final["current_integral_eV"]),
                ballistic_current_same_potential=transport.amperes(fine["ballistic_current_integral_eV"]),
                conduction_population=fine["conduction_population"],
                spectral_current=dict(energies=fine["energies"], layers=fine["layer_spectrum"],
                                      left=fine["left_spectrum"], right=fine["right_spectrum"],
                                      ballistic=fine["ballistic_spectrum"]),
                scba=dict(window=dict(iterations=final["iterations"], change=final["change"],
                                      roughness_iterations=final.get("roughness_iterations", 0),
                                      converged=final["converged"]),
                          tunnelling=dict(iterations=fine["iterations"], change=fine["change"],
                                          roughness_iterations=fine.get("roughness_iterations", 0),
                                          converged=fine["converged"],
                                          currents=fine["currents"])))
        return Result(bias, -shift, population, current, energies, transmission,
                      lead_mu_left, lead_mu_right, converged, len(state.history),
                      perf_counter()-started, state.history, details)

    def _continued(self, previous, bias, older=None):
        """Interpolate accepted fields or extrapolate at most one prior voltage step."""
        fraction = np.repeat(np.linspace(0., 1., self.structure.cells), self.structure.sites_per_cell)
        guess = previous.potential + fraction * (bias - previous.bias)
        if older is not None and previous.bias != older.bias:
            step = (bias - previous.bias) / (previous.bias - older.bias)
            if -1 <= step <= 1 + 1e-12:
                # Keep the two contact cells in the known terminal gauge.
                inside = (fraction > 0) & (fraction < 1)
                guess[inside] = (previous.potential[inside]
                                 + step * (previous.potential[inside] - older.potential[inside]))
        return guess

    def sweep(self, biases, *, gate=None, solver=None, callback=None):
        """Reuse the last two converged solutions at a fixed gate voltage."""
        results, previous, older = [], None, None
        for bias in biases:
            initial = None
            if previous is not None and self.electrostatics is not None:
                initial = (previous if solver is not None and solver.leads.potential == "reservoir" and solver.bias_step
                           else self._continued(previous, bias, older))
            result = self.solve(bias, gate=gate, solver=solver, initial=initial, callback=callback)
            results.append(result)
            if result.converged:
                older, previous = previous, result
        return results
