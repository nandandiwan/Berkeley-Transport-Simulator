"""Self-consistent Born electron-phonon scattering on a block-tridiagonal chain.

Local (site-block) deformation-potential scattering.  With ``g_s = B_s G B_s^+``
the Green function on scattering site ``s`` (an atom's orbitals),

    Sigma^<(E) = sum_s B_s^+ [ K_el g_s^<(E)
                 + K_op ((N+1) g_s^<(E + hw) + N g_s^<(E - hw)) ] B_s
    Sigma^>(E) = sum_s B_s^+ [ K_el g_s^>(E)
                 + K_op ((N+1) g_s^>(E - hw) + N g_s^>(E + hw)) ] B_s
    Sigma^r(E) = K_el B^+ g^r B + (Sigma^>_op - Sigma^<_op)/2

``B_s`` are orbital selectors in the full basis and rows of the mode
transformation in mode space, so the same equations (including inter-mode
scattering through the dense form factors) are solved in both.  The Hermitian
part of the optical retarded self-energy is neglected; the elastic one is kept
unless ``broadening_only`` is set.

Energies are a uniform grid whose step divides the phonon energy.  Currents
are per spin and per unit ``e/h`` (multiply the energy integral, in eV, by
``degeneracy * e^2/h`` for amperes).
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np

from .._runtime import single_threaded_blas
from ..greens import fermi, keldysh, surface_green
from .roughness import correlated_keldysh


def _dagger(x):
    return np.conj(np.swapaxes(x, -1, -2))


def _born_stencil(active, stride):
    """Sigma changes at refreshed energies and one optical step on either side."""
    affected = active.copy()
    k = stride
    if k:
        affected[:-k] |= active[k:]
        affected[k:] |= active[:-k]
    rows = np.flatnonzero(affected)
    if len(rows)*2 > len(active):
        return None  # Dense slices cost less than gathering most of the grid.
    up = rows[rows < len(active)-k] + k
    down = rows[rows >= k] - k
    support = np.unique(np.concatenate((rows, up, down)))
    return (rows, support, np.searchsorted(support, rows),
            (slice(None, len(up)), np.searchsorted(support, up)),
            (slice(len(rows)-len(down), None), np.searchsorted(support, down)))


class ModeSites:
    """Scattering sites given by equal-size row blocks ``B[s]`` (size x modes)."""

    def __init__(self, blocks):
        self.B = np.ascontiguousarray(blocks)                  # (sites, size, modes)
        self.count, self.size, self.modes = self.B.shape
        self._flat = self.B.reshape(self.count*self.size, self.modes)
        self._dagger = np.ascontiguousarray(_dagger(self.B))

    def local(self, G):
        """(E, modes, modes) -> (E, sites, size, size)."""
        ne = len(G)
        split = np.isrealobj(self.B) and np.iscomplexobj(G)
        # Real projectors act on the real and imaginary parts independently.
        x = np.concatenate((G.real, G.imag)) if split else G
        rows = (self._flat @ x).reshape(len(x), self.count, self.size, self.modes)
        out = rows @ self._dagger
        return out[:ne]+1j*out[ne:] if split else out

    def embed(self, sigma):
        """(E, sites, size, size) -> (E, modes, modes)."""
        ne = len(sigma)
        split = np.isrealobj(self.B) and np.iscomplexobj(sigma)
        x = np.concatenate((sigma.real, sigma.imag)) if split else sigma
        rows = (x @ self.B).reshape(len(x), -1, self.modes)
        out = self._flat.conj().T @ rows
        return out[:ne]+1j*out[ne:] if split else out

    def compact(self):
        """Store uniform, single-channel Born updates in the smaller representation."""
        if self.modes**2 >= self.count*self.size**2:
            return self
        return _ProjectedSites(self)


class _ProjectedSites:
    """Project Σ before energy shifts and mixing, which commute with this linear map."""

    def __init__(self, site):
        self.site = site
        self.count = 1
        self.size = self.modes = site.modes

    def local(self, G):
        # The periodic lead can pass its entire grid here.
        block = max(1, (64 << 20)//(16*self.site.count*self.site.size*self.modes))
        if len(G) <= block:
            return self.site.embed(self.site.local(G))[:, None]
        out = np.empty((len(G), 1, self.modes, self.modes), complex)
        for i in range(0, len(G), block):
            out[i:i+block, 0] = self.site.embed(self.site.local(G[i:i+block]))
        return out

    def embed(self, sigma):
        return sigma[:, 0]


class OrbitalSites:
    """Scattering sites that are index sets of the full orbital basis."""

    def __init__(self, indices, orbitals):
        self.idx = np.asarray(indices, int)                    # (sites, size)
        self.count, self.size = self.idx.shape
        self.modes = int(orbitals)

    def local(self, G):
        return G[:, self.idx[:, :, None], self.idx[:, None, :]]

    def embed(self, sigma):
        out = np.zeros((sigma.shape[0], self.modes, self.modes), complex)
        out[:, self.idx[:, :, None], self.idx[:, None, :]] = sigma
        return out


class SCBA:
    """SCBA solver.  ``sites[l]`` is a ModeSites/OrbitalSites or None per layer.

    ``elastic`` and ``optical`` are coupling strengths in eV^2 (per site, or
    arrays over the sites of a layer through ``site_weights``).
    ``broadening_only`` keeps only the anti-Hermitian part of the retarded
    self-energy (the default keeps the full elastic part).
    """

    def __init__(self, hs, w, sigma_left, sigma_right, sites, energies, mu_left, mu_right,
                 thermal_energy, *, elastic=0., optical=0., phonon_energy=0.,
                 phonon_thermal_energy=None, workers=1, chunk=32, broadening_only=False, interfaces=(),
                 ladder_period=None, ladder_weights=None):
        self.hs = [np.asarray(h) for h in hs]
        self.n = len(self.hs)
        self.ranks = tuple(len(h) for h in self.hs)
        if not self.n or any(h.shape != (k,k) for k,h in zip(self.ranks,self.hs)):
            raise ValueError("need square onsite blocks")
        self.m = max(self.ranks)
        self.uniform = min(self.ranks) == self.m
        if len(w) and np.ndim(w[0]) == 1:
            self.w = np.asarray(w)
            self.links = [self.w]*(self.n-1)
        else:
            self.w = None
            self.links = [np.asarray(a) for a in w]
        if len(self.links) != self.n-1 or any(
                a.shape != self.ranks[i:i+2] for i,a in enumerate(self.links)):
            raise ValueError("hopping must connect the neighboring block dimensions")
        if interfaces and (self.w is None or not self.uniform):
            raise ValueError("correlated interface SCBA requires a repeated hopping block")
        self.E = np.asarray(energies, float)
        if (self.E.ndim != 1 or len(self.E) < 2 or not np.isfinite(self.E).all()
                or np.any(np.diff(self.E) <= 0)):
            raise ValueError("need increasing finite energies")
        self.ladder_period = ladder_period
        self.ladder_weights = None
        if ladder_period is None:
            self.de = float(self.E[1]-self.E[0])
            if ladder_weights is not None or not np.allclose(np.diff(self.E), self.de, rtol=0, atol=1e-12):
                raise ValueError("SCBA needs a uniform grid or explicit phonon ladders")
            self.integration_weights = np.full(len(self.E), self.de)
        else:
            # Rows are phonon replicas. All nodes in a column share a quadrature
            # weight, so an optical transition contributes equally at both ends.
            weights = np.asarray(ladder_weights, float)
            if (weights.ndim != 1 or not weights.size or not np.isfinite(weights).all()
                    or np.any(weights <= 0) or not np.isfinite(ladder_period) or ladder_period <= 0):
                raise ValueError("need a positive period and one positive weight per ladder")
            stride = len(weights)
            if (len(self.E) % stride or len(self.E) < 2*stride or
                    not np.allclose(self.E[stride:]-self.E[:-stride], ladder_period, rtol=0, atol=1e-12)):
                raise ValueError("expected complete optical ladders in increasing energy order")
            self.de = None
            self.ladder_weights = weights.copy()
            self.integration_weights = np.tile(weights, len(self.E)//stride)
        self.sites = list(sites)
        if len(self.sites) != self.n:
            raise ValueError("expected one scattering site map per layer")
        self.interfaces = interfaces
        self.kel, self.kop, self.hw = float(elastic), float(optical), float(phonon_energy)
        # True: drop the Hermitian (level-shift) part of the elastic retarded self-energy too,
        # Sigma^r = (Sigma^> - Sigma^<)/2.  That part sums over the whole spectrum, so it is
        # not representable in a reduced energy window.
        self.broadening_only = bool(broadening_only)
        self.shift = 0
        self.bose = 0.
        if self.kop:
            if ladder_period is not None:
                if abs(self.hw-ladder_period) > 1e-12:
                    raise ValueError("optical ladder period must equal the phonon energy")
                self.shift = stride
            else:
                self.shift = int(round(self.hw/self.de))
            if self.shift < 1 or (self.de is not None and abs(self.shift*self.de-self.hw) > 1e-9):
                raise ValueError("phonon energy must be a positive multiple of the energy step")
            kt_ph = thermal_energy if phonon_thermal_energy is None else phonon_thermal_energy
            self.bose = 1/np.expm1(self.hw/kt_ph)
        self.sL, self.sR = np.asarray(sigma_left), np.asarray(sigma_right)
        for i, contact in ((0,self.sL),(-1,self.sR)):
            k = self.ranks[i]
            if contact.shape != (len(self.E),k,k):
                raise ValueError("contact self-energy does not match terminal size or energy grid")
        self.mu_left, self.mu_right, self.kt = mu_left, mu_right, thermal_energy
        self.gamL = 1j*(self.sL-_dagger(self.sL))
        self.gamR = 1j*(self.sR-_dagger(self.sR))
        self.fL, self.fR = fermi(self.E, mu_left, thermal_energy), fermi(self.E, mu_right, thermal_energy)
        self.workers, self.chunk = int(workers), int(chunk)
        if self.workers < 1 or self.chunk < 1:
            raise ValueError("workers and chunk must be positive")
        ne = len(self.E)
        self.sig_r = [None]*self.n      # local scattering self-energies (E, sites, size, size)
        self.sig_l = [None]*self.n
        self.loc_r = [None]*self.n
        self.loc_l = [None]*self.n
        self.iL = np.zeros(ne); self.iR = np.zeros(ne)
        self.J = np.zeros((max(self.n-1, 0), ne))
        self.history = []
        self._changed = self._ladder_scales = None

    # -- one Green-function sweep -------------------------------------------------
    def _solve_chunk(self, sl):
        E = self.E[sl]
        sr, sles = [], []
        for l in range(self.n):
            r = np.zeros((len(E), self.ranks[l], self.ranks[l]), complex)
            s = np.zeros_like(r)
            if self.sig_r[l] is not None:
                r += self.sites[l].embed(self.sig_r[l][sl])
                s += self.sites[l].embed(self.sig_l[l][sl])
            if l == 0:
                r += self.sL[sl]; s += 1j*self.fL[sl][:, None, None]*self.gamL[sl]
            if l == self.n-1:
                r += self.sR[sl]; s += 1j*self.fR[sl][:, None, None]*self.gamR[sl]
            sr.append(r); sles.append(s)
        roughness_steps = 0
        if self.interfaces:
            G, Gl, J, roughness_steps = correlated_keldysh(E, self.hs, self.w, sr, sles, self.interfaces)
        else:
            G, Gl, J = keldysh(E, self.hs, self.links, sr, sles)
        iL = np.einsum("eij,eji->e", self.gamL[sl], 1j*(self.fL[sl][:, None, None]*(G[0]-_dagger(G[0]))+Gl[0])).real
        iR = np.einsum("eij,eji->e", self.gamR[sl], 1j*(self.fR[sl][:, None, None]*(G[-1]-_dagger(G[-1]))+Gl[-1])).real
        local = [(None, None) if st is None else (st.local(g), st.local(gl))
                 for st, g, gl in zip(self.sites, G, Gl)]
        rho = [(-1j/(2*np.pi))*np.einsum("e...,eij->...ij", self._weights[sl], gl)
               for gl in Gl]
        spectral = np.array([np.einsum("eii->e", gl).imag for gl in Gl])       # Tr(-i G^<) per layer
        available = np.array([-2*np.einsum("eii->e", g).imag for g in G])
        return sl, local, iL, iR, J, rho, spectral, available, roughness_steps

    def solve(self, weights=None, *, split=False, active=None):
        """Sweep the grid, optionally accumulating the even-minus-odd density.

        For an even phonon stride the two subgrids are independent. The signed
        density is half the difference between their coarse-grid estimates.
        An active mask refreshes selected local Green functions for an interim
        Born iteration only. A complete sweep is required to obtain densities.
        """
        ne = len(self.E)
        self._weights = self.integration_weights if weights is None else np.asarray(weights, float)
        if self._weights.shape != (ne,):
            raise ValueError("one weight per energy required")
        self.rho_difference = None
        if split:
            if self.ladder_period is not None or self.shift % 2:
                raise ValueError("independent subgrids require an even phonon stride")
            self._weights = np.column_stack((self._weights, self._weights*(-1)**np.arange(ne)))
        # Bound simultaneous block storage, including the two Keldysh sweeps.
        per_energy = 16*sum(k*k for k in self.ranks)
        chunk = min(self.chunk, (ne+self.workers-1)//self.workers, max(1, (64 << 20)//per_energy))
        if active is None:
            self._changed = self._ladder_scales = None
            chunks = [slice(a, min(a+chunk, ne)) for a in range(0, ne, chunk)]
        else:
            mask = np.asarray(active)
            if (mask.shape != (ne,) or mask.dtype != bool or not mask.any() or split
                    or self.ladder_period is None or not hasattr(self, "lesser_trace")):
                raise ValueError("a partial ladder sweep needs a boolean mask and a previous full sweep")
            ids = np.flatnonzero(mask)
            self._changed = mask.copy() if self._changed is None else self._changed | mask
            chunk = min(chunk, (len(ids)+self.workers-1)//self.workers)
            chunks = [ids[a:a+chunk] for a in range(0, len(ids), chunk)]
        self._partial = active is not None
        if self._partial:
            self.converged = False

        def empty_density():
            if self.uniform:
                return np.zeros((self.n, self.m, self.m), complex)
            return [np.zeros((k,k), complex) for k in self.ranks]

        self.rho_lesser = empty_density() if active is None else None
        if split:
            self.rho_difference = empty_density()
        if active is None:
            self.lesser_trace = np.zeros((self.n, ne))
            self.spectral_trace = np.zeros_like(self.lesser_trace)
        self.roughness_iterations = 0
        for i, site in enumerate(self.sites):
            if site is not None and self.loc_r[i] is None:
                self.loc_r[i] = np.empty((ne, site.count, site.size, site.size), complex)
                self.loc_l[i] = np.empty_like(self.loc_r[i])

        # Threads write disjoint energy ranges. Only integrated densities are reduced.
        def solve_slice(sl):
            _, local, il, ir, current, rho, spectrum, available, steps = self._solve_chunk(sl)
            self.iL[sl], self.iR[sl] = il, ir
            self.J[:, sl] = current
            self.lesser_trace[:, sl] = spectrum
            self.spectral_trace[:, sl] = available
            for i, (gr, gl) in enumerate(local):
                if gr is not None:
                    self.loc_r[i][sl], self.loc_l[i][sl] = gr, gl
            return rho, steps

        pool = ThreadPoolExecutor(self.workers) if self.workers > 1 else nullcontext()
        with pool as executor:
            schedule = executor.map if executor else map
            for rho, steps in schedule(solve_slice, chunks):
                if active is not None:
                    continue
                for i, block in enumerate(rho):
                    self.rho_lesser[i] += block[0] if split else block
                    if split:
                        self.rho_difference[i] += block[1]
                self.roughness_iterations = max(self.roughness_iterations, steps)
        return self

    # -- self-energy update ---------------------------------------------------------
    def _update_layer(self, l, mixing, stencil=None):
        N, k = self.bose, self.shift
        if stencil is None:
            rows = support = center = slice(None)
            up = slice(None, -k), slice(k, None)
            down = slice(k, None), slice(None, -k)
        else:
            rows, support, center, up, down = stencil
        if self.loc_r[l] is None:
            if self.ladder_period is not None:
                return np.zeros((4, len(self.E[rows])))
            return 0., 0., 0., 0.
        gr = self.loc_r[l][support]
        gl = self.loc_l[l][support]
        # G^< is anti-Hermitian; removing roundoff keeps the lesser iteration stable
        gl = .5*(gl-_dagger(gl))
        lesser = self.kel*gl[center]
        local = gr[center]
        retarded = self.kel*(.5*(local-_dagger(local)) if self.broadening_only else local)
        if self.kop:
            gg = gl+gr-_dagger(gr)
            # Only transitions with both ends on the grid contribute in either direction.
            for (dest, src), gain, loss in ((up, N+1, N), (down, N, N+1)):
                incoming = (self.kop*gain)*gl[src]
                lesser[dest] += incoming
                retarded[dest] += .5*((self.kop*loss)*gg[src]-incoming)
        def norm(x):
            if self.ladder_period is not None:
                return np.abs(x).reshape(len(x), -1).max(1)
            return float(np.abs(x).max())

        def mix(target, previous):
            scale = norm(target)
            if previous is None:
                return target, scale, scale
            delta = target-previous[rows]
            if stencil is not None:
                previous[rows] = target
                return previous, norm(delta), scale
            if self.ladder_period is not None and mixing == 1.:
                return target, norm(delta), scale
            return previous+mixing*delta, norm(delta), scale

        self.sig_l[l], dl, sl = mix(lesser, self.sig_l[l])
        self.sig_r[l], dr, sr = mix(retarded, self.sig_r[l])
        return dl, sl, dr, sr

    def update(self, mixing=1., *, sparse=False):
        """Sparse unit-mixing steps overwrite affected rows after a partial sweep."""
        stencil = None
        if sparse:
            if mixing != 1. or self._changed is None or self._ladder_scales is None:
                raise ValueError("sparse update requires unit mixing, a full unit update and a partial sweep")
            stencil = _born_stencil(self._changed, self.shift)
        self._changed = None
        if self.workers > 1:
            with ThreadPoolExecutor(self.workers) as pool:
                parts = list(pool.map(lambda l: self._update_layer(l, mixing, stencil), range(self.n)))
        else:
            parts = [self._update_layer(l, mixing, stencil) for l in range(self.n)]
        dl, sl, dr, sr = np.max(parts, axis=0)
        if self.ladder_period is not None:
            if stencil is not None:
                # Normalization spans the whole ladder, including unchanged replicas.
                rows = stencil[0]
                scales = self._ladder_scales
                scales[0][rows], scales[1][rows] = sl, sr
                sl, sr = scales
                changes = np.zeros((2, len(self.E)))
                changes[0, rows], changes[1, rows] = dl, dr
                dl, dr = changes
            self._ladder_scales = (sl, sr) if mixing == 1. else None

            def relative(diff, scale):
                width = len(self.ladder_weights)
                largest = scale.reshape(-1, width).max(0)
                return (diff.reshape(-1, width)/np.maximum(largest, 1e-300)).ravel()
            lesser, retarded = relative(dl, sl), relative(dr, sr)
            self.energy_residual = np.maximum(lesser, retarded)
            self.lesser_residual = float(lesser.max())
            self.retarded_residual = float(retarded.max())
        else:
            self.lesser_residual = float(dl/max(sl, 1e-300))
            self.retarded_residual = float(dr/max(sr, 1e-300))
        if not np.isfinite(self.lesser_residual+self.retarded_residual):
            raise FloatingPointError("nonfinite Born residual")
        return max(self.lesser_residual, self.retarded_residual)

    @single_threaded_blas
    def run(self, *, tolerance=1e-5, max_iterations=100, mixing=1., weights=None, callback=None):
        """Iterate to a relative self-energy change below ``tolerance``."""
        self.solve(weights)
        self.converged = not (self.kel or self.kop)
        if self.converged or all(s is None for s in self.sites):
            self.converged = True
            return self
        for iteration in range(1, max_iterations+1):
            change = self.update(mixing)
            self.solve(weights)
            record = dict(iteration=iteration, change=change, **self.currents())
            self.history.append(record)
            if callback is not None:
                callback(record)
            if change < tolerance:
                self.converged = True
                break
        return self

    # -- observables ------------------------------------------------------------------
    def currents(self):
        """Energy-integrated particle currents (eV, per spin, units of e/h)."""
        if getattr(self, "_partial", False):
            raise RuntimeError("currents require a complete energy sweep")
        w = self.integration_weights
        out = dict(left=float(self.iL @ w), right=float(self.iR @ w))
        if self.n > 1:
            layer = self.J @ w
            out.update(layer_min=float(layer.min()), layer_max=float(layer.max()))
        out["energy_left"] = float((self.E*self.iL) @ w)
        out["energy_right"] = float((self.E*self.iR) @ w)
        return out


class CoupledChannels:
    """Local SCBA with momentum transfer between transverse Bloch channels.

    Each SCBA has its own Hamiltonian, lead self-energies and mode projectors.
    The site indices and orbital conventions must agree across channels. A
    local, uncorrelated deformation potential scatters into the weighted
    Brillouin-zone average of the site Green functions.
    """

    def __init__(self, channels, weights):
        self.channels = tuple(channels)
        self.weights = np.asarray(weights, float)
        if (len(self.weights) != len(self.channels) or not len(self.channels)
                or np.any(self.weights < 0) or self.weights.sum() <= 0):
            raise ValueError("supply one nonnegative weight per channel")
        self.weights = self.weights/self.weights.sum()
        first = self.channels[0]
        for channel in self.channels[1:]:
            if (channel.n != first.n or not np.array_equal(channel.E, first.E)
                    or not np.array_equal(channel.integration_weights, first.integration_weights)
                    or (channel.kel, channel.kop, channel.hw, channel.bose, channel.broadening_only)
                    != (first.kel, first.kop, first.hw, first.bose, first.broadening_only)
                    or not np.array_equal(channel.fL, first.fL)
                    or not np.array_equal(channel.fR, first.fR)
                    or any((site is None) != (ref is None)
                           or (site is not None and (site.count, site.size) != (ref.count, ref.size))
                           for site, ref in zip(channel.sites, first.sites))):
                raise ValueError("channels need matching grids, scattering parameters and sites")
        self.history = []
        self.converged = False

    def _solve(self):
        first = self.channels[0]
        average = {name: [None]*first.n for name in ("loc_r", "loc_l")}
        for weight, channel in zip(self.weights, self.channels):
            channel.solve()
            for name, total in average.items():
                for layer, value in enumerate(getattr(channel, name)):
                    if value is not None:
                        if total[layer] is None:
                            total[layer] = weight*value
                        else:
                            total[layer] += weight*value
                setattr(channel, name, [None]*first.n)
        for name, value in average.items():
            setattr(first, name, value)

    @single_threaded_blas
    def run(self, *, tolerance=1e-5, max_iterations=100, mixing=1., callback=None):
        first = self.channels[0]
        self.converged = not (first.kel or first.kop) or all(s is None for s in first.sites)
        self._solve()
        if self.converged:
            return self
        for iteration in range(1, max_iterations+1):
            change = first.update(mixing)
            for channel in self.channels[1:]:
                channel.sig_r, channel.sig_l = list(first.sig_r), list(first.sig_l)
            self._solve()
            record = dict(iteration=iteration, change=change, **self.currents())
            self.history.append(record)
            if callback is not None:
                callback(record)
            if change < tolerance:
                self.converged = True
                break
        return self

    def currents(self):
        values = [channel.currents() for channel in self.channels]
        out = {name: float(sum(w*value[name] for w, value in zip(self.weights, values)))
               for name in ("left", "right", "energy_left", "energy_right")}
        if self.channels[0].n > 1:
            layer = sum(w*(channel.J @ channel.integration_weights)
                        for w, channel in zip(self.weights, self.channels))
            out.update(layer_min=float(layer.min()), layer_max=float(layer.max()))
        return out


def equilibrium_wire(h, w, site, energies, mu, thermal_energy, eta, *, elastic=0.,
                     optical=0., phonon_energy=0., broadening_only=False, tolerance=1e-6,
                     max_iterations=400, workers=1, initial=None, mixing=1.,
                     electrons_per_spin=None):
    """Infinite uniform wire in equilibrium with SCBA scattering on every cell.

    Returns the scattering self-energy ``sigma`` (E, m, m), the contact self-energies
    ``left``/``right`` that such a wire presents to a device attached at its end,
    ``rho = int f A dE / 2 pi`` of one cell and ``state`` (pass as ``initial`` to start
    a nearby calculation).  In equilibrium ``G^< = -f (G^r - G^a)`` holds with
    scattering, so a lead built this way is still described by its retarded
    self-energy and a Fermi function. With ``electrons_per_spin``, refit the
    Fermi level to the current spectral density at each Born iteration.
    """
    if not 0 < mixing <= 1:
        raise ValueError("mixing must be in (0, 1]")
    energies = np.asarray(energies, float)
    m = len(w)
    zero = np.zeros((len(energies), m, m), complex)
    model = SCBA([h], w, zero, zero, [site], energies, mu, mu, thermal_energy, elastic=elastic,
                 optical=optical, phonon_energy=phonon_energy, broadening_only=broadening_only)
    z = energies+1j*eta
    wd = w.conj().T
    f = fermi(energies, mu, thermal_energy)
    active = bool(elastic or optical)
    sigma = zero
    if active and initial is not None:
        model.sig_r[0], model.sig_l[0] = initial
        sigma = site.embed(model.sig_r[0])
    pieces = [slice(a, min(a+8, len(z))) for a in range(0, len(z), 8)]

    def green(sl):
        effective = h+sigma[sl]
        gl, gr = surface_green(z[sl], effective, wd, w, both=True)
        left, right = wd@gl@w, w@gr@wd
        return left, right, np.linalg.inv(z[sl, None, None]*np.eye(m)-effective-left-right)
    pool = ThreadPoolExecutor(workers) if workers > 1 else None
    try:
        for iteration in range(max_iterations+1):
            parts = list(pool.map(green, pieces)) if pool else [green(p) for p in pieces]
            left, right, G = (np.concatenate([p[i] for p in parts]) for i in range(3))
            if electrons_per_spin is not None:
                from .leads import neutrality_mu
                dos = -np.trace(G, axis1=1, axis2=2).imag*model.de/np.pi
                mu = neutrality_mu(energies, dos, electrons_per_spin, thermal_energy, degeneracy=1)
                f = fermi(energies, mu, thermal_energy)
            if not active:
                break
            local = site.local(G)
            model.loc_r[0] = local
            model.loc_l[0] = -f[:, None, None, None]*(local-_dagger(local))
            change = model.update(mixing)
            if change < tolerance:                 # sigma (used for G above) is converged
                break
            sigma = site.embed(model.sig_r[0])
        else:
            raise RuntimeError("equilibrium wire SCBA did not converge")
    finally:
        if pool:
            pool.shutdown()
    weight = (energies[1]-energies[0])*f/(2*np.pi)
    rho = np.einsum("e,eij->ij", weight, 1j*(G-_dagger(G)))
    return dict(sigma=sigma, left=left, right=right, rho=rho, iterations=iteration, mu=mu,
                state=(model.sig_r[0], model.sig_l[0]) if active else None)


@single_threaded_blas
def equilibrium_channels(hamiltonians, couplings, sites, weights, energies, mu, thermal_energy,
                         eta, *, elastic=0., optical=0., phonon_energy=0., broadening_only=False,
                         tolerance=1e-6, max_iterations=200, mixing=.7, workers=1, initial=None):
    """Uniform equilibrium sheet with local phonon self-energy shared across k.

    Returns one integrated density matrix and a pair of scattering lead
    self-energies for each channel. The local SCBA state is in the original
    site orbital basis, independent of transverse mode ranks.
    """
    weights = np.asarray(weights, float)
    weights = weights/weights.sum()
    energies = np.asarray(energies, float)
    z = energies+1j*eta
    f = fermi(energies, mu, thermal_energy)
    m = len(couplings[0])
    zero = np.zeros((len(z),m,m),complex)
    update = SCBA([hamiltonians[0]],couplings[0],zero,zero,[sites[0]],energies,mu,mu,
                  thermal_energy,elastic=elastic,optical=optical,phonon_energy=phonon_energy,
                  broadening_only=broadening_only)
    if initial is not None:
        update.sig_r[0],update.sig_l[0] = initial
    pieces = [slice(i,min(i+16,len(z))) for i in range(0,len(z),16)]
    pool = ThreadPoolExecutor(workers) if workers>1 else None
    history = []
    try:
        for iteration in range(max_iterations+1):
            local_total = None
            results = []
            for weight,h,w,site in zip(weights,hamiltonians,couplings,sites):
                wd = w.conj().T
                effective = h if update.sig_r[0] is None else h+site.embed(update.sig_r[0])
                def green(sl):
                    block = effective if effective.ndim==2 else effective[sl]
                    left = wd@surface_green(z[sl],block,wd,w)@w
                    right = w@surface_green(z[sl],block,w,wd)@wd
                    g = np.linalg.inv(z[sl,None,None]*np.eye(len(w))-block-left-right)
                    return left,right,g
                partial = list(pool.map(green,pieces)) if pool else [green(sl) for sl in pieces]
                left,right,g = (np.concatenate([p[i] for p in partial]) for i in range(3))
                rho = np.einsum("e,eij->ij",update.de*f/(2*np.pi),1j*(g-_dagger(g)))
                local = weight*site.local(g)
                local_total = local if local_total is None else local_total+local
                results.append(dict(left=left,right=right,rho=rho,spectral=1j*(g-_dagger(g))))
            if not (elastic or optical):
                return results,None,history
            update.loc_r[0] = local_total
            update.loc_l[0] = -f[:,None,None,None]*(local_total-_dagger(local_total))
            change = update.update(mixing)
            history.append(change)
            if change<tolerance:
                return results,(update.sig_r[0],update.sig_l[0]),history
    finally:
        if pool is not None:
            pool.shutdown()
    raise RuntimeError(f"equilibrium transverse SCBA did not converge: {history[-1]:.3g}")
