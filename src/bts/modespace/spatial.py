"""Layer-dependent Galerkin projection of the real-axis bias correction."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh, svd

from .._runtime import single_threaded_blas
from ..greens.recursion import integrated_injection, split_injection
from ..greens.real_axis import real_split_density
from ..greens.response import contour_response, split_response


def _real_span(columns, cutoff):
    x = np.column_stack(columns)
    x = np.column_stack((x.real, x.imag))
    v, s, _ = svd(x, full_matrices=False)
    return v[:, s > max(1e-12, cutoff * s[0])] if s.size else v


def _nested_space(device, lead_shift, upper, nk, cutoff, occupied_cutoff, tolerance):
    """Compress a real, gapped parent cell while retaining its occupied manifold."""
    if np.iscomplexobj(device.h0) or np.iscomplexobj(device.w):
        raise ValueError("automatic spatial reduction requires real cell operators")
    if nk < 5 or nk % 4 != 1 or not 0 < cutoff < 1 or not 0 < occupied_cutoff < 1:
        raise ValueError("use 4n+1 momenta and singular-value cutoffs in (0, 1)")
    if (
        np.shape(lead_shift) != (device.sites,)
        or not np.isfinite(lead_shift).all()
        or not np.isfinite([upper, tolerance]).all()
        or upper <= device.neutral_mu
        or tolerance <= 0
    ):
        raise ValueError("expected a site-resolved lead shift and a window above the neutral gap")
    gap = device.neutral_mu
    phases = np.exp(1j * np.linspace(0, np.pi, nk)).tolist()
    phases[0], phases[-1] = 1, -1
    operators = (device.h0, device.hamiltonians(np.asarray(lead_shift)[None])[0])
    target, occupied, checks = [], [], []
    for i, onsite in enumerate(operators):
        for j, phase in enumerate(phases):
            hk = onsite + phase * device.w + phase.conjugate() * device.wd
            e = np.linalg.eigvalsh(hk)
            filled = np.searchsorted(e, gap)
            checks.append((i, phase, e, filled))
            if j % (2 if i == 0 else 4) == 0:
                x = eigh(hk, subset_by_value=(gap, upper + 0.06))[1]
                target.append(x if i == 0 else 0.6 * x)
            if not i and j % 4 == 0 and filled:
                occupied.append(eigh(hk, subset_by_index=(0, filled - 1))[1])

    q = _real_span(target, cutoff)
    if not q.shape[1]:
        raise ValueError("no states in the spatial transport window")
    if occupied:
        # Preserve the valence directions shared by adjacent cells at a rank change.
        v = _real_span([x - q @ (q.T @ x) for x in occupied], occupied_cutoff)
        q = np.column_stack((q, v))

    reduced = [q.T @ h @ q for h in operators]
    link = q.T @ device.w @ q
    worst = 0.0
    for i, phase, e, filled in checks:
        bands = np.linalg.eigvalsh(reduced[i] + phase * link + phase.conjugate() * link.T)
        stop = max(np.searchsorted(x, upper - tolerance) for x in (e, bands))
        if np.searchsorted(bands, gap) != filled or stop > len(bands):
            raise ValueError("spatial reduction changed the number of occupied or active bands")
        error = np.max(abs(e[filled:stop] - bands[filled:stop]), initial=0.0)
        worst = max(worst, error)
    if worst > tolerance:
        raise ValueError(f"spatial band error {worst:.4g} eV exceeds {tolerance:g} eV")
    return q, worst


class RealSiteProjector:
    """Apply real orbital-to-site projectors without storing a dense matrix per site."""

    def __init__(self, basis, rows):
        self.basis = np.asarray(basis)
        self.rows = np.asarray(rows)
        if (self.basis.ndim != 2 or np.iscomplexobj(self.basis)
                or self.rows.ndim != 1 or self.rows.dtype.kind not in "iu"
                or np.any(self.rows <= 0) or self.rows.sum() != len(self.basis)):
            raise ValueError("need a real mode basis with a positive orbital count for each site")
        self.starts = np.cumsum(self.rows) - self.rows

    def __len__(self):
        return len(self.rows)

    def project(self, potential):
        if np.shape(potential) != (len(self),):
            raise ValueError("expected one potential per site")
        return self.basis.T @ (np.repeat(potential, self.rows)[:, None] * self.basis)

    def population(self, rho):
        action = self.basis @ np.ascontiguousarray(rho.real)
        diagonal = np.einsum("ij,ij->i", action, self.basis)
        return np.add.reduceat(diagonal, self.starts)


@dataclass
class BiasChain:
    onsite: list
    links: list
    narrow: np.ndarray
    projectors: tuple
    rotations: tuple | None = None

    @property
    def ranks(self):
        return np.array([len(h) for h in self.onsite])

    def site_blocks(self, vector):
        """Project site shifts with the trace transpose of sites()."""
        sizes = np.array([len(p) for p in self.projectors])[self.narrow]
        v = np.asarray(vector)
        if np.iscomplexobj(v) or v.size != sizes.sum() or not np.isfinite(v).all():
            raise ValueError("expected one real shift per site")
        fields = np.split(v.ravel(), np.cumsum(sizes)[:-1])
        blocks = [None] * len(fields)
        for key, p in enumerate(self.projectors):
            ids = np.flatnonzero(self.narrow == key)
            if not len(ids):
                continue
            if isinstance(p, RealSiteProjector):
                for i in ids:
                    blocks[i] = p.project(fields[i])
            else:
                shifts = np.stack([fields[i] for i in ids]) @ p.reshape(len(p), -1)
                for i, h in zip(ids, shifts):
                    blocks[i] = h.reshape(p.shape[1:])
        if self.rotations is not None:
            blocks = [h if q is None else q.conj().T @ h @ q
                      for h, q in zip(blocks, self.rotations, strict=True)]
        return blocks

    def charge_response(self, device, z, weights, left, right, vector, *,
                        split=None, cells=None, adjoint=False):
        """Matrix-free population response for a fixed quadrature and lead field.

        With a split, differentiate the real-axis correction. Otherwise take
        Re sum w G on the selected contour cells. Return one value per site.
        """
        if not len(z) or not len(z) == len(weights) == len(left) == len(right):
            raise ValueError("one weight and both contact matrices needed per energy")
        if split is not None and (cells is not None or np.iscomplexobj(weights)):
            raise ValueError("split response needs real weights and both segments")
        selected = range(len(self.onsite)) if cells is None else tuple(cells)
        if not len(selected) or min(selected) < 0 or max(selected) >= len(self.onsite):
            raise ValueError("contour cells must be inside the device")
        b = self.site_blocks(vector)
        if adjoint and cells is not None:
            b = [h if i in selected else np.zeros_like(h) for i, h in enumerate(b)]

        outputs = range(len(self.onsite)) if adjoint else selected

        def part(sl):
            rho = [np.zeros_like(h, dtype=complex) for h in self.onsite]
            for j in range(sl.start, sl.stop):
                if split is None:
                    blocks = contour_response(z[j], self.onsite, self.links, left[j], right[j], b)
                else:
                    blocks = split_response(z[j], self.onsite, self.links, left[j], right[j],
                                            split, b, adjoint=adjoint)
                for i in outputs:
                    rho[i] += weights[j] * blocks[i]
                del blocks
            return self.sites(rho).ravel()

        parts = device._map(part, device._chunks(len(z), size=len(z)))
        return device.degeneracy * sum(parts)

    def integrate(self, device, z, weights, left, right, *, split=None, embedding=None):
        """Integrate the bias correction with precomputed contact self-energies.

        A real split chain accepts (energy, rule) weights to reuse each solve.
        In that case the population has a leading rule axis.
        """
        weights = np.asarray(weights)
        if weights.ndim not in (1, 2) or len(weights) != len(z):
            raise ValueError("expected quadrature weights for every energy")
        ranks = self.ranks
        batch = max(1, (64 << 20) // (16 * sum(ranks**2)))
        multiple = np.ndim(weights) == 2
        compatible = (
            split is not None and 0 < split < len(self.onsite)
            and embedding is None
            and (self.rotations is None or all(q is None or np.isrealobj(q) for q in self.rotations))
            and all(np.isrealobj(x) for x in (z, weights, *self.onsite, *self.links))
            and all(isinstance(p, RealSiteProjector) or np.isrealobj(p) for p in self.projectors)
        )
        if multiple and not compatible:
            raise ValueError("multiple weight columns require a real split chain and real rotations")
        real_cut = compatible and (multiple or (
            batch == 1 and 2 * max(ranks[split-1:split+1]) <= max(ranks)
        ))

        def part(sl):
            if real_cut:
                return real_split_density(
                    z[sl], weights[sl], self.onsite, self.links, left[sl], right[sl], split
                )
            rho = [np.zeros(h.shape, complex) for h in self.onsite]
            transmission = []
            for start in range(sl.start, sl.stop, batch):
                r = slice(start, min(sl.stop, start + batch))
                args = z[r], weights[r], self.onsite, self.links, left[r], right[r]
                if split is None:
                    contrib, t = integrated_injection(*args)
                else:
                    out = None if embedding is None else embedding[r]
                    contrib, t = split_injection(*args, split, embedding=out)
                for total, block in zip(rho, contrib):
                    total += block
                transmission.extend(t)
            return rho, transmission

        parts = device._map(part, device._chunks(len(z), size=len(z)))

        def project(groups):
            density = next(groups)
            for blocks in groups:
                for total, block in zip(density, blocks):
                    total += block
            return self.sites(density)

        if multiple:
            sites = np.stack([project(rho[k] for rho, _ in parts) for k in range(weights.shape[1])])
        else:
            sites = project(rho for rho, _ in parts)
        return device.degeneracy * sites, np.concatenate([t for _, t in parts])

    def sites(self, blocks):
        """Back-project the integrated density once per group of equal bases."""
        if self.rotations is not None:
            blocks = [
                rho if q is None else q @ rho @ q.conj().T
                for q, rho in zip(self.rotations, blocks, strict=True)
            ]
        sizes = np.array([len(p) for p in self.projectors])[self.narrow]
        ends = np.cumsum(sizes)
        out = np.empty(ends[-1])
        for index, projectors in enumerate(self.projectors):
            ids = np.flatnonzero(self.narrow == index)
            if len(ids):
                if isinstance(projectors, RealSiteProjector):
                    for i in ids:
                        out[ends[i]-sizes[i]:ends[i]] = projectors.population(blocks[i])
                    continue
                rho = np.stack([blocks[i] for i in ids])
                if np.isrealobj(projectors):
                    rho = rho.real
                values = np.einsum("lij,sji->ls", rho, projectors, optimize=True).real
                for i, value in zip(ids, values):
                    out[ends[i]-sizes[i]:ends[i]] = value
        return out.reshape(len(blocks),-1) if np.all(sizes==sizes[0]) else out


class SpatialBasis:
    """Use a smaller basis where the local upper energy fits its verified window.

    The outermost cells keep the original device basis, so both contact self-energies
    and all contour nodes can be shared with the uniform calculation.
    """

    @classmethod
    @single_threaded_blas
    def from_window(
        cls,
        device,
        lead_shift,
        upper_energy,
        *,
        nk=33,
        cutoff=0.008,
        occupied_cutoff=0.06,
        tolerance=0.003,
        buffer_cells=1,
    ):
        """Build a nested basis from local neutral and lead-field Bloch states (eV)."""
        q, error = _nested_space(
            device, lead_shift, upper_energy, nk, cutoff, occupied_cutoff, tolerance
        )
        result = cls(device, q, upper_energy, buffer_cells=buffer_cells)
        result.band_error = error
        return result

    @single_threaded_blas
    def __init__(self, device, rotation, upper_energy, *, buffer_cells=1):
        q = np.asarray(rotation)
        if q.ndim != 2 or q.shape[0] != device.modes or not 0 < q.shape[1] <= device.modes:
            raise ValueError("rotation must map the inner basis to the parent modes")
        if not np.allclose(q.conj().T @ q, np.eye(q.shape[1]), atol=1e-9, rtol=0):
            raise ValueError("inner basis must be orthonormal")
        if not np.isfinite(upper_energy) or not isinstance(buffer_cells, int) or buffer_cells < 0:
            raise ValueError("expected a finite upper energy and nonnegative buffer")
        self.device = device
        self.upper = upper_energy
        self.buffer = buffer_cells
        self.band_error = None
        self.rotation = q
        self.h0 = q.conj().T @ device.h0 @ q
        starts = device.starts
        inner = device.U @ q
        self.P = np.empty((device.sites, q.shape[1], q.shape[1]), dtype=inner.dtype)
        for projector, a, b in zip(self.P, starts, starts[1:]):
            np.matmul(inner[a:b].conj().T, inner[a:b], out=projector)
        w = np.asarray(device.w, complex)
        self.links = {(0, 0): w, (0, 1): w @ q, (1, 0): q.conj().T @ w, (1, 1): q.conj().T @ w @ q}

    def _wide(self, shift, energy_max):
        if not np.isfinite(energy_max):
            raise ValueError("expected a finite upper integration energy")
        shift = self.device._shape(shift)
        wide = energy_max - shift.min(axis=1) > self.upper
        for _ in range(self.buffer):
            wide = wide | np.r_[False, wide[:-1]] | np.r_[wide[1:], False]
        wide[[0, -1]] = True
        return wide

    def ranks(self, shift, energy_max):
        """Active modes per cell in physical order."""
        return np.where(self._wide(shift, energy_max), self.device.modes, len(self.h0))

    def project(self, shift, onsite, energy_max, *, reverse=False):
        """Choose ranks in physical order, reversing the chain for source injection."""
        shift = self.device._shape(shift)
        narrow = (~self._wide(shift, energy_max)).astype(int)
        reduced = shift @ self.P.reshape(self.device.sites, -1)
        reduced = self.h0 + reduced.reshape(len(shift), *self.h0.shape)
        hs = [reduced[i] if small else onsite[i] for i, small in enumerate(narrow)]
        links = self.links
        if reverse:
            hs = hs[::-1]
            links = {(j, i): t.conj().T for (i, j), t in self.links.items()}
            narrow = narrow[::-1]
        ws = [links[i, j] for i, j in zip(narrow, narrow[1:])]
        return BiasChain(hs, ws, narrow, (self.device.P, self.P))
