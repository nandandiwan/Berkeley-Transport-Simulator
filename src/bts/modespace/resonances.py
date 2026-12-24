"""Experimental local quadrature for narrow source resonances at positive drain bias."""

import numpy as np
from scipy.linalg import eigh
from scipy.special import roots_legendre

from ..greens import broadening, fermi


def resonance_knots(energy, inverse, parallel):
    """Extra integration boundaries around poles of the affine inverse Green function."""
    if len(energy) < 2 or np.any(np.diff(energy) <= 0) or len(energy) != len(inverse):
        raise ValueError("expected increasing energies and one inverse block per node")
    delta = -np.diff(inverse, axis=0)

    def poles(s):
        values = np.linalg.eigvals(np.linalg.solve(inverse[:-1][s], delta[s]))
        return np.divide(1., values, out=np.full_like(values, np.inf), where=values != 0)

    slices = [slice(i, i+16) for i in range(0, len(delta), 16)]
    roots = np.vstack(parallel(poles, slices))
    knots = []
    for lo, step, row in zip(energy[:-1], np.diff(energy), roots):
        near = (row.real > -.05) & (row.real < 1.05) & (abs(row.imag) < .15)
        for pole in row[near]:
            center = lo + step*pole.real
            width = step*abs(pole.imag)
            if width <= 8*np.spacing(max(1., abs(center))):
                continue  # A decoupled bound state has no drain injectivity.
            while width < 2*step:
                knots.extend([center-width, center+width])
                width *= 4

    return np.unique(np.clip(knots, energy[0], energy[-1]))


def _panels(energy, inverse, order, parallel):
    nodes = np.union1d(energy, resonance_knots(energy, inverse, parallel))
    x, w = roots_legendre(order)
    half = np.diff(nodes)[:, None] / 2
    return (nodes[:-1, None] + half*(1+x)).ravel(), (half*w).ravel()


def _density(energy, h, left, right, mus, kt, order, parallel):
    inverse = energy[:, None, None]*np.eye(len(h)) - h - left - right
    e, de = _panels(energy, inverse, order, parallel)
    weights = de*(fermi(e, mus[0], kt) - fermi(e, mus[1], kt))/(2*np.pi)
    index = np.clip(np.searchsorted(energy, e)-1, 0, len(energy)-2)
    fraction = (e-energy[index]) / np.diff(energy)[index]

    def integrate(s):
        i, a = index[s], fraction[s, None, None]
        g = np.linalg.inv((1-a)*inverse[i] + a*inverse[i+1])
        gamma = broadening((1-a)*right[i] + a*right[i+1])
        injectivity = g @ gamma @ g.conj().swapaxes(1, 2)
        return np.einsum("e,eij->ij", weights[s], injectivity.real)

    return sum(parallel(integrate, [slice(i, i+24) for i in range(0, len(e), 24)]))


def _basis(chain, split, energy, weights, left, right, rank, parallel):
    """Compress drain-injected wavefunctions from the embedded source segment."""
    def waves(i):
        values, vectors = np.linalg.eigh(broadening(right[i]).real)
        keep = values > max(1e-10, 1e-8*values[-1])
        injection = vectors[:, keep]*np.sqrt(values[keep])
        sigma = left[i]
        transfers = []
        for j in range(split):
            h = chain.onsite[j]
            block = energy[i]*np.eye(len(h)) - h - sigma
            if j == split-1:
                break
            link = chain.links[j]
            transfer = np.linalg.solve(block, link)
            sigma = link.conj().T @ transfer
            transfers.append(transfer)
        columns = [np.linalg.solve(block-right[i], injection)]
        for transfer in reversed(transfers):
            columns.append(transfer @ columns[-1])
        wave = np.vstack(columns[::-1])
        if not wave.shape[1]:
            return wave
        power, rotation = eigh(wave.conj().T @ wave)
        return np.sqrt(weights[i])*wave @ rotation[:, power > max(1e-8, 1e-8*power[-1])]

    samples = np.column_stack(parallel(waves, range(len(energy))))
    real = np.column_stack((samples.real, samples.imag))
    gram = real @ real.T
    if not 0 < rank <= len(gram):
        raise ValueError("rank exceeds the embedded source size")
    values, basis = eigh(gram, subset_by_index=(len(gram)-rank, len(gram)-1))
    if values[0] <= 0:
        raise ValueError("insufficient source snapshots for this rank")
    return basis[:, ::-1]


class SourceRefinement:
    """One real ballistic device and split per instance. Freeze the first snapshot basis.

    The coarse grid determines the embedding and the reported current. Refine only
    the remote drain density on the source segment. Check rank, grid and quadrature
    order separately before using a converged field.
    """

    def __init__(self, rank, order=8):
        if not isinstance(rank, int) or not isinstance(order, int) or min(rank, order) < 1:
            raise ValueError("rank and order must be positive integers")
        self.rank = rank
        self.order = order
        self.basis = None
        self._key = None

    @classmethod
    def from_basis(cls, basis, order=8):
        """Reuse snapshots for the same spatial basis, e.g. for a quadrature check."""
        q = np.asarray(basis)
        if (q.ndim != 2 or not np.isrealobj(q)
                or not np.allclose(q.T @ q, np.eye(q.shape[1]), rtol=0, atol=1e-9)):
            raise ValueError("expected real orthonormal source basis columns")
        result = cls(q.shape[1], order)
        result.basis = q.copy()
        return result

    def correction(self, device, chain, split, energy, weights, left, right, mus):
        if len(energy) < 2 or mus[0] <= mus[1]:
            raise ValueError("source refinement requires positive drain bias and two or more knots")
        if any(np.any(a.imag) for blocks in (chain.onsite, chain.links) for a in blocks):
            raise ValueError("source refinement requires a real Hamiltonian")
        sizes = tuple(chain.ranks[:split])
        if self.basis is None:
            self.basis = _basis(chain, split, energy, weights, left, right, self.rank, device._map)
        if self._key is None:
            if len(self.basis) != sum(sizes):
                raise ValueError("source basis does not match the embedded segment")
            self._key = (device, sizes)
        if self._key != (device, sizes):
            raise ValueError("source basis changed during refinement")
        q = np.split(self.basis, np.cumsum(sizes)[:-1])
        h = sum(a.T @ b @ a for a, b in zip(q, chain.onsite))
        hop = sum(a.T @ w.real @ b for a, w, b in zip(q, chain.links, q[1:]))
        rho = _density(energy, h+hop+hop.T, q[0].T @ left @ q[0], q[-1].T @ right @ q[-1],
                       mus, device.kt, self.order, device._map)
        result = []
        for a, index in zip(q, chain.narrow):
            block = a @ rho @ a.T
            result.append(np.einsum("ij,sji->s", block, chain.projectors[index]).real)
        return -device.degeneracy*np.array(result)
