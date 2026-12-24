"""Ballistic density with the nearer reservoir as the contour reference."""
from functools import lru_cache

import numpy as np
from scipy.linalg import eigh_tridiagonal

from ..greens import fermi, retarded
from .spatial import BiasChain


@lru_cache(maxsize=8)
def _thermal_poles(level):
    """Positive poles t and residues w for f(x) = 1/2 - sum w x/(x²+t²), x in kT."""
    span = 2000 * 2**level
    if span > 16000:
        raise ValueError("spectrum too wide for split-reference poles at this temperature")
    # The continued fraction of tanh(x/2) gives a symmetric tridiagonal
    # resolvent. Project its positive half onto sampled resolvent vectors.
    j = np.arange(1, 512)
    e, v = eigh_tridiagonal(np.zeros(512), 0.5 / np.sqrt(4*j*j - 1))
    d, b = e[256:]**2, v[0, 256:] / np.sqrt(2)
    x = np.geomspace(2, span, 32 + 4*level)
    q, _ = np.linalg.qr(b[:, None] / (1 + d[:, None]*x**2))
    values, vectors = np.linalg.eigh(q.T @ (d[:, None]*q))
    return 1/np.sqrt(values), (b @ q @ vectors)**2 / values


def chain_contour(device, chain, leads, mus, split, *, grid="split_contours"):
    """Return the equilibrium populations from two contours on the full chain."""
    h, links = chain.onsite, chain.links
    # Block row sum bounds the spectrum of the chain including both reservoirs.
    bound = max(np.linalg.norm(a, np.inf) for a in (*h, *leads))
    bound += sum(max(np.linalg.norm(a, order) for a in (*links,device.w)) for order in (1,np.inf))
    span = (bound + max(map(abs, mus))) / device.kt
    level = int(np.ceil(np.log2(max(1., span / 2000))))
    t, weights = _thermal_poles(level)
    same = mus[0] == mus[1]
    z = np.concatenate([mu + 1j*device.kt*t for mu in (mus[:1] if same else mus)])
    left, right = device.lead_self_energies(z, leads, grid=grid)
    real = all(np.isrealobj(p) for p in chain.projectors)

    def part(sl):
        density = [np.zeros(a.shape, float if real else complex) for a in h]
        for j in range(sl.start, sl.stop):
            r = slice(j, j+1)
            cells = range(len(h)) if same else (range(split) if j < len(t) else range(split, len(h)))
            diagonal = retarded(z[r], h, links, left[r], right[r], cells=cells)
            for i, block in zip(cells, diagonal, strict=True):
                g = block[0]
                hermitian = g.real if real else (g + g.conj().T) / 2
                density[i] += (device.kt * weights[j % len(t)]) * hermitian
            del diagonal
        return density

    parts = device._map(part, device._chunks(len(z), size=len(z)))
    rho = [sum(group) for group in zip(*parts)]
    for block in rho:
        block.flat[::len(block)+1] += .5
    return device.degeneracy * chain.sites(rho)


def _equilibrium(device, h, leads, mus, split):
    links = [device.w.astype(complex)] * (device.layers-1)
    chain = BiasChain(h, links, np.zeros(device.layers, int), (device.P,))
    return chain_contour(device, chain, leads, mus, split)


def split_population(device, shift, mu_left, mu_right, *, split_cell, bias_grid,
                     reservoir_shifts=None, spatial_basis=None, refinement=None):
    """Use an explicit real quadrature (energy, dE) in eV, without Fermi factors."""
    if not isinstance(split_cell, (int, np.integer)) or not 0 < split_cell < device.layers:
        raise ValueError("split_cell must be an interior cell index")
    energy, widths = (np.asarray(x, float) for x in bias_grid)
    if (energy.ndim != 1 or not len(energy) or energy.shape != widths.shape
            or not np.all(np.isfinite([energy, widths])) or np.any(widths <= 0)
            or np.any(np.diff(energy) <= 0)):
        raise ValueError("bias_grid needs increasing energies and positive quadrature weights")
    h = device.hamiltonians(shift)
    leads = h if reservoir_shifts is None else device.hamiltonians(np.asarray(reservoir_shifts))
    pop = _equilibrium(device, h, leads, (mu_left, mu_right), split_cell)
    if mu_left == mu_right:
        return pop, np.empty(0), np.empty(0), None
    left, right = device.lead_self_energies(energy + 1j*device.eta, leads, grid="split_bias")
    if spatial_basis is None:
        links = [device.w.astype(complex)] * (device.layers-1)
        chain = BiasChain(h, links, np.zeros(device.layers, int), (device.P,))
    else:
        chain = spatial_basis.project(shift, h, energy[-1])
    diff = fermi(energy, mu_left, device.kt) - fermi(energy, mu_right, device.kt)
    weights = widths * diff / (2*np.pi)
    embedding = None
    if refinement is not None:
        size = chain.ranks[split_cell-1]
        embedding = np.empty((len(energy), size, size), complex)
    correction, transmission = chain.integrate(
        device, energy, weights, left, right, split=split_cell, embedding=embedding)
    if refinement is not None:
        correction[:split_cell] = refinement.correction(
            device, chain, split_cell, energy, weights, left, embedding, (mu_left, mu_right))
    return pop + correction, energy, transmission, float(np.dot(widths*diff, transmission))
