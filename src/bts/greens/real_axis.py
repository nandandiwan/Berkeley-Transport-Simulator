"""Charge-only real matrix blocks for coherent injection through a narrow cut."""
import numpy as np
from scipy.linalg import eigh
from scipy.linalg.blas import daxpy, dsyrk
from scipy.linalg.lapack import zgesv

from .recursion import broadening


def _solve(a, b):
    _, _, x, info = zgesv(a, b, overwrite_a=True)
    if info:
        raise np.linalg.LinAlgError(f"split injection solve failed (zgesv info={info})")
    return x


def _advance(energy, onsite, coupling, sigma, indices, transfers, capture=None, *, retain_last=False):
    """Eliminate towards the cut. Retain the last transfer for propagation across it."""
    for i in indices:
        if capture is not None and i in capture:
            capture[i][:] = sigma
        link = coupling[i] if indices.step == 1 else coupling[i - 1].T
        a = np.subtract(-onsite[i], sigma, dtype=np.complex128, order="F")
        a.ravel(order="F")[::len(a)+1] += energy
        last = i == indices[-1]
        t = _solve(a.copy(order="F") if last else a, link)
        if transfers is not None and (not last or retain_last):
            transfers[i] = t
        # Real hopping needs only two real products, even though t is complex.
        sigma = np.empty((link.shape[1],)*2, complex)
        sigma.real = link.T @ np.ascontiguousarray(t.real)
        sigma.imag = link.T @ np.ascontiguousarray(t.imag)
    return a, sigma


def _propagate(block, sigma, indices, transfers, density, weight, trace):
    # Factor Gamma = U diag(sign) U^H without a rank cutoff. Keep negative
    # roundoff components to reproduce the supplied discrete self-energy.
    values, vectors = eigh(broadening(sigma), driver="evd")
    sign = np.sign(values)
    waves = _solve(block - sigma, vectors * np.sqrt(abs(values)))
    k = np.count_nonzero(values < 0)
    groups = ((slice(0, k), -1), (slice(k, None), 1))
    for i in indices:
        if i != indices.start:
            waves = transfers[i] @ waves
            transfers[i] = None
        for columns, polarity in groups:
            part = waves[:, columns]
            if part.size:
                factor = weight if polarity == 1 else -weight
                # Re(P P^H) = [Re P, Im P] [Re P, Im P]^T.
                x = np.asfortranarray(np.column_stack((part.real, part.imag)))
                if trace is not None:
                    trace[i] += polarity * np.vdot(x.T, x.T)
                if len(density) == 1:
                    acc = density[0]
                    acc[i] = dsyrk(factor[0], x, beta=1., c=acc[i], overwrite_c=1)
                else:
                    gram = np.zeros_like(density[0][i])
                    gram = dsyrk(1., x, c=gram, overwrite_c=1).ravel(order="F")
                    for acc, scale in zip(density, factor):
                        daxpy(gram, acc[i].ravel(order="F"), a=scale)
    return waves, sign


def real_split_density(energies, weights, onsite, coupling, left, right, split, *,
                       capture=None, spectral_trace=None):
    """Real part of split_injection for real Hamiltonians and real site projectors.

    The inward solves and outgoing amplitudes are complex. Propagating
    amplitudes instead of square spectral matrices saves work in wide leads.
    Weights of shape (energies, rules) return one block list per rule.
    Optional capture[i] receives the incoming retarded self-energy at cell i
    from the left for i < split and from the right otherwise.
    spectral_trace receives the unweighted injected spectral trace per energy
    and cell, before the split sign, spin factor and quadrature weights.
    """
    n = len(onsite)
    if not 0 < split < n or np.iscomplexobj(energies) or np.iscomplexobj(weights):
        raise ValueError("expected a real quadrature and an interior cut")
    if any(np.iscomplexobj(x) for x in (*onsite, *coupling)):
        raise ValueError("real hopping and onsite blocks required")
    weights = np.asarray(weights)
    if weights.ndim not in (1, 2) or not weights.size:
        raise ValueError("expected one or more sets of quadrature weights")
    rules = weights[:, None] if weights.ndim == 1 else weights
    if spectral_trace is not None:
        if (spectral_trace.shape != (len(energies), n) or spectral_trace.dtype != np.float64
                or not spectral_trace.flags.writeable):
            raise ValueError("expected a writable float64 trace per energy and cell")
        spectral_trace.fill(0.)
    if capture is not None:
        for i, out in capture.items():
            if (not 0 <= i < n or out.shape != (len(energies), *onsite[i].shape)
                    or out.dtype != np.complex128 or not out.flags.writeable):
                raise ValueError("expected a writable complex128 self-energy buffer per selected cell")
    density = [[np.zeros(h.shape, order="F") for h in onsite] for _ in range(rules.shape[1])]
    transmission = np.empty(len(energies))
    for j, (e, weight, l, r) in enumerate(zip(energies, rules, left, right, strict=True)):
        transfers = [None] * n
        save = None if capture is None else {i: out[j] for i, out in capture.items()}
        a, sr = _advance(e, onsite, coupling, l, range(split), transfers, save)
        b, sl = _advance(e, onsite, coupling, r, range(n-1, split-1, -1), transfers, save)
        trace = None if spectral_trace is None else spectral_trace[j]
        x, sign = _propagate(a, sl, range(split-1, -1, -1), transfers, density, -weight, trace)
        transmission[j] = np.einsum("ij,ij,j->", x.conj(), broadening(l) @ x, sign).real
        _propagate(b, sr, range(split, n), transfers, density, weight, trace)
    for rule in density:
        for block in rule:
            block += np.triu(block, 1).T
    return (density[0] if weights.ndim == 1 else density), transmission
