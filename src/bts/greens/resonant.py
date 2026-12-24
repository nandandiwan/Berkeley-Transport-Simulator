"""Real-axis charge quadrature guided by poles of a retarded Green function."""
import warnings

import numpy as np
from scipy.optimize import nnls


def resonance_candidates(energy, onsite, links, left, right, *, slopes=None, count=8):
    """Nearby complex energies and per-block norms of open-system Ritz vectors.

    Solve A(E) u = (E - z) [I - Σ'(E)] u with one block factorization.
    Omit slopes to freeze the contacts. Recenter and check candidates before
    using them, especially near lead thresholds. The norms are not occupations.
    """
    from scipy.sparse.linalg import LinearOperator, eigs
    from .response import _factor, _solve

    ends = np.cumsum([len(h) for h in onsite])
    if (not len(ends) or len(links) != len(ends)-1 or not 0 < count < ends[-1]-1
            or not np.isreal(energy) or not np.isfinite(energy)):
        raise ValueError("need a real shift, a connected block chain and 0 < count < size - 1")
    if slopes is not None:
        dl, dr = slopes
        if dl.shape != left.shape or dr.shape != right.shape:
            raise ValueError("contact derivatives must match the terminal self-energies")
    hopping = [np.asarray(w, complex) for w in links]
    factors = _factor(energy, onsite, hopping, left, right)

    def action(x):
        rhs = np.split(x.copy(), ends[:-1])
        if slopes is not None:
            rhs[0] -= dl @ x[:len(dl)]
            rhs[-1] -= dr @ x[-len(dr):]
        return np.concatenate(_solve(factors, hopping, rhs))

    n = int(ends[-1])
    op = LinearOperator((n, n), matvec=action, dtype=np.complex128)
    initial = np.random.default_rng(449).standard_normal(n).astype(complex)
    values, vectors = eigs(op, k=count, which="LM", v0=initial, tol=2e-9, ncv=min(n, 2*count+6))
    order = np.argsort(-abs(values))
    weights = np.add.reduceat(abs(vectors)**2, np.r_[0, ends[:-1]], axis=0)
    return energy - 1/values[order], weights[:, order]


class UnresolvedFit(RuntimeError):
    """The retarded samples did not resolve the rational approximation."""


def retarded_poles(z, trace, bounds, *, rtol=1e-10, max_terms=32):
    """Find narrow lower-half-plane poles on one panel between lead thresholds.

    Only the retarded probe is continued. Its residues are not occupations.
    """
    from scipy.interpolate import AAA

    z, trace = np.asarray(z), np.asarray(trace)
    a, b = bounds
    if (z.ndim != 1 or len(z) < 6 or trace.shape != z.shape or
            not np.isfinite([z, trace]).all() or not np.isfinite([a,b]).all() or
            not np.all(np.diff(z.real) > 0) or not a < z.real[0] or not z.real[-1] < b or
            np.any(z.imag < 0)):
        raise ValueError("expected ordered retarded samples within one energy panel")
    if np.ptp(trace.real) == np.ptp(trace.imag) == 0:
        return np.empty(0, dtype=complex)
    mid, half = (a+b)/2, (b-a)/2
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="AAA failed to converge", category=RuntimeWarning)
        try:
            fit = AAA((z-mid)/half, trace, rtol=rtol, max_terms=min(max_terms, (len(z)+1)//2))
        except RuntimeWarning as exc:
            raise UnresolvedFit(f"unresolved retarded fit on [{a:g}, {b:g}]") from exc
    p = fit.poles()
    inside = (abs(p.real) < 1) & (p.imag < 0) & (p.imag > -.2)
    return mid + half * np.sort_complex(p[inside])


def resonant_rule(bounds, poles, order):
    """Positive open rule preserving polynomial moments and each pole pair.

    Add points around resonances to a nested cosine grid. Fit the real and
    imaginary Cauchy kernels, including dispersive interference terms. A
    positive floor retains all nodes for independent higher-order checks.
    """
    a, b = bounds
    p = np.asarray(poles, dtype=complex)
    if (not np.isfinite([a,b]).all() or not a < b or p.ndim != 1 or
            not np.isfinite(p).all() or np.any(p.imag >= 0) or
            np.any((p.real <= a) | (p.real >= b)) or order < 8 or order & (order-1)):
        raise ValueError("need lower-half-plane poles inside the panel and power-of-two order >= 8")
    mid, half = (a+b)/2, (b-a)/2
    nodes = mid - half*np.cos(np.pi*(np.arange(1,order)/order))
    local = p.real[:,None] + p.imag[:,None]*np.array([-1.,0.,1.])
    nodes = np.union1d(nodes, local[(local > a) & (local < b)])
    x, p = (nodes-mid)/half, (p-mid)/half
    degree = order//2
    leg = np.polynomial.legendre.legvander(x, degree)
    gamma = -p.imag
    f = gamma/(x[:,None]-p)
    moment = gamma*(np.log(1-p)-np.log(-1-p))
    mat = np.column_stack([leg, f.real, f.imag]).T
    rhs = np.r_[2., np.zeros(degree), moment.real, moment.imag]
    prior = np.diff(np.r_[-1., (x[1:]+x[:-1])/2, 1.])
    scale = np.sqrt(prior)
    weights = prior + scale*np.linalg.lstsq(mat*scale, rhs-mat@prior, rcond=1e-13)[0]
    if np.any(weights <= 0):
        floor = 1e-7*prior
        positive, _ = nnls(mat, rhs-mat@floor, maxiter=10*len(x))
        weights = positive + floor
    if not np.allclose(mat@weights, rhs, rtol=1e-9, atol=2e-12) or np.any(weights <= 0):
        raise ValueError("cannot resolve pole moments at this order")
    return nodes, half*weights
