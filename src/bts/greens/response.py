"""Ballistic charge derivatives with fixed reservoir self-energies and basis."""
import numpy as np
from scipy.linalg import lu_factor, lu_solve

from .recursion import broadening


def contour_response(z, onsite, links, left, right, perturbation):
    """Diagonal blocks of G B G for a block-diagonal perturbation B.

    Differentiate the two sweeps of the retarded recursion. By cyclicity of
    trace the same operation propagates an observable back to all onsite blocks.
    """
    forward = []
    sigma, dsigma = left, 0.
    for i, (h, b) in enumerate(zip(onsite, perturbation, strict=True)):
        a = z*np.eye(len(h), dtype=complex) - h - sigma
        if i == len(onsite)-1:
            a -= right
        g = np.linalg.inv(a)
        dg = g @ (b + dsigma) @ g
        forward.append((g, dg))
        if i < len(links):
            w = links[i]
            sigma = w.conj().T @ (g @ w)
            dsigma = w.conj().T @ (dg @ w)

    full, delta = forward.pop()
    out = [delta]
    for w in reversed(links):
        g, dg = forward.pop()
        t, u = g @ w, w.conj().T @ g
        delta = dg + (dg @ w) @ (full @ u) + t @ (delta @ u + full @ (w.conj().T @ dg))
        full = g + (t @ full) @ u
        out.append(delta)
    return out[::-1]


def _factor(e, onsite, links, left, right):
    """Block LU factors shared by the contact columns and the response solve."""
    factors = []
    for i, h in enumerate(onsite):
        a = e*np.eye(len(h), dtype=complex) - h
        if i == 0:
            a -= left
        else:
            w = links[i-1]
            a -= w.conj().T @ lu_solve(factors[-1], w)
        if i == len(onsite)-1:
            a -= right
        factors.append(lu_factor(a))
    return factors


def _solve(factors, links, rhs, *, adjoint=False):
    """Overwrite a list of block right-hand sides with G rhs or G† rhs."""
    trans = 2 if adjoint else 0
    for i, w in enumerate(links):
        rhs[i+1] += w.conj().T @ lu_solve(factors[i], rhs[i], trans=trans)
    for i in reversed(range(len(factors))):
        if i < len(links):
            rhs[i] += links[i] @ rhs[i+1]
        rhs[i] = lu_solve(factors[i], rhs[i], trans=trans)
    return rhs


def _split_tangent(e, onsite, links, left, right, split, perturbation):
    """Differentiate the split elimination, keeping only cut-width columns outside."""
    n = len(onsite)
    transfers = [None]*n

    def inward(indices, sigma):
        dsigma = 0.
        for i in indices:
            w = links[i] if indices.step == 1 else links[i-1].conj().T
            a = e*np.eye(len(onsite[i]), dtype=complex) - onsite[i] - sigma
            b = perturbation[i] + dsigma
            lu = lu_factor(a)
            t = lu_solve(lu, w)
            dt = lu_solve(lu, b @ t)
            transfers[i] = t, dt
            sigma = w.conj().T @ t
            dsigma = w.conj().T @ dt
        return a, b, sigma, dsigma

    a, da, sl, dl = inward(range(split), left)
    b, db, sr, dr = inward(range(n-1, split-1, -1), right)
    out = [None]*n

    def outward(indices, block, shift, sigma, dsigma, sign):
        x = np.linalg.inv(block - sigma)
        dx = x @ (shift + dsigma) @ x
        gamma, dgamma = sign*broadening(sigma), sign*broadening(dsigma)
        for i in indices:
            if i != indices.start:
                t, dt = transfers[i]
                dx = dt @ x + t @ dx
                x = t @ x
            transfers[i] = None
            y = (dx @ gamma + .5*(x @ dgamma)) @ x.conj().T
            out[i] = y + y.conj().T

    outward(range(split-1, -1, -1), a, da, sr, dr, -1)
    outward(range(split, n), b, db, sl, dl, 1)
    return out


def split_response(e, onsite, links, left, right, split, perturbation, *, adjoint=False):
    """Directional derivative or real trace adjoint of one split-injection energy.

    The charge on each side uses only the remote contact. The tangent
    differentiates its embedding at the cut. The adjoint uses full contact
    columns to propagate a masked observation back through both sides.
    The returned Hermitian blocks exclude energy weights and degeneracy.
    """
    if not 0 < split < len(onsite) or len(links) != len(onsite)-1 or np.iscomplexobj(e):
        raise ValueError("expected a real energy and an interior split")
    if len(perturbation) != len(onsite):
        raise ValueError("one perturbation block required per onsite")
    if not adjoint:
        return _split_tangent(e, onsite, links, left, right, split, perturbation)
    n, m = len(left), len(right)
    factors = _factor(e, onsite, links, left, right)
    rhs = [np.zeros((len(h), n+m), complex) for h in onsite]
    rhs[0][:, :n] = np.eye(n)
    rhs[-1][:, n:] = np.eye(m)
    columns = _solve(factors, links, rhs)
    gl, gr = broadening(left), broadening(right)

    rhs = []
    for i, (b, c) in enumerate(zip(perturbation, columns, strict=True)):
        y = np.zeros_like(c)
        if i < split:
            y[:, n:] = -b @ (c[:, n:] @ gr)
        else:
            y[:, :n] = b @ (c[:, :n] @ gl)
        rhs.append(y)
    response = _solve(factors, links, rhs, adjoint=True)
    for i, (c, y) in enumerate(zip(columns, response)):
        block = c @ y.conj().T
        response[i] = block + block.conj().T
    return response
