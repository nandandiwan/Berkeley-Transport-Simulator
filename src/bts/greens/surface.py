"""Periodic surface Green function: decimation with a checked Schur fallback."""
import numpy as np
from scipy.linalg import ordqz, solve


def _schur_surface(d, a, b):
    """Stable subspace of ``a F^2 - d F + b = 0``, without inverting hopping."""
    m = len(d)
    eye, zero = np.eye(m), np.zeros((m, m))
    lhs = np.block([[d, -b], [eye, zero]])
    rhs = np.block([[a, zero], [zero, eye]])
    _, _, alpha, beta, _, vectors = ordqz(lhs, rhs, sort="iuc", output="complex", check_finite=False)
    if np.count_nonzero(abs(alpha) < abs(beta)) != m:
        raise RuntimeError("lead Schur decomposition could not separate decaying modes")
    upper, lower = vectors[:m, :m], vectors[m:, :m]
    transfer = solve(lower.T, upper.T, check_finite=False).T
    return solve(d-a@transfer, eye, check_finite=False)


def _dyson_error(d, a, b, g):
    return np.max(abs((d-a@g@b)@g-np.eye(g.shape[-1])), axis=(-2, -1))


def _invalid_surface(z, d, a, b, g, *, strict=False):
    raw = _dyson_error(d, a, b, g)
    # Surface poles can make G large: use the backward error of the Dyson solve.
    scale = 1+np.linalg.norm(d-a@g@b, np.inf, axis=(-2, -1))*np.linalg.norm(g, np.inf, axis=(-2, -1))
    error = raw/scale
    bad = ~np.isfinite(error) | (error > 1e-11)
    if strict:
        bad |= raw > 1e-7
    good = np.flatnonzero(~bad)
    if len(good):
        spectral = 1j*(g[good]-g[good].conj().swapaxes(-1, -2))*np.sign(z[good].imag)[:, None, None]
        eigenvalues = np.linalg.eigvalsh(spectral)
        bad[good] |= eigenvalues[:, 0] < -1e-8*np.maximum(1., abs(eigenvalues).max(1))
    return bad, error


def surface_green(z, h, a, b, *, overlap=None, tolerance=1e-14, max_iterations=300, method="auto",
                  both=False):
    """Batched over the spectral points ``z`` (E,).

    ``h`` is the lead cell, (m, m) or (E, m, m); ``a`` couples the surface cell to the
    next cell into the bulk and ``b`` is the reverse coupling.  ``overlap`` is an optional
    ``(s, sa, sb)`` for a non-orthogonal basis.  Works for electrons (``z = E + i eta``)
    and phonons (``z = (omega + i eta)^2`` with the dynamical matrix as ``h``).
    ``method="auto"`` checks Dyson's equation and falls back to LAPACK's ordered
    generalized Schur decomposition if decimation loses accuracy. It never increases eta.
    With ``both=True``, also return the opposite face (a and b interchanged)
    from the same decimation. Each face is checked independently.
    """
    z = np.asarray(z, complex)
    zs = z[:, None, None]
    if overlap is None:
        es = zs*np.eye(np.shape(h)[-1])-h
        alpha = np.broadcast_to(a, es.shape).astype(complex).copy()
        beta = np.broadcast_to(b, es.shape).astype(complex).copy()
    else:
        s, sa, sb = overlap
        es = zs*s-h
        alpha, beta = a-zs*sa, b-zs*sb
    if method not in ("auto", "decimation", "schur"):
        raise ValueError('surface method must be "auto", "decimation", or "schur"')
    d, original_a, original_b = es.copy(), alpha.copy(), beta.copy()
    result = np.full_like(d, np.nan)
    if both:
        opposite = np.full_like(d, np.nan)
        reverse = es.copy()
    if method != "schur":
        e = es.copy()
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                for _ in range(max_iterations):
                    g = np.linalg.inv(e)
                    ga, gb = g@alpha, g@beta
                    forward, backward = alpha@gb, beta@ga
                    es = es-forward
                    if both:
                        reverse = reverse-backward
                    e = e-backward-forward
                    alpha, beta = alpha@ga, beta@gb
                    if max(np.abs(alpha).max(), np.abs(beta).max()) < tolerance:
                        result = np.linalg.inv(es)
                        if both:
                            opposite = np.linalg.inv(reverse)
                        break
        except (np.linalg.LinAlgError, FloatingPointError):
            pass
    checked = _check_surface(z, d, original_a, original_b, result, method)
    if both:
        return checked, _check_surface(z, d, original_b, original_a, opposite, method)
    return checked


def _check_surface(z, d, original_a, original_b, result, method):
    bad, error = _invalid_surface(z, d, original_a, original_b, result, strict=True)
    if method == "decimation" and bad.any():
        raise RuntimeError("lead decimation failed its Dyson residual check")
    for i in np.flatnonzero(bad):
        result[i] = _schur_surface(d[i], original_a[i], original_b[i])
    bad, error = _invalid_surface(z, d, original_a, original_b, result)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise RuntimeError(f"surface Green function failed Dyson/causality check at {z[i]} "
                           f"(scaled residual {error[i]:.3e}, |G|max {abs(result[i]).max():.3e})")
    return result


def lead_self_energies(z, h_first, h_last, w_first, w_last):
    """Self-energies of the leads that continue the first and last cell.

    ``w_first`` and ``w_last`` are the couplings from a cell to the next one (towards
    the right) at the two ends.
    """
    wd_first, wd_last = np.conj(np.swapaxes(w_first, -1, -2)), np.conj(np.swapaxes(w_last, -1, -2))
    left = surface_green(z, h_first, wd_first, w_first)
    right = surface_green(z, h_last, w_last, wd_last)
    return wd_first@left@w_first, w_last@right@wd_last
