"""Mode-space basis that also reproduces the evanescent (complex-k) states in the gap.

A Bloch-window basis reproduces the real bands inside its window, but its
projected Hamiltonian still has unphysical *evanescent* solutions: branches of
the complex band structure that decay more slowly than any true state and
therefore dominate tunnelling.  ``build_tunnelling_basis``

1. adds the true evanescent states with ``|Im k| < kappa_add`` at energies
   across the gap (low-rank part of their residual outside the window basis);
2. adds vectors, one at a time, that minimize a smooth count of all complex-band
   solutions with ``|Im k| < kappa_clean`` at gap energies plus the filtered
   count of real-k states in the window (basis.py), until every remaining
   solution has a full-space partner.

``kappa`` is in inverse cells.  Real (time-reversal symmetric) Hamiltonians only.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.linalg as sl
from scipy.optimize import minimize

from .basis import WindowBasis, _FullBands, bloch_hamiltonian, find_spurious


def complex_bands(h0, w, energy, *, kappa_max=3., vectors=False):
    """Solutions ``lambda = exp(ik)`` of ``(E - h0 - w lambda - w^+ / lambda) psi = 0``
    with ``|ln|lambda|| < kappa_max``, sorted by decay rate."""
    n = len(h0)
    eye, zero = np.eye(n), np.zeros((n, n))
    a = np.block([[zero, eye], [-w.conj().T, energy*eye-h0]])
    b = np.block([[eye, zero], [zero, w]])
    lam, vec = sl.eig(a, b)
    ok = np.isfinite(lam) & (np.abs(lam) > 0)
    kappa = np.full(len(lam), np.inf)
    kappa[ok] = np.abs(np.log(np.abs(lam[ok])))
    keep = np.where(kappa < kappa_max)[0]
    keep = keep[np.argsort(kappa[keep])]
    if not vectors:
        return lam[keep]
    psi = vec[:n, keep]
    return lam[keep], psi/np.linalg.norm(psi, axis=0)


def _full_bands_at(args):
    h0, w, energy, kappa_max = args
    return complex_bands(h0, w, energy, kappa_max=kappa_max, vectors=True)


def _reduced_bands_at(args):
    hr, wr, energy, kappa_max = args
    return complex_bands(hr, wr, energy, kappa_max=kappa_max, vectors=True)


def unmatched_evanescent(h0, w, U, energies, reference, kappa, *, tolerance=.03, pool=None):
    """Reduced complex-band solutions with ``|Im k| < kappa`` and no full partner.

    Returns ``([(energy, lambda, coefficients), ...], error)`` with ``error`` the
    largest deviation of the slowest decay rate from the full one.
    """
    hr, wr = U.T@h0@U, U.T@w@U
    jobs = [(hr, wr, e, kappa) for e in energies]
    reduced = list(pool.map(_reduced_bands_at, jobs)) if pool else [_reduced_bands_at(j) for j in jobs]
    bad, worst = [], 0.
    for energy, (lam_full, _), (lam, coefficients) in zip(energies, reference, reduced):
        lam_full = lam_full[np.abs(np.log(np.abs(lam_full))) < kappa+3*tolerance]
        for value, c in zip(lam, coefficients.T):
            distance = np.abs(np.log(value)-np.log(lam_full)) if len(lam_full) else np.array([np.inf])
            distance = np.minimum(distance, np.abs(distance-2*np.pi))
            if distance.min() > tolerance:
                bad.append((float(energy), value, c))
        full_rate = np.sort(np.abs(np.log(np.abs(lam_full))))
        rate = np.sort(np.abs(np.log(np.abs(lam))))
        if len(rate) and len(full_rate):
            worst = max(worst, abs(rate[0]-full_rate[0]))
    return bad, worst


def _trial_space(h0, w, U):
    project = lambda x: x-U@(U.T@x)
    xi, s, _ = np.linalg.svd(np.hstack([project(h0@U), project(w@U), project(w.T@U)]),
                             full_matrices=False)
    return xi[:, s > 1e-8*s[0]]


class _Objective:
    """Soft evanescent count + filtered real-k window count for one bordering vector.

    Built from plain arrays so it can be sent to worker processes.
    """

    def __init__(self, h0, w, U, xi, window, momenta, energies, kappa, width, smoothing=.03, nz=8):
        self.r, self.n = U.shape[1], xi.shape[1]
        self.huu, self.wuu = U.T@h0@U, U.T@w@U
        self.hu0, self.huw, self.hud = U.T@h0@xi, U.T@w@xi, U.T@w.T@xi
        self.xx0, self.xxw = xi.T@h0@xi, xi.T@w@xi
        self.energies, self.kappa, self.width, self.smoothing = energies, kappa, width, smoothing
        lo, hi = window
        center, radius = .5*(lo+hi), .5*(hi-lo)
        theta = np.pi*(np.arange(nz)+.5)/nz
        nodes, weights = center+radius*np.exp(1j*theta), -2*radius*np.exp(1j*theta)/nz
        A, B, eye = [], [], np.eye(self.n)
        for q in momenta:
            hq = bloch_hamiltonian(h0, w, q)
            energy, vectors = np.linalg.eigh(U.T@hq@U)
            hx = hq@xi
            xhx, b = xi.T@hx, vectors.conj().T@(U.T@hx)
            for z, weight in zip(nodes, weights):
                g = 1/(energy-z)
                A.append(xhx-z*eye-(b.conj().T*g)@b)
                B.append(weight*(eye+(b.conj().T*g**2)@b))
        A, B = np.array(A), np.array(B)
        self.terms = len(A)
        self.A = (.5*(A+A.transpose(0, 2, 1))).reshape(self.terms*self.n, self.n)
        self.B = (.5*(B+B.transpose(0, 2, 1))).reshape(self.terms*self.n, self.n)

    def _window(self, c):
        Ac, Bc = (self.A@c).reshape(self.terms, self.n), (self.B@c).reshape(self.terms, self.n)
        a, b = Ac@c, Bc@c
        d = np.abs(a)**2+self.smoothing**2
        value = (b*a.conj()/d).sum().real
        gradient = (2*Bc*(a.conj()/d)[:, None]+2*Ac.conj()*(b/d)[:, None]
                    - 4*(b*a.conj()/d**2)[:, None]*(a.conj()[:, None]*Ac).real).sum(0).real
        return float(value), gradient

    def _evanescent(self, c):
        r, N = self.r, self.r+1
        h, ww = np.zeros((N, N)), np.zeros((N, N))
        h[:r, :r], ww[:r, :r] = self.huu, self.wuu
        h[:r, r] = h[r, :r] = self.hu0@c
        h[r, r] = c@self.xx0@c
        ww[:r, r], ww[r, :r], ww[r, r] = self.huw@c, self.hud@c, c@self.xxw@c
        eye, zero = np.eye(N), np.zeros((N, N))
        b = np.block([[eye, zero], [zero, ww]])
        total, gh, gw = 0., np.zeros((N, N)), np.zeros((N, N))
        for energy in self.energies:
            a = np.block([[zero, eye], [-ww.T, energy*eye-h]])
            lam, left, right = sl.eig(a, b, left=True, right=True)
            ok = np.isfinite(lam) & (np.abs(lam) > 1e-12)
            log = np.where(ok, np.log(np.abs(np.where(ok, lam, 1.))), np.inf)
            f = 1/(1+np.exp(np.clip((np.abs(log)-self.kappa)/self.width, -50, 50)))
            total += f[ok].sum()
            slope = -f*(1-f)/self.width*np.sign(log)
            index = np.where(ok & (np.abs(slope) > 1e-9))[0]
            W, Wl = np.zeros((2*N, 2*N), complex), np.zeros((2*N, 2*N), complex)
            done = np.zeros(len(index), bool)
            for position, i in enumerate(index):
                if done[position]:
                    continue
                group = index[np.abs(lam[index]-lam[i]) < 1e-7*abs(lam[i])]   # degenerate cluster
                done[np.isin(index, group)] = True
                X, Y = right[:, group], left[:, group]
                M = X@np.linalg.solve(Y.conj().T@b@X, Y.conj().T)
                W += slope[i]/lam[i]*M
                Wl += slope[i]*M
            gh += (-W[N:, N:]).real.T
            gw += (-W[:N, N:]).real+(-Wl[N:, N:]).real.T
        gradient = (self.hu0.T@(gh[:r, r]+gh[r, :r])+2*gh[r, r]*(self.xx0@c)
                    + self.huw.T@gw[:r, r]+self.hud.T@gw[r, :r]+gw[r, r]*((self.xxw+self.xxw.T)@c))
        return float(total), gradient

    def __call__(self, x):
        norm = np.linalg.norm(x)
        c = x/norm
        f1, g1 = self._evanescent(c)
        f2, g2 = self._window(c)
        g = g1+g2
        return f1+f2, (g-(g@c)*c)/norm


def _minimize(args):
    objective, start, iterations = args
    return minimize(objective, start, jac=True, method="L-BFGS-B", options=dict(maxiter=iterations))


def build_tunnelling_basis(h0, w, initial, gap, *, energies=24, edge=.02, kappa=None,
                           residual_tolerance=.03, tolerance=5e-3, match_tolerance=.03,
                           check_nk=41, optimize_nk=12, max_added=120, iterations=60,
                           workers=8, callback=None):
    """Extend the clean window basis ``initial`` (a WindowBasis) to the evanescent states.

    ``gap = (valence_max, conduction_min)``; ``kappa`` (inverse cells) is the decay
    rate below which the complex bands must be exact; by default 3% above the
    largest decay rate of the slowest true branch in the gap.
    """
    h0, w = np.asarray(h0), np.asarray(w)
    U = np.asarray(initial.U)
    if any(np.iscomplexobj(x) and np.abs(np.imag(x)).max() > 1e-12 for x in (h0, w, U)):
        raise ValueError("the tunnelling basis needs a real Hamiltonian and basis")
    h0, w, U = np.real(h0), np.real(w), np.real(U)
    window = tuple(initial.window)
    grid = np.linspace(gap[0]+edge, gap[1]-edge, int(energies))
    momenta, optimize = np.linspace(0, np.pi, check_nk), np.linspace(0, np.pi, optimize_nk)
    bands = _FullBands(h0, w)
    history = []
    with ProcessPoolExecutor(workers) as pool:
        reference = list(pool.map(_full_bands_at, [(h0, w, e, 3.) for e in grid]))
        slowest = max(np.abs(np.log(np.abs(lam))).min() for lam, _ in reference)
        kappa = 1.03*slowest if kappa is None else float(kappa)
        residual = []
        for lam, psi in reference:
            p = psi[:, np.abs(np.log(np.abs(lam))) < kappa+.1]
            p = p-U@(U.T@p)
            residual += [p.real, p.imag]
        u, s, _ = np.linalg.svd(np.hstack(residual), full_matrices=False)
        U = np.hstack([U, u[:, s > residual_tolerance*s[0]]])
        U, _ = np.linalg.qr(U)
        for _ in range(max_added+1):
            bad, error = find_spurious(h0, w, U, window, momenta, tolerance=tolerance, full_bands=bands)
            evanescent, rate_error = unmatched_evanescent(h0, w, U, grid, reference, kappa,
                                                          tolerance=match_tolerance, pool=pool)
            history.append(dict(rank=int(U.shape[1]), spurious=len(bad), band_error=error,
                                unphysical_evanescent=len(evanescent), decay_rate_error=rate_error,
                                kappa=kappa))
            if callback is not None:
                callback(history[-1])
            if not bad and not evanescent:
                return WindowBasis(U=U, window=window, band_error=error, spurious=0,
                                   history=tuple(initial.history)+tuple(history))
            xi = _trial_space(h0, w, U)
            objective = _Objective(h0, w, U, xi, window, optimize, grid[1::3], kappa, .1)
            starts = [xi.T@((h0+w*value+w.T/value)@(U@c))
                      for _, value, c in sorted(evanescent, key=lambda item: abs(np.log(abs(item[1]))))[:6:2]]
            middle = .5*(window[0]+window[1])
            for k, e in sorted(bad, key=lambda item: abs(item[1]-middle))[:1]:
                hq = bloch_hamiltonian(h0, w, k)
                energy, vectors = np.linalg.eigh(U.T@hq@U)
                starts.append(xi.T@(hq@(U@vectors[:, np.argmin(np.abs(energy-e))])))
            jobs = [(objective, x/np.linalg.norm(x), iterations)
                    for start in starts for x in (start.real, start.imag) if np.linalg.norm(x) > 1e-8]
            best = min(pool.map(_minimize, jobs), key=lambda result: result.fun)
            vector = xi@(best.x/np.linalg.norm(best.x))
            vector -= U@(U.T@vector)
            U = np.hstack([U, (vector/np.linalg.norm(vector))[:, None]])
    raise RuntimeError(f"unphysical states remain after adding {max_added} vectors: {history[-1]}")
