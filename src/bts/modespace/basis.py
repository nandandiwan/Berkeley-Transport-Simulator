"""Energy-window mode-space basis for a periodic wire cell.

The basis is the span of Bloch states inside an energy window, followed by the
removal of unphysical branches of the projected band structure (Mil'nikov, Mori
and Kamakura, PRB 85, 035317 (2012); Shin, J. Appl. Phys. 130, 104303 (2021)).

Conventions: ``H(k) = H0 + W exp(ik) + W^+ exp(-ik)`` with ``W = H_{n,n+1}``,
orthogonal orbitals.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


def bloch_hamiltonian(h0, w, k):
    return h0 + w*np.exp(1j*k) + w.conj().T*np.exp(-1j*k)


@dataclass(frozen=True)
class WindowBasis:
    """Orthonormal columns ``U`` (orbitals x modes) and construction evidence."""

    U: np.ndarray
    window: tuple
    band_error: float
    spurious: int
    history: tuple = ()

    @property
    def rank(self):
        return self.U.shape[1]


def bloch_window_states(h0, w, window, *, nk=9, svd_tolerance=1e-6):
    """Orthonormalized Bloch states with energies inside ``window``.

    ``nk`` points sample ``[0, pi]``; the ``-k`` partners are added explicitly.
    A real Hamiltonian gives a real basis.
    """
    lo, hi = window
    real = not (np.iscomplexobj(h0) and np.abs(np.imag(h0)).max() > 1e-12
                or np.iscomplexobj(w) and np.abs(np.imag(w)).max() > 1e-12)
    columns = []
    for k in np.linspace(0, np.pi, nk):
        energy, vectors = np.linalg.eigh(bloch_hamiltonian(h0, w, k))
        columns.append(vectors[:, (energy >= lo) & (energy <= hi)])
        if not real and 0 < k < np.pi:
            energy, vectors = np.linalg.eigh(bloch_hamiltonian(h0, w, -k))
            columns.append(vectors[:, (energy >= lo) & (energy <= hi)])
    stack = np.hstack(columns)
    if stack.shape[1] == 0:
        raise ValueError("no Bloch state lies inside the requested window")
    if real:
        stack = np.hstack([stack.real, stack.imag])
    u, s, _ = np.linalg.svd(stack, full_matrices=False)
    return u[:, s > svd_tolerance*s[0]]


class _FullBands:
    """Cache of full-cell eigenvalues at the checking momenta."""

    def __init__(self, h0, w):
        self.h0, self.w, self.cache = h0, w, {}

    def __call__(self, k):
        key = round(float(k), 12)
        if key not in self.cache:
            self.cache[key] = np.linalg.eigvalsh(bloch_hamiltonian(self.h0, self.w, k))
        return self.cache[key]


def find_spurious(h0, w, U, window, momenta, *, tolerance=5e-3, full_bands=None):
    """Projected eigenvalues inside the window that have no full partner.

    Returns ``([(k, energy), ...], band_error)`` where ``band_error`` is the
    largest distance from a full in-window eigenvalue to the projected spectrum.
    Both tests exclude a ``tolerance`` strip at the window edges.
    """
    lo, hi = window
    full_bands = full_bands or _FullBands(h0, w)
    hr, wr = U.conj().T@h0@U, U.conj().T@w@U
    bad, worst = [], 0.
    for k in momenta:
        full, reduced = full_bands(k), np.linalg.eigvalsh(bloch_hamiltonian(hr, wr, k))
        inside = reduced[(reduced > lo+tolerance) & (reduced < hi-tolerance)]
        if len(inside):
            distance = np.abs(inside[:, None]-full[None, :]).min(1)
            bad += [(float(k), float(e)) for e in inside[distance > tolerance]]
        target = full[(full > lo+tolerance) & (full < hi-tolerance)]
        if len(target):
            worst = max(worst, float(np.abs(target[:, None]-reduced[None, :]).min(1).max()))
    return bad, worst


def _add_vector(h0, w, U, window, momenta, seeds, *, nz=8, rng=None, maxiter=150):
    """One basis vector minimizing the filtered in-window state count.

    Bordering the projected ``h(q)`` by a vector ``xi c`` changes the trace of
    its resolvent by ``(1 + b^+ g^2 b)/(a - z - b^+ g b)``; integrating over a
    contour around the window counts the states added to (or removed from) it.
    """
    lo, hi = window
    center, radius = .5*(lo+hi), .5*(hi-lo)
    theta = np.pi*(np.arange(nz)+.5)/nz
    nodes = center+radius*np.exp(1j*theta)
    weights = -2*radius*np.exp(1j*theta)/nz
    project = lambda x: x-U@(U.conj().T@x)
    trial = np.hstack([project(h0@U), project(w@U), project(w.conj().T@U)])
    if not np.iscomplexobj(U):
        trial = np.hstack([trial.real, trial.imag])
    xi, s, _ = np.linalg.svd(trial, full_matrices=False)
    xi = xi[:, s > 1e-8*s[0]]
    n = xi.shape[1]
    if n == 0:
        raise RuntimeError("the projected Hamiltonian is already closed; no trial space")
    A, B = [], []
    eye = np.eye(n)
    for q in momenta:
        hq = bloch_hamiltonian(h0, w, q)
        energy, vectors = np.linalg.eigh(U.conj().T@hq@U)
        hx = hq@xi
        xhx = xi.conj().T@hx
        b = vectors.conj().T@(U.conj().T@hx)
        for z, weight in zip(nodes, weights):
            g = 1/(energy-z)
            A.append(xhx-z*eye-(b.conj().T*g)@b)
            B.append(weight*(eye+(b.conj().T*g**2)@b))
    A, B = np.array(A), np.array(B)

    def objective(x):
        c = x[:n]+1j*x[n:]
        Ac, Bc = A@c, B@c
        a = np.einsum("i,ki->k", c.conj(), Ac)
        bb = np.einsum("i,ki->k", c.conj(), Bc)
        ratio = bb/a
        Ah = np.einsum("kji,j->ki", A.conj(), c)
        Bh = np.einsum("kji,j->ki", B.conj(), c)
        grad = ((Bc-ratio[:, None]*Ac)/a[:, None]
                + (Bh-ratio.conj()[:, None]*Ah)/a.conj()[:, None]).sum(0)
        return float(np.real(ratio.sum())), np.concatenate([grad.real, grad.imag])

    starts = []
    for k, e in seeds:
        hq = bloch_hamiltonian(h0, w, k)
        energy, vectors = np.linalg.eigh(U.conj().T@hq@U)
        ritz = U@vectors[:, np.argmin(np.abs(energy-e))]
        c0 = xi.conj().T@(hq@ritz)                      # residual direction
        if np.linalg.norm(c0) > 1e-10:
            starts.append(np.concatenate([c0.real, c0.imag])/np.linalg.norm(c0))
    random = rng.standard_normal(2*n)
    random[n:] = 0
    starts.append(random/np.linalg.norm(random))
    best = None
    for start in starts:
        result = minimize(objective, start, jac=True, method="L-BFGS-B",
                          options=dict(maxiter=maxiter))
        if best is None or result.fun < best.fun:
            best = result
    vector = xi@(best.x[:n]+1j*best.x[n:])
    if not np.iscomplexobj(U):
        vector = vector.real if np.linalg.norm(vector.real) >= np.linalg.norm(vector.imag) else vector.imag
    vector = project(vector[:, None])[:, 0]
    vector = vector/np.linalg.norm(vector)
    return np.hstack([U, vector[:, None]]), best.fun


def build_window_basis(h0, w, window, *, nk=9, check_nk=41, optimize_nk=12,
                       tolerance=5e-3, max_added=200, seed=0, initial=None, callback=None):
    """Bloch-window basis with all unphysical in-window branches removed.

    ``tolerance`` (eV) decides whether a projected eigenvalue matches a full
    one.  Raises if ``max_added`` vectors do not clear the window: an unclean
    basis must not be used silently.
    """
    h0, w = np.asarray(h0), np.asarray(w)
    lo, hi = map(float, window)
    if not hi > lo or h0.ndim != 2 or h0.shape != w.shape or h0.shape[0] != h0.shape[1]:
        raise ValueError("supply square h0, w of equal shape and an increasing window")
    if np.abs(h0-h0.conj().T).max() > 1e-10:
        raise ValueError("h0 must be Hermitian")
    if np.abs(np.imag(h0)).max() < 1e-12 and np.abs(np.imag(w)).max() < 1e-12:
        h0, w = np.real(h0), np.real(w)
    U = bloch_window_states(h0, w, (lo, hi), nk=nk) if initial is None else np.array(initial)
    momenta = np.linspace(0, np.pi, check_nk) if not np.iscomplexobj(h0) else np.linspace(-np.pi, np.pi, 2*check_nk-1)
    optimize = np.linspace(0, np.pi, optimize_nk) if not np.iscomplexobj(h0) else np.linspace(-np.pi, np.pi, 2*optimize_nk, endpoint=False)
    bands = _FullBands(h0, w)
    rng = np.random.default_rng(seed)
    history = []
    for _ in range(max_added+1):
        bad, error = find_spurious(h0, w, U, (lo, hi), momenta, tolerance=tolerance, full_bands=bands)
        history.append(dict(rank=int(U.shape[1]), spurious=len(bad), band_error=error))
        if callback is not None:
            callback(history[-1])
        if not bad:
            return WindowBasis(U=U, window=(lo, hi), band_error=error, spurious=0,
                               history=tuple(history))
        if U.shape[1] >= h0.shape[0] or len(history) > max_added:
            break
        middle = .5*(lo+hi)
        ordered = sorted(bad, key=lambda item: abs(item[1]-middle))
        seeds = ordered[::max(1, len(ordered)//3)][:3]
        U, _ = _add_vector(h0, w, U, (lo, hi), optimize, seeds, rng=rng)
    raise RuntimeError(f"unphysical states remain after adding {max_added} vectors: "
                       f"{history[-1]}")
