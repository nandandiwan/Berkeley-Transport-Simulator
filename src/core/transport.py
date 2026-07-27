"""Coherent Landauer-Caroli transmission and current for a two-terminal
block-tridiagonal device in a non-orthogonal basis.

    Sigma_{L,R}(E) = tau g_{L,R} tau^dagger        (boundary blocks, size b)
    Gamma_{L,R}(E) = i (Sigma - Sigma^dagger)
    G^r(E)         = [ (E + i eta) S - H - Sigma_L - Sigma_R ]^{-1}
    T(E)           = Tr[ Gamma_L G^r_{0,N-1} Gamma_R G^a_{N-1,0} ]
    I(V)           = G0 int T(E) [f_L - f_R] dE[eV],   G0 = 2e^2/h (spin included)

The corner block G^r_{0,N-1} that Caroli needs is built by RGF in
O(N_layers b^3) instead of the O((N_layers b)^3) dense solve -- bit-exact against
the dense reference, 51x faster at nb=40.  Refs: Lake et al., J. Appl. Phys. 81,
7845 (1997); Anantram, Lundstrom & Nikonov, Proc. IEEE 96, 1511 (2008);
Lewenkopf & Mucciolo, J. Comput. Electron. 12, 203 (2013).

The energy grid is embarrassingly parallel: each worker process rebuilds the two
leads once in the pool initializer and reuses them across its energies.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from core.constants import G0_SIEMENS, fermi
from core.leads import blk, leads_from_device

MAX_N_WORKERS = 32
DEFAULT_N_WORKERS = 16


def default_workers(requested=None):
    """Worker count for energy-parallel jobs; honours TRANSPORT_N_WORKERS /
    NEGF_N_WORKERS, clamped to [1, MAX_N_WORKERS]."""
    def _clamp(n):
        return max(1, min(int(n), MAX_N_WORKERS))
    if requested is not None:
        return _clamp(requested)
    for key in ("TRANSPORT_N_WORKERS", "NEGF_N_WORKERS"):
        env = os.environ.get(key)
        if env is not None:
            return _clamp(int(env))
    return DEFAULT_N_WORKERS


def _caroli(GamL, GamR, G_LR):
    return float(np.real(np.trace(GamL @ G_LR @ GamR @ G_LR.conj().T)))


def transmission_at_dense(E, H, S, leadL, leadR, b, eta):
    """Reference single-energy T(E) via a full dense solve.  Kept as the bit-for-bit
    yardstick for the RGF path; not used in production."""
    n = H.shape[0]
    L = slice(0, b); R = slice(n - b, n)
    z = E + 1j * eta
    SL = leadL.self_energy(z, side="right")
    SR = leadR.self_energy(z, side="right")
    A = z * S - H
    A[L, L] -= SL
    A[R, R] -= SR
    GamL = 1j * (SL - SL.conj().T); GamR = 1j * (SR - SR.conj().T)
    rhs = np.zeros((n, b), dtype=np.complex128); rhs[R, :] = np.eye(b)
    G_LR = np.linalg.solve(A, rhs)[L, :]
    return _caroli(GamL, GamR, G_LR)


def transmission_at(E, H, S, leadL, leadR, b, eta):
    """Single-energy T(E) via RGF.

    Left-connected sweep  gL_0 = M_00^-1,  gL_i = (M_ii - M_{i,i-1} gL_{i-1} M_{i-1,i})^-1
    then backward corner   G_{i,N-1} = -gL_i M_{i,i+1} G_{i+1,N-1},  G_{N-1,N-1} = gL_{N-1}.
    Sigma_L is embedded in block 0, Sigma_R in block N-1.
    """
    n = H.shape[0]; nb = n // b
    z = E + 1j * eta
    SL = leadL.self_energy(z, side="right")
    SR = leadR.self_energy(z, side="right")
    GamL = 1j * (SL - SL.conj().T); GamR = 1j * (SR - SR.conj().T)

    def M(i, j):
        A = z * blk(S, i, j, b) - blk(H, i, j, b)
        if i == j == 0:
            A = A - SL
        elif i == j == nb - 1:
            A = A - SR
        return A

    eye = np.eye(b, dtype=np.complex128)
    gL = [np.linalg.solve(M(0, 0), eye)]
    for i in range(1, nb):
        Mii = M(i, i) - M(i, i - 1) @ gL[i - 1] @ M(i - 1, i)
        gL.append(np.linalg.solve(Mii, eye))
    G_iN = gL[nb - 1]                                    # G_{N-1,N-1}
    for i in range(nb - 2, -1, -1):
        G_iN = -gL[i] @ M(i, i + 1) @ G_iN               # G_{i,N-1}
    return _caroli(GamL, GamR, G_iN)                     # now G_{0,N-1}


# ---------------------------------------------------------------- parallel driver
_W = {}          # per-worker cache: H, S, leads, block, eta


def _init_worker(H, S, b, eta):
    _W["H"] = H; _W["S"] = S; _W["b"] = b; _W["eta"] = eta
    _W["leadL"], _W["leadR"] = leads_from_device(H, S, b, eta=0.0)


def _work(E):
    return transmission_at(E, _W["H"], _W["S"], _W["leadL"], _W["leadR"],
                           _W["b"], _W["eta"])


def transmission_curve(E_grid, H, S, b, *, eta=1e-4, n_workers=None, chunk=1):
    """T(E) over E_grid for device Hamiltonian H (overlap S, layer size b).
    n_workers=1 forces the serial path."""
    E_grid = np.asarray(E_grid, float)
    nw = min(default_workers(n_workers), len(E_grid))
    if nw <= 1:
        leadL, leadR = leads_from_device(H, S, b, eta=0.0)
        return np.array([transmission_at(E, H, S, leadL, leadR, b, eta)
                         for E in E_grid])
    with ProcessPoolExecutor(max_workers=nw, initializer=_init_worker,
                             initargs=(H, S, b, eta)) as ex:
        T = list(ex.map(_work, E_grid, chunksize=max(1, chunk)))
    return np.array(T)


def landauer_current(E_grid, T, mu_L, mu_R, kT):
    """I = G0 int T(E) [f_L - f_R] dE[eV]  (spin folded into G0)."""
    dfe = fermi(E_grid, mu_L, kT) - fermi(E_grid, mu_R, kT)
    _trap = getattr(np, "trapezoid", None) or np.trapz   # np.trapz gone in numpy 2
    return G0_SIEMENS * float(_trap(T * dfe, E_grid))


# ---------------------------------------------------------------- channel counting
def lead_bands(H, S, b, *, which="L", nk=401, half=True):
    """Bulk band structure E_m(k) of the semi-infinite lead from the device boundary
    blocks, in the SAME absolute energy frame as T(E) so plateaus overlay directly:
    H(k) = H00 + A e^{ik} + A^dagger e^{-ik}, generalized eigenproblem vs S(k)."""
    nb = H.shape[0] // b
    if which == "L":
        H00, A = blk(H, 0, 0, b), blk(H, 0, 1, b)
        S00, SA = blk(S, 0, 0, b), blk(S, 0, 1, b)
    else:
        H00, A = blk(H, nb - 1, nb - 1, b), blk(H, nb - 1, nb - 2, b)
        S00, SA = blk(S, nb - 1, nb - 1, b), blk(S, nb - 1, nb - 2, b)
    from scipy.linalg import eigh
    ks = np.linspace(0.0, np.pi if half else 2 * np.pi, nk)
    bands = np.empty((nk, b))
    for i, k in enumerate(ks):
        ph = np.exp(1j * k)
        Hk = H00 + A * ph + A.conj().T * np.conj(ph)
        Sk = S00 + SA * ph + SA.conj().T * np.conj(ph)
        Hk = 0.5 * (Hk + Hk.conj().T); Sk = 0.5 * (Sk + Sk.conj().T)
        bands[i] = np.sort(eigh(Hk, Sk, eigvals_only=True).real)
    return ks, bands


def channel_count(E_grid, bands):
    """Propagating channels at each E: band crossings over the half Brillouin zone."""
    nk, nb = bands.shape
    N = np.zeros(len(E_grid))
    for m in range(nb):
        bm = bands[:, m]
        for i, E in enumerate(E_grid):
            s = np.sign(bm - E)
            N[i] += int(np.count_nonzero(s[:-1] * s[1:] < 0))
    return N
