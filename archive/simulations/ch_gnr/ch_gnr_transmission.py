"""Coherent Landauer transmission T(E) and current I(V) for the REAL C-H armchair
GNR device (Hoffmann Extended Huckel, C=4 orb + H=1 orb, NON-orthogonal S != I),
using Berkeley's OWN Lopez-Sancho-Rubio lead self-energies on the REAL axis.

This is the transport analogue of simulations/gnr_equilibrium/ch_gnr_forward_pass.py
(which does the equilibrium Mulliken density). The two differences from the simple
1-orbital orthogonal GNR transmission (simulations/gnr_equilibrium/gnr_transmission.py):

  * NON-orthogonal leads: the surface Green's function and the embedding self-energy
    carry the overlap blocks S00/S01/S10, so we use RecursionSelfEnergyLead
    (== SanchoRubioLead, QATK RecursionSelfEnergy defaults) instead of the
    orthogonal surface_greens_function.
  * The retarded self-energy lives at E + i*eta on the real axis; the recursion
    lead evaluates the surface GF at any (complex) energy, so nothing about the
    equilibrium contour machinery is reused here.

Caroli (spin folded into G0):
  Sigma_{L,R}(E) = tau g_{L,R} tau^dagger           (block b at the two device ends)
  Gamma_{L,R}(E) = i (Sigma - Sigma^dagger)
  G^r(E)         = [ (E + i eta) S - H - Sigma_L - Sigma_R ]^{-1}
  T(E)           = Tr[ Gamma_L G^r_{LR} Gamma_R G^a_{RL} ]        (corner blocks)
  I(V)           = G0 \\int T(E) [ f_L(E) - f_R(E) ] dE[eV],  G0 = 2e^2/h

The energy grid is embarrassingly parallel; T(E) is evaluated with a process pool
(parallel_pool.make_pool, default 16 workers) -- each worker rebuilds the two
recursion leads once via the pool initializer and reuses them across its energies.

Lead-block / side conventions are copied verbatim from ch_gnr_forward_pass.build_leads
so the transport Sigma is the SAME embedding as the validated equilibrium density.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from recursion_self_energy import RecursionSelfEnergyLead
from parallel_pool import default_transport_workers

G0_SIEMENS = 7.748091729e-5          # 2 e^2 / h  (spin included)


def _fermi(E, mu, kT):
    return 1.0 / (1.0 + np.exp(np.clip((E - mu) / kT, -500, 500)))


def _blk(M, i, j, b):
    return M[i * b:(i + 1) * b, j * b:(j + 1) * b]


def build_leads(H, S, b, *, eta=0.0):
    """Left/right recursion (Sancho-Rubio) leads from the device boundary blocks.

    Identical block/side convention to ch_gnr_forward_pass.build_leads: both leads
    are queried with self_energy(z, side='right') and placed at the [:b,:b] and
    [-b:,-b:] corners of (zS - H).
    """
    nb = H.shape[0] // b
    leadL = RecursionSelfEnergyLead(
        H00=_blk(H, 0, 0, b), H01=_blk(H, 1, 0, b), H10=_blk(H, 0, 1, b),
        S00=_blk(S, 0, 0, b), S01=_blk(S, 1, 0, b), S10=_blk(S, 0, 1, b),
        eta=eta, max_iter=400, tol=1e-13)
    leadR = RecursionSelfEnergyLead(
        H00=_blk(H, nb - 1, nb - 1, b), H01=_blk(H, nb - 2, nb - 1, b),
        H10=_blk(H, nb - 1, nb - 2, b),
        S00=_blk(S, nb - 1, nb - 1, b), S01=_blk(S, nb - 2, nb - 1, b),
        S10=_blk(S, nb - 1, nb - 2, b),
        eta=eta, max_iter=400, tol=1e-13)
    return leadL, leadR


def _caroli(GamL, GamR, G_LR):
    return float(np.real(np.trace(GamL @ G_LR @ GamR @ G_LR.conj().T)))


def transmission_at_dense(E, H, S, leadL, leadR, b, eta):
    """Reference single-energy Caroli T(E) via a full dense solve (O(N^3)).

    Kept for bit-for-bit validation of the RGF path; not used in production."""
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
    """Single-energy Caroli T(E) via the Recursive Green's Function method.

    The device (E S - H) is block-tridiagonal in principal layers of size ``b``
    (nearest-layer coupling only), so the corner block G^r_{0,N-1} that Caroli
    needs is built in O(N_layers * b^3) instead of the O((N_layers*b)^3) dense
    solve.  Refs: Lake et al., J. Appl. Phys. 81, 7845 (1997); Anantram, Lundstrom
    & Nikonov, Proc. IEEE 96, 1511 (2008); Lewenkopf & Mucciolo, J. Comput.
    Electron. 12, 203 (2013).

    Left-connected sweep  gL_0 = M_00^{-1},  gL_i = (M_ii - V_{i,i-1} gL_{i-1} V_{i-1,i})^{-1}
    then backward corner   G_{i,N-1} = -gL_i V_{i,i+1} G_{i+1,N-1},  G_{N-1,N-1}=gL_{N-1}.
    Sigma_L is embedded in block 0, Sigma_R in block N-1.
    """
    n = H.shape[0]; nb = n // b
    z = E + 1j * eta
    SL = leadL.self_energy(z, side="right")
    SR = leadR.self_energy(z, side="right")
    GamL = 1j * (SL - SL.conj().T); GamR = 1j * (SR - SR.conj().T)

    def M(i, j):                       # (z S - H) block, with lead Sigma on the ends
        A = z * _blk(S, i, j, b) - _blk(H, i, j, b)
        if i == j == 0:
            A = A - SL
        elif i == j == nb - 1:
            A = A - SR
        return A

    eye = np.eye(b, dtype=np.complex128)
    # forward left-connected surface GFs
    gL = [np.linalg.solve(M(0, 0), eye)]
    for i in range(1, nb):
        Mii = M(i, i) - M(i, i - 1) @ gL[i - 1] @ M(i - 1, i)
        gL.append(np.linalg.solve(Mii, eye))
    # backward recursion for the (0, N-1) corner block only
    G_iN = gL[nb - 1]                                   # G_{N-1,N-1}
    for i in range(nb - 2, -1, -1):
        G_iN = -gL[i] @ M(i, i + 1) @ G_iN              # G_{i,N-1}
    return _caroli(GamL, GamR, G_iN)                    # G_iN is now G_{0,N-1}


# ---------------------------------------------------------------- parallel driver
_W = {}  # per-worker cache: H, S, leads, block, eta


def _init_worker(H, S, b, eta):
    _W["H"] = H; _W["S"] = S; _W["b"] = b; _W["eta"] = eta
    _W["leadL"], _W["leadR"] = build_leads(H, S, b, eta=0.0)


def _work(E):
    return transmission_at(E, _W["H"], _W["S"], _W["leadL"], _W["leadR"],
                           _W["b"], _W["eta"])


def transmission_curve(E_grid, H, S, b, *, eta=1e-4, n_workers=None, chunk=1):
    """T(E) over E_grid for device Hamiltonian H (overlap S), block size b.

    Parallelized over energy with a process pool (default 16 workers). Set
    n_workers=1 to force the serial path (useful for debugging / tiny grids).
    """
    E_grid = np.asarray(E_grid, float)
    nw = min(default_transport_workers(n_workers), len(E_grid))
    if nw <= 1:
        leadL, leadR = build_leads(H, S, b, eta=0.0)
        return np.array([transmission_at(E, H, S, leadL, leadR, b, eta)
                         for E in E_grid])
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=nw, initializer=_init_worker,
                             initargs=(H, S, b, eta)) as ex:
        T = list(ex.map(_work, E_grid, chunksize=max(1, chunk)))
    return np.array(T)


def landauer_current(E_grid, T, mu_L, mu_R, kT):
    """I = G0 \\int T(E)[f_L - f_R] dE[eV]  (spin folded into G0)."""
    dfe = _fermi(E_grid, mu_L, kT) - _fermi(E_grid, mu_R, kT)
    _trap = getattr(np, "trapezoid", None) or np.trapz   # np.trapz removed in numpy 2
    return G0_SIEMENS * float(_trap(T * dfe, E_grid))


# ---------------------------------------------------------------- channel counting
def lead_bands(H, S, b, *, which="L", nk=401, half=True):
    """Bulk band structure E_m(k) of the semi-infinite lead, from the device
    boundary principal-layer blocks -- in the SAME absolute (device) energy frame
    as the transmission, so plateaus and channel counts overlay directly.

        H(k) = H00 + A e^{ik} + A^dagger e^{-ik},   generalized eig vs S(k).
    """
    nb = H.shape[0] // b
    if which == "L":
        H00, A = _blk(H, 0, 0, b), _blk(H, 0, 1, b)
        S00, SA = _blk(S, 0, 0, b), _blk(S, 0, 1, b)
    else:
        H00, A = _blk(H, nb - 1, nb - 1, b), _blk(H, nb - 1, nb - 2, b)
        S00, SA = _blk(S, nb - 1, nb - 1, b), _blk(S, nb - 1, nb - 2, b)
    from scipy.linalg import eigh
    ks = np.linspace(0.0, np.pi if half else 2 * np.pi, nk)
    bands = np.empty((nk, b))
    for i, k in enumerate(ks):
        ph = np.exp(1j * k)
        Hk = H00 + A * ph + A.conj().T * np.conj(ph)
        Sk = S00 + SA * ph + SA.conj().T * np.conj(ph)
        Hk = 0.5 * (Hk + Hk.conj().T); Sk = 0.5 * (Sk + Sk.conj().T)
        w = eigh(Hk, Sk, eigvals_only=True)      # generalized: Hk v = E Sk v
        bands[i] = np.sort(w.real)
    return ks, bands


def channel_count(E_grid, bands):
    """Number of propagating channels at each E: count band crossings of E over
    the half Brillouin zone (each crossing = one right-moving mode)."""
    nk, nb = bands.shape
    N = np.zeros(len(E_grid))
    for m in range(nb):
        bm = bands[:, m]
        for i, E in enumerate(E_grid):
            s = np.sign(bm - E)
            N[i] += int(np.count_nonzero(s[:-1] * s[1:] < 0))
    return N
