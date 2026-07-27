"""Equilibrium and non-equilibrium electron density from the retarded Green's
function, for a two-terminal block-tridiagonal device in a NON-orthogonal basis.

Two pieces, both material- and geometry-agnostic (they see only H, S, the principal
layer size, the orbital-per-atom map and the chemical potentials):

  ArcDensity          equilibrium density matrix on the Ozaki contour, with the two
                      corrections that a non-orthogonal lead requires:
                        * closure C_inf = lim_{z->inf} z G(z) instead of (1/2) S^-1
                          -- with S01 != 0 the lead Sigma grows like z, so the naive
                          arc term is wrong;
                        * device<->lead Mulliken spill-in G_dl = -G_dd A_dl g (note
                          the minus), without which the boundary atoms are wrong.
                      Both from memory `nonorthogonal-arc-closure-and-spill`.
  bias_window_*       the non-equilibrium injection of the higher-mu lead,
                      rho_win = (1/2pi) int_{mu_lo}^{mu_hi} G^r Gamma_in G^a df dE.

Convention for applied bias V (validated against QATK, memory
`ch-gnr-bias-density-mu-convention`):  mu_L = Ef, mu_R = Ef - V.  The equilibrium
part sits at mu_lo and the window carries the difference.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from core.constants import KT, fermi
from core.contour import OzakiContour
from core.leads import blk, leads_from_device

Z_BIG = 1.0e6           # |Im z| for the z->inf closure


class ArcDensity:
    """Equilibrium density matrix / per-atom Mulliken at a given device H.

    Everything pole-independent -- the two leads, their surface g at each contour
    point, the coupling blocks and the z->inf closures -- is precomputed ONCE from
    `H_lead`, so each SCF evaluation costs only the n_poles device solves plus the
    spill contractions.

    `H_lead` is the Hamiltonian the LEADS are built from (under bias: the neutral H
    rigidly shifted to the electrode potentials).  The Hamiltonian whose density is
    wanted is passed per call to `mulliken`/`density_matrix` -- this class never
    builds an H, which is what keeps it free of any material model.
    """

    def __init__(self, H_lead, S, block, opa, mu, *, ef=None, kT=KT,
                 n_poles=64, sigma=None):
        """sigma: optional precomputed (SL, SR) self-energy stacks, one per contour
        point, used instead of this lead's own Sancho-Rubio recursion.  Only valid
        for the contour they were generated on."""
        H, b = np.asarray(H_lead), int(block)
        self.S = np.asarray(S)
        self.N = H.shape[0]
        self.b = b
        self.nb = self.N // b
        self.opa = np.asarray(opa, int)
        self.off = np.concatenate([[0], np.cumsum(self.opa)])
        self.mu = float(mu)
        self.ef = self.mu if ef is None else float(ef)

        self.SlL = blk(self.S, 0, 1, b)                       # S_ld, left spill
        self.SlR = blk(self.S, self.nb - 1, self.nb - 2, b)
        self.leadL, self.leadR = leads_from_device(H, self.S, b, eta=0.0)
        self.tauL = lambda z: z * blk(self.S, 1, 0, b) - blk(H, 1, 0, b)
        self.tauR = lambda z: (z * blk(self.S, self.nb - 2, self.nb - 1, b)
                               - blk(H, self.nb - 2, self.nb - 1, b))

        self.cE, self.cw = OzakiContour(mu=self.mu, kT=kT,
                                        n_poles=n_poles).points_and_weights()
        if sigma is not None:
            SL, SR = sigma
            self.SL, self.SR = np.asarray(SL), np.asarray(SR)
        else:
            self.SL = np.array([self.leadL.self_energy(z, side="right")
                                for z in self.cE])
            self.SR = np.array([self.leadR.self_energy(z, side="right")
                                for z in self.cE])
        self.gL = [self.leadL.surface_greens_function(z) for z in self.cE]
        self.gR = [self.leadR.surface_greens_function(z) for z in self.cE]

        # z->inf closures.  Evaluated at the EQUILIBRIUM Ef (not mu): Z_BIG=1e6
        # dominates either way, and this is the reference the correction was
        # validated at.  dphi ~ 1 eV is negligible vs Z_BIG, so H_lead is fine here.
        zb = self.ef + 1j * Z_BIG
        A = zb * self.S - H
        A[:b, :b] -= self.leadL.self_energy(zb, side="right")
        A[-b:, -b:] -= self.leadR.self_energy(zb, side="right")
        Gb = np.linalg.inv(A)
        Cinf = zb * Gb
        self.Cinf = 0.5 * (Cinf + Cinf.conj().T)
        gLb = self.leadL.surface_greens_function(zb)
        gRb = self.leadR.surface_greens_function(zb)
        self.CblL = -zb * (Gb[:b, :b] @ self.tauL(zb) @ gLb)
        self.CblR = -zb * (Gb[-b:, -b:] @ self.tauR(zb) @ gRb)

    # ------------------------------------------------------------------ contour
    def _pole_chunk(self, idxs, H, eye):
        """Partial (device M, four spill blocks) summed over a subset of poles."""
        b, N = self.b, self.N
        M = np.zeros((N, N), complex)
        MblL = np.zeros((b, b), complex); MlbL = np.zeros((b, b), complex)
        MblR = np.zeros((b, b), complex); MlbR = np.zeros((b, b), complex)
        for ip in idxs:
            z = self.cE[ip]
            A = z * self.S - H
            A[:b, :b] -= self.SL[ip]
            A[-b:, -b:] -= self.SR[ip]
            G = np.linalg.solve(A, eye)
            M += self.cw[ip] * G
            gL, gR = self.gL[ip], self.gR[ip]
            MblL += self.cw[ip] * (-G[:b, :b] @ self.tauL(z) @ gL)
            MlbL += self.cw[ip] * (-gL @ self.tauL(np.conj(z)).conj().T @ G[:b, :b])
            MblR += self.cw[ip] * (-G[-b:, -b:] @ self.tauR(z) @ gR)
            MlbR += self.cw[ip] * (-gR @ self.tauR(np.conj(z)).conj().T @ G[-b:, -b:])
        return M, MblL, MlbL, MblR, MlbR

    def _accumulate(self, H, workers=16, n_chunks=32):
        """Spin-summed device DM P and the two boundary device<->lead spill blocks.

        numpy.linalg.solve releases the GIL, so threads give real parallelism over
        the independent contour poles (BLAS must be pinned to 1 thread each).

        The poles are split into a FIXED number of chunks, deliberately NOT tied to
        `workers`: ex.map preserves order, so the floating-point reduction order -- and
        hence the result bit-for-bit -- is then independent of the thread count, and
        only scheduling changes.  Tying chunking to `workers` instead makes a saved
        density reproducible only at the thread count that produced it.  n_chunks=32
        with 64 poles is exactly the grouping every validated run used.
        """
        eye = np.eye(self.N)
        nE = len(self.cE)
        nc = min(n_chunks, nE)
        chunks = [list(range(i, nE, nc)) for i in range(nc)]
        nw = max(1, min(workers, nc))
        with ThreadPoolExecutor(nw) as ex:
            parts = list(ex.map(lambda ix: self._pole_chunk(ix, H, eye), chunks))
        M = sum(p[0] for p in parts)
        MblL = sum(p[1] for p in parts); MlbL = sum(p[2] for p in parts)
        MblR = sum(p[3] for p in parts); MlbR = sum(p[4] for p in parts)
        arc = (M.conj().T - M) / (2j * np.pi)
        P = 2 * arc + self.Cinf                          # spin-summed device DM
        PblL = (MlbL.conj().T - MblL) / (1j * np.pi) + self.CblL
        PblR = (MlbR.conj().T - MblR) / (1j * np.pi) + self.CblR
        return P, PblL, PblR

    def _n_from_P(self, P, PblL, PblR):
        """Per-atom Mulliken: diag(P S) plus the device<->lead cross term on the
        two boundary blocks."""
        b = self.b
        n_orb = np.real(np.diag(P @ self.S)).copy()
        n_orb[:b] += np.real(np.diag(PblL @ self.SlL))
        n_orb[-b:] += np.real(np.diag(PblR @ self.SlR))
        return self.to_atoms(n_orb)

    def to_atoms(self, v_orb):
        return np.array([v_orb[self.off[a]:self.off[a + 1]].sum()
                         for a in range(len(self.opa))])

    # -------------------------------------------------------------------- public
    def density_matrix(self, H, workers=16):
        """Spin-summed device density matrix at Hamiltonian H."""
        return self._accumulate(H, workers)[0]

    def mulliken(self, H, workers=16):
        """Equilibrium per-atom Mulliken population at Hamiltonian H."""
        return self._n_from_P(*self._accumulate(H, workers))


# ------------------------------------------------------------------ bias window
def window_grid(mu_L, mu_R, ne, pad_kT=10.0):
    """Energy grid SPANNING [mu_lo, mu_hi] plus Fermi tails.  A grid centred on Ef
    with half-width |V|/2 misses the far edge under the asymmetric mu convention."""
    lo, hi = min(mu_L, mu_R), max(mu_L, mu_R)
    pad = pad_kT * KT
    return np.linspace(lo - pad, hi + pad, ne)


def bias_window_orbital(dens, H, mu_lo, mu_hi, in_lead, *, n_pts, eta, workers,
                        kT=KT):
    """Per-orbital Mulliken increment (ONE spin) from the injecting lead:
    n_win[o] = diag( (1/2pi) int G^r Gamma_in G^a (f_hi - f_lo) dE @ S )[o].

    Only the b columns of G touching the injecting lead are needed, so this solves
    (zS - H - Sigma) X = e_cols rather than forming a full inverse.  Threaded over
    energy."""
    S, b, N = dens.S, dens.b, dens.N
    E = np.linspace(mu_lo - 6 * kT, mu_hi + 6 * kT, n_pts)
    rhs = np.zeros((N, b), dtype=np.complex128)
    if in_lead == "L":
        rhs[:b, :] = np.eye(b)
    else:
        rhs[-b:, :] = np.eye(b)

    def one(Ei):
        z = Ei + 1j * eta
        SL = dens.leadL.self_energy(z, side="right")
        SR = dens.leadR.self_energy(z, side="right")
        A = z * S - H
        A[:b, :b] -= SL
        A[-b:, -b:] -= SR
        Gc = np.linalg.solve(A, rhs)                     # G[:, cols], N x b
        Gam = (1j * (SL - SL.conj().T) if in_lead == "L"
               else 1j * (SR - SR.conj().T))
        rho = Gc @ Gam @ Gc.conj().T                     # G^r Gamma_in G^a
        w = fermi(Ei, mu_hi, kT) - fermi(Ei, mu_lo, kT)
        return np.real(np.einsum("ij,ji->i", rho, S)) * w

    nw = min(workers, n_pts)
    with ThreadPoolExecutor(nw) as ex:
        vals = list(ex.map(one, E))
    dE = E[1] - E[0]
    return np.sum(vals, axis=0) * dE / (2 * np.pi)


def bias_window_atom(dens, H, mu_lo, mu_hi, in_lead, *, n_pts, eta, workers,
                     kT=KT):
    """Per-atom bias-window population, spin-summed (x2)."""
    if mu_hi - mu_lo <= 1e-9:
        return np.zeros(len(dens.opa))
    n_orb = bias_window_orbital(dens, H, mu_lo, mu_hi, in_lead, n_pts=n_pts,
                                eta=eta, workers=workers, kT=kT)
    return 2.0 * dens.to_atoms(n_orb)
