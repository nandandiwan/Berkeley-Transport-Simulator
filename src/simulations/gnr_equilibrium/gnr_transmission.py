"""Coherent Landauer transmission T(E) and current for the GNR device, using
Berkeley's OWN Sancho-Rubio lead self-energies evaluated on the REAL axis.

This is where the own-Sancho-Rubio path pays off: QATK only exports Sigma on the
Ozaki contour, but the retarded self-energy needed for transport lives on the
real axis (E + i eta), which the surface Green's function gives at any energy.

  Gamma_{L,R}(E) = i (Sigma - Sigma^dagger)         (28x28 lead-coupled blocks)
  G^r(E)         = [ (E + i eta) S - H - Sigma_L - Sigma_R ]^{-1}
  T(E)           = Tr[ Gamma_L  G^r_{L,R}  Gamma_R  G^a_{R,L} ]   (Caroli)
  I(V)           = (2e/h) \int T(E) [ f_L(E) - f_R(E) ] dE
                 = G0 \int T(E) [f_L - f_R] dE[eV],   G0 = 2e^2/h = 7.748e-5 S
"""
from __future__ import annotations
import numpy as np

from self_energy.surface import surface_greens_function

G0_SIEMENS = 7.748091729e-5          # 2 e^2 / h


def _fermi(E, mu, kT):
    return 1.0 / (1.0 + np.exp(np.clip((E - mu) / kT, -500, 500)))


def lead_blocks(H_bare, block):
    n = H_bare.shape[0] // block
    def blk(i, j):
        return H_bare[i*block:(i+1)*block, j*block:(j+1)*block]
    return blk(0, 0), blk(n-1, n-1), blk(0, 1)


def sigma_real_axis(E, H00_L, H00_R, H01, eta):
    """Retarded Sigma_L, Sigma_R (full-block) at real energy E via own SR surface GF."""
    z = E + 1j*eta
    H01d = H01.conj().T
    gL = surface_greens_function(z, H00_L, H01)
    gR = surface_greens_function(z, H00_R, H01d)
    return H01d @ gL @ H01, H01 @ gR @ H01d


def transmission_curve(E_grid, H_dev, S, H00_L, H00_R, H01, block, eta=1e-4):
    """T(E) on E_grid for the (potential-baked) device Hamiltonian H_dev.

    Sigma_L sits in the first `block` orbitals, Sigma_R in the last `block`.
    Uses the L,R corner block of G^r (Caroli), which is exact and cheap."""
    n = H_dev.shape[0]
    L = slice(0, block); R = slice(n-block, n)
    T = np.empty(len(E_grid))
    for i, E in enumerate(E_grid):
        SL, SR = sigma_real_axis(E, H00_L, H00_R, H01, eta)
        A = (E + 1j*eta) * S - H_dev
        A[L, L] -= SL; A[R, R] -= SR
        GamL = 1j*(SL - SL.conj().T); GamR = 1j*(SR - SR.conj().T)
        # G^r columns on the R block, rows on the L block: solve A X = I_R
        rhs = np.zeros((n, block), dtype=np.complex128); rhs[R, :] = np.eye(block)
        G_colR = np.linalg.solve(A, rhs)          # (n, block)
        G_LR = G_colR[L, :]                        # (block, block)
        T[i] = float(np.real(np.trace(GamL @ G_LR @ GamR @ G_LR.conj().T)))
    return T


def landauer_current(E_grid, T, mu_L, mu_R, kT):
    """I(V) = G0 \int T(E)[f_L - f_R] dE[eV]  (spin included in G0)."""
    dfe = _fermi(E_grid, mu_L, kT) - _fermi(E_grid, mu_R, kT)
    return G0_SIEMENS * float((getattr(np,'trapezoid',None) or np.trapz)(T * dfe, E_grid))
