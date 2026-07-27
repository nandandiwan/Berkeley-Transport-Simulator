"""Ozaki continued-fraction equilibrium contour.

Ozaki, Phys. Rev. B 75, 035123 (2007) -- the same construction QuantumATK's
`OzakiContour` and OpenMX's zero_cfrac.c use.  The (z_p, R_p) are deterministic
eigen-quantities of a fixed 2M x 2M tridiagonal matrix.

The Pade approximant of f is exact on the real axis but asymptotes to a Heaviside
step on the closed UHP contour, so the poles alone do NOT give the density matrix:
an arc-at-infinity term is required.  This module supplies only the poles and
weights; the closure lives in `core.density` (which uses the exact
C_inf = lim_{z->inf} z G(z) form rather than the (1/2) S^-1 approximation, because
S01 != 0 leads make Sigma grow like z -- see memory
`nonorthogonal-arc-closure-and-spill`).
"""
from dataclasses import dataclass

import numpy as np


def ozaki_poles_and_weights(n_poles):
    """Ozaki Pade poles `z_p` (in kT units, ascending) and residues `R_p` (negative).

    Let n = 2M and A be symmetric tridiagonal with
        A[k, k+1] = A[k+1, k] = -0.5 / sqrt((2(k+1) - 1)(2(k+1) + 1)).
    Diagonalising gives eigenvalues +-lambda_p; from the M positive ones,
        z_p = 1 / lambda_p,   R_p = -0.25 * v_p[0]^2 / lambda_p^2.
    The equilibrium integral is then
        n = -2 kT sum_p R_p Re G^R(mu + i z_p kT).
    M=64 is enough for room-temperature TB-NEGF; M=128 gives ~14 digits.
    """
    M = int(n_poles)
    if M < 1:
        raise ValueError("n_poles must be >= 1")
    n = 2 * M
    A = np.zeros((n, n), dtype=float)
    for k in range(n - 1):
        i = k + 1
        v = -0.5 / np.sqrt((2.0 * i - 1.0) * (2.0 * i + 1.0))
        A[k, k + 1] = v
        A[k + 1, k] = v
    eigvals, eigvecs = np.linalg.eigh(A)
    pos_idx = np.arange(M, n)
    lam = eigvals[pos_idx]
    v0 = eigvecs[0, pos_idx]
    z_p = 1.0 / lam
    R_p = -0.25 * v0 * v0 / (lam * lam)
    order = np.argsort(z_p)
    return z_p[order], R_p[order]


@dataclass(frozen=True)
class OzakiContour:
    """Contour points `E_p = mu + i z_p kT` with weights `w_p = 2 pi i kT R_p`,
    so that `Gint = sum_p w_p G(E_p)` feeds the arc extractor in `core.density`."""

    mu: float
    kT: float
    n_poles: int = 128

    def __post_init__(self):
        if self.n_poles < 1:
            raise ValueError("n_poles must be >= 1")
        if self.kT <= 0.0:
            raise ValueError("kT must be > 0")

    def points_and_weights(self):
        z_p, R_p = ozaki_poles_and_weights(self.n_poles)
        E_complex = float(self.mu) + 1j * z_p * float(self.kT)
        w_p = (2.0 * np.pi * 1j) * float(self.kT) * R_p
        return E_complex.astype(np.complex128), w_p.astype(np.complex128)
