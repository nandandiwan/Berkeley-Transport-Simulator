"""Lopez-Sancho-Rubio surface Green's function and lead embedding self-energy for
NON-orthogonal bases (S00/S01/S10 carried explicitly), evaluated at real or complex
energy so the same object serves the equilibrium contour and real-axis transport.

Defaults (eta=0, tol=1e-13, max_iter=400) match QuantumATK's `RecursionSelfEnergy`;
with them Berkeley's own Sigma reproduces QATK's exported Sigma to a median 0.12%
(memory `gnr-own-sancho-rubio`).
"""
from dataclasses import dataclass

import numpy as np


def blk(M, i, j, b):
    """Principal-layer block (i, j) of a matrix with layer size b."""
    return M[i * b:(i + 1) * b, j * b:(j + 1) * b]


def surface_greens_function_sancho_rubio(E, H00, H01, H10=None, S00=None,
                                        S01=None, S10=None, *,
                                        max_iter=200, tol=1.0e-12):
    """Surface Green's function of a periodic semi-infinite lead.

    Written in terms of K(E) = E S - H, so it supports non-orthogonal bases and
    complex contour energies unchanged.
    """
    H00 = np.asarray(H00, dtype=np.complex128)
    H01 = np.asarray(H01, dtype=np.complex128)
    n = H00.shape[0]
    I = np.eye(n, dtype=np.complex128)
    H10 = H01.conj().T if H10 is None else np.asarray(H10, dtype=np.complex128)
    S00 = I if S00 is None else np.asarray(S00, dtype=np.complex128)
    S01 = np.zeros_like(H01) if S01 is None else np.asarray(S01, dtype=np.complex128)
    S10 = S01.conj().T if S10 is None else np.asarray(S10, dtype=np.complex128)

    if H00.shape != (n, n) or H01.shape != (n, n) or H10.shape != (n, n):
        raise ValueError("H00/H01/H10 must be square matrices of the same size")
    if S00.shape != H00.shape or S01.shape != H01.shape or S10.shape != H10.shape:
        raise ValueError("S00/S01/S10 shapes must match H00/H01/H10")

    z = complex(E)
    eps = z * S00 - H00
    eps_s = eps.copy()
    alpha = z * S01 - H01
    beta = z * S10 - H10

    for _ in range(int(max_iter)):
        g_bulk = np.linalg.solve(eps, I)
        alpha_g = alpha @ g_bulk
        beta_g = beta @ g_bulk
        alpha_g_beta = alpha_g @ beta
        beta_g_alpha = beta_g @ alpha

        eps_s = eps_s - alpha_g_beta
        eps = eps - alpha_g_beta - beta_g_alpha
        alpha = -alpha_g @ alpha
        beta = -beta_g @ beta
        if max(np.max(np.abs(alpha)), np.max(np.abs(beta))) < tol:
            break

    return np.linalg.solve(eps_s, I)


@dataclass
class Lead:
    """Semi-infinite periodic lead: surface GF and embedding self-energy.

    Defaults are QATK's RecursionSelfEnergy settings.  eta=0 is deliberate -- the
    contour supplies its own imaginary part, and on the real axis the CALLER adds
    i*eta to the energy so the device and the lead see the same z.
    """

    H00: np.ndarray
    H01: np.ndarray
    H10: np.ndarray | None = None
    S00: np.ndarray | None = None
    S01: np.ndarray | None = None
    S10: np.ndarray | None = None
    eta: float = 0.0
    max_iter: int = 400
    tol: float = 1.0e-13

    def __post_init__(self):
        H00 = np.asarray(self.H00, dtype=np.complex128)
        H01 = np.asarray(self.H01, dtype=np.complex128)
        if H00.ndim != 2 or H00.shape[0] != H00.shape[1]:
            raise ValueError("H00 must be a square matrix")
        if H01.shape != H00.shape:
            raise ValueError("H01 shape must match H00")
        n = H00.shape[0]
        H10 = (H01.conj().T if self.H10 is None
               else np.asarray(self.H10, dtype=np.complex128))
        S00 = (np.eye(n, dtype=np.complex128) if self.S00 is None
               else np.asarray(self.S00, dtype=np.complex128))
        S01 = (np.zeros_like(H01, dtype=np.complex128) if self.S01 is None
               else np.asarray(self.S01, dtype=np.complex128))
        S10 = (S01.conj().T if self.S10 is None
               else np.asarray(self.S10, dtype=np.complex128))
        for name, M in (("H10", H10), ("S00", S00), ("S01", S01), ("S10", S10)):
            if M.shape != H00.shape:
                raise ValueError(f"{name} shape must match H00")
        if self.eta < 0.0:
            raise ValueError("eta must be nonnegative")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be positive")
        if self.tol <= 0.0:
            raise ValueError("tol must be positive")
        self.H00, self.H01, self.H10 = H00, H01, H10
        self.S00, self.S01, self.S10 = S00, S01, S10

    @property
    def n_lead(self):
        return int(self.H00.shape[0])

    def _retarded_energy(self, E):
        z = complex(E)
        if self.eta > 0.0 and z.imag < float(self.eta):
            z += 1j * (float(self.eta) - z.imag)
        return z

    def surface_greens_function(self, E):
        return surface_greens_function_sancho_rubio(
            self._retarded_energy(E), self.H00, self.H01, self.H10,
            self.S00, self.S01, self.S10,
            max_iter=self.max_iter, tol=self.tol)

    def coupling_matrix(self, E):
        z = self._retarded_energy(E)
        return z * self.S01 - self.H01

    def self_energy(self, E, *, side="right"):
        """Embedding self-energy; side='right' is tau g tau^dagger, 'left' the
        transpose orientation.  Both device ends are queried with side='right' --
        the orientation difference is already in the block choice (see
        `leads_from_device`)."""
        z = self._retarded_energy(E)
        tau_forward = z * self.S01 - self.H01
        tau_backward = z * self.S10 - self.H10
        g_s = self.surface_greens_function(E)
        side_key = str(side).lower()
        if side_key == "right":
            return tau_forward @ g_s @ tau_backward
        if side_key == "left":
            return tau_backward @ g_s @ tau_forward
        raise ValueError("side must be 'left' or 'right'")


def leads_from_device(H, S, b, *, eta=0.0):
    """Left/right leads built from the device's own boundary principal-layer blocks.

    This is the ONE block convention shared by the equilibrium density and the
    transport transmission -- previously duplicated in ArcDensity.__init__ and
    ch_gnr_transmission.build_leads.  Both leads are queried with
    `self_energy(z, side='right')` and placed at the [:b,:b] / [-b:,-b:] corners.
    """
    nb = H.shape[0] // b
    leadL = Lead(H00=blk(H, 0, 0, b), H01=blk(H, 1, 0, b), H10=blk(H, 0, 1, b),
                 S00=blk(S, 0, 0, b), S01=blk(S, 1, 0, b), S10=blk(S, 0, 1, b),
                 eta=eta, max_iter=400, tol=1e-13)
    leadR = Lead(H00=blk(H, nb - 1, nb - 1, b), H01=blk(H, nb - 2, nb - 1, b),
                 H10=blk(H, nb - 1, nb - 2, b),
                 S00=blk(S, nb - 1, nb - 1, b), S01=blk(S, nb - 2, nb - 1, b),
                 S10=blk(S, nb - 1, nb - 2, b),
                 eta=eta, max_iter=400, tol=1e-13)
    return leadL, leadR
