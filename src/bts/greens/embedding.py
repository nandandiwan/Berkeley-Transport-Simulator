"""Exact elimination of a finite set of orbitals attached to a retained block."""
import numpy as np
from scipy.linalg import eigh


class OrbitalEmbedding:
    """Schur complement for a finite, coherent interface in a local basis.

    h and s describe the eliminated orbitals. coupling and overlap have rows
    on retained orbitals and columns on eliminated orbitals. Omit s and
    overlap for an orthonormal basis. Supply the same complex energy as in
    the retained Green function. This is not a reservoir or a loss term.
    """

    def __init__(self, h, coupling, *, s=None, overlap=None):
        h = np.asarray(h)
        if h.ndim != 2 or not h.size or h.shape[0] != h.shape[1]:
            raise ValueError("h must be a nonempty square matrix")
        for a in (h, s):
            if a is not None:
                a = np.asarray(a)
                if a.shape != h.shape or not np.allclose(a, a.conj().T, rtol=1e-10, atol=1e-12):
                    raise ValueError("h and s must be Hermitian with equal dimensions")
        coupling = np.asarray(coupling)
        if (coupling.ndim != 2 or not coupling.size or coupling.shape[1] != len(h)
                or not np.isfinite(coupling).all()):
            raise ValueError("coupling needs one column per eliminated orbital")
        if overlap is not None and (np.shape(overlap) != coupling.shape or not np.isfinite(overlap).all()):
            raise ValueError("overlap must match coupling")
        self.poles, self._basis = eigh(h, s)
        self._h = coupling @ self._basis
        self._s = None if overlap is None else np.asarray(overlap) @ self._basis

    def _response(self, z):
        if np.ndim(z) or not np.isfinite(z) or np.any(z == self.poles):
            raise ValueError("expected a finite scalar energy away from isolated poles")
        # At complex z the return hopping uses z, not its conjugate.
        right = self._h.conj().T
        if self._s is not None:
            right = right - z * self._s.conj().T
        return right / (z - self.poles[:, None])

    def self_energy(self, z):
        """Subtract this matrix from z S - H on the retained orbitals."""
        left = self._h if self._s is None else self._h - z * self._s
        return left @ self._response(z)

    def amplitudes(self, z, retained):
        """Recover eliminated amplitudes for states driven on retained orbitals."""
        return self._basis @ (self._response(z) @ retained)
