"""Dynamical matrices from force constants.

Units: force constants in eV/angstrom^2, masses in amu; the dynamical matrix handed to
the transport kernel is in meV^2, so that its eigenvalues are (hbar omega / meV)^2.
"""
import numpy as np
from scipy.constants import atomic_mass, elementary_charge, hbar

# hbar * sqrt(eV / angstrom^2 / amu) in meV
ENERGY_UNIT = hbar*np.sqrt(elementary_charge/(1e-20*atomic_mass))/elementary_charge*1e3


def enforce_asr(K, n_atom=None, dof=3):
    """Impose the acoustic sum rule on a force-constant matrix, in place-safe fashion.

    Translational invariance requires sum_j K_ij = 0 for every row: displacing the whole
    crystal rigidly costs no energy.  Numerically-derived force constants violate this at
    the 1e-3..1e-2 level, and the symptom is IMAGINARY frequencies at Gamma -- the single
    most common way a phonon calculation is silently wrong.  The standard fix is to dump
    the residual onto the on-site block:

        K_ii <- K_ii - sum_j K_ij         (3x3 block-wise)

    Returns a new array; the input is not modified.
    """
    K = np.array(K, dtype=float, copy=True)
    n = K.shape[0]
    d = int(dof)                       # 3 for a real crystal; 1 for a 1-D test chain
    if n % d:
        raise ValueError("force-constant size %d is not a multiple of dof=%d" % (n, d))
    na = n // d if n_atom is None else int(n_atom)
    for a in range(na):
        ia = slice(d * a, d * a + d)
        row = K[ia, :].reshape(d, na, d).sum(axis=1)      # sum over all atoms j
        K[ia, ia] -= row
    return K


def dynamical_matrix(K, masses, *, asr=True, dof=3):
    """Mass-scaled dynamical matrix D = M^(-1/2) K M^(-1/2), eigenvalues = omega^2.

    masses: per-ATOM masses in amu (length n_atom), expanded to 3 Cartesian DOF each.
    """
    masses = np.asarray(masses, float)
    K = np.asarray(K, float)
    if K.shape[0] != int(dof) * len(masses):
        raise ValueError("K is %dx%d but masses has %d atoms at dof=%d (expect %d)"
                         % (K.shape[0], K.shape[1], len(masses), dof,
                            int(dof) * len(masses)))
    if asr:
        K = enforce_asr(K, n_atom=len(masses), dof=dof)
    w = 1.0 / np.sqrt(np.repeat(masses, int(dof)))
    return (w[:, None] * K) * w[None, :]


def to_meV2(matrix):
    """Dynamical matrix from eV/angstrom^2/amu to meV^2 (complex matrices stay complex)."""
    return np.asarray(matrix)*ENERGY_UNIT**2


def frequencies(eigenvalues_meV2):
    """hbar omega in meV from eigenvalues in meV^2; imaginary modes come out negative."""
    values = np.asarray(eigenvalues_meV2, float)
    return np.sign(values)*np.sqrt(np.abs(values))
