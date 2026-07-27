# -*- coding: utf-8 -*-
"""Self-contained Ozaki Padé poles/weights for QATK scripts (no Berkeley imports).

Matches ``negf.energy_integration.ozaki_poles_and_weights`` / ``OzakiContour``.
"""
from __future__ import absolute_import

import numpy as np

# Room-temperature kT in eV (same as negf_functions.KT @ 300 K)
KT_EV = 8.617333262145e-5 * 300.0


def ozaki_poles_and_weights(n_poles):
    """Return Ozaki poles ``z_p`` (kT units) and residues ``R_p`` (all negative)."""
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


def ozaki_contour_points_and_weights(mu_eV, kT_eV, n_poles):
    """Complex contour energies and weights for ``M = sum_p w_p G(z_p)``."""
    z_p, R_p = ozaki_poles_and_weights(n_poles)
    E = float(mu_eV) + 1j * z_p * float(kT_eV)
    w = (2.0 * np.pi * 1j) * float(kT_eV) * R_p
    return E.astype(np.complex128), w.astype(np.complex128)


def load_contour_from_reference(ref_dir, ozaki_poles, fermi_eV, kT_eV=None):
    """Load ``qatk_sigma_contour_E.npy`` and Berkeley-compatible Ozaki weights.

    Uses ``qatk_contour_W_eV.npy`` from *ref_dir* when present and long enough;
    otherwise recomputes weights from the Padé formula.
    """
    import os

    cE_all = np.load(os.path.join(ref_dir, "qatk_sigma_contour_E.npy")).astype(
        np.complex128)
    kT = float(KT_EV if kT_eV is None else kT_eV)
    _, cw_berk = ozaki_contour_points_and_weights(fermi_eV, kT, ozaki_poles)
    cw_path = os.path.join(ref_dir, "qatk_contour_W_eV.npy")
    if os.path.isfile(cw_path):
        cw_try = np.load(cw_path).astype(np.complex128)
        if cw_try.size >= cE_all.size:
            return cE_all, cw_berk, cw_try
    return cE_all, cw_berk, cw_berk
