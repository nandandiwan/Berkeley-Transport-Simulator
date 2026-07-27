"""Small dense NEGF helpers for tests and contour prototyping."""
from __future__ import annotations

import numpy as np

from energy_integration import trapezoid_weights
from negf_functions import KT


def embed_two_terminal_self_energies(n_orb, sigma_L, sigma_R):
    """Embed lead self-energy blocks into a full device-sized matrix."""
    n_orb = int(n_orb)
    sigma_L = np.asarray(sigma_L, dtype=np.complex128)
    sigma_R = np.asarray(sigma_R, dtype=np.complex128)
    if sigma_L.ndim != 2 or sigma_L.shape[0] != sigma_L.shape[1]:
        raise ValueError("sigma_L must be a square matrix")
    if sigma_R.ndim != 2 or sigma_R.shape[0] != sigma_R.shape[1]:
        raise ValueError("sigma_R must be a square matrix")
    if sigma_L.shape[0] > n_orb or sigma_R.shape[0] > n_orb:
        raise ValueError("lead self-energy blocks cannot exceed device size")

    sigma = np.zeros((n_orb, n_orb), dtype=np.complex128)
    nL = sigma_L.shape[0]
    nR = sigma_R.shape[0]
    if nL:
        sigma[:nL, :nL] += sigma_L
    if nR:
        sigma[-nR:, -nR:] += sigma_R
    return sigma


def dense_retarded_green(E, H, S=None, sigma_L=None, sigma_R=None, eta=0.0):
    """Return dense retarded Green's function at real or complex energy."""
    H = np.asarray(H, dtype=np.complex128)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError("H must be a square matrix")
    n_orb = H.shape[0]
    if S is None:
        S = np.eye(n_orb, dtype=np.complex128)
    else:
        S = np.asarray(S, dtype=np.complex128)
        if S.shape != H.shape:
            raise ValueError("S shape must match H")

    z = complex(E)
    if z.imag == 0.0 and eta:
        z += 1j * float(eta)
    sigma = np.zeros_like(H)
    if sigma_L is not None or sigma_R is not None:
        if sigma_L is None:
            sigma_L = np.zeros((0, 0), dtype=np.complex128)
        if sigma_R is None:
            sigma_R = np.zeros((0, 0), dtype=np.complex128)
        sigma = embed_two_terminal_self_energies(n_orb, sigma_L, sigma_R)

    return np.linalg.solve(z * S - H - sigma, np.eye(n_orb, dtype=np.complex128))


def fermi(E, mu, kT=KT):
    """Fermi occupation for real-energy integrations."""
    return 1.0 / (1.0 + np.exp(np.clip((np.asarray(E) - mu) / kT, -200, 200)))


def spectral_density_diag(G):
    """Return diagonal spectral density from a retarded Green's function."""
    return np.real(-np.diag(G).imag / np.pi)


def equilibrium_density_real_axis(
    H,
    S,
    sigma_fn,
    E_grid,
    weights,
    mu,
    *,
    eta=0.0,
    kT=KT,
):
    """Return diagonal equilibrium density from a real-axis quadrature."""
    E_grid = np.asarray(E_grid, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if E_grid.shape != weights.shape:
        raise ValueError("E_grid and weights must have the same shape")

    H = np.asarray(H, dtype=np.complex128)
    density = np.zeros(H.shape[0], dtype=float)
    for E, w in zip(E_grid, weights):
        G = dense_retarded_green(
            E,
            H,
            S,
            sigma_L=sigma_fn(E, "L"),
            sigma_R=sigma_fn(E, "R"),
            eta=eta,
        )
        density += spectral_density_diag(G) * float(fermi(E, mu, kT)) * w
    return density


def accumulate_complex_green(
    H,
    S,
    sigma_fn,
    contour_E,
    contour_weights,
):
    """Return ``sum_i w_i G(E_i)`` for a complex-energy contour grid."""
    contour_E = np.asarray(contour_E)
    contour_weights = np.asarray(contour_weights, dtype=np.complex128)
    if contour_E.shape != contour_weights.shape:
        raise ValueError("contour_E and contour_weights must have the same shape")

    H = np.asarray(H, dtype=np.complex128)
    accum = np.zeros_like(H, dtype=np.complex128)
    for E, w in zip(contour_E, contour_weights):
        accum += w * dense_retarded_green(
            E,
            H,
            S,
            sigma_L=sigma_fn(E, "L"),
            sigma_R=sigma_fn(E, "R"),
        )
    return accum


def closed_contour_points_weights(center, radius, n_points=64):
    """Return counter-clockwise circular contour points and ``dz`` weights."""
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    if n_points < 8:
        raise ValueError("n_points must be at least 8")
    theta = np.linspace(0.0, 2.0 * np.pi, int(n_points), endpoint=False)
    dtheta = 2.0 * np.pi / int(n_points)
    points = complex(center) + float(radius) * np.exp(1j * theta)
    weights = 1j * float(radius) * np.exp(1j * theta) * dtheta
    return points, weights


def equilibrium_density_closed_contour_matrix(
    H,
    S=None,
    *,
    center,
    radius,
    n_points=96,
    sigma_fn=None,
):
    """Return an equilibrium density matrix from a closed complex contour.

    This is a zero-temperature contour projector: the contour must enclose the
    occupied device poles and exclude the empty poles.  It is the simplest
    verifiable version of the complex integration idea used in NEGF-DFT codes.
    Production finite-temperature TranSIESTA-style calculations add Fermi-pole
    handling and a real-axis nonequilibrium correction.
    """
    H = np.asarray(H, dtype=np.complex128)
    if S is None:
        S = np.eye(H.shape[0], dtype=np.complex128)
    else:
        S = np.asarray(S, dtype=np.complex128)
    if sigma_fn is None:
        def sigma_fn(E, lead="L"):
            return np.zeros((0, 0), dtype=np.complex128)

    points, weights = closed_contour_points_weights(
        center, radius, n_points=n_points)
    accum = np.zeros_like(H, dtype=np.complex128)
    for z, dz in zip(points, weights):
        accum += dz * dense_retarded_green(
            z,
            H,
            S,
            sigma_L=sigma_fn(z, "L"),
            sigma_R=sigma_fn(z, "R"),
        )
    return accum / (2j * np.pi)


def equilibrium_density_contour_path_matrix(
    H,
    S,
    sigma_fn,
    contour_E,
    contour_weights,
):
    """Return ``(2 pi i)^-1 int_C G(z) dz`` on a supplied contour path."""
    accum = accumulate_complex_green(H, S, sigma_fn, contour_E, contour_weights)
    return accum / (2j * np.pi)


def mulliken_population_from_density_matrix(D, S=None):
    """Return orbital Mulliken populations ``Re diag(D S)``."""
    D = np.asarray(D, dtype=np.complex128)
    if S is None:
        S = np.eye(D.shape[0], dtype=np.complex128)
    else:
        S = np.asarray(S, dtype=np.complex128)
    if D.shape != S.shape:
        raise ValueError("D and S must have the same shape")
    return np.real(np.diag(D @ S))


def nonequilibrium_correction_real_axis(
    H,
    S,
    sigma_fn,
    E_grid,
    weights,
    mu_from,
    mu_to,
    lead="R",
    *,
    eta=0.0,
    kT=KT,
):
    """Return dense bias-window correction ``∫ A_lead(E)[f_to-f_from] dE``."""
    H = np.asarray(H, dtype=np.complex128)
    S = np.eye(H.shape[0], dtype=np.complex128) if S is None else np.asarray(S)
    E_grid = np.asarray(E_grid, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if E_grid.shape != weights.shape:
        raise ValueError("E_grid and weights must have the same shape")

    lead_key = str(lead).upper()
    out = np.zeros_like(H, dtype=np.complex128)
    for E, w in zip(E_grid, weights):
        sigL = sigma_fn(E, "L")
        sigR = sigma_fn(E, "R")
        G = dense_retarded_green(
            E, H, S, sigma_L=sigL, sigma_R=sigR, eta=eta)
        Sigma = embed_two_terminal_self_energies(
            H.shape[0],
            sigL if lead_key == "L" else np.zeros((0, 0)),
            sigR if lead_key == "R" else np.zeros((0, 0)),
        )
        Gamma = 1j * (Sigma - Sigma.conj().T)
        A_lead = G @ Gamma @ G.conj().T / (2.0 * np.pi)
        df = fermi(E, mu_to, kT) - fermi(E, mu_from, kT)
        out += A_lead * float(df) * float(w)
    return out


def density_matrix_contour_equilibrium_plus_correction(
    H,
    S,
    sigma_fn,
    *,
    contour_center,
    contour_radius,
    contour_points=96,
    E_window=None,
    window_weights=None,
    mu_eq=0.0,
    mu_other=None,
    correction_lead="R",
    eta=0.0,
    kT=KT,
):
    """Return ``D_eq + Delta D`` using complex equilibrium integration.

    ``D_eq`` is computed by a closed contour enclosing the occupied poles for
    the chosen equilibrium reference.  If ``mu_other`` and ``E_window`` are
    supplied, a real-axis correction from ``mu_eq`` to ``mu_other`` is added for
    the requested lead.  This mirrors the TranSIESTA density split in a compact
    dense form suitable for toy-device verification.
    """
    D_eq = equilibrium_density_closed_contour_matrix(
        H,
        S,
        center=contour_center,
        radius=contour_radius,
        n_points=contour_points,
        sigma_fn=sigma_fn,
    )
    if mu_other is None or E_window is None:
        return D_eq
    if window_weights is None:
        window_weights = trapezoid_weights(E_window)
    return D_eq + nonequilibrium_correction_real_axis(
        H,
        S,
        sigma_fn,
        E_window,
        window_weights,
        mu_from=mu_eq,
        mu_to=mu_other,
        lead=correction_lead,
        eta=eta,
        kT=kT,
    )
