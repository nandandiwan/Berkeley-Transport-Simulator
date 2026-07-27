"""Smoke check for contour-equilibrium plus real-axis correction density.

This is a deliberately tiny nonorthogonal two-orbital problem.  The closed
complex contour should reproduce the exact occupied generalized-eigenvector
projector, and the real-axis nonequilibrium correction should vanish when the
two chemical potentials are equal.
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.linalg import eigh

from dense_negf import (
    density_matrix_contour_equilibrium_plus_correction,
    equilibrium_density_closed_contour_matrix,
    embed_two_terminal_self_energies,
    mulliken_population_from_density_matrix,
    nonequilibrium_correction_real_axis,
)
from energy_integration import trapezoid_weights
from lead_self_energy import SanchoRubioLead, TwoTerminalSanchoRubioLeads


def _toy_problem():
    H = np.array([[-0.90, -0.12], [-0.12, 0.65]], dtype=np.complex128)
    S = np.array([[1.00, 0.18], [0.18, 1.00]], dtype=np.complex128)
    return H, S


def _exact_lowest_projector(H, S):
    evals, vecs = eigh(H, S)
    c = vecs[:, 0]
    return evals, np.outer(c, c.conj())


def _zero_sigma(E, lead="L"):
    return np.zeros((0, 0), dtype=np.complex128)


def _wideband_sigma(E, lead="L"):
    if str(lead).upper() == "L":
        return np.array([[-0.08j]], dtype=np.complex128)
    return np.array([[-0.11j]], dtype=np.complex128)


def _sancho_sigma_fn():
    lead = SanchoRubioLead(
        H00=np.array([[0.0]], dtype=np.complex128),
        H01=np.array([[-1.0]], dtype=np.complex128),
        eta=1.0e-9,
    )
    leads = TwoTerminalSanchoRubioLeads(
        E_grid=np.linspace(-2.5, 2.5, 101),
        left=lead,
        right=lead,
    )
    return leads.sigma_fn()


def run(args):
    H, S = _toy_problem()
    evals, D_exact = _exact_lowest_projector(H, S)
    gap = float(np.real(evals[1] - evals[0]))
    center = float(np.real(evals[0]))
    radius = 0.35 * gap

    D_contour = equilibrium_density_closed_contour_matrix(
        H,
        S,
        center=center,
        radius=radius,
        n_points=args.contour_points,
        sigma_fn=_zero_sigma,
    )
    q_exact = mulliken_population_from_density_matrix(D_exact, S)
    q_contour = mulliken_population_from_density_matrix(D_contour, S)

    E_window = np.linspace(-0.2, 0.2, args.real_points)
    weights = trapezoid_weights(E_window)
    delta_zero = nonequilibrium_correction_real_axis(
        H,
        S,
        _wideband_sigma,
        E_window,
        weights,
        mu_from=0.0,
        mu_to=0.0,
        lead="R",
        eta=args.eta,
    )
    D_split = density_matrix_contour_equilibrium_plus_correction(
        H,
        S,
        _wideband_sigma,
        contour_center=center,
        contour_radius=radius,
        contour_points=args.contour_points,
        E_window=E_window,
        mu_eq=0.0,
        mu_other=-0.05,
        correction_lead="R",
        eta=args.eta,
    )
    sancho_sigma = _sancho_sigma_fn()
    sancho_complex_sample = sancho_sigma(center + 0.25j, "L")
    sancho_delta_zero = nonequilibrium_correction_real_axis(
        H,
        S,
        sancho_sigma,
        E_window,
        weights,
        mu_from=0.0,
        mu_to=0.0,
        lead="R",
        eta=args.eta,
    )
    sigL0 = sancho_sigma(0.0, "L")
    sigR0 = sancho_sigma(0.0, "R")
    gamma0 = 1j * (
        embed_two_terminal_self_energies(H.shape[0], sigL0, sigR0)
        - embed_two_terminal_self_energies(H.shape[0], sigL0, sigR0).conj().T
    )

    contour_error = float(np.linalg.norm(D_contour - D_exact))
    mulliken_error = float(np.linalg.norm(q_contour - q_exact))
    zero_correction_norm = float(np.linalg.norm(delta_zero))
    split_population = mulliken_population_from_density_matrix(D_split, S)
    sancho_complex_norm = float(np.linalg.norm(sancho_complex_sample))
    sancho_zero_correction_norm = float(np.linalg.norm(sancho_delta_zero))
    gamma0_trace = float(np.real(np.trace(gamma0)))

    print(f"evals_eV=({float(evals[0]):+.8f}, {float(evals[1]):+.8f})")
    print(f"contour_center_radius=({center:+.8f}, {radius:.8f})")
    print(f"contour_error_fro={contour_error:.6e}")
    print(f"mulliken_error_norm={mulliken_error:.6e}")
    print(f"zero_bias_correction_norm={zero_correction_norm:.6e}")
    print(f"exact_mulliken_sum={float(q_exact.sum()):.12f}")
    print(f"contour_mulliken_sum={float(q_contour.sum()):.12f}")
    print(f"split_mulliken_sum={float(split_population.sum()):.12f}")
    print(f"sancho_complex_sigma_norm={sancho_complex_norm:.6e}")
    print(f"sancho_zero_bias_correction_norm={sancho_zero_correction_norm:.6e}")
    print(f"sancho_gamma_trace_at_Ef={gamma0_trace:.6e}")

    ok = (
        contour_error < args.tol
        and mulliken_error < args.tol
        and zero_correction_norm < args.tol
        and np.all(np.isfinite(sancho_complex_sample))
        and sancho_complex_norm > 0.0
        and sancho_zero_correction_norm < args.tol
        and gamma0_trace > 0.0
    )
    return 0 if ok else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contour-points", type=int, default=192)
    parser.add_argument("--real-points", type=int, default=101)
    parser.add_argument("--eta", type=float, default=1.0e-5)
    parser.add_argument("--tol", type=float, default=1.0e-8)
    args = parser.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
