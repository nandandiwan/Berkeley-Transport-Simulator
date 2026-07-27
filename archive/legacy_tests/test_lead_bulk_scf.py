"""Tests for the periodic lead-bulk SCF used by the ATK-style PN recipe."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


_HERE = Path(__file__).resolve().parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from lead_bulk_scf import (
    LeadBulkSCFResult,
    lead_blocks_from_device_endpoints,
    lead_blocks_from_principal_layers,
    solve_lead_bulk_scf,
)
from lead_self_energy import surface_greens_function_sancho_rubio


def _toy_two_band_chain(n_atoms_per_layer: int = 4,
                        on_site: float = 0.0,
                        hop: float = 1.0):
    """Build an orthogonal 1D nearest-neighbour chain with N atoms per layer.

    Returns ``(H00, H01, S00, S01)`` for a periodic chain whose principal
    layer contains ``n_atoms_per_layer`` orbitals.  This is the simplest
    nontrivial setting for a Sancho-Rubio surface GF test.
    """
    n = int(n_atoms_per_layer)
    if n <= 0:
        raise ValueError("n_atoms_per_layer must be positive")
    H00 = np.full((n, n), 0.0, dtype=complex)
    np.fill_diagonal(H00, on_site)
    for i in range(n - 1):
        H00[i, i + 1] = hop
        H00[i + 1, i] = hop
    H01 = np.zeros((n, n), dtype=complex)
    H01[-1, 0] = hop
    S00 = np.eye(n, dtype=complex)
    S01 = np.zeros((n, n), dtype=complex)
    return H00, H01, S00, S01


def _analytic_filling_two_atom_chain(phi: float, mu: float, eta: float,
                                     hop: float = 1.0,
                                     E_grid: np.ndarray | None = None):
    """Reference per-atom filling for a 1D chain via direct k integration.

    1D chain with on-site shift ``-phi`` has dispersion
    ``E(k) = -phi + 2 hop cos(k)`` for ``k in [-pi, pi]``.  The Mulliken
    population per atom equals ``mean over k of f(E(k) - mu)``.
    """
    if E_grid is None:
        E_grid = np.linspace(-12.0, 12.0, 4001)
    KT = 0.025852
    n_k = 2001
    k = np.linspace(-np.pi, np.pi, n_k, endpoint=False)
    E_k = -phi + 2.0 * hop * np.cos(k)
    x = (E_k - mu) / KT
    f = np.where(x > 200.0, 0.0,
                 np.where(x < -200.0, 1.0, 1.0 / (1.0 + np.exp(np.clip(x, -200, 200)))))
    return float(np.mean(f))


def test_lead_bulk_scf_orthogonal_two_band_chain_neutral():
    """Charge neutrality on an orthogonal 1D chain pins phi to 0 at half-filling.

    A 1D chain with on-site 0 and hop t has dispersion E(k) = 2 t cos(k),
    so at mu = 0 the spinless filling is exactly 0.5 electron per orbital.
    """
    H00, H01, S00, S01 = _toy_two_band_chain(n_atoms_per_layer=4, hop=1.0)
    E_grid = np.linspace(-6.0, 6.0, 481)
    NEUTRAL = 0.5

    common = dict(
        H00=H00, S00=S00, H01=H01, S01=S01,
        NdNa_per_atom=0.0,
        mu_lead_eV=0.0,
        E_grid=E_grid,
        eta=2.0e-2,
        n0_neutral_per_atom=NEUTRAL,
        orbs_per_atom=1,
        phi_bracket=(-1.0, 1.0),
        side="L",
        density_method="band_sum",
    )
    result = solve_lead_bulk_scf(**common)
    assert isinstance(result, LeadBulkSCFResult)
    assert abs(result.phi_bulk_V) < 5.0e-2
    assert abs(result.achieved_n_per_atom - NEUTRAL) < 5.0e-3


def test_lead_bulk_scf_orthogonal_chain_donor_doping_lifts_phi():
    """Donor doping (target n > neutral) requires phi > 0 (bands shift down)."""
    H00, H01, S00, S01 = _toy_two_band_chain(n_atoms_per_layer=4, hop=1.0)
    E_grid = np.linspace(-6.0, 6.0, 481)
    NEUTRAL = 0.5
    NdNa = 0.05

    result = solve_lead_bulk_scf(
        H00=H00, S00=S00, H01=H01, S01=S01,
        NdNa_per_atom=NdNa,
        mu_lead_eV=0.0,
        E_grid=E_grid,
        eta=2.0e-2,
        n0_neutral_per_atom=NEUTRAL,
        orbs_per_atom=1,
        phi_bracket=(-2.0, 2.0),
        side="L",
        density_method="band_sum",
    )
    assert result.phi_bulk_V > 0.0
    assert abs(result.achieved_n_per_atom - (NEUTRAL + 0.5 * NdNa)) < 5.0e-3


def test_lead_bulk_scf_orthogonal_chain_acceptor_doping_lowers_phi():
    """Acceptor doping (target n < neutral) requires phi < 0 (bands shift up)."""
    H00, H01, S00, S01 = _toy_two_band_chain(n_atoms_per_layer=4, hop=1.0)
    E_grid = np.linspace(-6.0, 6.0, 481)
    NEUTRAL = 0.5
    NdNa = -0.05

    result = solve_lead_bulk_scf(
        H00=H00, S00=S00, H01=H01, S01=S01,
        NdNa_per_atom=NdNa,
        mu_lead_eV=0.0,
        E_grid=E_grid,
        eta=2.0e-2,
        n0_neutral_per_atom=NEUTRAL,
        orbs_per_atom=1,
        phi_bracket=(-2.0, 2.0),
        side="L",
        density_method="band_sum",
    )
    assert result.phi_bulk_V < 0.0
    assert abs(result.achieved_n_per_atom - (NEUTRAL + 0.5 * NdNa)) < 5.0e-3


def test_lead_bulk_scf_density_matches_analytic_one_band_chain():
    """Sancho-Rubio Mulliken filling matches analytic 1D chain at phi=0."""
    H00, H01, S00, S01 = _toy_two_band_chain(n_atoms_per_layer=2, hop=1.0)
    E_grid = np.linspace(-6.0, 6.0, 1201)
    eta = 5.0e-3
    mu = 0.0
    NEUTRAL = 0.5
    result = solve_lead_bulk_scf(
        H00=H00, S00=S00, H01=H01, S01=S01,
        NdNa_per_atom=0.0,
        mu_lead_eV=mu,
        E_grid=E_grid,
        eta=eta,
        n0_neutral_per_atom=NEUTRAL,
        orbs_per_atom=1,
        phi_bracket=(-0.5, 0.5),
        side="L",
        density_method="band_sum",
    )
    n_analytic = _analytic_filling_two_atom_chain(
        phi=result.phi_bulk_V, mu=mu, eta=eta, hop=1.0)
    assert abs(result.achieved_n_per_atom - n_analytic) < 1.5e-2


def test_lead_bulk_scf_phi_bracket_failure_raises():
    """A bracket that does not contain the root must raise."""
    H00, H01, S00, S01 = _toy_two_band_chain(n_atoms_per_layer=4, hop=1.0)
    E_grid = np.linspace(-6.0, 6.0, 401)
    with pytest.raises(RuntimeError, match="bracket"):
        solve_lead_bulk_scf(
            H00=H00, S00=S00, H01=H01, S01=S01,
            NdNa_per_atom=0.0,
            mu_lead_eV=0.0,
            E_grid=E_grid,
            eta=2.0e-2,
            n0_neutral_per_atom=0.5,
            orbs_per_atom=1,
            phi_bracket=(-2.0, -1.5),  # both below neutrality on n axis
            side="L",
            density_method="band_sum",
        )


def test_lead_blocks_from_device_endpoints_round_trip():
    """End-to-end check that endpoint slicing pulls the right blocks."""
    rng = np.random.default_rng(0)
    n = 4
    n_lead = 2
    H = rng.normal(size=(n, n))
    H = 0.5 * (H + H.T)
    S = np.eye(n) + 0.05 * rng.normal(size=(n, n))
    S = 0.5 * (S + S.T)
    blocks = lead_blocks_from_device_endpoints(H, S, n_lead)
    H00_L, H01_L, H10_L, S00_L, S01_L, S10_L = blocks["L"]
    np.testing.assert_allclose(H00_L, H[:n_lead, :n_lead])
    np.testing.assert_allclose(H01_L, H[:n_lead, n_lead:2 * n_lead])
    np.testing.assert_allclose(H10_L, H[n_lead:2 * n_lead, :n_lead])
    np.testing.assert_allclose(S00_L, S[:n_lead, :n_lead])
    H00_R, H01_R, H10_R, S00_R, S01_R, S10_R = blocks["R"]
    np.testing.assert_allclose(H00_R, H[-n_lead:, -n_lead:])
    np.testing.assert_allclose(H01_R, H[-n_lead:, -2 * n_lead:-n_lead])


def test_lead_blocks_from_principal_layers_split():
    """Splitting a doubled principal-layer block returns the right pieces."""
    rng = np.random.default_rng(1)
    n_lead = 3
    H_block = rng.normal(size=(2 * n_lead, 2 * n_lead))
    S_block = np.eye(2 * n_lead)
    blocks = lead_blocks_from_principal_layers(
        H_block, S_block, H_block, S_block)
    H00_L, H01_L, H10_L, S00_L, S01_L, S10_L = blocks["L"]
    np.testing.assert_allclose(H00_L, H_block[:n_lead, :n_lead])
    np.testing.assert_allclose(H01_L, H_block[:n_lead, n_lead:])
    np.testing.assert_allclose(H10_L, H_block[n_lead:, :n_lead])
    np.testing.assert_allclose(S00_L, np.eye(n_lead))


def test_surface_greens_function_orthogonal_chain_imag_negative():
    """Surface GF on a 1D chain has negative imaginary part (LDOS positive)."""
    H00, H01, _, _ = _toy_two_band_chain(n_atoms_per_layer=2, hop=1.0)
    g = surface_greens_function_sancho_rubio(0.0 + 1.0e-2j, H00, H01)
    ldos = -np.imag(np.diag(g)) / np.pi
    assert np.all(ldos > 0.0)


def test_lead_bulk_scf_parallel_matches_serial():
    """Parallelized energy quadrature must produce the same result as serial."""
    H00, H01, S00, S01 = _toy_two_band_chain(n_atoms_per_layer=4, hop=1.0)
    E_grid = np.linspace(-6.0, 6.0, 401)
    common = dict(
        H00=H00, S00=S00, H01=H01, S01=S01,
        NdNa_per_atom=0.05,
        mu_lead_eV=0.0,
        E_grid=E_grid,
        eta=2.0e-2,
        n0_neutral_per_atom=0.5,
        orbs_per_atom=1,
        phi_bracket=(-2.0, 2.0),
        side="L",
        density_method="band_sum",
    )
    serial = solve_lead_bulk_scf(n_workers=1, **common)
    parallel = solve_lead_bulk_scf(n_workers=4, **common)
    assert abs(serial.phi_bulk_V - parallel.phi_bulk_V) < 1.0e-4
    assert abs(serial.achieved_n_per_atom - parallel.achieved_n_per_atom) < 1.0e-6
    np.testing.assert_allclose(serial.n_bulk_orb, parallel.n_bulk_orb,
                               atol=1.0e-6)


def test_lead_bulk_scf_kresolved_single_kpoint_matches_gamma():
    """k-resolved path with one k-point and weight 1 must match Gamma-only."""
    H00, H01, S00, S01 = _toy_two_band_chain(n_atoms_per_layer=4, hop=1.0)
    E_grid = np.linspace(-6.0, 6.0, 401)
    common = dict(
        NdNa_per_atom=0.05,
        mu_lead_eV=0.0,
        E_grid=E_grid,
        eta=2.0e-2,
        n0_neutral_per_atom=0.5,
        orbs_per_atom=1,
        phi_bracket=(-2.0, 2.0),
        side="L",
        density_method="band_sum",
    )
    gamma = solve_lead_bulk_scf(
        H00=H00, S00=S00, H01=H01, S01=S01, **common)
    H00_k = H00[np.newaxis]
    H01_k = H01[np.newaxis]
    S00_k = S00[np.newaxis]
    S01_k = S01[np.newaxis]
    kres = solve_lead_bulk_scf(
        H00=H00_k, S00=S00_k, H01=H01_k, S01=S01_k,
        kweights=np.array([1.0]), **common)
    assert abs(gamma.phi_bulk_V - kres.phi_bulk_V) < 1.0e-6
    np.testing.assert_allclose(gamma.n_bulk_orb, kres.n_bulk_orb, atol=1.0e-9)


def test_lead_bulk_scf_kresolved_two_phi_shifted_kpoints():
    """A 2-k-point grid where both blocks are rigid potential shifts of one
    base block reduces to evaluating the bulk SCF on the average shifted
    Hamiltonian. With NdNa=0 and a symmetric (+/-V) shift the converged
    phi_bulk_V should be 0 by symmetry."""
    H00, H01, S00, S01 = _toy_two_band_chain(n_atoms_per_layer=4, hop=1.0)
    V = 0.3
    H00_k = np.stack([H00 + V * S00, H00 - V * S00], axis=0)
    H01_k = np.stack([H01 + V * S01, H01 - V * S01], axis=0)
    S00_k = np.stack([S00, S00], axis=0)
    S01_k = np.stack([S01, S01], axis=0)
    E_grid = np.linspace(-6.0, 6.0, 401)
    result = solve_lead_bulk_scf(
        H00=H00_k, S00=S00_k, H01=H01_k, S01=S01_k,
        NdNa_per_atom=0.0,
        mu_lead_eV=0.0,
        E_grid=E_grid,
        eta=2.0e-2,
        n0_neutral_per_atom=0.5,
        orbs_per_atom=1,
        phi_bracket=(-1.5, 1.5),
        side="L",
        kweights=np.array([0.5, 0.5]),
        density_method="band_sum",
    )
    assert abs(result.phi_bulk_V) < 5.0e-2


def test_lead_blocks_from_device_endpoints_supports_kstack():
    """Endpoint slicing must accept a 3D (n_k, n, n) device stack."""
    rng = np.random.default_rng(2)
    n_k, n, n_lead = 3, 4, 2
    H_k = rng.normal(size=(n_k, n, n)) + 1j * rng.normal(size=(n_k, n, n))
    S_k = (np.eye(n)[None] + 0.05 * (
        rng.normal(size=(n_k, n, n)) + 1j * rng.normal(size=(n_k, n, n))))
    blocks = lead_blocks_from_device_endpoints(H_k, S_k, n_lead)
    H00_L, H01_L, H10_L, S00_L, S01_L, S10_L = blocks["L"]
    assert H00_L.shape == (n_k, n_lead, n_lead)
    np.testing.assert_allclose(H00_L, H_k[:, :n_lead, :n_lead])
    np.testing.assert_allclose(H01_L, H_k[:, :n_lead, n_lead:2 * n_lead])
    np.testing.assert_allclose(S10_L, S_k[:, n_lead:2 * n_lead, :n_lead])
    H00_R, H01_R, H10_R, S00_R, S01_R, S10_R = blocks["R"]
    np.testing.assert_allclose(H00_R, H_k[:, -n_lead:, -n_lead:])
    np.testing.assert_allclose(H01_R, H_k[:, -n_lead:, -2 * n_lead:-n_lead])
