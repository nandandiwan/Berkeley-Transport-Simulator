#!/usr/bin/env python3
"""Synthetic Ozaki DM reference: full P matrix vs exact thermal projector.

Validates Berkeley's Ozaki arc construction on small complex Hermitian
systems **without** QATK, leads, or the 1040-orbital device.  Use this
before debugging the PN junction contour mismatch.

Tests
-----
1. **5×5 complex Hermitian** (random, S = I): exact ``P(T)`` from eigenvectors
   vs Berkeley ``P = 2·[(M†−M)/(2πi) + 0.5 S⁻¹]``.
2. **2-atom p-chain (4×4)** with Bloch phase ``t·e^{iφ}``: mimics a single
   k-point's complex hopping without a BZ sum.

Pass criteria (default): ``||P_B − P_exact||_F / ||P_exact||_F < 1e-10``.

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_ozaki_matrix_reference.py
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.linalg import eigh

from energy_integration import OzakiContour
from negf_functions import KT


def _exact_thermal_density_matrix(
    H: np.ndarray,
    S: np.ndarray,
    *,
    mu: float,
    kT: float,
) -> np.ndarray:
    """Spin-summed equilibrium DM: Σ_n f(ε_n−μ) |c_n⟩⟨c_n| (orthogonal)."""
    H = np.asarray(H, dtype=np.complex128)
    S = np.asarray(S, dtype=np.complex128)
    evals, vecs = eigh(H, S)
    f = 1.0 / (1.0 + np.exp(np.clip((evals - mu) / kT, -200.0, 200.0)))
    D = np.zeros_like(H, dtype=np.complex128)
    for n, fn in enumerate(f):
        if fn < 1e-30:
            continue
        c = vecs[:, n : n + 1]
        D += fn * (c @ c.conj().T)
    return 2.0 * D  # spin-summed


def _berkeley_ozaki_density_matrix(
    H: np.ndarray,
    S: np.ndarray,
    *,
    mu: float,
    kT: float,
    n_poles: int,
    hermitise_mulliken: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (P_spin_summed, M_acc) with no lead self-energy."""
    n = H.shape[0]
    I = np.eye(n, dtype=np.complex128)
    oc = OzakiContour(mu=mu, kT=kT, n_poles=n_poles)
    cE, cw = oc.points_and_weights()
    M = np.zeros((n, n), dtype=np.complex128)
    for z, w in zip(cE, cw):
        G = np.linalg.solve(z * S - H, I)
        M += w * G
    Sinv = np.linalg.solve(S, I)
    D_per_spin = (M.conj().T - M) / (2.0 * np.pi * 1j) + 0.5 * Sinv
    P = 2.0 * D_per_spin
    if hermitise_mulliken:
        # Hermitian Mulliken path does not change P here; exposed for extension.
        pass
    return P, M


def _report_case(name: str, P_ref: np.ndarray, P_berk: np.ndarray, S: np.ndarray):
    dP = P_berk - P_ref
    frob = float(np.linalg.norm(dP))
    rel = frob / max(float(np.linalg.norm(P_ref)), 1e-30)
    tr_ref = float(np.real(np.trace(P_ref @ S)))
    tr_b = float(np.real(np.trace(P_berk @ S)))
    m_ref = np.real(np.diag(P_ref @ S))
    m_b = np.real(np.diag(P_berk @ S))
    n = S.shape[0]
    mask = np.ones((n, n), bool)
    np.fill_diagonal(mask, False)
    print(f"\n--- {name} ---")
    print(f"  ||dP||_F = {frob:.3e}  rel = {rel:.3e}")
    print(f"  Tr(PS)  ref={tr_ref:.8f}  berk={tr_b:.8f}  diff={(tr_b-tr_ref)*1e3:.3f} me")
    print(f"  max|diag Mulliken| diff = {np.max(np.abs(m_b-m_ref))*1e3:.3f} me")
    print(f"  offdiag ||dP||_F / full = "
          f"{np.linalg.norm(dP[mask])/max(frob,1e-30):.3f}")
    return rel


def _random_complex_hermitian(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    H = (A + A.conj().T) / 2.0
    H += np.diag(rng.uniform(-2.0, 2.0, n))
    return H.astype(np.complex128)


def _two_atom_p_chain(phi: float, t: float = 0.5) -> np.ndarray:
    """4-orbital px/py on two sites with complex hopping (Bloch phase φ)."""
    h = np.array(
        [
            [0.0, 0.0, t * np.exp(1j * phi), 0.0],
            [0.0, 0.0, 0.0, t * np.exp(1j * phi)],
            [t * np.exp(-1j * phi), 0.0, 0.0, 0.0],
            [0.0, t * np.exp(-1j * phi), 0.0, 0.0],
        ],
        dtype=np.complex128,
    )
    h += np.diag([0.1, -0.05, 0.1, -0.05])
    return h


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mu", type=float, default=0.0)
    ap.add_argument("--n-poles", type=int, default=128)
    ap.add_argument("--tol-rel", type=float, default=1e-10)
    args = ap.parse_args()

    mu = float(args.mu)
    kT = KT
    n_poles = int(args.n_poles)

    print("=" * 72)
    print("Synthetic Ozaki DM vs exact thermal reference")
    print(f"  mu = {mu:+.4f} eV   kT = {kT:.6f} eV   M = {n_poles}")
    print("=" * 72)

    worst = 0.0

    # Case A: 5×5 complex Hermitian (documented in energy_integration.py)
    H5 = _random_complex_hermitian(5, seed=42)
    S5 = np.eye(5, dtype=np.complex128)
    P_ref5 = _exact_thermal_density_matrix(H5, S5, mu=mu, kT=kT)
    P_b5, _ = _berkeley_ozaki_density_matrix(
        H5, S5, mu=mu, kT=kT, n_poles=n_poles)
    worst = max(worst, _report_case("5×5 complex Hermitian (S=I)", P_ref5, P_b5, S5))

    # Case B: 2×2 nonorthogonal (contour_density_smoke toy)
    H2 = np.array([[-0.90, -0.12], [-0.12, 0.65]], dtype=np.complex128)
    S2 = np.array([[1.00, 0.18], [0.18, 1.00]], dtype=np.complex128)
    P_ref2 = _exact_thermal_density_matrix(H2, S2, mu=mu, kT=kT)
    P_b2, _ = _berkeley_ozaki_density_matrix(
        H2, S2, mu=mu, kT=kT, n_poles=n_poles)
    worst = max(worst, _report_case("2×2 nonorthogonal toy", P_ref2, P_b2, S2))

    # Case C: 4×4 p-chain at several Bloch phases (k-like)
    for phi_deg in (0, 45, 90, 135):
        phi = np.deg2rad(phi_deg)
        H4 = _two_atom_p_chain(phi)
        S4 = np.eye(4, dtype=np.complex128)
        P_ref4 = _exact_thermal_density_matrix(H4, S4, mu=mu, kT=kT)
        P_b4, _ = _berkeley_ozaki_density_matrix(
            H4, S4, mu=mu, kT=kT, n_poles=n_poles)
        worst = max(
            worst,
            _report_case(f"2-atom p-chain φ={phi_deg}°", P_ref4, P_b4, S4),
        )

    print("\n" + "=" * 72)
    ok = worst < args.tol_rel
    print(f"  worst rel ||dP||_F = {worst:.3e}  "
          f"({'PASS' if ok else 'FAIL'} tol={args.tol_rel:.0e})")
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
