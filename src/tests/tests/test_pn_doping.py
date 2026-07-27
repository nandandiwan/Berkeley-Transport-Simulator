"""2D PN junction test using DopingProfile + two-band gapped Hamiltonian.

Validates that the doping infrastructure produces correct band bending
across a PN junction at equilibrium. Uses a simple finite-difference Poisson
solver (no dolfinx dependency) for portability.
"""
from __future__ import annotations

import time
import numpy as np

from doping import (
    DopingProfile, DopingBox, doping_profile_to_sites_2d,
    device_nz_with_dopant_background,
)
from hamiltonian_functions import build_slice_two_band, build_device_H
from negf_functions import (
    cache_self_energies, negf_density,
    KT, V0, E_CHARGE, EPS_0, sancho_rubio,
)


def _make_geometry(W_rows, L_slices, a_lat=0.5):
    n_per = W_rows
    n_atoms = L_slices * n_per
    pos = np.zeros((n_atoms, 2))
    slice_idx = np.zeros(n_atoms, dtype=int)
    for s in range(L_slices):
        i0 = s * n_per
        for r in range(n_per):
            pos[i0 + r] = (s * a_lat, r * a_lat)
        slice_idx[i0:i0 + n_per] = s
    return pos, slice_idx, n_per, a_lat


def _alpha_from_lattice(a_lat_nm):
    a_m = a_lat_nm * 1e-9
    return E_CHARGE / (EPS_0 * KT * a_m)


def find_neutral_phi(H_slice, V_slice, E_grid, eta, NdNa_target,
                     n_orb_per_site=2):
    """Find uniform phi (in V0 units) that gives charge neutrality in bulk.

    Neutrality means: NdNa - n + p = 0, i.e., n - p = NdNa.
    For the two-band model: n = n_cond + n_val, p = 1 - n_val (per site).
    So neutrality: (n_cond + n_val) - (1 - n_val) = NdNa
    => total_electrons = 1 + NdNa  (per site, where 1 = filled valence).
    """
    n_per = H_slice.shape[0]
    W = n_per // n_orb_per_site
    dE = E_grid[1] - E_grid[0]
    # Target total electron count per site for neutrality
    n_target = 1.0 + NdNa_target

    def get_n_per_site(phi):
        H_eff = H_slice - phi * V0 * np.eye(n_per)
        n_total = np.zeros(n_per)
        for E in E_grid:
            z = E + 1j * eta
            g = sancho_rubio(z, H_eff, V_slice)
            ldos = -np.imag(np.diag(g)) / np.pi
            f = 1.0 / (1.0 + np.exp(np.clip((E - 0.0) / KT, -200, 200)))
            n_total += ldos * f * dE
        return n_total.reshape(W, n_orb_per_site).sum(axis=1).mean()

    from scipy.optimize import brentq
    def residual(phi):
        return get_n_per_site(phi) - n_target

    lo, hi = -60.0, 60.0
    try:
        r_lo = residual(lo)
        r_hi = residual(hi)
        if r_lo * r_hi > 0:
            return lo if abs(r_lo) < abs(r_hi) else hi
        phi_neutral = brentq(residual, lo, hi, xtol=0.1)
    except Exception:
        phi_neutral = 0.0
    return phi_neutral


def poisson_1d_solve(phi_slice, rho_slice, alpha, eps_r, BC_L, BC_R, dx,
                     mix=0.3):
    """One Poisson step: -eps_r d^2 phi/dx^2 = alpha * rho, with Dirichlet BCs."""
    L = len(phi_slice)
    phi_new = phi_slice.copy()
    # Finite difference: phi''_i = (phi_{i-1} - 2*phi_i + phi_{i+1}) / dx^2
    for i in range(1, L - 1):
        phi_new[i] = 0.5 * (phi_slice[i-1] + phi_slice[i+1]
                            + alpha * rho_slice[i] * dx**2 / eps_r)
    phi_new[0] = BC_L
    phi_new[-1] = BC_R
    return phi_slice + mix * (phi_new - phi_slice)


def run_pn_junction_test():
    """Run a 2D PN junction SCF test with the two-band model."""
    # --- Parameters ---
    W = 3
    L = 40
    a_lat = 0.5  # nm
    t_hop = 1.0
    Eg = 2.0
    eta = 0.05
    Nd_cm3 = 5e19
    Na_cm3 = 5e19
    n_E = 151
    mix = 0.02
    max_iter = 150
    tol = 5e-3

    print("=" * 60)
    print("2D PN Junction Test — Two-Band Effective-Mass Model")
    print("=" * 60)
    print(f"  W={W} sites, L={L} slices, a_lat={a_lat} nm")
    print(f"  Eg={Eg} eV, t={t_hop} eV, eta={eta}")
    print(f"  Nd={Nd_cm3:.1e} cm^-3, Na={Na_cm3:.1e} cm^-3")

    # --- Geometry ---
    pos, slice_idx, n_per, _ = _make_geometry(W, L, a_lat)
    N_sites = len(pos)
    n_orb_per_site = 2
    N_orb = N_sites * n_orb_per_site

    # --- Doping via DopingProfile ---
    L_half = L // 2
    x_mid = L_half * a_lat
    x_max = L * a_lat
    y_max = W * a_lat

    doping = DopingProfile(boxes=[
        DopingBox(bounds_min=(0, 0, 0), bounds_max=(x_mid, y_max, 1),
                  concentration=-Na_cm3),
        DopingBox(bounds_min=(x_mid, 0, 0), bounds_max=(x_max, y_max, 1),
                  concentration=Nd_cm3),
    ])

    site_coords_3d = np.column_stack([pos, np.full(N_sites, 0.5)])
    NdNa_site = doping_profile_to_sites_2d(doping, site_coords_3d, a_lat)

    print(f"  NdNa per site: p-region mean={NdNa_site[slice_idx < L_half].mean():.4e}, "
          f"n-region mean={NdNa_site[slice_idx >= L_half].mean():.4e}")

    # --- Hamiltonian ---
    H_slice, V_slice = build_slice_two_band(W, t_hop, Eg)
    H_dev = build_device_H(H_slice, V_slice, L)
    print(f"  H_dev shape: {H_dev.shape}, n_per_slice={H_slice.shape[0]}")

    # --- Energy grid (cover both bands) ---
    E_min = -Eg / 2 - 4 * t_hop - 0.5
    E_max = +Eg / 2 + 4 * t_hop + 0.5
    E_grid = np.linspace(E_min, E_max, n_E)

    # --- Find neutral-bulk lead potentials ---
    NdNa_p_val = NdNa_site[slice_idx < L_half].mean()
    NdNa_n_val = NdNa_site[slice_idx >= L_half].mean()

    print(f"\n  Finding neutral lead potentials (NdNa_p={NdNa_p_val:.4e}, NdNa_n={NdNa_n_val:.4e})...")
    phi_p = find_neutral_phi(H_slice, V_slice, E_grid, eta, NdNa_p_val, n_orb_per_site)
    phi_n = find_neutral_phi(H_slice, V_slice, E_grid, eta, NdNa_n_val, n_orb_per_site)
    print(f"  phi_p (p-lead) = {phi_p:.4f} V0,  phi_n (n-lead) = {phi_n:.4f} V0")
    print(f"  phi_p = {phi_p*V0*1000:.1f} mV,  phi_n = {phi_n*V0*1000:.1f} mV")

    # --- Contact BCs ---
    BC_L = phi_p
    BC_R = phi_n

    # --- Cache lead self-energies ---
    print("  Caching self-energies...")
    SL, SR = cache_self_energies(E_grid, 0.0, 0.0, phi_p, phi_n,
                                 H_slice, V_slice, eta, verbose=False)

    # --- Poisson setup (1D slice-averaged) ---
    alpha = _alpha_from_lattice(a_lat)
    eps_r = 11.7
    dx = 1.0  # normalized lattice spacing

    # --- Initial potential: linear ramp ---
    phi_slice = np.linspace(BC_L, BC_R, L)
    phi_site = phi_slice[slice_idx]

    # --- SCF loop ---
    print(f"\n  Starting SCF (mix={mix}, max_iter={max_iter}, tol={tol})...")
    t0 = time.time()
    converged = False

    for it in range(max_iter):
        # Broadcast phi to orbitals
        phi_orb = np.repeat(phi_site, n_orb_per_site)

        # NEGF density
        n_orb, p_orb, J_orb, A_orb = negf_density(
            phi_orb, 0.0, 0.0, SL, SR, H_dev, E_grid, eta,
            n_workers=1, verbose=False)

        # Sum orbitals to sites, then average per slice
        n_site = n_orb.reshape(N_sites, n_orb_per_site).sum(axis=1)
        p_site = p_orb.reshape(N_sites, n_orb_per_site).sum(axis=1)

        # Slice-averaged quantities
        n_slice = np.array([n_site[slice_idx == s].mean() for s in range(L)])
        p_slice = np.array([p_site[slice_idx == s].mean() for s in range(L)])
        NdNa_slice = np.array([NdNa_site[slice_idx == s].mean() for s in range(L)])

        # Charge density (in per-site units)
        rho_slice = NdNa_slice - n_slice + p_slice

        # Poisson solve (1D FD, iterative)
        phi_slice_new = poisson_1d_solve(
            phi_slice, rho_slice, alpha, eps_r, BC_L, BC_R, dx, mix=mix)

        max_res = float(np.max(np.abs(phi_slice_new - phi_slice)))
        phi_slice = phi_slice_new
        phi_site = phi_slice[slice_idx]

        if it % 20 == 0 or max_res < tol:
            print(f"    iter {it:3d}: max|dphi|={max_res:.4e}  "
                  f"rho_L={rho_slice[2]:.3e} rho_R={rho_slice[-3]:.3e}")
        if max_res < tol:
            print(f"  Converged at iter {it}")
            converged = True
            break

    elapsed = time.time() - t0
    if not converged:
        print(f"  Not converged (final dphi={max_res:.4e})")
    print(f"  SCF time: {elapsed:.1f}s")

    # --- Results ---
    phi_V = phi_slice * V0  # in Volts
    V_bi = phi_V[-1] - phi_V[0]
    x_slice = np.arange(L) * a_lat

    print(f"\n  Built-in potential V_bi = {V_bi*1000:.1f} mV")
    print(f"  (Theoretical max for Eg={Eg} eV: ~{Eg*1000:.0f} mV)")

    # Bulk neutrality check
    rho_left = rho_slice[:5].mean()
    rho_right = rho_slice[-5:].mean()
    print(f"  Bulk neutrality:")
    print(f"    Left 5 slices:  mean rho = {rho_left:.4e}")
    print(f"    Right 5 slices: mean rho = {rho_right:.4e}")

    # Profile
    print(f"\n  Potential profile:")
    print(f"  {'slice':>5} {'x(nm)':>6} {'phi(mV)':>8} {'rho':>10} {'n':>8} {'NdNa':>10}")
    for s in range(0, L, max(1, L // 8)):
        print(f"  {s:5d} {x_slice[s]:6.2f} {phi_V[s]*1000:8.1f} "
              f"{rho_slice[s]:10.4e} {n_slice[s]:8.4f} {NdNa_slice[s]:10.4e}")

    # Verify band bending direction: n-side should be at higher potential
    correct_direction = V_bi > 0
    print(f"  Band bending direction: {'CORRECT (n-side higher)' if correct_direction else 'WRONG'}")

    print("\n" + "=" * 60)
    passed = abs(V_bi) > 0.01 and converged and correct_direction
    print("TEST PASSED" if passed else "TEST FAILED")
    if passed:
        print("  - DopingProfile correctly assigns regional doping")
        print("  - SCF converges with doped charge")
        print(f"  - Built-in potential {V_bi*1000:.1f} mV (n-side higher, correct)")
    print("=" * 60)
    return {"V_bi": V_bi, "phi_V": phi_V, "converged": converged}


def test_device_nz_with_dopant_background_recipe():
    """arc + ionized-dopant correction: flat ends get 4+NdNa, junction gets arc.

    Synthetic fully-depleted junction: the electronic arc is neutral (~4.0) at
    the flat contacts (misses the rigid dopant) and reaches 4+NdNa across the
    depletion region. The correction must recover 4+NdNa at the ends and hand
    the smooth junction transition to the arc.
    """
    z = np.linspace(0.0, 140.0, 104)
    z_jun = 70.0
    mag = 4.0e-4
    NdNa = np.where(z < z_jun, -mag, +mag)

    # Arc model: neutral at contacts, ramps to +/-mag near the junction.
    ramp = np.exp(-((z - z_jun) / 20.0) ** 2)          # 1 at junction -> 0 at ends
    n_arc = 4.0 + NdNa * ramp

    n = device_nz_with_dopant_background(
        n_arc, NdNa, z, z_jun, n_neutral=4.0, junction_window_ang=6.0)

    # Flat contacts: rigid dopant restored (arc alone would be ~neutral there).
    assert abs(n[0] - (4.0 - mag)) < 1e-6
    assert abs(n[-1] - (4.0 + mag)) < 1e-6
    # Junction window: takes the arc value (smooth transition, not a sharp step).
    jn = np.abs(z - z_jun) < 6.0
    np.testing.assert_allclose(n[jn], n_arc[jn])
    # Shape checks + no NaNs.
    assert n.shape == z.shape
    assert np.all(np.isfinite(n))


def test_device_nz_dopant_background_shape_guard():
    import pytest
    z = np.linspace(0.0, 10.0, 5)
    with pytest.raises(ValueError):
        device_nz_with_dopant_background(
            np.zeros(5), np.zeros(4), z, 5.0)


if __name__ == "__main__":
    run_pn_junction_test()
