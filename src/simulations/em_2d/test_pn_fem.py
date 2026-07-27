"""2D PN junction with FEM Poisson + NEGF + DopingProfile + IV curve.

Uses extended contacts + Neumann BCs for correct flat-band behavior.
The NEGF device includes N_EXT extra slices on each side that are pinned
to the lead potential, absorbing the partition-boundary perturbation.
Poisson is solved only on the active region with zero-flux (Neumann) BCs.

Run with negf_env:
    /home/nandan_diwan/.conda/envs/negf_env/bin/python test_pn_fem.py
"""
from __future__ import annotations

import sys
import importlib.util
from pathlib import Path

_here = Path(__file__).resolve().parent
_src = _here.parents[1]
for sub in ("", "negf", "poisson"):
    p = str(_src / sub) if sub else str(_src)
    if p not in sys.path:
        sys.path.insert(0, p)

import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from doping import DopingProfile, DopingBox, doping_profile_to_sites_2d
from hamiltonian_functions import build_slice_two_band, build_device_H
from negf_functions import (
    cache_self_energies, negf_density, compute_current,
    KT, V0, E_CHARGE, EPS_0, HBAR, sancho_rubio,
)
from geometry_legacy_2d import make_geometry, alpha_from_lattice
from parallel_pool import default_n_workers

_poisson_spec = importlib.util.spec_from_file_location(
    "device_poisson", str(_src / "poisson" / "poisson_legacy_2d.py"))
_poisson_mod = importlib.util.module_from_spec(_poisson_spec)
_poisson_spec.loader.exec_module(_poisson_mod)
build_mesh_from_pos = _poisson_mod.build_mesh_from_pos
build_dof_maps = _poisson_mod.build_dof_maps
PoissonFE = _poisson_mod.PoissonFE
gummel_J = _poisson_mod.gummel_J
anderson_step = _poisson_mod.anderson_step
update_history = _poisson_mod.update_history
from_slice = _poisson_mod.from_slice

from dolfinx import fem
from scipy.optimize import brentq


# ====================================================================== #
#  Neutral-bulk potential finder (surface GF)                            #
# ====================================================================== #
def find_neutral_phi(H_slice, V_slice, E_grid, eta, NdNa_target,
                     n_orb_per_site=2):
    """Find phi (V0 units) so surface-GF density gives charge neutrality."""
    n_per = H_slice.shape[0]
    W = n_per // n_orb_per_site
    dE = E_grid[1] - E_grid[0]
    n_target = 1.0 + NdNa_target

    def get_n(phi):
        H_eff = H_slice - phi * V0 * np.eye(n_per)
        n_total = np.zeros(n_per)
        for E in E_grid:
            g = sancho_rubio(E + 1j * eta, H_eff, V_slice)
            ldos = -np.imag(np.diag(g)) / np.pi
            f = 1.0 / (1.0 + np.exp(np.clip(E / KT, -200, 200)))
            n_total += ldos * f * dE
        return n_total.reshape(W, n_orb_per_site).sum(axis=1).mean()

    try:
        return brentq(lambda p: get_n(p) - n_target, -60, 60, xtol=0.1)
    except Exception:
        return 0.0


# ====================================================================== #
#  SCF solver with extended contacts                                     #
# ====================================================================== #
def run_scf_extended(poisson, H_dev, SL, SR, E_grid, eta,
                     NdNa_active, N_sites_full, N_sites_active,
                     n_orb_per_site, mu_L, mu_R,
                     phi_ext_L, phi_ext_R,
                     active_mask, left_ext_mask, right_ext_mask,
                     mix=0.2, max_iter=100, tol=1e-3, anderson_depth=5,
                     n_workers=8, verbose=True):
    """NEGF-Poisson SCF with extended contact regions.

    Extension slices are pinned to lead potentials; Poisson is solved
    only on the active region with Neumann BCs.
    """
    history = []
    converged = False

    for it in range(max_iter):
        phi_active = poisson.get_phi_site()

        phi_full = np.empty(N_sites_full)
        phi_full[left_ext_mask] = phi_ext_L
        phi_full[right_ext_mask] = phi_ext_R
        phi_full[active_mask] = phi_active

        phi_orb = np.repeat(phi_full, n_orb_per_site)
        n_orb, p_orb, _, _ = negf_density(
            phi_orb, mu_L, mu_R, SL, SR, H_dev, E_grid, eta,
            n_workers=n_workers, verbose=False)

        n_full = n_orb.reshape(N_sites_full, n_orb_per_site).sum(axis=1)
        p_full = p_orb.reshape(N_sites_full, n_orb_per_site).sum(axis=1)

        n_active = n_full[active_mask]
        p_active = p_full[active_mask]
        J_active = gummel_J(n_active, p_active)
        poisson.set_inputs(n_active, p_active, J_active, NdNa_active)

        phi_newton = poisson.solve_step()
        phi_in = poisson.phi.x.array.copy()
        res_F = phi_newton - phi_in
        phi_new = anderson_step(phi_in, res_F, history, mix)
        update_history(history, phi_in, res_F, anderson_depth)

        delta = np.clip(phi_new - phi_in, -5, 5)
        poisson.phi.x.array[:] = phi_in + delta
        fem.set_bc(poisson.phi.x.array, poisson.bcs)

        max_res = float(np.max(np.abs(delta)))
        if verbose and (it % 15 == 0 or max_res < tol):
            print(f"    iter {it:3d}: max|d|={max_res:.4e}")
        if max_res < tol:
            if verbose:
                print(f"  Converged at iter {it}")
            converged = True
            break

    if not converged and verbose:
        print(f"  Not converged (final delta={max_res:.4e})")

    phi_active_final = poisson.get_phi_site()
    return phi_active_final, n_active, p_active, converged


# ====================================================================== #
#  Main test                                                             #
# ====================================================================== #
def run_pn_fem_test(*, n_workers: int | None = None):
    """Full 2D PN junction with extended contacts + Neumann BCs + IV curve."""
    # --- Parameters ---
    W = 3
    L_active = 100
    N_EXT = 10
    L_total = L_active + 2 * N_EXT
    a_lat = 0.5       # nm
    t_hop = 1.0
    Eg = 0.3          # narrow gap for visible transport
    eta = 0.02
    Nd_cm3 = 5e20
    Na_cm3 = 5e20
    n_E = 201
    mix = 0.2
    max_iter = 100
    tol = 1e-3
    anderson_depth = 5
    n_workers = default_n_workers(n_workers)
    print(f"  parallel workers  : {n_workers}")
    n_orb_per_site = 2
    eps_r = 11.7

    print("=" * 70)
    print("  2D PN Junction — Extended Contacts + Neumann BCs")
    print("=" * 70)
    print(f"  W={W}, L_active={L_active}, N_EXT={N_EXT} (total={L_total})")
    print(f"  a_lat={a_lat}nm, Eg={Eg}eV, t={t_hop}eV, eta={eta}")
    print(f"  Nd={Nd_cm3:.1e}, Na={Na_cm3:.1e} cm^-3")
    print(f"  Device: {L_active*a_lat:.0f}nm active + "
          f"{N_EXT*a_lat:.1f}nm extension/side")

    # --- Full geometry (NEGF device) ---
    pos_full, slice_idx_full, n_per, _ = make_geometry(W, L_total, a_lat)
    N_sites_full = len(pos_full)
    H_slice, V_slice = build_slice_two_band(W, t_hop, Eg)
    H_dev = build_device_H(H_slice, V_slice, L_total)

    # --- Masks ---
    active_mask = ((slice_idx_full >= N_EXT) &
                   (slice_idx_full < N_EXT + L_active))
    left_ext_mask = slice_idx_full < N_EXT
    right_ext_mask = slice_idx_full >= N_EXT + L_active
    N_sites_active = int(active_mask.sum())

    # --- Doping (on full device including extensions) ---
    L_half = L_active // 2
    x_junction = (N_EXT + L_half) * a_lat
    x_max_full = L_total * a_lat
    y_max = W * a_lat

    doping = DopingProfile(boxes=[
        DopingBox(bounds_min=(0, 0, 0),
                  bounds_max=(x_junction, y_max, 1),
                  concentration=-Na_cm3),
        DopingBox(bounds_min=(x_junction, 0, 0),
                  bounds_max=(x_max_full, y_max, 1),
                  concentration=Nd_cm3),
    ])
    site_coords_3d = np.column_stack([pos_full, np.full(N_sites_full, 0.5)])
    NdNa_full = doping_profile_to_sites_2d(doping, site_coords_3d, a_lat)
    NdNa_active = NdNa_full[active_mask]

    NdNa_p = NdNa_full[left_ext_mask].mean()
    NdNa_n = NdNa_full[right_ext_mask].mean()
    print(f"  NdNa/site: p={NdNa_p:.4f}, n={NdNa_n:.4f}")

    # --- Energy grid ---
    E_min = -Eg / 2 - 4 * t_hop - 0.5
    E_max = +Eg / 2 + 4 * t_hop + 0.5
    E_grid = np.linspace(E_min, E_max, n_E)

    # --- Neutral lead potentials (surface GF) ---
    print("\n  Finding neutral lead potentials (surface GF)...")
    phi_p = find_neutral_phi(H_slice, V_slice, E_grid, eta, NdNa_p,
                             n_orb_per_site)
    phi_n = find_neutral_phi(H_slice, V_slice, E_grid, eta, NdNa_n,
                             n_orb_per_site)
    V_bi_lead = (phi_n - phi_p) * V0
    print(f"  phi_p={phi_p:.3f} V0 ({phi_p*V0*1000:.1f}mV)")
    print(f"  phi_n={phi_n:.3f} V0 ({phi_n*V0*1000:.1f}mV)")
    print(f"  V_bi(leads) = {V_bi_lead*1000:.1f} mV")

    # --- Self-energies ---
    print("  Caching self-energies...")
    SL, SR = cache_self_energies(E_grid, 0.0, 0.0, phi_p, phi_n,
                                 H_slice, V_slice, eta, verbose=True)

    # --- FEM Poisson on active region only ---
    pos_active = pos_full[active_mask]
    slice_idx_active = slice_idx_full[active_mask] - N_EXT

    alpha = alpha_from_lattice(a_lat)
    eps_x = 0.01 * a_lat
    msh = build_mesh_from_pos(pos_active)
    V_space = fem.functionspace(msh, ("Lagrange", 1))
    s2d, d2s = build_dof_maps(V_space, pos_active)
    poisson = PoissonFE(msh, V_space, s2d, d2s, pos_active, eps_x)

    # Neumann BCs (None = zero-flux, gauge pinned internally)
    poisson.make_problem(alpha, eps_r, None, None)

    # Initial potential: linear ramp
    phi_init = np.linspace(phi_p, phi_n, L_active)
    poisson.set_phi_site(from_slice(phi_init, slice_idx_active))

    # ================================================================== #
    #  EQUILIBRIUM SCF                                                   #
    # ================================================================== #
    print(f"\n{'='*70}")
    print("  EQUILIBRIUM SCF (V_bias = 0)")
    print(f"{'='*70}")
    t0 = time.time()
    phi_eq, n_eq, p_eq, conv_eq = run_scf_extended(
        poisson, H_dev, SL, SR, E_grid, eta,
        NdNa_active, N_sites_full, N_sites_active,
        n_orb_per_site, mu_L=0.0, mu_R=0.0,
        phi_ext_L=phi_p, phi_ext_R=phi_n,
        active_mask=active_mask,
        left_ext_mask=left_ext_mask,
        right_ext_mask=right_ext_mask,
        mix=mix, max_iter=max_iter, tol=tol,
        anderson_depth=anderson_depth, n_workers=n_workers)
    t_eq = time.time() - t0
    print(f"  Equilibrium SCF: {t_eq:.1f}s")

    # --- Equilibrium results ---
    phi_V_eq = phi_eq * V0
    phi_slice_eq = np.array([phi_V_eq[slice_idx_active == s].mean()
                             for s in range(L_active)])
    x_slice = np.arange(L_active) * a_lat
    V_bi = phi_slice_eq[-1] - phi_slice_eq[0]

    Ec_eq = Eg / 2 - phi_slice_eq
    Ev_eq = -Eg / 2 - phi_slice_eq

    flat_L = np.std(Ec_eq[:10]) * 1000
    flat_R = np.std(Ec_eq[-10:]) * 1000
    print(f"\n  V_bi(SCF) = {V_bi*1000:.1f} mV")
    print(f"  Band flatness (std): left={flat_L:.1f}meV, right={flat_R:.1f}meV")

    # ================================================================== #
    #  IV CURVE SWEEP                                                    #
    # ================================================================== #
    print(f"\n{'='*70}")
    print("  IV CURVE SWEEP")
    print(f"{'='*70}")

    V_bias_pts = np.array([-0.20, -0.15, -0.10, -0.05, 0.0,
                           0.05, 0.10, 0.15, 0.20])
    I_vals = np.zeros(len(V_bias_pts))
    order = np.argsort(np.abs(V_bias_pts))
    t_iv_start = time.time()

    for idx in order:
        Vb = V_bias_pts[idx]
        mu_L_b = 0.0
        mu_R_b = -Vb
        phi_ext_R_b = phi_n + Vb / V0

        # Rebuild problem for each bias (gauge shifts)
        poisson.make_problem(alpha, eps_r, None, None)

        phi_b, n_b, p_b, conv_b = run_scf_extended(
            poisson, H_dev, SL, SR, E_grid, eta,
            NdNa_active, N_sites_full, N_sites_active,
            n_orb_per_site, mu_L=mu_L_b, mu_R=mu_R_b,
            phi_ext_L=phi_p, phi_ext_R=phi_ext_R_b,
            active_mask=active_mask,
            left_ext_mask=left_ext_mask,
            right_ext_mask=right_ext_mask,
            mix=mix, max_iter=max_iter, tol=tol,
            anderson_depth=anderson_depth, n_workers=n_workers,
            verbose=False)

        # Current at converged potential
        phi_full_b = np.empty(N_sites_full)
        phi_full_b[left_ext_mask] = phi_p
        phi_full_b[right_ext_mask] = phi_ext_R_b
        phi_full_b[active_mask] = phi_b
        phi_orb_b = np.repeat(phi_full_b, n_orb_per_site)

        I_amps, _ = compute_current(
            phi_orb_b, mu_L_b, mu_R_b,
            SL, SR, H_dev, V_slice, E_grid, eta,
            n_workers=n_workers, verbose=False)
        I_vals[idx] = I_amps

        status = "OK" if conv_b else "NC"
        print(f"  V={Vb:+.3f}V: I={I_amps:.4e} A  [{status}]")

    t_iv = time.time() - t_iv_start
    print(f"  IV sweep: {t_iv:.1f}s")

    # Rectification
    I_fwd = I_vals[V_bias_pts > 0.05]
    I_rev = I_vals[V_bias_pts < -0.05]
    if len(I_fwd) > 0 and len(I_rev) > 0:
        max_fwd = np.max(np.abs(I_fwd))
        max_rev = np.max(np.abs(I_rev))
        rectification = max_fwd / max_rev if max_rev > 0 else np.inf
    else:
        rectification = 0
    print(f"  Rectification: {rectification:.2f}x")

    # ================================================================== #
    #  PLOT                                                              #
    # ================================================================== #
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Band diagram
    ax = axes[0]
    ax.plot(x_slice, Ec_eq * 1000, "b-", lw=2, label="Ec")
    ax.plot(x_slice, Ev_eq * 1000, "r-", lw=2, label="Ev")
    ax.axhline(0, color="green", ls="--", lw=1.5, label="E_F")
    ax.axvline(L_half * a_lat, color="gray", ls=":", lw=1)
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("Energy (meV)")
    ax.set_title(f"Band Diagram (V_bi={V_bi*1000:.0f}mV)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Potential
    ax = axes[1]
    ax.plot(x_slice, phi_slice_eq * 1000, "b-", lw=2)
    ax.axvline(L_half * a_lat, color="red", ls=":", lw=1, label="junction")
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("Potential (mV)")
    ax.set_title("Electrostatic Potential")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # IV curve
    ax = axes[2]
    ax.plot(V_bias_pts * 1000, I_vals * 1e9, "ro-", lw=2, ms=5)
    ax.axhline(0, color="gray", ls="--", lw=0.5)
    ax.axvline(0, color="gray", ls="--", lw=0.5)
    ax.set_xlabel("V_bias (mV)")
    ax.set_ylabel("Current (nA)")
    ax.set_title(f"IV Curve (rect={rectification:.1f}x)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("pn_junction_results.png", dpi=150, bbox_inches="tight")
    print(f"\n  Plot saved: pn_junction_results.png")

    # --- Summary ---
    print(f"\n{'='*70}")
    print(f"  SUMMARY")
    print(f"  V_bi = {V_bi*1000:.1f} mV")
    print(f"  Band flatness: left={flat_L:.1f}meV, right={flat_R:.1f}meV")
    print(f"  Rectification: {rectification:.2f}x")
    print(f"  Equilibrium converged: {conv_eq}")
    print(f"{'='*70}")

    return {
        "V_bi": V_bi,
        "V_bias": V_bias_pts,
        "I_amps": I_vals,
        "rectification": rectification,
        "converged_eq": conv_eq,
    }


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="2D EM PN junction FEM+NEGF")
    p.add_argument("--n-workers", type=int, default=None,
                   help="Parallel workers (max 32)")
    args = p.parse_args()
    run_pn_fem_test(n_workers=args.n_workers)
