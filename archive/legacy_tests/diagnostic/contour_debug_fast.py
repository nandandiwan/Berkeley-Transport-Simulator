"""Fast contour-integration debug harness for silicon nanowire NEGF density.

This script avoids slow Poisson SCF loops and isolates the density integration:
  1) equilibrium check: contour vs real-axis density at phi=0, mu_L=mu_R=Ef
  2) finite-bias check: compare contour and real-axis density deltas

Use this to iterate on contour quadrature in minutes instead of hours.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from contacts import setup_two_terminal_bias
from device_config import ContourIntegrationSpec
from negf_si import build_sigma_cache, negf_density_si, negf_density_si_contour
from si_data import load_sancho_rubio_leads_from_silicon_data, load_silicon_nanowire_data


DEBUG_LOG_PATH = Path(
    "/home/nandan_diwan/Desktop/NEGF_project/Berkeley-Transport-Simulator/src/.cursor/debug-1ef924.log"
)
DEBUG_SESSION_ID = "1ef924"


def _debug_log(*, run_id, hypothesis_id, location, message, data):
    payload = {
        "sessionId": DEBUG_SESSION_ID,
        "runId": str(run_id),
        "hypothesisId": str(hypothesis_id),
        "location": str(location),
        "message": str(message),
        "data": data,
        "timestamp": int(time.time() * 1000),
    }
    try:
        DEBUG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with DEBUG_LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, separators=(",", ":")) + "\n")
    except Exception:
        pass


def _parse_window(value):
    parts = [p.strip() for p in str(value).split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("window must be E_MIN,E_MAX")
    lo = float(parts[0])
    hi = float(parts[1])
    if lo >= hi:
        raise argparse.ArgumentTypeError("window must satisfy E_MIN < E_MAX")
    return lo, hi


def _density_real_axis(phi_orb, mu_L, mu_R, mu_ref, sigma_fn, H, S, E_grid, eta, n_workers):
    nL = int(sigma_fn(float(E_grid[0]), "L").shape[0])
    SL, SR = build_sigma_cache(sigma_fn, E_grid, nL=nL)
    n_orb, _, _, _ = negf_density_si(
        phi_orb,
        mu_L,
        mu_R,
        SL,
        SR,
        H,
        S,
        E_grid,
        eta,
        n_workers=n_workers,
        verbose=False,
        population_model="mulliken",
        density_mode="full",
        mu_ref=mu_ref,
    )
    return n_orb


def _density_contour(phi_orb, mu_L, mu_R, mu_ref, sigma_fn, H, S, E_window, eta, contour_spec):
    contour_E, contour_w, _ = contour_spec.build(mu_ref)
    center = 0.5 * (float(np.real(contour_E).min()) + float(np.real(contour_E).max()))
    radius = 0.5 * (float(np.real(contour_E).max()) - float(np.real(contour_E).min()))
    n_orb, _, _, _ = negf_density_si_contour(
        phi_orb,
        mu_L,
        mu_R,
        sigma_fn,
        H,
        S,
        E_window,
        eta,
        contour_center=center,
        contour_radius=radius,
        contour_points=int(len(contour_E)),
        contour_E=contour_E,
        contour_weights=contour_w,
        population_model="mulliken",
        mu_ref=mu_ref,
        verbose=False,
    )
    return n_orb


def _sancho_surface_residual(lead, z):
    g = np.asarray(lead.surface_greens_function(z), dtype=np.complex128)
    zc = complex(z)
    lhs = zc * lead.S00 - lead.H00
    tau_f = zc * lead.S01 - lead.H01
    tau_b = zc * lead.S10 - lead.H10
    fixed = lhs - tau_f @ g @ tau_b
    try:
        inv_g = np.linalg.inv(g)
        residual = float(np.linalg.norm(inv_g - fixed))
    except np.linalg.LinAlgError:
        residual = float("inf")
    return {
        "g_norm": float(np.linalg.norm(g)),
        "fixed_point_residual": residual,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data-dir",
        default="DFT_data/TB_silicon_nw",
        help="Path to silicon nanowire TB dataset directory.",
    )
    p.add_argument("--Ef", type=float, default=-4.321)
    p.add_argument("--bias", type=float, default=0.05)
    p.add_argument("--eta", type=float, default=1.0e-3)
    p.add_argument("--n-workers", type=int, default=2)
    p.add_argument("--real-points", type=int, default=81)
    p.add_argument("--real-window", type=_parse_window, default=(-4.8, -3.8))
    p.add_argument("--wide-real-points", type=int, default=241)
    p.add_argument("--wide-real-window", type=_parse_window, default=(-8.0, -3.8))
    p.add_argument("--contour-points", type=int, default=48)
    p.add_argument("--contour-window", type=_parse_window, default=(-8.0, -4.321))
    p.add_argument("--reduced-blocks", type=int, default=2)
    p.add_argument("--reduced-real-points", type=int, default=1201)
    p.add_argument("--reduced-only", action="store_true")
    p.add_argument("--run-constant-sigma-control", action="store_true")
    args = p.parse_args(argv)

    t0 = time.time()
    data = load_silicon_nanowire_data(args.data_dir)
    leads = load_sancho_rubio_leads_from_silicon_data(args.data_dir)
    sigma_fn = leads.sigma_fn()
    H = np.asarray(data.H_device, dtype=np.complex128)
    S = np.asarray(data.S_device, dtype=np.complex128)
    phi0 = np.zeros(H.shape[0], dtype=float)
    block_size = int(sigma_fn(float(args.Ef), "L").shape[0])

    e_min, e_max = args.real_window
    E_real = np.linspace(float(e_min), float(e_max), int(args.real_points))
    w_min, w_max = args.wide_real_window
    E_real_wide = np.linspace(float(w_min), float(w_max), int(args.wide_real_points))
    contour_spec = ContourIntegrationSpec(
        n_points=int(args.contour_points),
        energy_window=tuple(float(x) for x in args.contour_window),
    )
    contour_points, _, _ = contour_spec.build(float(args.Ef))
    sample_ids = [0, int(len(contour_points) // 2), int(len(contour_points) - 1)]
    sancho_samples = []
    for idx in sample_ids:
        z = complex(contour_points[idx])
        r = _sancho_surface_residual(leads.left, z)
        sancho_samples.append({
            "idx": int(idx),
            "z_real": float(np.real(z)),
            "z_imag": float(np.imag(z)),
            "g_norm": r["g_norm"],
            "fixed_point_residual": r["fixed_point_residual"],
        })
    # #region agent log
    _debug_log(
        run_id="fast-harness",
        hypothesis_id="F5",
        location="contour_debug_fast.py:main:sancho_residual",
        message="Sancho surface-GF fixed-point residual on contour",
        data={"samples": sancho_samples},
    )
    # #endregion

    # #region agent log
    _debug_log(
        run_id="fast-harness",
        hypothesis_id="F1,F2",
        location="contour_debug_fast.py:main:setup",
        message="Fast contour harness setup",
        data={
            "n_orb": int(H.shape[0]),
            "lead_block_size": int(block_size),
            "Ef": float(args.Ef),
            "bias": float(args.bias),
            "eta": float(args.eta),
            "real_points": int(args.real_points),
            "real_window": [float(e_min), float(e_max)],
            "wide_real_points": int(args.wide_real_points),
            "wide_real_window": [float(w_min), float(w_max)],
            "contour_points": int(args.contour_points),
            "contour_window": [float(args.contour_window[0]), float(args.contour_window[1])],
            "reduced_blocks": int(args.reduced_blocks),
            "reduced_real_points": int(args.reduced_real_points),
        },
    )
    # #endregion

    mu_eq = float(args.Ef)
    eq_rel = float("nan")
    eq_rel_wide = float("nan")
    d_rel = float("nan")
    d_rel_wide = float("nan")
    sum_n_eq_real = float("nan")
    sum_n_eq_real_wide = float("nan")
    sum_n_eq_contour = float("nan")
    sum_delta_real = float("nan")
    sum_delta_real_wide = float("nan")
    sum_delta_contour = float("nan")
    if not args.reduced_only:
        n_eq_real = _density_real_axis(
            phi0, mu_eq, mu_eq, mu_eq, sigma_fn, H, S, E_real, args.eta, args.n_workers)
        n_eq_real_wide = _density_real_axis(
            phi0, mu_eq, mu_eq, mu_eq, sigma_fn, H, S, E_real_wide, args.eta, args.n_workers)
        n_eq_contour = _density_contour(
            phi0, mu_eq, mu_eq, mu_eq, sigma_fn, H, S, E_real, args.eta, contour_spec)

        bias = setup_two_terminal_bias(args.Ef, args.bias, "right_drop")
        mu_L = float(bias.mu_L)
        mu_R = float(bias.mu_R)
        n_neq_real = _density_real_axis(
            phi0, mu_L, mu_R, mu_eq, sigma_fn, H, S, E_real, args.eta, args.n_workers)
        n_neq_real_wide = _density_real_axis(
            phi0, mu_L, mu_R, mu_eq, sigma_fn, H, S, E_real_wide, args.eta, args.n_workers)
        n_neq_contour = _density_contour(
            phi0, mu_L, mu_R, mu_eq, sigma_fn, H, S, E_real, args.eta, contour_spec)

        eq_diff = n_eq_contour - n_eq_real
        eq_diff_wide = n_eq_contour - n_eq_real_wide
        d_real = n_neq_real - n_eq_real
        d_real_wide = n_neq_real_wide - n_eq_real_wide
        d_contour = n_neq_contour - n_eq_contour
        d_diff = d_contour - d_real
        d_diff_wide = d_contour - d_real_wide
        eq_rel = float(np.linalg.norm(eq_diff) / max(np.linalg.norm(n_eq_real), 1.0e-16))
        eq_rel_wide = float(np.linalg.norm(eq_diff_wide) / max(np.linalg.norm(n_eq_real_wide), 1.0e-16))
        d_rel = float(np.linalg.norm(d_diff) / max(np.linalg.norm(d_real), 1.0e-16))
        d_rel_wide = float(np.linalg.norm(d_diff_wide) / max(np.linalg.norm(d_real_wide), 1.0e-16))
        sum_n_eq_real = float(np.sum(n_eq_real))
        sum_n_eq_real_wide = float(np.sum(n_eq_real_wide))
        sum_n_eq_contour = float(np.sum(n_eq_contour))
        sum_delta_real = float(np.sum(d_real))
        sum_delta_real_wide = float(np.sum(d_real_wide))
        sum_delta_contour = float(np.sum(d_contour))

        # #region agent log
        _debug_log(
            run_id="fast-harness",
            hypothesis_id="F1",
            location="contour_debug_fast.py:main:equilibrium",
            message="Equilibrium contour-vs-real density error",
            data={
                "sum_n_eq_real": sum_n_eq_real,
                "sum_n_eq_real_wide": sum_n_eq_real_wide,
                "sum_n_eq_contour": sum_n_eq_contour,
                "eq_l2_error": float(np.linalg.norm(eq_diff)),
                "eq_relative_error": eq_rel,
                "eq_l2_error_wide": float(np.linalg.norm(eq_diff_wide)),
                "eq_relative_error_wide": eq_rel_wide,
            },
        )
        # #endregion
        # #region agent log
        _debug_log(
            run_id="fast-harness",
            hypothesis_id="F2",
            location="contour_debug_fast.py:main:nonequilibrium",
            message="Nonequilibrium contour-vs-real delta error",
            data={
                "mu_L": mu_L,
                "mu_R": mu_R,
                "sum_delta_real": sum_delta_real,
                "sum_delta_real_wide": sum_delta_real_wide,
                "sum_delta_contour": sum_delta_contour,
                "delta_l2_error": float(np.linalg.norm(d_diff)),
                "delta_relative_error": d_rel,
                "delta_l2_error_wide": float(np.linalg.norm(d_diff_wide)),
                "delta_relative_error_wide": d_rel_wide,
            },
        )
        # #endregion

    # Reduced-model cross-check: faster high-resolution real-axis comparator.
    n_blocks_reduced = max(int(args.reduced_blocks), 1)
    n_orb_reduced = block_size * n_blocks_reduced
    n_orb_reduced = min(n_orb_reduced, H.shape[0] - (H.shape[0] % block_size))
    Hr = H[:n_orb_reduced, :n_orb_reduced]
    Sr = S[:n_orb_reduced, :n_orb_reduced]
    phir = np.zeros(n_orb_reduced, dtype=float)
    E_reduced = np.linspace(float(w_min), float(w_max), int(args.reduced_real_points))
    n_eq_real_reduced = _density_real_axis(
        phir, mu_eq, mu_eq, mu_eq, sigma_fn, Hr, Sr, E_reduced, args.eta, args.n_workers)
    n_eq_contour_reduced = _density_contour(
        phir, mu_eq, mu_eq, mu_eq, sigma_fn, Hr, Sr, E_reduced, args.eta, contour_spec)
    eq_reduced_diff = n_eq_contour_reduced - n_eq_real_reduced
    eq_reduced_rel = float(
        np.linalg.norm(eq_reduced_diff) / max(np.linalg.norm(n_eq_real_reduced), 1.0e-16))
    # #region agent log
    _debug_log(
        run_id="fast-harness",
        hypothesis_id="F3",
        location="contour_debug_fast.py:main:reduced_equilibrium",
        message="Reduced-model contour-vs-real equilibrium error",
        data={
            "n_orb_reduced": int(n_orb_reduced),
            "sum_n_eq_real_reduced": float(np.sum(n_eq_real_reduced)),
            "sum_n_eq_contour_reduced": float(np.sum(n_eq_contour_reduced)),
            "eq_l2_error_reduced": float(np.linalg.norm(eq_reduced_diff)),
            "eq_relative_error_reduced": eq_reduced_rel,
        },
    )
    # #endregion
    control_rel = float("nan")
    control_sum_real = float("nan")
    control_sum_contour = float("nan")
    if args.run_constant_sigma_control:
        nLr = int(Hr.shape[0])
        gamma = 5.0e-2

        def sigma_const(E, lead="L"):
            _ = E, lead
            return (-1j * gamma) * np.eye(nLr, dtype=np.complex128)

        n_eq_real_control = _density_real_axis(
            phir, mu_eq, mu_eq, mu_eq, sigma_const, Hr, Sr, E_reduced, args.eta, args.n_workers)
        n_eq_contour_control = _density_contour(
            phir, mu_eq, mu_eq, mu_eq, sigma_const, Hr, Sr, E_reduced, args.eta, contour_spec)
        control_diff = n_eq_contour_control - n_eq_real_control
        control_rel = float(
            np.linalg.norm(control_diff) / max(np.linalg.norm(n_eq_real_control), 1.0e-16))
        control_sum_real = float(np.sum(n_eq_real_control))
        control_sum_contour = float(np.sum(n_eq_contour_control))
        # #region agent log
        _debug_log(
            run_id="fast-harness",
            hypothesis_id="F4",
            location="contour_debug_fast.py:main:constant_sigma_control",
            message="Constant self-energy contour-vs-real control",
            data={
                "n_orb_reduced": int(n_orb_reduced),
                "gamma": gamma,
                "sum_n_eq_real_control": control_sum_real,
                "sum_n_eq_contour_control": control_sum_contour,
                "eq_relative_error_control": control_rel,
            },
        )
        # #endregion

    elapsed = time.time() - t0
    print(f"elapsed_s={elapsed:.2f}")
    print(f"eq_relative_error={eq_rel:.6e}")
    print(f"eq_relative_error_wide={eq_rel_wide:.6e}")
    print(f"delta_relative_error={d_rel:.6e}")
    print(f"delta_relative_error_wide={d_rel_wide:.6e}")
    print(f"sum_n_eq_real={sum_n_eq_real:.12f}")
    print(f"sum_n_eq_real_wide={sum_n_eq_real_wide:.12f}")
    print(f"sum_n_eq_contour={sum_n_eq_contour:.12f}")
    print(f"sum_delta_real={sum_delta_real:.12f}")
    print(f"sum_delta_real_wide={sum_delta_real_wide:.12f}")
    print(f"sum_delta_contour={sum_delta_contour:.12f}")
    print(f"eq_relative_error_reduced={eq_reduced_rel:.6e}")
    print(f"sum_n_eq_real_reduced={float(np.sum(n_eq_real_reduced)):.12f}")
    print(f"sum_n_eq_contour_reduced={float(np.sum(n_eq_contour_reduced)):.12f}")
    print(f"eq_relative_error_control={control_rel:.6e}")
    print(f"sum_n_eq_real_control={control_sum_real:.12f}")
    print(f"sum_n_eq_contour_control={control_sum_contour:.12f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
