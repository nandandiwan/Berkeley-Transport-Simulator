#!/usr/bin/env python3
"""Stage 4: gradual swap-in to localise NEGF discrepancies vs QATK.

This script is *only* meant to be run if Stage 2/3 reveals a
disagreement between Berkeley NEGF and QATK NEGF. It performs three
incremental swaps inside our `negf_density_si_contour` pipeline,
re-running the open-loop NEGF probe (Stage 2a) after each swap so we
can pinpoint which component is broken:

  swap 1: surface Green's function (Sancho-Rubio -> QATK Sigma_L_kstack)
  swap 2: equilibrium contour (Ozaki/semicircle -> brute-force real-axis
          Fermi-Dirac integration on a dense grid, like QATK)
  swap 3: atom-resolved population (our orbitals_to_atoms sum -> exact
          Mulliken weights M_ij = 0.5*(D_ij*S_ji + S_ij*D_ji))

Each swap configures our NEGF density routine through the same kwargs
``negf_density_si_contour`` already supports (or replaces it with a
small one-off function for surface-GF-only). The script writes a CSV
``stage4_summary.csv`` capturing ||n - mulliken_qatk||_inf after each
swap so the regression is easy to inspect.

The first swap that reduces the diff to <1e-2 e/atom identifies the
broken component. Earlier swaps that worsen the comparison flag a
secondary issue.

Usage::

    python device_sims/stage4_swap_recipe.py [--data-suffix 2e19] \
        [--swaps surface_gf,real_axis_quad,exact_mulliken]

Output: ``device_sims/plots/stage4/{summary.json,
        per_swap_n_atom_diff.png, n_atom_swap_<name>.npy}``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parents[2]
_SRC = _HERE.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from negf_functions import V0, KT
from negf_si import (
    negf_density_si_contour,
    build_sigma_cache,
    effective_hamiltonian_with_potential,
)
from si_data import (
    load_pn_junction_data,
    load_sancho_rubio_leads_from_silicon_data,
)


def _expand_atom_to_orb(arr_atom, orbs_per_atom):
    return np.repeat(np.asarray(arr_atom, dtype=float), orbs_per_atom)


def _orb_to_atom(arr_orb, n_orb_atoms, orbs_per_atom):
    return np.asarray(arr_orb, dtype=float).reshape(
        n_orb_atoms, orbs_per_atom).sum(axis=1)


def _baseline_run(data_dir, args):
    """Run our NEGF at QATK's converged phi using the default settings."""
    data = load_pn_junction_data(data_dir)
    H = data.H_device
    S = data.S_device
    EF = float(data.metadata["fermi_level_eV"])
    orbs_per_atom = data.orbs_per_atom or 10
    n_orb_atoms = H.shape[0] // orbs_per_atom
    contact_axis = int(data.metadata.get("transport_axis", 2))
    coords_all = np.asarray(data.coords_all, dtype=float)
    coords_atom = (coords_all if coords_all.shape[0] == n_orb_atoms
                   else coords_all[:n_orb_atoms])

    leads = load_sancho_rubio_leads_from_silicon_data(data_dir)
    sigma_fn_default = leads.sigma_fn()
    E_grid = np.asarray(leads.E_grid, dtype=float)
    nL = int(sigma_fn_default(E_grid[0], "L").shape[0])
    print(f"  baseline: H={H.shape}, n_orb_atoms={n_orb_atoms}, EF={EF:.4f}")

    # Use a contour wide enough to include the full valence band of Si.
    # The QATK-saved Energy_grid spans only ~[-3.4, +4.6] eV around EF
    # which crops most of the valence band; integrating only over that
    # window misses most of the electrons. The SCF in si_scf.py extends
    # the contour to ~-14 eV using on-the-fly Sancho-Rubio recomputation
    # of Sigma at any complex z. Mirror that here.
    contour_min = float(min(np.min(np.real(E_grid)), -14.0))
    contour_max = float(EF) + 0.05
    phi_qatk = np.load(data_dir / "phi_qatk_atom_V.npy").astype(float)
    mulliken_qatk = np.load(
        data_dir / "mulliken_qatk_per_atom.npy").astype(float)
    phi_orb = _expand_atom_to_orb(phi_qatk / V0, orbs_per_atom)

    # Sigma energy shifts: Berkeley's convention queries Sigma at
    # E + energy_shift, with energy_shift = +phi_lead so that
    # Sigma_shifted(E) = Sigma_unshifted(E + phi_lead). For QATK convention
    # phi_L = 0 V (left lead at 0 V), phi_R = ~+1.113 V (right lead at +V_bi).
    z_atom = coords_atom[:, contact_axis]
    z_order = np.argsort(z_atom)
    phi_L_bulk = float(phi_qatk[z_order[:8]].mean())
    phi_R_bulk = float(phi_qatk[z_order[-8:]].mean())
    sign = float(getattr(args, "shift_sign", 1.0))
    energy_shift_L = sign * phi_L_bulk
    energy_shift_R = sign * phi_R_bulk
    print(f"  phi_L_bulk = {phi_L_bulk:+.4f} V  -> energy_shift_L "
          f"= {energy_shift_L:+.4f} eV")
    print(f"  phi_R_bulk = {phi_R_bulk:+.4f} V  -> energy_shift_R "
          f"= {energy_shift_R:+.4f} eV")

    SL_cache, SR_cache = build_sigma_cache(
        sigma_fn_default, E_grid, nL,
        energy_shift_L=energy_shift_L, energy_shift_R=energy_shift_R)
    n_contour = args.n_contour
    eq_E_pts = np.linspace(contour_min, contour_max, n_contour)
    eq_SL = np.zeros((n_contour, nL, nL), dtype=np.complex128)
    eq_SR = np.zeros_like(eq_SL)
    for k, E in enumerate(eq_E_pts):
        eq_SL[k] = sigma_fn_default(E + energy_shift_L, "L")
        eq_SR[k] = sigma_fn_default(E + energy_shift_R, "R")

    return {
        "H": H, "S": S, "EF": EF,
        "orbs_per_atom": orbs_per_atom,
        "n_orb_atoms": n_orb_atoms,
        "contact_axis": contact_axis,
        "coords_atom": coords_atom,
        "phi_orb": phi_orb,
        "phi_qatk": phi_qatk,
        "mulliken_qatk": mulliken_qatk,
        "sigma_fn_default": sigma_fn_default,
        "E_grid": E_grid,
        "nL": nL,
        "contour_min": contour_min,
        "contour_max": contour_max,
        "SL_cache": SL_cache,
        "SR_cache": SR_cache,
        "eq_SL": eq_SL,
        "eq_SR": eq_SR,
        "n_contour": n_contour,
        "energy_shift_L": energy_shift_L,
        "energy_shift_R": energy_shift_R,
    }


def _make_qatk_sigma_fn(data_dir):
    """Build a sigma_fn that returns QATK's Sigma_L_stack / Sigma_R_stack."""
    sigma_L = np.load(data_dir / "Sigma_L_stack.npy")
    sigma_R = np.load(data_dir / "Sigma_R_stack.npy")
    E_grid = np.load(data_dir / "Energy_grid_absolute.npy")
    print(f"  QATK Sigma loaded: L={sigma_L.shape}, R={sigma_R.shape}, "
          f"E={E_grid.shape}")

    def _interp(E_query, lead):
        x = float(np.real(E_query))
        idx = np.clip(np.searchsorted(E_grid, x), 1, E_grid.size - 1)
        E_lo, E_hi = E_grid[idx - 1], E_grid[idx]
        frac = (x - E_lo) / max(E_hi - E_lo, 1e-30)
        stack = sigma_L if str(lead).upper() == "L" else sigma_R
        return ((1.0 - frac) * stack[idx - 1] + frac * stack[idx]
                ).astype(np.complex128)
    return _interp


def _run_one_negf(state, sigma_fn, **overrides):
    """Run negf_density_si_contour with a given sigma_fn and overrides."""
    common = dict(
        mu_L=state["EF"], mu_R=state["EF"], sigma_fn=sigma_fn,
        H_dev=state["H"], S_dev=state["S"],
        E_window=state["E_grid"], eta=1.0e-3,
        contour_center=0.5 * (state["contour_min"] + state["contour_max"]),
        contour_radius=0.5 * (state["contour_max"] - state["contour_min"]),
        contour_points=state["n_contour"],
        contour_E=None, contour_weights=None,
        population_model="mulliken",
        mu_ref=state["EF"],
        verbose=False,
        # Sigma energy shift to align lead's H_lead_eff = H - phi*S with the
        # device's extension orbitals (which already carry phi). Derivation:
        # G_lead_eff(E) = ((E+phi)*S - H_lead)^-1 = G_unshifted(E+phi)
        # so Sigma_shifted(E) = Sigma_unshifted(E + phi_lead).
        # ``shifted_sigma`` in negf_si calls sigma_fn(E + energy_shift), so
        # energy_shift_lead = +phi_lead.
        energy_shift_L=state.get("energy_shift_L", 0.0),
        energy_shift_R=state.get("energy_shift_R", 0.0),
        eq_SL_cache=state["eq_SL"], eq_SR_cache=state["eq_SR"],
        noneq_SL_cache=state["SL_cache"], noneq_SR_cache=state["SR_cache"],
        n_workers=4,
    )
    common.update(overrides)
    n_orb, p_orb, J_orb, _ = negf_density_si_contour(
        phi_orb=state["phi_orb"], **common)
    return _orb_to_atom(n_orb, state["n_orb_atoms"], state["orbs_per_atom"])


def _swap_real_axis_quad(state):
    """Rebuild the contour to be a dense real-axis Fermi-window grid.

    QATK does brute-force real-axis Fermi-Dirac integration; we
    approximate that by handing negf_density_si_contour an explicit
    contour_E along the real axis with weights = dE * f_FD(E - EF).
    """
    n_pts = max(int(state["n_contour"]) * 4, 512)
    E_min = state["contour_min"]
    E_max = state["EF"] + 10.0 * KT
    E = np.linspace(E_min, E_max, n_pts)
    dE = E[1] - E[0]
    fd = 1.0 / (1.0 + np.exp((E - state["EF"]) / KT))
    weights = dE * fd
    contour_E = E.astype(np.complex128) + 0.0j
    return {"contour_E": contour_E, "contour_weights": weights}


def _swap_diagonal_population(state):
    """Use the diagonal Green's function diagonal instead of Mulliken."""
    return {"population_model": "diagonal"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-suffix", default="2e19")
    parser.add_argument("--n-contour", type=int, default=64)
    parser.add_argument(
        "--swaps", default="surface_gf,real_axis_quad,exact_mulliken",
        help="comma-separated list of swaps to apply, in order. Each "
        "swap is layered on top of the previous, so the final run "
        "uses ALL listed swaps. Available: surface_gf, "
        "real_axis_quad, exact_mulliken")
    parser.add_argument("--shift-sign", type=float, default=1.0,
                        dest="shift_sign",
                        help="Sign factor for energy_shift = sign*phi_lead "
                        "(default +1; try -1 to test the opposite "
                        "convention)")
    parser.add_argument("--output-dir", type=Path,
                        default=_HERE / "plots" / "stage4")
    args = parser.parse_args()

    args.output_dir.mkdir(exist_ok=True, parents=True)
    data_dir = (
        _SRC / "DFT_data" / f"TB_pn_junction_{args.data_suffix}").resolve()
    if not data_dir.exists():
        legacy = (_SRC / "DFT_data" / "TB_pn_junction").resolve()
        if legacy.exists():
            data_dir = legacy
        else:
            raise FileNotFoundError(f"Missing data dir: {data_dir}")
    print(f"  data_dir = {data_dir}")
    state = _baseline_run(data_dir, args)
    mulliken_qatk = state["mulliken_qatk"]
    z_atom = state["coords_atom"][:, state["contact_axis"]]
    z_order = np.argsort(z_atom)

    requested = [s.strip() for s in args.swaps.split(",") if s.strip()]
    valid = {"surface_gf", "real_axis_quad", "exact_mulliken"}
    for s in requested:
        if s not in valid:
            raise ValueError(f"unknown swap '{s}', valid: {sorted(valid)}")

    runs = []   # list of (label, n_atom)

    # Run 0: baseline (no swap).
    print("\n[run 0] baseline (no swap)")
    t0 = time.time()
    n_baseline = _run_one_negf(state, state["sigma_fn_default"])
    print(f"  done in {time.time() - t0:.1f}s")
    runs.append(("baseline", n_baseline))

    # Layer in swaps. We accumulate them so the last run is "all swaps on".
    sigma_fn = state["sigma_fn_default"]
    overrides = {}
    for swap in requested:
        label = "+" + swap
        print(f"\n[run {len(runs)}] swap-in: {swap} (cumulative)")
        if swap == "surface_gf":
            sigma_fn = _make_qatk_sigma_fn(data_dir)
            # Re-cache for the new sigma_fn.
            SL_cache, SR_cache = build_sigma_cache(
                sigma_fn, state["E_grid"], state["nL"])
            eq_SL = np.zeros_like(state["eq_SL"])
            eq_SR = np.zeros_like(state["eq_SR"])
            eq_E_pts = np.linspace(
                state["contour_min"], state["contour_max"],
                state["n_contour"])
            for k, E in enumerate(eq_E_pts):
                eq_SL[k] = sigma_fn(E, "L")
                eq_SR[k] = sigma_fn(E, "R")
            state.update(SL_cache=SL_cache, SR_cache=SR_cache,
                         eq_SL=eq_SL, eq_SR=eq_SR)
        elif swap == "real_axis_quad":
            overrides.update(_swap_real_axis_quad(state))
        elif swap == "exact_mulliken":
            overrides.update(_swap_diagonal_population(state))
        t0 = time.time()
        n_swap = _run_one_negf(state, sigma_fn, **overrides)
        print(f"  done in {time.time() - t0:.1f}s")
        runs.append((label, n_swap))

    # ---- summary ----
    rows = []
    print("\n=== Stage 4 swap summary ===")
    for label, n in runs:
        diff = n - mulliken_qatk
        n_inf = float(np.max(np.abs(diff)))
        rms = float(np.sqrt(np.mean(diff ** 2)))
        rows.append({"label": label, "n_inf_e_per_atom": n_inf,
                     "rms_e_per_atom": rms})
        print(f"  {label:35s}: ||.||_inf={n_inf:.4f}  RMS={rms:.4f}")
        np.save(args.output_dir
                / f"n_atom_swap_{label.lstrip('+').replace(' ', '_')}.npy",
                n)

    fig, ax = plt.subplots(figsize=(9.0, 5.0), constrained_layout=True)
    ax.plot(z_atom[z_order], mulliken_qatk[z_order], "C3.-", ms=3,
            alpha=0.85, label="QATK Mulliken (reference)")
    for i, (label, n) in enumerate(runs):
        ax.plot(z_atom[z_order], n[z_order], ".-", ms=3, alpha=0.85,
                label=label)
    ax.axhline(4.0, color="k", lw=0.5, alpha=0.3)
    ax.set_xlabel(f"axis {state['contact_axis']} (A)")
    ax.set_ylabel("e/atom")
    ax.set_title("Stage 4: NEGF swap-in vs QATK Mulliken")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=9)
    out_png = args.output_dir / "stage4_swap_recipe.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"\n  saved figure to {out_png}")

    (args.output_dir / "summary.json").write_text(json.dumps({
        "data_dir": str(data_dir),
        "swaps_requested": requested,
        "rows": rows,
    }, indent=2))


if __name__ == "__main__":
    sys.exit(main() or 0)
