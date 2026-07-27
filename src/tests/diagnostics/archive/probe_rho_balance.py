"""Verify the rho=NdNa-n charge balance after the 'pin n0' bug fix.

Bug summary (fixed in si_scf.py):
    n0_atom_neutral was overwritten by the lead-bulk PIN, which in
    pin_target='doped' mode contains +0.5*NdNa_doping per spin baked
    into the value. The subsequent NdNa_atom += 0.5*NdNa_doping
    therefore double-counted the doping on every pinned bulk atom,
    leaving rho = -0.5*NdNa_doping (~ -2e-4 per spin for 2e19) on
    those atoms permanently. The Poisson SCF cannot drive rho to
    zero on pinned atoms (they're frozen), so it overcompensates phi
    everywhere else, producing the factor-of-2 interior undershoot we
    observed in iter_28's bulk plateaus.

This script doesn't need to run NEGF -- it just constructs the
NdNa_atom analytically from the saved iter state with the FIXED
formula and reports rho = NdNa - n_atom on each region. The actual
SCF run will tell us if the fix produces the right interior n(z).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from si_data import load_pn_junction_data
from doping import doping_profile_to_atoms
from si_data import doping_profile_from_tb_data


def main():
    DATA = ROOT / "DFT_data/TB_pn_junction_2e19"
    state = np.load(ROOT / "device_sims/plots/iters/latest_state.npz")
    n_atom = state["n_atom"]              # per-spin
    NdNa_atom_buggy = state["NdNa_atom"]  # per-spin (with the bug)

    # Reconstruct what NdNa_atom WOULD be with the fix.
    # Fixed: NdNa_atom = n0_neutral_atom + 0.5 * NdNa_doping_per_atom_total
    #        where n0_neutral_atom ~ 2.0 (raw NEGF at phi=0, undoped H)
    #        and NdNa_doping is per-atom-total dopant signature (4e-4 for 2e19).
    data = load_pn_junction_data(str(DATA))
    profile = doping_profile_from_tb_data(data, concentration_cm3=2.0e19)
    coords = np.asarray(data.coords_all, dtype=float)
    atom_vol_A3 = data.metadata.get("atom_volume_angstrom3")
    atom_volume_m3 = float(atom_vol_A3) * 1.0e-30
    NdNa_doping_per_atom_total = doping_profile_to_atoms(
        profile, coords, atom_volume_m3)

    # Approximation: neutral n0 ~ 2.0 exactly (no Mulliken speckle).
    NdNa_atom_fixed = 2.0 + 0.5 * NdNa_doping_per_atom_total

    # Compare buggy vs fixed
    z = state["z_atom"]
    print(f"NdNa_doping_per_atom_total range: "
          f"[{NdNa_doping_per_atom_total.min():+.6e}, "
          f"{NdNa_doping_per_atom_total.max():+.6e}]")
    print(f"NdNa_atom (buggy)  range: "
          f"[{NdNa_atom_buggy.min():.6f}, {NdNa_atom_buggy.max():.6f}]")
    print(f"NdNa_atom (fixed)  range: "
          f"[{NdNa_atom_fixed.min():.6f}, {NdNa_atom_fixed.max():.6f}]")
    print(f"n_atom (iter28)    range: "
          f"[{n_atom.min():.6f}, {n_atom.max():.6f}]")

    rho_buggy = NdNa_atom_buggy - n_atom
    rho_fixed = NdNa_atom_fixed - n_atom
    print(f"\nrho_buggy norm: max={np.max(np.abs(rho_buggy)):.3e}  "
          f"sum_abs={np.sum(np.abs(rho_buggy)):.3e}")
    print(f"rho_fixed norm: max={np.max(np.abs(rho_fixed)):.3e}  "
          f"sum_abs={np.sum(np.abs(rho_fixed)):.3e}")

    # Per-region averages
    print(f"\n  region            <rho_buggy>      <rho_fixed>   ratio")
    regions = [
        ("L_ext (0-7)",        np.arange(0, 8)),
        ("L_buf (8-15)",       np.arange(8, 16)),
        ("p-bulk-mid (16-39)", np.arange(16, 40)),
        ("p-bulk-deep (40-49)",np.arange(40, 50)),
        ("junction (50-55)",   np.arange(50, 56)),
        ("n-bulk-deep (60-79)",np.arange(60, 80)),
        ("R_buf (88-95)",      np.arange(88, 96)),
        ("R_ext (96-103)",     np.arange(96, 104)),
    ]
    for label, idx in regions:
        rb = rho_buggy[idx].mean()
        rf = rho_fixed[idx].mean()
        ratio = rf / rb if abs(rb) > 1e-12 else 0.0
        print(f"  {label:<22s} {rb:+.4e}     {rf:+.4e}    {ratio:.3f}")


if __name__ == "__main__":
    main()
