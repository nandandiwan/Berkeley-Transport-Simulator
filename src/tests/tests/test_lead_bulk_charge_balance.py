#!/usr/bin/env python3
"""Test 3: Verify lead-bulk SCF produces n_bulk that compensates NdNa exactly.

If `n_bulk_atom - (n0_neutral + NdNa)` != 0, the extension carries net charge
even before the device SCF starts. This directly drives the field that prevents
phi from flattening.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from si_data import (
    doping_profile_from_tb_data,
    extension_atom_indices_from_metadata,
    lead_doping_per_atom_from_profile,
    lead_principal_layer_blocks_kresolved,
    load_pn_junction_data,
)
from doping import doping_profile_to_atoms
from lead_bulk_scf import solve_lead_bulk_scf

DATA = (_HERE.parent / "DFT_data" / "TB_pn_junction_2e19").resolve()


def main():
    print("=" * 60)
    print("TEST 3: Lead-Bulk SCF Charge Balance Check")
    print("=" * 60)

    data = load_pn_junction_data(DATA)
    ef = float(data.fermi_level_eV)
    meta = data.metadata or {}
    orbs_per_atom = data.orbs_per_atom or 10

    coords_all = np.asarray(data.coords_all, dtype=float)
    n_atoms = coords_all.shape[0]

    # Doping
    profile = doping_profile_from_tb_data(data, concentration_cm3=2.0e19)
    atom_vol_A3 = meta.get("atom_volume_angstrom3")
    atom_volume_m3 = float(atom_vol_A3) * 1.0e-30
    NdNa_atom_full = doping_profile_to_atoms(profile, coords_all, atom_volume_m3)
    leads_NdNa = lead_doping_per_atom_from_profile(data, NdNa_atom_full)
    NdNa_L, NdNa_R = leads_NdNa

    ext_pair = extension_atom_indices_from_metadata(data)
    ext_L_idx, ext_R_idx = ext_pair

    # k-resolved blocks
    kres = lead_principal_layer_blocks_kresolved(data)
    kres_blocks, kweights = kres
    (H00_L, H01_L, H10_L, S00_L, S01_L, S10_L) = kres_blocks["L"]
    (H00_R, H01_R, H10_R, S00_R, S01_R, S10_R) = kres_blocks["R"]

    print(f"\nDoping per atom: NdNa_L = {NdNa_L:+.6e}, NdNa_R = {NdNa_R:+.6e}")
    print(f"Fermi level: {ef:.4f} eV")
    print(f"Extension L atoms: {ext_L_idx}")
    print(f"Extension R atoms: {ext_R_idx}")

    # Run lead-bulk SCF for both sides
    print("\n--- Left Lead ---")
    bulk_L = solve_lead_bulk_scf(
        H00=H00_L, S00=S00_L, H01=H01_L, S01=S01_L,
        NdNa_per_atom=NdNa_L, mu_lead_eV=ef,
        n0_neutral_per_atom=None, orbs_per_atom=orbs_per_atom,
        phi_bracket=(-2.5, 2.5), side="L", kweights=kweights, n_kz=64)

    print(f"  phi_bulk_V = {bulk_L.phi_bulk_V:+.6f} V")
    print(f"  n0_neutral_per_atom = {bulk_L.n0_neutral_per_atom:.6f}")
    print(f"  target_n_per_atom   = {bulk_L.target_n_per_atom:.6f}")
    print(f"  achieved_n_per_atom = {bulk_L.achieved_n_per_atom:.6f}")
    print(f"  n_bulk_atom (per atom): {bulk_L.n_bulk_atom}")

    # The extension density in the SCF is pinned to n_bulk_orb (per-spin orbital density).
    # What gets fed to Poisson: NdNa_effective = NdNa_doping + n0_orb (per spin)
    # and n_extension = n_bulk_orb (per spin).
    # residual = NdNa_eff - n_extension = NdNa_doping + n0 - n_bulk
    # But in the electron_reference model: NdNa_eff = NdNa_doping + n0_perspin
    # rho = NdNa_eff - n_perspin = (NdNa_doping + n0) - n_bulk_perspin
    # At charge neutrality: n_bulk = n0 + NdNa => rho = (NdNa + n0) - (n0 + NdNa) = 0
    # So if the SCF converges, the extension SHOULD be charge-neutral.

    # Per-atom verification:
    n_neutral_L = bulk_L.n0_neutral_per_atom  # per atom total electrons at phi=0
    n_bulk_L_mean = bulk_L.achieved_n_per_atom  # should = n0 + NdNa

    residual_L = n_bulk_L_mean - (n_neutral_L + NdNa_L)
    print(f"\n  Charge balance check:")
    print(f"    n_bulk - (n0 + NdNa) = {n_bulk_L_mean:.6f} - ({n_neutral_L:.6f} + {NdNa_L:+.6e})")
    print(f"                         = {residual_L:+.2e} electrons/atom")
    print(f"    (should be 0 for charge neutrality)")

    # Also check per-atom spread
    n_bulk_L_atoms = bulk_L.n_bulk_atom
    print(f"  Per-atom n_bulk spread: min={n_bulk_L_atoms.min():.6f}, max={n_bulk_L_atoms.max():.6f}")
    print(f"  Per-atom residual (n - n0 - NdNa):")
    for i, n_a in enumerate(n_bulk_L_atoms):
        res = n_a - (n_neutral_L + NdNa_L)
        print(f"    atom {i}: n={n_a:.6f}, residual={res:+.2e}")

    print("\n--- Right Lead ---")
    bulk_R = solve_lead_bulk_scf(
        H00=H00_R, S00=S00_R, H01=H01_R, S01=S01_R,
        NdNa_per_atom=NdNa_R, mu_lead_eV=ef,
        n0_neutral_per_atom=None, orbs_per_atom=orbs_per_atom,
        phi_bracket=(-2.5, 2.5), side="R", kweights=kweights, n_kz=64)

    print(f"  phi_bulk_V = {bulk_R.phi_bulk_V:+.6f} V")
    print(f"  n0_neutral_per_atom = {bulk_R.n0_neutral_per_atom:.6f}")
    print(f"  target_n_per_atom   = {bulk_R.target_n_per_atom:.6f}")
    print(f"  achieved_n_per_atom = {bulk_R.achieved_n_per_atom:.6f}")
    print(f"  n_bulk_atom (per atom): {bulk_R.n_bulk_atom}")

    n_neutral_R = bulk_R.n0_neutral_per_atom
    n_bulk_R_mean = bulk_R.achieved_n_per_atom
    residual_R = n_bulk_R_mean - (n_neutral_R + NdNa_R)
    print(f"\n  Charge balance check:")
    print(f"    n_bulk - (n0 + NdNa) = {n_bulk_R_mean:.6f} - ({n_neutral_R:.6f} + {NdNa_R:+.6e})")
    print(f"                         = {residual_R:+.2e} electrons/atom")

    n_bulk_R_atoms = bulk_R.n_bulk_atom
    print(f"  Per-atom n_bulk spread: min={n_bulk_R_atoms.min():.6f}, max={n_bulk_R_atoms.max():.6f}")
    print(f"  Per-atom residual (n - n0 - NdNa):")
    for i, n_a in enumerate(n_bulk_R_atoms):
        res = n_a - (n_neutral_R + NdNa_R)
        print(f"    atom {i}: n={n_a:.6f}, residual={res:+.2e}")

    # --- Compare with QATK's extension density ---
    mulliken_q = np.load(DATA / "mulliken_qatk_per_atom.npy")
    contact_axis = data.contact_axis
    z_all = coords_all[:, contact_axis]
    order = np.argsort(z_all)

    # Extension atoms in z-sorted order
    mull_ext_L = mulliken_q[order[:8]]
    mull_ext_R = mulliken_q[order[-8:]]

    print(f"\n{'='*60}")
    print("COMPARISON WITH QATK EXTENSION DENSITY")
    print(f"{'='*60}")
    print(f"\n  QATK mulliken L-ext (total e/atom): {mull_ext_L}")
    print(f"  QATK mulliken R-ext (total e/atom): {mull_ext_R}")
    print(f"  QATK L-ext mean: {mull_ext_L.mean():.6f}")
    print(f"  QATK R-ext mean: {mull_ext_R.mean():.6f}")
    print(f"  QATK (n-4) L-ext: {(mull_ext_L - 4).mean():+.6e}")
    print(f"  QATK (n-4) R-ext: {(mull_ext_R - 4).mean():+.6e}")

    print(f"\n  Berkeley n_bulk_atom (total e/atom):")
    print(f"    L lead: mean={bulk_L.n_bulk_atom.mean():.6f}, (n-4)={bulk_L.n_bulk_atom.mean() - 4:+.6e}")
    print(f"    R lead: mean={bulk_R.n_bulk_atom.mean():.6f}, (n-4)={bulk_R.n_bulk_atom.mean() - 4:+.6e}")

    # The physical charge in the extension:
    # QATK: rho = NdNa - (n - 4)
    # Berkeley: rho = NdNa - (n_bulk - 4) [should be same as NdNa if SCF balanced]
    rho_ext_L_qatk = NdNa_L - (mull_ext_L.mean() - 4)
    rho_ext_R_qatk = NdNa_R - (mull_ext_R.mean() - 4)
    rho_ext_L_berk = NdNa_L - (bulk_L.n_bulk_atom.mean() - 4)
    rho_ext_R_berk = NdNa_R - (bulk_R.n_bulk_atom.mean() - 4)

    print(f"\n  Physical charge (rho = NdNa - (n-4)):")
    print(f"    QATK L-ext:    {rho_ext_L_qatk:+.6e} e/atom")
    print(f"    Berkeley L-ext: {rho_ext_L_berk:+.6e} e/atom")
    print(f"    QATK R-ext:    {rho_ext_R_qatk:+.6e} e/atom")
    print(f"    Berkeley R-ext: {rho_ext_R_berk:+.6e} e/atom")

    # How does Berkeley's rho compare to the device SCF state?
    state = np.load(_HERE / "plots" / "iters" / "latest_state.npz", allow_pickle=True)
    n_us_perspin = np.asarray(state["n_atom"])
    NdNa_us = np.asarray(state["NdNa_atom"])
    # rho in the device SCF = NdNa_us - n_us (per-spin)
    rho_scf_ext_L = (NdNa_us[order[:8]] - n_us_perspin[order[:8]]).mean()
    rho_scf_ext_R = (NdNa_us[order[-8:]] - n_us_perspin[order[-8:]]).mean()

    print(f"\n  Device SCF rho in extensions (NdNa_eff - n_perspin):")
    print(f"    L-ext mean: {rho_scf_ext_L:+.6e}")
    print(f"    R-ext mean: {rho_scf_ext_R:+.6e}")
    print(f"    (should be ~0 for flat potential)")

    print(f"\n{'='*60}")
    print("CONCLUSION")
    print(f"{'='*60}")
    if abs(residual_L) < 1e-10 and abs(residual_R) < 1e-10:
        print("  Lead-bulk SCF achieves perfect charge neutrality (by design).")
        print("  The extension charge in the device SCF comes from how n0 is computed")
        print("  in the electron_reference model at the initial phi, not from lead-bulk.")
    else:
        print(f"  Lead-bulk SCF residual: L={residual_L:+.2e}, R={residual_R:+.2e}")
        print("  -> The brentq targets MEAN neutrality but per-atom spread may differ.")


if __name__ == "__main__":
    main()
