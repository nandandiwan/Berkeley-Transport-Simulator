#!/usr/bin/env python3
"""Lead-bulk SCF debug: compare every step against QATK reference.

This focuses on the *small* 80-orbital lead-bulk problem (8 atoms).
QATK's converged PN junction has phi_L_bulk = 0 V, phi_R_bulk = +1.113 V.
Berkeley's lead-bulk SCF gives phi_R_bulk = +0.6026 V instead - a 0.5 V
disagreement.

Steps tested:
  1. Berkeley's _bulk_density_at_phi(phi=0) -> "neutral baseline" n0.
     Compare to QATK's bulk lead Mulliken in the L extension (phi=0).
  2. Berkeley's _bulk_density_at_phi(phi=+1.113) -> "shifted" density
     for the R lead. Compare to QATK's R-lead Mulliken.
  3. Berkeley's solve_lead_bulk_scf(NdNa=+4e-4) -> phi_bulk.
     Compare to QATK's phi_R = +1.113 V.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
DATA = (HERE.parent / "DFT_data" / "TB_pn_junction_2e19").resolve()

from si_data import load_pn_junction_data, lead_principal_layer_blocks_kresolved
from lead_bulk_scf import (
    _bulk_density_at_phi, _bulk_lead_eigenpairs, _atom_block_sum,
    _atom_offsets_for, solve_lead_bulk_scf,
)


def main():
    print("=" * 72)
    print("Lead-bulk SCF debug vs QATK reference")
    print("=" * 72)

    data = load_pn_junction_data(DATA)
    Ef = float(data.metadata["fermi_level_eV"])
    NdNa_R = float(data.metadata["doping_compensation_per_atom"]["n_type"])
    NdNa_L = float(data.metadata["doping_compensation_per_atom"]["p_type"])
    print(f"  Ef             = {Ef:+.4f} eV")
    print(f"  NdNa_L (P)     = {NdNa_L:+.5e} e/atom (acceptor)")
    print(f"  NdNa_R (N)     = {NdNa_R:+.5e} e/atom (donor)")

    # QATK reference values
    phi_qatk_atom = np.load(DATA / "phi_qatk_atom_V.npy")
    mulliken_q = np.load(DATA / "mulliken_qatk_per_atom.npy")
    coords = np.load(DATA / "central_coords_angstrom.npy")
    z = coords[:, 2]
    z_order = np.argsort(z)
    phi_L_qatk = float(phi_qatk_atom[z_order[:8]].mean())
    phi_R_qatk = float(phi_qatk_atom[z_order[-8:]].mean())
    mull_L_qatk = float(mulliken_q[z_order[:8]].mean())
    mull_R_qatk = float(mulliken_q[z_order[-8:]].mean())
    print(f"  QATK phi_L     = {phi_L_qatk:+.4f} V "
          f"(L extension mean)")
    print(f"  QATK phi_R     = {phi_R_qatk:+.4f} V "
          f"(R extension mean)")
    print(f"  QATK n_L_mean  = {mull_L_qatk:.5f} e/atom")
    print(f"  QATK n_R_mean  = {mull_R_qatk:.5f} e/atom")

    # --------------------------------------------------------------
    # Get lead principal-layer blocks for R (transverse-BZ k-resolved).
    kres = lead_principal_layer_blocks_kresolved(data)
    if kres is None:
        raise SystemExit("ERROR: missing k-resolved lead blocks in QATK export")
    blocks, kweights = kres
    H00_R, H01_R, H10_R, S00_R, S01_R, S10_R = blocks["R"]
    H00_L, H01_L, H10_L, S00_L, S01_L, S10_L = blocks["L"]
    n_kxy = H00_R.shape[0]
    n_orb_lead = H00_R.shape[1]
    print(f"  k-grid (xy)    = {n_kxy} points")
    print(f"  lead block     = {n_orb_lead}x{n_orb_lead} orbitals "
          f"(= {n_orb_lead // 10} atoms)")

    # --------------------------------------------------------------
    # Step 1: density at phi=0 for R lead (no shift).
    print()
    print("-" * 72)
    print("STEP 1: Berkeley n_bulk(phi=0) for R lead vs QATK L-extension Mulliken")
    print("        (phi=0 should give the same density on either lead since")
    print("         H_lead is the same; QATK's L extension is at phi=0 V)")
    print("-" * 72)
    E_kn_R, W_knm_R, kw_full_R = _bulk_lead_eigenpairs(
        H00_k=H00_R, H01_k=H01_R, S00_k=S00_R, S01_k=S01_R,
        kweights_xy=kweights, n_kz=64)
    KT = 0.025852

    n_orb_phi0 = _bulk_density_at_phi(
        0.0, E=E_kn_R, W=W_knm_R, kw=kw_full_R, mu=Ef, KT=KT)
    offs = _atom_offsets_for(n_orb_lead, None, 10)
    n_atom_phi0 = _atom_block_sum(n_orb_phi0, offs)
    print(f"  Berkeley n_atom @ phi=0 (R lead H_lead):")
    print(f"    mean        = {n_atom_phi0.mean():.5f} e/atom (per-spin)")
    print(f"    *2 (spin)   = {2*n_atom_phi0.mean():.5f} e/atom (total)")
    print(f"    each atom   = {[f'{x:.5f}' for x in n_atom_phi0]}")
    print()
    print(f"  QATK L extension Mulliken (8 atoms at phi=0):")
    print(f"    mean        = {mull_L_qatk:.5f} e/atom (total)")
    print(f"    /2 (spin)   = {mull_L_qatk/2:.5f} e/atom (per-spin)")
    print()
    print(f"  Difference (Berkeley * 2 - QATK_L): "
          f"{2*n_atom_phi0.mean() - mull_L_qatk:+.5f} e/atom")
    print()

    # --------------------------------------------------------------
    # Step 2: density at phi = +1.113 V for R lead.
    print("-" * 72)
    print("STEP 2: Berkeley n_bulk(phi=+1.113 V) for R lead vs QATK R-ext Mulliken")
    print("-" * 72)
    n_orb_phiR = _bulk_density_at_phi(
        phi_R_qatk, E=E_kn_R, W=W_knm_R, kw=kw_full_R, mu=Ef, KT=KT)
    n_atom_phiR = _atom_block_sum(n_orb_phiR, offs)
    print(f"  Berkeley n_atom @ phi={phi_R_qatk:+.4f} V (R lead):")
    print(f"    mean        = {n_atom_phiR.mean():.5f} e/atom (per-spin)")
    print(f"    *2 (spin)   = {2*n_atom_phiR.mean():.5f} e/atom (total)")
    print()
    print(f"  QATK R extension Mulliken (8 atoms at phi=+1.113 V):")
    print(f"    mean        = {mull_R_qatk:.5f} e/atom (total)")
    print()
    print(f"  Difference (Berkeley * 2 - QATK_R): "
          f"{2*n_atom_phiR.mean() - mull_R_qatk:+.5f} e/atom")
    print(f"  Expected difference (from doping): {NdNa_R:+.5e} e/atom")
    print()

    # --------------------------------------------------------------
    # Step 3: solve full lead-bulk SCF, brentq on phi.
    print("-" * 72)
    print("STEP 3: Berkeley solve_lead_bulk_scf -> phi_bulk vs QATK phi_R")
    print("-" * 72)
    res = solve_lead_bulk_scf(
        H00=H00_R, S00=S00_R, H01=H01_R, S01=S01_R,
        NdNa_per_atom=NdNa_R,
        mu_lead_eV=Ef, KT_eV=KT,
        kweights=kweights, n_kz=64,
        side="R",
        orbs_per_atom=10,
    )
    print(f"  Berkeley phi_bulk_R     = {res.phi_bulk_V:+.5f} V")
    print(f"  QATK phi_R              = {phi_R_qatk:+.5f} V")
    print(f"  diff (Berkeley - QATK)  = "
          f"{res.phi_bulk_V - phi_R_qatk:+.5f} V")
    print(f"  Berkeley n0_neutral     = {res.n0_neutral_per_atom:.5f} e/atom")
    print(f"  Berkeley target n       = {res.target_n_per_atom:.5f} e/atom")
    print(f"  Berkeley achieved n     = {res.achieved_n_per_atom:.5f} e/atom")
    print(f"  brentq iters            = {res.iters}")

    # Also do L lead.
    print()
    print("-" * 72)
    print("STEP 3b: Berkeley solve_lead_bulk_scf for L lead -> phi vs QATK phi_L")
    print("-" * 72)
    res_L = solve_lead_bulk_scf(
        H00=H00_L, S00=S00_L, H01=H01_L, S01=S01_L,
        NdNa_per_atom=NdNa_L,
        mu_lead_eV=Ef, KT_eV=KT,
        kweights=kweights, n_kz=64,
        side="L",
        orbs_per_atom=10,
    )
    print(f"  Berkeley phi_bulk_L     = {res_L.phi_bulk_V:+.5f} V")
    print(f"  QATK phi_L              = {phi_L_qatk:+.5f} V")
    print(f"  diff                    = "
          f"{res_L.phi_bulk_V - phi_L_qatk:+.5f} V")
    print(f"  V_bi (Berkeley)         = "
          f"{res.phi_bulk_V - res_L.phi_bulk_V:+.5f} V")
    print(f"  V_bi (QATK)             = "
          f"{phi_R_qatk - phi_L_qatk:+.5f} V")


if __name__ == "__main__":
    main()
