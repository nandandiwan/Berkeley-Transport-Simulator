"""Diagnose why Berkeley lead-bulk brentq gives Vbi_self ~ +1.196 V
while QATK reports Vbi ~ +1.111 V (+85 mV gap).

Run:
    PYTHONPATH=device_sims:. python device_sims/diagnostics/probe_lead_bulk_vbi_root.py

Findings (equilibrium TB_pn_junction_2e19)
========================================
1. Hamiltonians are NOT the problem.
   - H_device[:n_lead] == H_left_kstack H00 block exactly (all 16 k).
   - H_device[-n_lead:] vs H_right_kstack H00: max |dH| ~ 3 mV (Hartree
     relaxation tail from central region; documented in qatk_dump_pure_lead_H.py).
   - At equilibrium H_left and H_right are the same bulk Si TB to ~15 meV
     Frobenius (doping enters via Poisson compensation, not different H).

2. brentq root is internally self-consistent for the band-sum formula.
   - p-type: phi_L = -612 mV gives n = 1.9998/spin (target)
   - n-type: phi_R = +584 mV gives n = 2.0002/spin (target)
   - Vbi_self = phi_R - phi_L = +1196 mV

3. THE BUG: band-sum density != QATK device NEGF Mulliken at the same phi.
   At QATK's converged right-contact phi = +1.111 V on the exported H:
       QATK Mulliken (right ext):  4.00040 e/atom total  (neutral)
       Berkeley band-sum:          4.03598 e/atom total  (+35.6 me/atom)
   brentq finds phi where *band-sum* is neutral (+584 mV), not where
   QATK's density would be neutral (+1111 mV). The +85 mV Vbi gap is
   exactly the phi shift needed to move along the n(phi) curve between
   these two density definitions.

4. kz sampling is NOT the issue (tested n_kz = 16..256; converged at 64).

5. n0_neutral calibration is NOT the issue (self-cal gives n0 = 2.000000
   exactly; hard-coded 2.0 gives identical brentq roots).

What QATK actually does
=======================
QATK does NOT use an isolated analytic band-sum brentq on the exported
electrode H. Inside DeviceSemiEmpiricalCalculator it runs
``_electrodeSCFLoopFunction`` on each RepeatedElectrode: a full
Poisson + GreensFunction (Ozaki/SemiCircle contour) SCF on the isolated
periodic bulk electrode with AtomicCompensationCharge doping. The device
Vbi is then phi_R - phi_L from the converged 3D device Poisson solution.

Our brentq approximates the electrode bulk with a rigid phi shift on an
infinite periodic chain and a T>0 band-sum (FD on Bloch eigenpairs).
That density map n(phi) has a steeper slope above phi ~ +0.5 V than
QATK's contour NEGF density, so neutrality lands at a lower phi_R.

Fix path (to match QATK Vbi to mV)
==================================
Replace ``_bulk_density_at_phi`` in ``solve_lead_bulk_scf`` with the
same equilibrium density QATK uses:
    - Ozaki M=64 or QATK SemiCircle contour
    - Sancho-Rubio Sigma on the lead PL blocks
    - ``upper_arc_equilibrium_population_recursive`` Mulliken (hermitised)
    - optional: baseline_per_orbital = 0.5 for Ozaki (0 for SemiCircle)

Secondary (smaller): use translation-invariant pure-bulk lead H from
``qatk_dump_pure_lead_H.py`` (isolated electrode bulk SCF) instead of
``calculateElectrodeHamiltonianAndOverlap`` which includes the ~3 mV
central-region Hartree tail on H_right.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from lead_bulk_scf import (
    _bulk_density_at_phi,
    _bulk_lead_eigenpairs,
    solve_lead_bulk_scf,
)
from si_data import lead_principal_layer_blocks_kresolved, load_pn_junction_data

DATA = ROOT / "data" / "TB_pn_junction_2e19"


def main():
    data = load_pn_junction_data(str(DATA))
    Ef = float(data.fermi_level_eV)
    md = data.metadata
    NdNa_L = float(md["doping_compensation_per_atom"]["p_type"])
    NdNa_R = float(md["doping_compensation_per_atom"]["n_type"])
    phi_q = np.load(DATA / "phi_qatk_atom_V.npy")
    n_q = np.load(DATA / "mulliken_qatk_per_atom.npy")
    Vbi_qatk = float(phi_q[-8:].mean() - phi_q[:8].mean())

    blocks, kw = lead_principal_layer_blocks_kresolved(data)
    H00, H01, _, S00, S01, _ = blocks["L"]

    print("=" * 72)
    print("Lead-bulk brentq Vbi root-cause diagnostic")
    print("=" * 72)
    print(f"  QATK Vbi           : {Vbi_qatk:+.6f} V")
    print(f"  QATK phi_L (ext)   : {phi_q[:8].mean()*1000:+.3f} mV")
    print(f"  QATK phi_R (ext)   : {phi_q[-8:].mean()*1000:+.3f} mV")
    print(f"  QATK n_L (ext)     : {n_q[:8].mean():.6f} e/atom  "
          f"(target {4+NdNa_L:.6f})")
    print(f"  QATK n_R (ext)     : {n_q[-8:].mean():.6f} e/atom  "
          f"(target {4+NdNa_R:.6f})")

    # brentq on canonical L-H
    res_L = solve_lead_bulk_scf(
        H00=H00, S00=S00, H01=H01, S01=S01,
        NdNa_per_atom=NdNa_L, mu_lead_eV=Ef, kweights=kw, n_kz=64,
        side="L", orbs_per_atom=10, n0_neutral_per_atom=2.0,
        density_method="band_sum")
    res_R = solve_lead_bulk_scf(
        H00=H00, S00=S00, H01=H01, S01=S01,
        NdNa_per_atom=NdNa_R, mu_lead_eV=Ef, kweights=kw, n_kz=64,
        side="R", orbs_per_atom=10, n0_neutral_per_atom=2.0,
        density_method="band_sum")
    Vbi_self = res_R.phi_bulk_V - res_L.phi_bulk_V
    print()
    print("  Berkeley brentq (band-sum on exported H):")
    print(f"    phi_L = {res_L.phi_bulk_V*1000:+.3f} mV")
    print(f"    phi_R = {res_R.phi_bulk_V*1000:+.3f} mV")
    print(f"    Vbi   = {Vbi_self*1000:+.3f} mV")
    print(f"    gap vs QATK = {(Vbi_self - Vbi_qatk)*1000:+.2f} mV")

    print()
    print("  Running NEGF Ozaki brentq (n0 self-calibrated; may take ~2 min)...")
    res_L_negf = solve_lead_bulk_scf(
        H00=H00, S00=S00, H01=H01, S01=S01,
        NdNa_per_atom=NdNa_L, mu_lead_eV=Ef, kweights=kw,
        side="L", orbs_per_atom=10,
        density_method="negf_ozaki", ozaki_n_poles=64, xtol=1.0e-3)
    res_R_negf = solve_lead_bulk_scf(
        H00=H00, S00=S00, H01=H01, S01=S01,
        NdNa_per_atom=NdNa_R, mu_lead_eV=Ef, kweights=kw,
        side="R", orbs_per_atom=10,
        density_method="negf_ozaki", ozaki_n_poles=64, xtol=1.0e-3)
    Vbi_negf = res_R_negf.phi_bulk_V - res_L_negf.phi_bulk_V
    print("  Berkeley brentq (NEGF Ozaki + Sancho-Rubio Sigma, n0 self-cal):")
    print(f"    n0_neutral/spin   = {res_L_negf.n0_neutral_per_atom:.6f}")
    print(f"    phi_L = {res_L_negf.phi_bulk_V*1000:+.3f} mV")
    print(f"    phi_R = {res_R_negf.phi_bulk_V*1000:+.3f} mV")
    print(f"    Vbi   = {Vbi_negf*1000:+.3f} mV")
    print(f"    gap vs QATK = {(Vbi_negf - Vbi_qatk)*1000:+.2f} mV")
    print()
    print("  (With n0=2.0 hard-coded, both roots collapse near +1 V and")
    print("   Vbi ~ +7 mV — always self-calibrate n0 for NEGF methods.)")

    # band-sum at QATK phi values
    E, W, w = _bulk_lead_eigenpairs(
        H00_k=H00, H01_k=H01, S00_k=S00, S01_k=S01,
        kweights_xy=kw, n_kz=64)
    n_orb_L = _bulk_density_at_phi(0.0, E=E, W=W, kw=w, mu=Ef, KT=0.025852)
    n_orb_R = _bulk_density_at_phi(Vbi_qatk, E=E, W=W, kw=w, mu=Ef, KT=0.025852)
    n_spin_L = float(n_orb_L.sum()) / 8
    n_spin_R = float(n_orb_R.sum()) / 8
    tgt_L = 2.0 + 0.5 * NdNa_L
    tgt_R = 2.0 + 0.5 * NdNa_R

    print()
    print("  Band-sum density at QATK's phi (same exported H, mu=Ef):")
    print(f"    phi=0:      n/spin = {n_spin_L:.7f}  "
          f"target = {tgt_L:.7f}  "
          f"delta = {(n_spin_L-tgt_L)*1e6:+.1f} µe/spin")
    print(f"    phi=Vbi:    n/spin = {n_spin_R:.7f}  "
          f"target = {tgt_R:.7f}  "
          f"delta = {(n_spin_R-tgt_R)*1e6:+.1f} µe/spin")
    print(f"    QATK n_R/spin at phi=Vbi: {n_q[-8:].mean()/2:.7f}")
    print()
    print("  => At QATK phi_R, band-sum overshoots by "
          f"{(n_spin_R - n_q[-8:].mean()/2)*1e6:+.1f} µe/spin.")
    print("     brentq finds phi where band-sum is neutral, not where")
    print("     QATK NEGF density would be neutral.")
    print()
    print("  FIX: use Ozaki/SemiCircle NEGF density (with Sigma) in")
    print("       solve_lead_bulk_scf brentq residual, matching QATK's")
    print("       GreensFunction contour integration.")


if __name__ == "__main__":
    main()
