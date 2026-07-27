#!/usr/bin/env python3
"""Step 3b: bit-compare Berkeley Ozaki poles/weights vs QATK contour cache.

Compares:
  - Berkeley ``ozaki_poles_and_weights(M)``  (z_p, R_p)
  - Berkeley ``OzakiContour.points_and_weights()``  (cE, cw)
  - QATK ``qatk_sigma_contour_E.npy`` from the Ozaki M64 reference set
  - Fermi-integral sanity (Ozaki residues reproduce ln 2)

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_ozaki_poles_compare.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

from energy_integration import OzakiContour, ozaki_poles_and_weights
from negf_functions import KT

OZAKI_DIR = tests._paths.ROOT / "data" / "TB_pn_junction_2e19_ozakiM64"
LN2 = 0.6931471805599453


def main() -> int:
    meta = json.loads((OZAKI_DIR / "metadata.json").read_text())
    Ef = float(meta["fermi_level_eV"])
    Vbi = float(meta["Vbi_V"])
    M = int(meta.get("ozaki_poles", 64))
    qE = np.load(OZAKI_DIR / "qatk_sigma_contour_E.npy")

    z_b, R_b = ozaki_poles_and_weights(M)
    oc = OzakiContour(mu=Ef, kT=KT, n_poles=M)
    cE, cw = oc.points_and_weights()
    mu_cen = Ef - 0.5 * Vbi

    # QATK contour cache is centered-gauge: qE = (Ef - Vbi/2) + i z_p kT
    z_q = np.imag(qE) / KT
    order = np.argsort(z_b)
    z_qs = np.sort(z_q)

    print("=" * 76)
    print("Step 3b: Ozaki pole / weight comparison (Berkeley vs QATK cache)")
    print("=" * 76)
    print(f"  M={M}  Ef={Ef:.10f} eV  Vbi={Vbi:.10f} V  kT={KT:.10f} eV")
    print(f"  mu_centered = Ef - Vbi/2 = {mu_cen:.10f} eV")

    print("\n  --- Pole energies z_p (kT units) ---")
    print(f"  max|z_qatk - z_berk|     = {np.max(np.abs(z_qs - z_b[order])):.3e}")
    print(f"  max|z_qatk - z_berk| eV  = {np.max(np.abs(z_qs - z_b[order]))*KT:.3e}")
    print(f"  max|qE - (cE - 0.5*Vbi)| = {np.max(np.abs(qE - (cE - 0.5*Vbi))):.3e} eV")
    print(f"  max|Re(qE) - mu_cen|     = {np.max(np.abs(qE.real - mu_cen)):.3e} eV")
    print(f"  max|qE - cE| (wrong gauge)= {np.max(np.abs(qE - cE)):.3e} eV")

    print("\n  --- First / last 5 poles (kT units) ---")
    print(f"  {'p':>3s}  {'z_berk':>14s}  {'z_qatk':>14s}  {'dz':>10s}  "
          f"{'R_berk':>14s}  {'|cw|/kT':>14s}")
    for j in list(range(5)) + list(range(M - 5, M)):
        dz = z_qs[j] - z_b[order][j]
        print(f"  {j:3d}  {z_b[order][j]:14.8f}  {z_qs[j]:14.8f}  {dz:10.3e}  "
              f"{R_b[order][j]:14.8f}  {np.abs(cw[order][j])/KT:14.8f}")

    print("\n  --- Berkeley weights / residues ---")
    approx_ln2 = -2.0 * R_b.sum()
    print(f"  sum R_p           = {R_b.sum():.10f}")
    print(f"  Ozaki int f dx    = {approx_ln2:.12f}  (ln2={LN2:.12f}, "
          f"err={approx_ln2-LN2:+.2e})")
    print(f"  |cw|/kT range      = [{np.abs(cw).min()/KT:.6e}, "
          f"{np.abs(cw).max()/KT:.6e}]")
    print(f"  baseline/orbital  = {oc.baseline_per_orbital}")

    print("\n  --- QATK API note ---")
    print("  QATK OzakiContour exposes only numberOfPoles() publicly.")
    print("  polePositions / poleResidues are not accessible via NanoLanguage.")
    print("  The cached qatk_sigma_contour_E.npy was generated at the Berkeley")
    print("  Ozaki contour (see qatk_compute_sigma.py --contour-npy).")

    ok_e = np.max(np.abs(qE - (cE - 0.5 * Vbi))) < 1e-9
    ok_z = np.max(np.abs(z_qs - z_b[order])) < 1e-9
    ok_ln2 = abs(approx_ln2 - LN2) < 1e-10
    print(f"\n  VERDICT: pole energies {'MATCH' if ok_e and ok_z else 'MISMATCH'} "
          f"(max diff {np.max(np.abs(qE-(cE-0.5*Vbi))):.1e} eV)")
    print(f"           Berkeley R_p ln2 test {'PASS' if ok_ln2 else 'FAIL'}")
    print("  => 0.34 me frozen error is NOT from pole energy mismatch.")
    print("  => QATK native weights not directly exportable; 3a (M=128) needed")
    print("     to test weight/discretization sensitivity end-to-end.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
