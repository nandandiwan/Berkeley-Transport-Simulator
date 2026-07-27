#!/usr/bin/env python3
"""Validate the vacuum-permittivity atomistic electrode bulk SCF vs QATK.

QATK's ``RepeatedElectrode`` pre-device step solves the *vacuum* Poisson
equation (eps_r = 1) coupled to the periodic-bulk (GreensFunction/band) density,
with an ``AtomicCompensationCharge`` background that makes the electrode
charge-neutral. The converged state is ``phi_bulk = 0`` and Mulliken
``n = 4 + NdNa`` (both sides), see ``/tmp/qatk_electrode_bulk_scf``.

This probe runs a real iterative Poisson+density loop with **vacuum**
permittivity and the clean periodic-bulk electronic density
(``_bulk_kz_band_density_orb`` = full-BZ band occupation, exactly what QATK's
``BulkConfiguration`` computes; = 4.000 e/atom at phi=0 and ~phi-invariant in
this mid-gap TB model). It confirms:

  1. phi_bulk -> 0 self-consistently (NOT hand-imposed), n -> 4 + NdNa == QATK.
  2. The result is *independent of eps_r* (1.0 vs 11.7 give the same phi=0),
     because the cell is neutral -- so QATK's vacuum choice is the physically
     correct one and the legacy eps_r=11.7 was moot for the electrode.
  3. CONTRAST: if the compensation electrons are omitted from the density (the
     old spatial-path bug), the Poisson source is a spurious NdNa and phi is
     nonzero and scales like 1/eps_r -- i.e. eps_r only ever "mattered" because
     the cell was wrongly left non-neutral.

Run::

    PYTHONPATH=.:negf:poisson OMP_NUM_THREADS=6 python \\
        tests/diagnostics/probe_electrode_vacuum_poisson_scf.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

ROOT = tests._paths.ROOT
OUT_JSON = ROOT / "tests" / "diagnostics" / "electrode_vacuum_poisson_scf_vs_qatk.json"
QATK_DIR = Path("/tmp/qatk_electrode_bulk_scf")


def _band_density_total_per_atom(bulk_fn, H00, H01, kw, Ef, KT, n_kz,
                                 offs, phi_V, NdNa, *, compensate=True):
    """Clean periodic-bulk Mulliken n(phi): 2*spin band occ + rigid NdNa."""
    from lead_bulk_scf import _atom_block_sum
    n_orb_spin = bulk_fn(H00, H01, kw, Ef, KT, n_kz=n_kz, phi_shift_V=phi_V)
    n_atom_spin = _atom_block_sum(n_orb_spin, offs)
    n_e_total = 2.0 * n_atom_spin
    return (n_e_total + NdNa) if compensate else n_e_total


def _vacuum_poisson_loop(*, side, NdNa, Ef, KT, blocks, kw, z_atom, area_xy,
                         eps_r, compensate, phi0=0.0, n_kz=100,
                         max_iter=25, mix=0.5, tol=1e-7, verbose=True):
    """Scalar (uniform-phi) self-consistent vacuum Poisson + band density.

    A periodic bulk electrode has a spatially flat potential, so the SCF
    unknown is a single bulk shift phi. Each iteration: band density at the
    current phi -> 1-D vacuum Poisson (open slab, Dirichlet-0 left / Neumann
    right) -> new mean phi. Returns (phi, n_atom_total, iters, history).
    """
    from isolated_electrode_scf import (
        _bulk_kz_band_density_orb,
        solve_poisson_1d_electrode,
    )
    from lead_bulk_scf import _atom_offsets_for

    H00, H01 = blocks
    n_lead = int(H00.shape[1])
    offs = _atom_offsets_for(n_lead, None, 10)
    n_atoms = z_atom.size
    NdNa_atom = np.full(n_atoms, NdNa, dtype=float)

    phi = float(phi0)
    hist = []
    for it in range(1, max_iter + 1):
        n_tot = _band_density_total_per_atom(
            _bulk_kz_band_density_orb, H00, H01, kw, Ef, KT, n_kz, offs,
            phi, NdNa, compensate=compensate)
        # n_tot has n_lead//10 atoms (8); the Poisson slab uses z_atom (8).
        _, _, phi_atom = solve_poisson_1d_electrode(
            z_atom, n_tot[: n_atoms], NdNa_atom, area_xy_m2=area_xy,
            n_grid=256, BC_L_V=0.0, BC_R_V=None, periodic=False, eps_r=eps_r)
        phi_new = float(np.mean(phi_atom))
        dphi = phi_new - phi
        phi = phi + mix * dphi
        hist.append((it, phi, float(np.mean(n_tot))))
        if verbose:
            print(f"    [{side}] it{it:2d}  phi={phi*1000:+.4e} mV  "
                  f"n={np.mean(n_tot):.8f}  |dphi|={abs(mix*dphi)*1000:.2e} mV")
        if abs(mix * dphi) < tol:
            break
    n_final = _band_density_total_per_atom(
        _bulk_kz_band_density_orb, H00, H01, kw, Ef, KT, n_kz, offs,
        phi, NdNa, compensate=compensate)
    return phi, n_final, it, hist


def main() -> int:
    from isolated_electrode_scf import (
        _LATTICE_A_ANG,
        load_pure_bulk_blocks,
        principal_layer_coords_angstrom,
    )
    from negf_functions import KT

    Ef = 0.5786711605941421  # data/TB_pn_junction_2e19 Fermi level
    area_xy = 0.5 * _LATTICE_A_ANG * _LATTICE_A_ANG * 1.0e-20

    print("=" * 76)
    print("Vacuum-permittivity electrode bulk SCF vs QATK")
    print("=" * 76)

    summary = {"Ef_eV": Ef, "sides": {}}
    for side in ("L", "R"):
        side_dir = QATK_DIR / side
        NdNa = float(np.load(side_dir / "NdNa_per_atom.npy")[0])
        phi_q = float(np.load(side_dir / "phi_bulk_V.npy")[0])
        mull_q = np.load(side_dir / "mulliken_per_atom.npy")
        (H00, H01, H10, S00, S01, S10), kw = load_pure_bulk_blocks(side, side_dir)
        n_atoms = H00.shape[1] // 10
        z_atom = principal_layer_coords_angstrom(n_cells=2)[:n_atoms, 2]

        print(f"\n--- Side {side}  (NdNa={NdNa:+.6e}/atom; "
              f"QATK phi={phi_q*1000:+.2e} mV, n={mull_q.mean():.8f}) ---")

        # (1) vacuum Poisson, compensated, start at phi=0
        print("  [vacuum eps_r=1, compensated, phi0=0]")
        t0 = time.time()
        phi_v, n_v, it_v, _ = _vacuum_poisson_loop(
            side=side, NdNa=NdNa, Ef=Ef, KT=KT, blocks=(H00, H01), kw=kw,
            z_atom=z_atom, area_xy=area_xy, eps_r=1.0, compensate=True)
        dt = time.time() - t0

        # (2) perturbation test: start at phi0 = +0.2 V, must relax to 0
        print("  [vacuum eps_r=1, compensated, phi0=+200 mV -> must relax]")
        phi_p, _, it_p, _ = _vacuum_poisson_loop(
            side=side, NdNa=NdNa, Ef=Ef, KT=KT, blocks=(H00, H01), kw=kw,
            z_atom=z_atom, area_xy=area_xy, eps_r=1.0, compensate=True,
            phi0=0.2, verbose=False)

        # (3) eps_r-independence: eps_r=11.7, compensated
        phi_e117, _, _, _ = _vacuum_poisson_loop(
            side=side, NdNa=NdNa, Ef=Ef, KT=KT, blocks=(H00, H01), kw=kw,
            z_atom=z_atom, area_xy=area_xy, eps_r=11.7, compensate=True,
            verbose=False)

        # (4) CONTRAST: omit compensation (old bug) -> spurious phi ~ 1/eps_r
        phi_nc1, _, _, _ = _vacuum_poisson_loop(
            side=side, NdNa=NdNa, Ef=Ef, KT=KT, blocks=(H00, H01), kw=kw,
            z_atom=z_atom, area_xy=area_xy, eps_r=1.0, compensate=False,
            verbose=False)
        phi_nc117, _, _, _ = _vacuum_poisson_loop(
            side=side, NdNa=NdNa, Ef=Ef, KT=KT, blocks=(H00, H01), kw=kw,
            z_atom=z_atom, area_xy=area_xy, eps_r=11.7, compensate=False,
            verbose=False)

        dphi_mV = (phi_v - phi_q) * 1000.0
        dn = float(abs(np.mean(n_v) - mull_q.mean()))
        print(f"  => phi_bulk = {phi_v*1000:+.4e} mV  (QATK {phi_q*1000:+.2e}; "
              f"dphi={dphi_mV:+.3e} mV)  n={np.mean(n_v):.8f}  ({it_v} it, {dt:.1f}s)")
        print(f"     perturbation phi0=+200mV -> {phi_p*1000:+.4e} mV ({it_p} it)")
        print(f"     eps_r-independence: eps=1 -> {phi_v*1000:+.3e} mV, "
              f"eps=11.7 -> {phi_e117*1000:+.3e} mV")
        print(f"     no-compensation (old bug): eps=1 -> {phi_nc1*1000:+.1f} mV, "
              f"eps=11.7 -> {phi_nc117*1000:+.1f} mV  (ratio "
              f"{phi_nc1/phi_nc117 if phi_nc117 else float('nan'):.2f} ~ 11.7)")

        summary["sides"][side] = {
            "NdNa_per_atom": NdNa,
            "phi_qatk_mV": phi_q * 1000.0,
            "phi_vacuum_mV": phi_v * 1000.0,
            "dphi_mV": dphi_mV,
            "n_qatk_mean": float(mull_q.mean()),
            "n_vacuum_mean": float(np.mean(n_v)),
            "dn_me": dn * 1e3,
            "phi_perturbed_start_mV": phi_p * 1000.0,
            "phi_eps117_mV": phi_e117 * 1000.0,
            "phi_no_comp_eps1_mV": phi_nc1 * 1000.0,
            "phi_no_comp_eps117_mV": phi_nc117 * 1000.0,
            "iters": it_v,
        }

    vbi = summary["sides"]["R"]["phi_vacuum_mV"] - summary["sides"]["L"]["phi_vacuum_mV"]
    summary["Vbi_electrode_only_mV"] = vbi
    print(f"\n  Vbi (electrode-only) = {vbi:+.4e} mV  (QATK ~ 0)")
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"  JSON -> {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
