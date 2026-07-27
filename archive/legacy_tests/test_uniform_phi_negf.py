#!/usr/bin/env python3
"""Diagnostic: NEGF with UNIFORM phi everywhere + matched lead shifts.

If rigid-shift NEGF with matched lead-self-energy energy_shifts is
self-consistent, then setting phi_orb = phi_R uniformly across the
*entire* device (so device, both leads, and both extension regions are
all at the same constant phi) and using ``energy_shift_L = energy_shift_R
= phi_R`` MUST reproduce the bare-bulk density (close to 4 e/atom at
EF), because there is no longer any gradient or boundary mismatch.

If we still see overfilling in n-bulk under this trivial uniform setup,
then there is a bug in how the contour integration combines the rigid
H shift with the lead-self-energy shift.

Run with ``--gamma`` for a single-k smoke test.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
DATA = (HERE.parent / "DFT_data" / "TB_pn_junction_2e19").resolve()

from si_data import load_pn_junction_data
from lead_self_energy import sancho_rubio_leads_from_device_blocks
from negf_si import negf_density_si_contour
from negf_functions import V0


def run_one(label, phi_uniform_V, shift_L, shift_R,
            H_dev, S_dev, E_grid, Ef, n_atoms, opa, n_lead):
    N_orb = H_dev.shape[0]
    phi_orb = np.full(N_orb, phi_uniform_V / V0)
    leads = sancho_rubio_leads_from_device_blocks(E_grid, H_dev, S_dev, n_lead)
    sigma_fn = leads.sigma_fn()
    # Contour must extend ABOVE the highest possibly-shifted VB top so the
    # rigid shift doesn't push occupied states above E_max. With phi up to
    # +/-1 V on a Bassani sp3d5s* basis whose bare VB top sits near 0 eV,
    # the shifted VB top can reach Ef + ~1 eV in the device frame; matching
    # ``self_consistent_solve_silicon_nw``'s default we use Ef + 1.0 eV.
    E_min, E_max = -14.0, Ef + 1.0
    n_orb, _, _, _ = negf_density_si_contour(
        phi_orb=phi_orb,
        mu_L=Ef, mu_R=Ef,
        sigma_fn=sigma_fn,
        H_dev=H_dev, S_dev=S_dev,
        E_window=(E_min, E_max),
        eta=1e-2,
        contour_center=0.5 * (E_min + E_max),
        contour_radius=0.5 * (E_max - E_min),
        contour_points=256,
        mu_ref=Ef,
        energy_shift_L=shift_L,
        energy_shift_R=shift_R,
        equilibrium_method=("real_axis" if "--real" in sys.argv else "upper_arc"),
        n_workers=1,
        verbose=False,
    )
    n_atom = 2 * n_orb.reshape(n_atoms, opa).sum(axis=1)
    print(f"  {label}:  mean(n_atom)={n_atom.mean():.5f}  "
          f"min={n_atom.min():.5f}  max={n_atom.max():.5f}  "
          f"std={n_atom.std():.5f}")
    return n_atom


def main():
    print("Loading data...")
    data = load_pn_junction_data(DATA)
    Ef = float(data.metadata["fermi_level_eV"])
    opa = data.orbs_per_atom or 10
    H_g = data.H_device
    S_g = data.S_device
    n_atoms = H_g.shape[0] // opa
    E_grid = np.load(DATA / "Energy_grid_absolute.npy")
    SL = np.load(DATA / "Sigma_L_stack.npy")
    n_lead = int(SL.shape[1])

    print(f"  N_orb={H_g.shape[0]}, n_atoms={n_atoms}, Ef={Ef:.4f} eV")
    print()
    print("Sanity tests for the rigid-shift convention.")
    print()
    print("Convention: mu_L=mu_R=Ef in DEVICE frame (constant); shifting phi")
    print("by +X V uniformly with matched lead Sigma shift ALSO by +X is the")
    print("same physical configuration as a doped lead at phi=X, where the")
    print("lead's bare-frame Fermi level sits at Ef + X. So density should")
    print("MATCH what solve_lead_bulk_scf gives at the same phi.")
    print()
    print("Test 1: phi_uniform = 0.0 V, matched shifts L=R=0  (trivial baseline)")
    n0 = run_one("phi=0,     L=0,     R=0    ", 0.0, 0.0, 0.0,
                 H_g, S_g, E_grid, Ef, n_atoms, opa, n_lead)

    print()
    print("Test 2: phi_uniform = -0.6123 V, matched shifts L=R=-0.6123")
    print("  -> matches our PN simulation's L lead bulk:")
    print("     lead-bulk SCF predicts n(per spin)=1.9998, n(per atom)=3.9996")
    nA = run_one("phi=-0.6123,L=-0.6123,R=-0.6123", -0.6123, -0.6123, -0.6123,
                 H_g, S_g, E_grid, Ef, n_atoms, opa, n_lead)

    print()
    print("Test 3: phi_uniform = +0.5837 V, matched shifts L=R=+0.5837")
    print("  -> matches our PN simulation's R lead bulk:")
    print("     lead-bulk SCF predicts n(per spin)=2.0002, n(per atom)=4.0004")
    nB = run_one("phi=+0.5837,L=+0.5837,R=+0.5837", 0.5837, 0.5837, 0.5837,
                 H_g, S_g, E_grid, Ef, n_atoms, opa, n_lead)

    print()
    print("Difference from lead-bulk-SCF prediction (in me/atom, per atom):")
    print(f"  Test 1: mean(n)={n0.mean():.5f}  expect ~4.00000  diff={(n0.mean()-4.0)*1e3:+.4f} me")
    print(f"  Test 2: mean(n)={nA.mean():.5f}  expect ~3.99960  diff={(nA.mean()-3.9996)*1e3:+.4f} me")
    print(f"  Test 3: mean(n)={nB.mean():.5f}  expect ~4.00040  diff={(nB.mean()-4.0004)*1e3:+.4f} me")
    print()
    print("Per-atom variance (interior):")
    interior = slice(n_lead // opa, n_atoms - n_lead // opa)
    for label, n in (("Test 1", n0), ("Test 2", nA), ("Test 3", nB)):
        ni = n[interior]
        ne = n[:n_lead//opa]
        print(f"  {label}: interior std={ni.std()*1e3:.4f} me, "
              f"ext std={ne.std()*1e3:.4f} me, "
              f"interior-ext gap={(ni.mean()-ne.mean())*1e3:+.4f} me")


if __name__ == "__main__":
    main()
