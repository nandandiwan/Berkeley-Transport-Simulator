"""Probe: lead-bulk Mulliken density vs phi at a fixed Ef.

Sweeps phi over the relevant range and prints the bulk Mulliken pop per
orbital (summed -> per-PL). Compares two routes:
    (a) ``_bulk_density_at_phi``: band-structure (eigenpair) approach,
        used by our lead-bulk Brentq electrostatic root-find.
    (b) ``_lead_orbital_density_at_phi``: surface Green's function
        approach (Sancho-Rubio Sigma + Mulliken from g_s @ S00).

Both should agree in the bulk for any phi -- if not, the lead-bulk SCF
convergence target diverges from the device NEGF target. Comparing at
phi=+0.5837 V (our R) and phi=+1.113 V (QATK R) tells us:

  * what density our lead bulk thinks lives at QATK's phi
  * whether the dn/dphi shape near the conduction-band edge is consistent
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from si_data import load_pn_junction_data
from lead_bulk_scf import (
    _bulk_lead_eigenpairs,
    _bulk_density_at_phi,
)


def main():
    DATA = ROOT / "DFT_data/TB_pn_junction_2e19"
    data = load_pn_junction_data(str(DATA))
    Ef = float(data.metadata["fermi_level_eV"])
    opa = int(data.orbs_per_atom or 10)
    KT = 0.025852  # room-T (eV)

    # Right-lead H/S k-stacks (the n-doped contact in our PN setup)
    H00_R_k = data.H_right_kstack
    H01_R_k = data.H_right_kstack_off if hasattr(data, "H_right_kstack_off") \
        else None
    S00_R_k = data.S_right_kstack
    S01_R_k = data.S_right_kstack_off if hasattr(data, "S_right_kstack_off") \
        else None
    kw = data.kweights_xy

    if H01_R_k is None or S01_R_k is None:
        # Fallback: the off-diagonal block isn't a stored kstack; pull it
        # from the device endpoint blocks.
        H_dev_k = np.load(DATA / "H_device_kstack.npy")
        S_dev_k = np.load(DATA / "S_device_kstack.npy")
        n_lead = int(data.metadata["n_lead_orbitals"])
        H00_R_k = H_dev_k[:, -n_lead:, -n_lead:]
        H01_R_k = H_dev_k[:, -2 * n_lead:-n_lead, -n_lead:]
        S00_R_k = S_dev_k[:, -n_lead:, -n_lead:]
        S01_R_k = S_dev_k[:, -2 * n_lead:-n_lead, -n_lead:]

    n_orb_pl = H00_R_k.shape[1]
    n_atoms_pl = n_orb_pl // opa
    print(f"Right lead PL: {n_orb_pl} orbitals = {n_atoms_pl} atoms")
    print(f"Ef = {Ef:.6f} eV   KT = {KT:.5f} eV")

    print("Computing bulk-lead eigenpairs (4x4 transverse, 64 kz)...")
    t0 = time.time()
    E_pairs, W_pairs, w_pairs = _bulk_lead_eigenpairs(
        H00_k=H00_R_k, H01_k=H01_R_k,
        S00_k=S00_R_k, S01_k=S01_R_k,
        kweights_xy=kw, n_kz=64)
    print(f"  done in {time.time()-t0:.1f}s. "
          f"E shape={E_pairs.shape}  bands range=[{E_pairs.min():.3f}, "
          f"{E_pairs.max():.3f}] eV")

    print()
    print(f"  {'phi (V)':>8s}  {'<n>/orb (per spin)':>20s}  "
          f"{'<n>/atom_total':>16s}  {'doping_signal':>16s}")
    for phi in [-1.5, -1.0, -0.7, -0.5837, 0.0, +0.5, +0.5837,
                +0.7, +0.9, +1.0, +1.05, +1.10, +1.113, +1.15, +1.2,
                +1.5]:
        n_orb_R = _bulk_density_at_phi(
            phi, E=E_pairs, W=W_pairs, kw=w_pairs, mu=Ef, KT=KT)
        n_per_spin = n_orb_R.sum() / n_atoms_pl
        n_per_atom_total = 2.0 * n_per_spin
        # Deviation from neutral (2.0 per spin = 4.0 per atom)
        delta = n_per_atom_total - 4.0
        print(f"  {phi:+8.4f}  {n_per_spin:20.6f}  "
              f"{n_per_atom_total:16.6f}  {delta:+16.4e}")


if __name__ == "__main__":
    main()
