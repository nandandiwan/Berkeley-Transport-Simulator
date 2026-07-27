"""
Test B with Berkeley's sancho_rubio_leads_from_device_blocks computing Sigma
from the consistent W-2024.09 H_DM (after fixing Hartree->eV).

Since H_DM has phi_QATK_gauge baked in, the lead-extension blocks (atoms 0-7
and 96-103) of H_DM have phi_QATK_gauge ≈ 0 (left bulk) and ≈ Vbi (right bulk).
So sancho_rubio_leads_from_device_blocks(H_DM_eV) should give Sigma in QATK gauge
naturally.

Use mu = Ef = 0.5787 (QATK gauge Fermi level).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from energy_integration import OzakiContour
from negf_functions import KT
from negf_si import upper_arc_equilibrium_population_recursive
from lead_self_energy import sancho_rubio_leads_from_device_blocks
from si_data import load_pn_junction_data


DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
NEW_DIR = Path("/tmp/qatk_pn_ozaki_M64")
HARTREE_TO_EV = 27.211386245988


def main():
    print("=" * 78)
    print("Test B: Berkeley NEGF in QATK gauge with sancho_rubio_leads_from_device")
    print("=" * 78)

    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)

    phi_qatk = np.load(NEW_DIR / "phi_qatk_atom_V.npy")
    n_qatk_atom = np.load(NEW_DIR / "mulliken_qatk_per_atom.npy")
    H_DM_hartree = np.load(NEW_DIR / "H_device_kstack_DM.npy")
    S_DM = np.load(NEW_DIR / "S_device_kstack_DM.npy")
    kw = np.load(NEW_DIR / "kweights_xy.npy").astype(float)

    Vbi = float(phi_qatk[-8:].mean() - phi_qatk[:8].mean())
    n_k = H_DM_hartree.shape[0]
    n_orb = H_DM_hartree.shape[1]
    n_atoms = n_orb // 10
    opa = 10
    n_lead_atoms = 8
    n_lead = n_lead_atoms * opa

    print(f"  Ef         : {Ef:+.6f} eV  Vbi = {Vbi:+.6f} V")

    # Convert Hartree -> eV
    H_DM_eV = H_DM_hartree * HARTREE_TO_EV

    # Sanity: H_DM_eV[atom 0,s] should be ~ -2.019 (close to bare T - 0)
    # H_DM_eV[atom 50,s] should be ~ -2.019 - 0.487 (bare - phi_DM[50])
    print(f"  H_DM_eV[atom 0,s]   = {H_DM_eV[0,0,0].real:+.4f} (expected near "
          f"T_s - phi[0] = {-2.019} - {phi_qatk[0]:+.4f})")
    print(f"  H_DM_eV[atom 50,s]  = {H_DM_eV[0,500,500].real:+.4f} (expected near "
          f"T_s - phi[50] = {-2.019} - {phi_qatk[50]:+.4f})")

    # Berkeley contour at QATK Fermi level
    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    cE = np.asarray(cE, dtype=np.complex128)
    cw = np.asarray(cw, dtype=np.complex128)
    print(f"  Berkeley contour cE_re = {float(cE[0].real):+.6f}  (= Ef)")

    n_orb_R = np.zeros(n_orb, dtype=np.float64)
    print()
    for ik in range(n_k):
        H = H_DM_eV[ik].astype(np.complex128)
        S = S_DM[ik].astype(np.complex128)

        # Berkeley's helper: builds Sancho-Rubio leads from device's first/last blocks
        sancho_k = sancho_rubio_leads_from_device_blocks(
            cE.real, H, S, n_lead=n_lead)
        sigma_fn = sancho_k.sigma_fn()

        # Build cache at our complex contour points
        sigL_cache = np.zeros((cE.size, n_lead, n_lead), dtype=np.complex128)
        sigR_cache = np.zeros((cE.size, n_lead, n_lead), dtype=np.complex128)
        for iE, E in enumerate(cE):
            sigL_cache[iE] = sigma_fn(complex(E), "L")
            sigR_cache[iE] = sigma_fn(complex(E), "R")

        n_k_orb = upper_arc_equilibrium_population_recursive(
            H, S,
            sigma_fn=sigma_fn,
            contour_E=cE, contour_weights=cw,
            eta=0.0, population_model="mulliken",
            SL_arc_cache=sigL_cache, SR_arc_cache=sigR_cache,
            hermitise=True,
            baseline_per_orbital=oc.baseline_per_orbital,
        )
        n_orb_R += float(kw[ik]) * n_k_orb
        if (ik + 1) % 4 == 0:
            print(f"  k {ik+1}/{n_k} done")

    n_orb_R *= 2.0
    n_orb_R_pa = n_orb_R.reshape(n_atoms, opa)
    n_atom_R = n_orb_R_pa.sum(axis=1)
    err_R = (n_atom_R - n_qatk_atom) * 1000.0
    print(f"\nBerkeley (Sancho QATK gauge) total : {n_atom_R.sum():.6f} e")
    print(f"QATK total                         : {n_qatk_atom.sum():.6f} e")
    print(f"per-atom : max|.| = {np.abs(err_R).max():.4e} me/atom,"
          f" std = {err_R.std():.4e}")

    print(f"\n  Boundary atoms:")
    for i in [0, 1, 2, 3, 50, 51, 52, 53, 100, 101, 102, 103]:
        print(f"  {i:3d} | phi={phi_qatk[i]:+.4f} | err={err_R[i]:+.4e} me")

    np.savez(NEW_DIR / "test_b_sancho_consistent.npz",
             phi_qatk=phi_qatk,
             n_qatk_atom=n_qatk_atom,
             n_berkeley=n_atom_R,
             err=err_R, Vbi=Vbi, Ef=Ef)
    print(f"\nSaved -> {NEW_DIR / 'test_b_sancho_consistent.npz'}")


if __name__ == "__main__":
    main()
