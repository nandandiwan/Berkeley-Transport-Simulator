"""
Test B with Sancho-Rubio Sigma computed at the CORRECT energies (not from
cache that was at qE = cE - 0.5*Vbi).

The current QATK Sigma cache was generated at qE = cE - 0.5*Vbi, but for the
centered gauge with H_centered = H_QATK + 0.5*Vbi*I and mu = Ef, the correct
Sigma evaluation is Sigma_L_lead_frame(cE + 0.5*Vbi) for the LEFT lead.
This script computes Sigma freshly via Sancho-Rubio at the correct cE values.

QATK gauge approach (simpler):
  - Use H_DM_eV (already QATK gauge, with phi_QATK_gauge baked in via H = T - V0*phi*S)
  - mu = Ef (QATK gauge Fermi level)
  - Sigma_L_QATK(cE) = lead self-energy with H_L = T_lead (QATK gauge phi_L = 0)
  - Sigma_R_QATK(cE) = lead self-energy with H_R = T_lead - Vbi (QATK gauge phi_R = Vbi)

Build Sigma using Sancho-Rubio from the bulk lead Hamiltonian, applying the
appropriate uniform shift for left/right.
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
from lead_self_energy import surface_greens_function_sancho_rubio
from si_data import load_pn_junction_data


DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
NEW_DIR = Path("/tmp/qatk_pn_ozaki_M64")
HARTREE_TO_EV = 27.211386245988


def compute_sigma_left(E_complex, H00, H01, V_dev_to_lead):
    """Sigma_L for a half-infinite lead extending in -z, attached to first
    block of device. Lead bulk H = H00 (=T_lead in QATK gauge for left).

    Lead extends in -z, so the principal-cell repeats are H00 with H01 = H_{cell n+1, n}
    coupling cell n+1 (further negative z) to cell n. The lead surface is the
    cell adjacent to the device (positive-most z cell of the lead).

    For Sancho-Rubio decimation we feed H00 and H01 = "into the lead bulk" =
    coupling from device-adjacent cell to next cell deeper in the lead.

    surface_greens_function_sancho_rubio(E, H00, H01) returns g_s.
    Sigma = V_dev_to_lead^dag @ g_s @ V_dev_to_lead = H_dl @ g_s @ H_ld
    where H_dl is the device-to-lead block and H_ld is its conjugate transpose.
    """
    g_s = surface_greens_function_sancho_rubio(E_complex, H00, H01)
    Sigma = V_dev_to_lead.conj().T @ g_s @ V_dev_to_lead
    return Sigma


def main():
    print("=" * 78)
    print("Test B with FRESH Sancho-Rubio Sigma at correct energies (QATK gauge)")
    print("=" * 78)

    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)

    phi_qatk = np.load(NEW_DIR / "phi_qatk_atom_V.npy")
    n_qatk_atom = np.load(NEW_DIR / "mulliken_qatk_per_atom.npy")
    H_DM_hartree = np.load(NEW_DIR / "H_device_kstack_DM.npy")
    S_DM = np.load(NEW_DIR / "S_device_kstack_DM.npy")
    H_left_kstack = np.load(DATA_DIR / "H_left_kstack.npy")
    S_left_kstack = np.load(DATA_DIR / "S_left_kstack.npy")
    kw = np.load(NEW_DIR / "kweights_xy.npy").astype(float)

    Vbi = float(phi_qatk[-8:].mean() - phi_qatk[:8].mean())
    n_k = H_DM_hartree.shape[0]
    n_orb = H_DM_hartree.shape[1]
    n_atoms = n_orb // 10
    opa = 10
    n_lead_atoms = 8  # principal cell = 8 atoms = 80 orbitals
    n_lead = n_lead_atoms * opa

    print(f"  Ef         : {Ef:+.6f} eV")
    print(f"  Vbi        : {Vbi:+.6f} V")
    print(f"  H_left_kstack shape: {H_left_kstack.shape}  (16 atoms = 2 PCs)")

    # H_DM is in HARTREE -> convert to eV
    H_DM_eV = H_DM_hartree * HARTREE_TO_EV

    # H_left is also in some units -- check units
    print(f"  H_left[0,0,10] = {H_left_kstack[0,0,10]}  -- compare to "
          f"H_DM_eV[0,0,10] = {H_DM_eV[0,0,10]} (should be similar magnitudes)")

    # USE QATK GAUGE: contour at mu = Ef, no centered transform
    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    cE = np.asarray(cE, dtype=np.complex128)
    cw = np.asarray(cw, dtype=np.complex128)
    print(f"  Berkeley contour at mu=Ef: cE_re = {float(cE[0].real):+.6f}")

    # ------------------------------------------------------------------
    # For each k, build Sigma_L and Sigma_R at the contour energies cE.
    # Use bulk lead Hamiltonian from H_left_kstack[k] (16x16 atoms = 2 PCs):
    #   H_L_QATK_gauge = H_left[:80,:80] (no phi shift, lead in QATK has phi_L=0)
    #   H_R_QATK_gauge = H_left[:80,:80] - Vbi*I (right lead has phi_R = Vbi,
    #                                              uniform diag shift down by Vbi)
    # H01 = H_left[:80, 80:160] (or similar)
    # ------------------------------------------------------------------
    n_orb_R = np.zeros(n_orb, dtype=np.float64)
    for ik in range(n_k):
        H_left = H_left_kstack[ik]  # (160, 160)
        S_left_b = S_left_kstack[ik] if S_left_kstack.ndim == 3 else None
        # H_left has 2 principal cells (16 atoms). PC0 is [:80,:80], PC1 is [80:160,80:160]
        H00 = H_left[:n_lead, :n_lead].astype(np.complex128)
        H01 = H_left[:n_lead, n_lead:2*n_lead].astype(np.complex128)
        # left lead extends in -z, but Sancho-Rubio: H00 is principal cell, H01 is
        # coupling toward bulk-side. For LEFT lead, H01 toward -z.
        # In our convention H_left has cells laid out with PC0 at z=0..z_pc and PC1 at
        # next z. So H01 = H_left[:n_lead, n_lead:2*n_lead] is PC0->PC1 (toward bulk).

        # Device boundary blocks (V_dev_to_lead)
        # In H_DM_eV, the first 8 atoms (block 0) are the device's lead-extension cell.
        # The coupling between block 0 (device) and the LEFT LEAD's PC0 is given by
        # the off-block coupling. For Berkeley NEGF, Sigma_L is applied to block 0 of H_dev.
        # The standard convention: Sigma_L = H_d_to_L @ g_s_L @ H_L_to_d
        # where H_d_to_L is the coupling FROM device PC0 to left lead PC0.
        # Since the left lead bulk has the same PC structure as device's block 0,
        # H_d_to_L = H01_forward in the lead = H01.

        # In Berkeley's convention, sigma_L is applied additively to the (z*S - H) at block 0.
        # The standard lead self-energy formula: 
        #   Sigma_L(E) = (E*S01 - H01)^dag @ g_s @ (E*S01 - H01)  — with non-orthogonal S
        # For S=I, S01 = 0, so Sigma_L = -H10 @ g_s @ -H01 = H10 @ g_s @ H01
        # But wait -- the sancho_rubio function takes alpha = E*S01 - H01.
        # For S01=0: alpha = -H01.
        # Then surface GF g_s is computed from H00, H01.
        # Sigma_L = alpha^dag @ g_s @ alpha = H10 @ g_s @ H01

        # HMM: Actually for left lead extending in -z, coupling from device PC0 to lead PC_{-1}
        # is via H01_in_lead (the inter-cell coupling). Same magnitude.

        # Compute g_s for left lead (decimation toward bulk = -z)
        # surface_greens_function_sancho_rubio(E, H00, H01)
        # Returns g_s for half-infinite lead extending in direction of H01.

        # For LEFT lead in QATK gauge: H_L = T_lead (no shift), phi_L = 0
        H00_L = H00.copy()
        H01_L = H01.copy()
        # For RIGHT lead in QATK gauge: H_R = T_lead - Vbi*I (uniform shift)
        H00_R = H00 - Vbi * np.eye(n_lead, dtype=np.complex128)
        H01_R = H01.copy()

        # Compute Sigma at each cE point
        for iE, E in enumerate(cE):
            g_s_L = surface_greens_function_sancho_rubio(
                complex(E), H00_L, H01_L, max_iter=400, tol=1e-13)
            sigma_L = H01_L.conj().T @ g_s_L @ H01_L

            g_s_R = surface_greens_function_sancho_rubio(
                complex(E), H00_R, H01_R, max_iter=400, tol=1e-13)
            sigma_R = H01_R.conj().T @ g_s_R @ H01_R

            # Now run RGF for this k, this E
            from negf_si import _retarded_partial_inverse_blocks
            from negf_si import _mulliken_population_from_block_integral

            H = H_DM_eV[ik].astype(np.complex128)
            S = S_DM[ik].astype(np.complex128)
            diag, upper, lower = _retarded_partial_inverse_blocks(
                E, H, S, sigma_L, sigma_R, eta=0.0)
            for i, blk in enumerate(diag):
                if iE == 0 and ik == 0:
                    pass
                # Accumulate
            # Accumulate via the contour weights
            n_pts = (cw[iE] * np.array([np.diag(b) for b in diag])).flatten()  
            # This is awkward... let me just integrate manually
            
            # Construct full Gint at this k point only at this E
            # Easier: use upper_arc_equilibrium_population_recursive with arrays that
            # have just one point. But that's expensive too.
            pass

        # Actually do it the clean way: build full Sigma_L/R cache for this k
        sigL_cache = np.zeros((cE.size, n_lead, n_lead), dtype=np.complex128)
        sigR_cache = np.zeros((cE.size, n_lead, n_lead), dtype=np.complex128)
        for iE, E in enumerate(cE):
            g_s_L = surface_greens_function_sancho_rubio(
                complex(E), H00_L, H01_L, max_iter=400, tol=1e-13)
            sigL_cache[iE] = H01_L.conj().T @ g_s_L @ H01_L
            g_s_R = surface_greens_function_sancho_rubio(
                complex(E), H00_R, H01_R, max_iter=400, tol=1e-13)
            sigR_cache[iE] = H01_R.conj().T @ g_s_R @ H01_R

        H = H_DM_eV[ik].astype(np.complex128)
        S = S_DM[ik].astype(np.complex128)

        n_k_orb = upper_arc_equilibrium_population_recursive(
            H, S,
            sigma_fn=lambda *a, **kw_: (
                _ for _ in ()).throw(RuntimeError("cache only")),
            contour_E=cE, contour_weights=cw,
            eta=0.0, population_model="mulliken",
            SL_arc_cache=sigL_cache, SR_arc_cache=sigR_cache,
            hermitise=True,
            baseline_per_orbital=oc.baseline_per_orbital,
        )
        n_orb_R += float(kw[ik]) * n_k_orb
        if (ik + 1) % 4 == 0:
            print(f"  k {ik+1}/{n_k} done")
    
    n_orb_R *= 2.0  # spin doubling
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

    np.savez(NEW_DIR / "test_b_sancho_qatk.npz",
             phi_qatk=phi_qatk,
             n_qatk_atom=n_qatk_atom,
             n_berkeley=n_atom_R,
             err=err_R, Vbi=Vbi, Ef=Ef)
    print(f"\nSaved -> {NEW_DIR / 'test_b_sancho_qatk.npz'}")


if __name__ == "__main__":
    main()
