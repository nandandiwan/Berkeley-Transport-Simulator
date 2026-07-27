"""
Test B: try mu = Ef + 0.5*Vbi (the CORRECT centered-gauge Fermi level).

Berkeley test_B uses mu = Ef = 0.5787 in OzakiContour, but Berkeley's H_eff is
shifted up by 0.5*Vbi (centered gauge), so mu_centered should be Ef + 0.5*Vbi.

But the QATK Sigma cache was generated at qE = cE - 0.5*Vbi where cE was at
mu = Ef (the wrong centered-gauge mu). So the cache is at qE_re = Ef - 0.5*Vbi.

If we use mu = Ef + 0.5*Vbi, we need to regenerate the cache at qE = cE - 0.5*Vbi
with the new cE = Ef + 0.5*Vbi + i*v_p, i.e., qE = Ef + i*v_p (in QATK frame).

Test this by:
  Method A: mu = Ef, existing cache (matches qE = Ef - 0.5*Vbi)  -- baseline
  Method B: mu = Ef + 0.5*Vbi, fresh Sancho-Rubio sigma at the right cE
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


def main():
    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)
    phi_qatk = np.load(NEW_DIR / "phi_qatk_atom_V.npy")
    n_qatk_atom = np.load(NEW_DIR / "mulliken_qatk_per_atom.npy")
    H_dev = np.load(DATA_DIR / "H_device_kstack.npy")  # bare V-2023.12 (eV)
    S_dev = np.load(DATA_DIR / "S_device_kstack.npy")
    kw = np.load(DATA_DIR / "kweights_xy.npy").astype(float)

    Vbi = float(phi_qatk[-8:].mean() - phi_qatk[:8].mean())
    n_k = H_dev.shape[0]
    n_orb = H_dev.shape[1]
    n_atoms = n_orb // 10
    opa = 10
    n_lead = 80

    print(f"Ef={Ef:.6f}  Vbi={Vbi:.6f}  Ef+0.5*Vbi={Ef+0.5*Vbi:.6f}")

    phi_orb_qatk = np.repeat(phi_qatk, opa)
    phi_orb_cen = (phi_orb_qatk - 0.5 * Vbi).astype(np.complex128)

    # Build H_eff for centered gauge (subtract phi_centered from diag, S=I orthogonal)
    diag_idx = np.arange(n_orb)
    H_eff_k = []
    for ik in range(n_k):
        H = H_dev[ik].astype(np.complex128).copy()
        H[diag_idx, diag_idx] -= phi_orb_cen
        H_eff_k.append(H)

    # Method B: mu_centered = Ef + 0.5*Vbi (correct gauge)
    mu_cen_correct = Ef + 0.5 * Vbi
    print(f"\n--- METHOD B: mu_centered = Ef + 0.5*Vbi = {mu_cen_correct:.6f} ---")
    oc = OzakiContour(mu=mu_cen_correct, kT=KT, n_poles=64)
    cE_B, cw_B = oc.points_and_weights()
    cE_B = np.asarray(cE_B, dtype=np.complex128)
    cw_B = np.asarray(cw_B, dtype=np.complex128)
    print(f"  cE_re={float(cE_B[0].real):.6f}")

    n_orb_B = np.zeros(n_orb, dtype=np.float64)
    for ik in range(n_k):
        H = H_eff_k[ik]
        S = np.asarray(S_dev[ik], dtype=np.complex128)
        # Build Sancho-Rubio Sigma at the correct cE_B points
        # H_eff has lead-extension blocks shifted to centered gauge already.
        # So sancho_rubio_leads_from_device_blocks(H_eff) gives centered-gauge Sigma.
        sancho_k = sancho_rubio_leads_from_device_blocks(
            cE_B.real, H, S, n_lead=n_lead)
        sigma_fn = sancho_k.sigma_fn()
        sigL_cache = np.zeros((cE_B.size, n_lead, n_lead), dtype=np.complex128)
        sigR_cache = np.zeros((cE_B.size, n_lead, n_lead), dtype=np.complex128)
        for iE, E in enumerate(cE_B):
            sigL_cache[iE] = sigma_fn(complex(E), "L")
            sigR_cache[iE] = sigma_fn(complex(E), "R")

        n_k_orb = upper_arc_equilibrium_population_recursive(
            H, S,
            sigma_fn=sigma_fn,
            contour_E=cE_B, contour_weights=cw_B,
            eta=0.0, population_model="mulliken",
            SL_arc_cache=sigL_cache, SR_arc_cache=sigR_cache,
            hermitise=True,
            baseline_per_orbital=oc.baseline_per_orbital,
        )
        n_orb_B += float(kw[ik]) * n_k_orb
        if (ik + 1) % 4 == 0:
            print(f"  k {ik+1}/{n_k} done")

    n_orb_B *= 2.0
    n_atom_B = n_orb_B.reshape(n_atoms, opa).sum(axis=1)
    err_B = (n_atom_B - n_qatk_atom) * 1000.0
    print(f"\nB total: {n_atom_B.sum():.6f} (target 416.0)")
    print(f"B max|err|: {np.abs(err_B).max():.4e} me/atom, std: {err_B.std():.4e}")
    print(f"B boundary: atom 0={err_B[0]:+.4e}, atom 103={err_B[-1]:+.4e}")

    # Method C: mu_centered = Ef + 0.5*Vbi, use Berkeley sancho on H_dev (V-2023 bare)
    # to verify Sancho-Rubio works
    print(f"\n--- METHOD C: mu_centered = Ef, sancho on H_eff (centered gauge) ---")
    mu_cen_old = Ef
    oc2 = OzakiContour(mu=mu_cen_old, kT=KT, n_poles=64)
    cE_C, cw_C = oc2.points_and_weights()
    cE_C = np.asarray(cE_C, dtype=np.complex128)
    cw_C = np.asarray(cw_C, dtype=np.complex128)

    n_orb_C = np.zeros(n_orb, dtype=np.float64)
    for ik in range(n_k):
        H = H_eff_k[ik]
        S = np.asarray(S_dev[ik], dtype=np.complex128)
        sancho_k = sancho_rubio_leads_from_device_blocks(
            cE_C.real, H, S, n_lead=n_lead)
        sigma_fn = sancho_k.sigma_fn()
        sigL_cache = np.zeros((cE_C.size, n_lead, n_lead), dtype=np.complex128)
        sigR_cache = np.zeros((cE_C.size, n_lead, n_lead), dtype=np.complex128)
        for iE, E in enumerate(cE_C):
            sigL_cache[iE] = sigma_fn(complex(E), "L")
            sigR_cache[iE] = sigma_fn(complex(E), "R")

        n_k_orb = upper_arc_equilibrium_population_recursive(
            H, S, sigma_fn=sigma_fn,
            contour_E=cE_C, contour_weights=cw_C,
            eta=0.0, population_model="mulliken",
            SL_arc_cache=sigL_cache, SR_arc_cache=sigR_cache,
            hermitise=True,
            baseline_per_orbital=oc2.baseline_per_orbital,
        )
        n_orb_C += float(kw[ik]) * n_k_orb
        if (ik + 1) % 4 == 0:
            print(f"  k {ik+1}/{n_k} done")

    n_orb_C *= 2.0
    n_atom_C = n_orb_C.reshape(n_atoms, opa).sum(axis=1)
    err_C = (n_atom_C - n_qatk_atom) * 1000.0
    print(f"C total: {n_atom_C.sum():.6f}")
    print(f"C max|err|: {np.abs(err_C).max():.4e} me/atom, std: {err_C.std():.4e}")
    print(f"C boundary: atom 0={err_C[0]:+.4e}, atom 103={err_C[-1]:+.4e}")


if __name__ == "__main__":
    main()
