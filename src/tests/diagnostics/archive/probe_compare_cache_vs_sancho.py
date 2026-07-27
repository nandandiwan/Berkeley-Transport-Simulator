"""
Direct compare: QATK Ozaki Sigma cache vs Berkeley's Sancho-Rubio Sigma at the
same (k, E) points and same H_dev (centered gauge).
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
from lead_self_energy import sancho_rubio_leads_from_device_blocks
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
NEW_DIR = Path("/tmp/qatk_pn_ozaki_M64")


def main():
    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)
    phi_qatk = np.load(NEW_DIR / "phi_qatk_atom_V.npy")
    H_dev = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev = np.load(DATA_DIR / "S_device_kstack.npy")
    qsigL = np.load(NEW_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(NEW_DIR / "qatk_sigma_R.npy")
    qE = np.load(NEW_DIR / "qatk_sigma_contour_E.npy")

    Vbi = float(phi_qatk[-8:].mean() - phi_qatk[:8].mean())
    n_orb = H_dev.shape[1]
    n_lead = 80
    opa = 10

    phi_orb_qatk = np.repeat(phi_qatk, opa)
    phi_orb_cen = (phi_orb_qatk - 0.5 * Vbi).astype(np.complex128)

    # Same as Test_B: H_eff = H_OLD - phi_centered (diag)
    diag_idx = np.arange(n_orb)

    # Pick a few (k, E) to compare
    test_points = [(0, 0), (0, 16), (0, 32), (0, 63),
                   (8, 0), (8, 32), (15, 0), (15, 63)]

    print(f"Comparing QATK Sigma cache vs Berkeley Sancho-Rubio at same (k, E)")
    print(f"  qE_re = {float(qE[0].real):.6f} (= Ef - 0.5*Vbi = {Ef-0.5*Vbi:.6f})")
    print()
    print(f"  {'ik':>3s} {'iE':>3s} {'E real':>9s} {'E imag':>10s} "
          f"{'L max diff':>14s} {'L rel':>10s}  {'R max diff':>14s} {'R rel':>10s}")

    max_rel_L = 0.0
    max_rel_R = 0.0
    for (ik, iE) in test_points:
        H = H_dev[ik].astype(np.complex128).copy()
        H[diag_idx, diag_idx] -= phi_orb_cen
        S = np.asarray(S_dev[ik], dtype=np.complex128)
        # Berkeley centered gauge: Sigma at cE = qE + 0.5*Vbi (energy shifted UP)
        cE_at_iE = qE[iE] + 0.5 * Vbi
        sancho_k = sancho_rubio_leads_from_device_blocks(
            np.array([float(cE_at_iE.real)]), H, S, n_lead=n_lead)
        sigma_fn = sancho_k.sigma_fn()
        sigL_brk = sigma_fn(complex(cE_at_iE), "L")
        sigR_brk = sigma_fn(complex(cE_at_iE), "R")

        # Wait -- QATK cache is at qE in QATK gauge; we need to compare against
        # Berkeley's Sigma in centered gauge. They're related by uniform shift.
        # Equivalently, Berkeley's H_eff has phi_centered baked in, which is
        # phi_QATK - 0.5*Vbi (uniform shift down by 0.5*Vbi for lead-extension blocks).
        # When Berkeley computes Sancho-Rubio on H_eff[:80,:80] (which has phi_L_centered ≈ -0.5*Vbi
        # baked in), the resulting Sigma is in centered gauge.
        # QATK cache qsigL[ik, iE] is in QATK gauge: at energy qE = cE - 0.5*Vbi.
        # Connecting: Sigma_L_centered(cE) = Sigma_L_QATK(cE - 0.5*Vbi) = qsigL[ik, iE]
        # So at the *same* contour-cache index iE, Berkeley centered Sigma at cE = qE + 0.5*Vbi
        # = qsigL[ik, iE].
        # We're computing Berkeley Sigma at energy qE[iE] (the QATK frame), but Berkeley's
        # H_eff is centered. These should be at DIFFERENT energies for Sigma to match.
        # Actually no, since Berkeley's Sancho-Rubio uses H_eff which is already centered,
        # its Sigma at energy E_cen = qE[iE] is Sigma_L_centered(qE[iE]).
        # That equals Sigma_L_QATK(qE[iE] - 0.5*Vbi).
        # But the CACHE is qsigL[ik, iE] = Sigma_L_QATK(qE[iE]).
        # MISMATCH by 0.5*Vbi shift in argument.

        L_diff = sigL_brk - qsigL[ik, iE]
        R_diff = sigR_brk - qsigR[ik, iE]
        L_max = float(np.abs(L_diff).max())
        R_max = float(np.abs(R_diff).max())
        L_norm = float(np.abs(qsigL[ik, iE]).max())
        R_norm = float(np.abs(qsigR[ik, iE]).max())
        L_rel = L_max / max(L_norm, 1e-30)
        R_rel = R_max / max(R_norm, 1e-30)
        max_rel_L = max(max_rel_L, L_rel)
        max_rel_R = max(max_rel_R, R_rel)
        print(f"  {ik:>3d} {iE:>3d} {qE[iE].real:+.4f} {qE[iE].imag:+.4e} "
              f"{L_max:>14.4e} {L_rel:>10.4e}  {R_max:>14.4e} {R_rel:>10.4e}")

    print(f"\nGLOBAL: max rel L = {max_rel_L:.4e}, max rel R = {max_rel_R:.4e}")
    if max_rel_L < 1e-8 and max_rel_R < 1e-8:
        print("--> Berkeley Sancho-Rubio MATCHES QATK Sigma cache to ~machine precision")
    else:
        print(f"--> SIGMA MISMATCH at the {max(max_rel_L, max_rel_R):.0e} relative level")
        print(f"    Likely due to QATK's RecursionSelfEnergy using a different scheme")
        print(f"    (e.g., using lead-extension blocks of device, not pure-bulk lead H)")


if __name__ == "__main__":
    main()
