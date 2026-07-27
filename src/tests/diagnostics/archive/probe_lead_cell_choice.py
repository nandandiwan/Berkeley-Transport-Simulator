"""Probe which lead-cell QATK uses as 'bulk' for Sancho-Rubio.

H_left is a 2-cell slice (160x160). Cell 0 (atoms 0-7) and cell 1 (atoms 8-15)
have on-site diagonals that differ by ~3 mV due to QATK's residual Hartree
relaxation tail from the central region. The 'true bulk' is a translationally-
invariant lead, but neither cell is exactly bulk.

For Sancho-Rubio, the convention matters. We test:
    (i)  alpha = cell 0  (interface side, what we currently use implicitly)
    (ii) alpha = cell 1  (slightly more bulk)
    (iii) alpha = (cell0+cell1)/2  (average)

For each, we compute Sigma at the FIRST (lowest-Im) Pade Ozaki contour point
and compare to QATK's cached Sigma at the SAME point.

The convention that matches QATK is the one we should use.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from negf_functions import sancho_rubio


DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
NEW_DIR = Path("/tmp/qatk_pn_ozaki_M64")


def main():
    print("=" * 78)
    print("Lead-cell convention probe: which 80x80 block does QATK use?")
    print("=" * 78)

    H_L = np.load(DATA_DIR / "H_left_kstack.npy")
    H_R = np.load(DATA_DIR / "H_right_kstack.npy")
    qsigL = np.load(NEW_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(NEW_DIR / "qatk_sigma_R.npy")
    qE = np.load(NEW_DIR / "qatk_sigma_contour_E.npy")

    n_lead_full = H_L.shape[-1]  # 160
    n_lead = n_lead_full // 2  # 80
    n_k = H_L.shape[0]
    print(f"  H_left: {H_L.shape}, lead cell size = {n_lead}")
    print(f"  qsigL : {qsigL.shape}, qE: {qE.shape}")
    print(f"  qE first 3 (gauge-shifted): {qE[:3]}")

    # Test at the first 4 contour points (lowest Im — most demanding)
    iE_test = [0, 1, 5, 31, 63]

    for ik in [0, 8, 15]:
        print(f"\n  --- k = {ik} ---")
        H_L_k = H_L[ik]
        a0 = H_L_k[:n_lead, :n_lead]
        a1 = H_L_k[n_lead:, n_lead:]
        beta = H_L_k[:n_lead, n_lead:]
        # Sanity: check translation
        diff = np.linalg.norm(a0 - a1)
        diag_diff = np.max(np.abs(np.diag(a0) - np.diag(a1)))
        print(f"  ||a0 - a1|| = {diff:.4e}, max diag diff = {diag_diff:.4e}")

        for label, alpha in [("cell 0 (interface)", a0),
                              ("cell 1 (further from interface)", a1),
                              ("avg(cell0, cell1)", 0.5 * (a0 + a1))]:
            # Berkeley sancho_rubio expects H_slice and V_slice such that
            # the lead is H_slice on the diagonal and V_slice on the
            # super-diagonal (i.e., V_slice = H[i, i+1]).
            # For the LEFT lead extending to the LEFT, the surface Green's
            # function is computed for layers ..., -2, -1 leading INTO the
            # device. The "first layer" inside the device is cell 0.
            # Sigma_L = beta^dag @ g_surface @ beta, where g_surface is the
            # surface GF of the semi-infinite lead.
            errs = []
            for iE in iE_test:
                z = qE[iE]
                # compute surface GF: g = sancho_rubio(z, alpha, beta)
                # Sigma_L = beta^dag @ g_surface @ beta
                g_surface = sancho_rubio(z, alpha, beta, max_iter=400, tol=1e-13)
                sigma = beta.conj().T @ g_surface @ beta
                err = np.max(np.abs(sigma - qsigL[ik, iE]))
                errs.append(err)
            print(f"  Berkeley Sigma_L vs QATK cache, alpha = {label}:")
            for j, iE in enumerate(iE_test):
                print(f"    contour point {iE:3d} (z={qE[iE]}): "
                      f"max|.| = {errs[j]:.4e}")


if __name__ == "__main__":
    main()
