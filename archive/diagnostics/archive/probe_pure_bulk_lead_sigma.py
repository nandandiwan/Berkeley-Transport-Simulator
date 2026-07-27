"""Compare Berkeley Sancho-Rubio with PURE BULK lead H to QATK's cached Sigma.

Three variants tested:
  (1) cached H_left_kstack (lead-as-extracted-from-device, NOT translation
      invariant - cell 0 != cell 1)
  (2) pure-bulk lead H from /tmp/qatk_lead_principal (translation invariant
      by Fourier extraction)
  (3) compare to QATK direct (single energy point, run earlier)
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
PURE_DIR = Path("/tmp/qatk_lead_principal")


def main():
    H_L_cached = np.load(DATA_DIR / "H_left_kstack.npy")
    H_L_pure = np.load(PURE_DIR / "H_lead_L_kstack.npy")
    V_L_pure = np.load(PURE_DIR / "V_lead_L_kstack.npy")
    qsigL = np.load(NEW_DIR / "qatk_sigma_L.npy")
    qE = np.load(NEW_DIR / "qatk_sigma_contour_E.npy")

    print("=" * 78)
    print("Pure-bulk-lead vs cached-lead Sancho-Rubio")
    print("=" * 78)

    # Compare the H matrices first
    ik = 0
    print(f"\nFor k = 0 ({np.load(DATA_DIR/'kpoints_xy.npy')[0]}):")
    a_cached = H_L_cached[ik, :80, :80]
    a_pure = H_L_pure[ik]
    diff = np.linalg.norm(a_cached - a_pure)
    diag_diff = np.max(np.abs(np.diag(a_cached) - np.diag(a_pure)))
    print(f"  ||H_cached[cell0] - H_pure|| = {diff:.4e}")
    print(f"  max diag diff: {diag_diff:.4e}")

    # Try a few contour points
    iE_test = [0, 1, 5, 10, 31, 63]
    print(f"\nSancho-Rubio Sigma_L vs QATK cache, ik=0:")
    for use_pure in [False, True]:
        if use_pure:
            label = "pure bulk"
            alpha = H_L_pure[ik]
            beta_full = V_L_pure[ik]
            # Pure-bulk-lead V_L is the principal-cell-to-next-cell coupling.
            # For Sancho-Rubio we want the inter-cell coupling matrix that
            # connects cell N to cell N+1: this is V_L[40:80, 0:40] (only
            # nonzero block). But Berkeley's sancho_rubio expects the FULL
            # 80x80 matrix where V_slice[i,j] is the coupling between orbital
            # i of cell N and orbital j of cell N+1.
            beta = beta_full
        else:
            label = "cached H_L cell 0"
            alpha = H_L_cached[ik, :80, :80]
            beta = H_L_cached[ik, :80, 80:160]

        print(f"\n  --- {label} ---")
        for iE in iE_test:
            z = qE[iE]
            g_surf = sancho_rubio(z, alpha, beta, max_iter=2000, tol=1e-15)
            sigma_be = beta.conj().T @ g_surf @ beta
            err = np.max(np.abs(sigma_be - qsigL[ik, iE]))
            qatk_max = np.max(np.abs(qsigL[ik, iE]))
            rel = err / (qatk_max + 1e-20)
            print(f"    iE={iE:3d} z.imag={z.imag:8.4f}: "
                  f"err={err:.4e}, rel={rel:.4e}, "
                  f"|Berkeley|={np.max(np.abs(sigma_be)):.3e}, "
                  f"|QATK|={qatk_max:.3e}")


if __name__ == "__main__":
    main()
