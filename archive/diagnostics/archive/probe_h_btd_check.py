"""Check if H, S are truly block-tridiagonal with PL block size 80.

If H_kstack has non-zero entries between PL i and PL i+2 (i.e., 2 PLs apart),
then RGF (which assumes only nearest-PL coupling) gives a different G(z_p)
from a full dense inverse.  This explains the 2.5 e discrepancy between
Berkeley v1 (RGF) and the full-inverse probe.

Also: directly compare Berkeley's `_retarded_partial_inverse_blocks`
(block-tridiagonal RGF) and a full dense inverse on one (k, E) pair to
quantify the difference.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
NEW_DIR = Path("/tmp/qatk_pn_ozaki_M64")

from negf_si import _retarded_partial_inverse_blocks


def main():
    H_dev = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev = np.load(DATA_DIR / "S_device_kstack.npy")
    qsigL = np.load(NEW_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(NEW_DIR / "qatk_sigma_R.npy")
    qE = np.load(NEW_DIR / "qatk_sigma_contour_E.npy")

    PL = 80
    n_orb = H_dev.shape[1]
    n_PL = n_orb // PL

    # Check for non-zero H, S elements beyond nearest-neighbor PLs
    print(f"Checking block-tridiagonal structure (PL={PL}, n_PL={n_PL}):")
    H0 = np.asarray(H_dev[0])
    S0 = np.asarray(S_dev[0])
    max_H_off = []
    max_S_off = []
    for d in range(0, n_PL):
        max_H_d = 0.0
        max_S_d = 0.0
        for i in range(n_PL - d):
            j = i + d
            H_block = H0[i*PL:(i+1)*PL, j*PL:(j+1)*PL]
            S_block = S0[i*PL:(i+1)*PL, j*PL:(j+1)*PL]
            mh = float(np.abs(H_block).max())
            ms = float(np.abs(S_block).max())
            max_H_d = max(max_H_d, mh)
            max_S_d = max(max_S_d, ms)
        max_H_off.append(max_H_d)
        max_S_off.append(max_S_d)
        print(f"  PL distance {d:2d}: max|H[i,i+{d}]|={max_H_d:.4e}, "
              f"max|S[i,i+{d}]|={max_S_d:.4e}")

    # Pick a representative contour energy: the lowest Im (closest to real axis)
    iE = int(np.argmin(qE.imag))
    z = complex(qE[iE])
    print(f"\nUsing contour point iE={iE}, z={z}, eta={z.imag:.4e} eV")

    # Run RGF
    Gd, Gu, Gl = _retarded_partial_inverse_blocks(z, H0, S0,
                                                    qsigL[0, iE],
                                                    qsigR[0, iE],
                                                    eta=0.0)

    # Run full inverse
    Sigma_full = np.zeros((n_orb, n_orb), dtype=np.complex128)
    Sigma_full[:PL, :PL] = qsigL[0, iE]
    Sigma_full[-PL:, -PL:] = qsigR[0, iE]
    A = z * S0.astype(np.complex128) - H0.astype(np.complex128) - Sigma_full
    G_full = np.linalg.solve(A, np.eye(n_orb, dtype=np.complex128))

    # Compare G_diag, G_upper, G_lower
    print(f"\nCompare RGF blocks vs full inverse:")
    print(f"  block (i, i)   : max|RGF_diag - full_diag|")
    for i in range(n_PL):
        s = i*PL; e = s+PL
        d = float(np.abs(Gd[i] - G_full[s:e, s:e]).max())
        rel = d / float(np.abs(G_full[s:e, s:e]).max() + 1e-30)
        print(f"    PL {i:2d}/{n_PL}: abs={d:.3e}, rel={rel:.3e}")

    print(f"  block (i, i+1) : max|RGF_upper - full_upper|")
    for i in range(n_PL - 1):
        s = i*PL; e = s+PL
        sn = e; en = e + PL
        d = float(np.abs(Gu[i] - G_full[s:e, sn:en]).max())
        rel = d / float(np.abs(G_full[s:e, sn:en]).max() + 1e-30)
        print(f"    PL {i:2d}->{i+1}: abs={d:.3e}, rel={rel:.3e}")

    # Far-PL elements of full G (which RGF doesn't compute):
    print(f"\n  G_full[i, i+2] far blocks (RGF assumes these are unused):")
    for i in range(n_PL - 2):
        s = i*PL; e = s+PL
        sn = (i+2)*PL; en = sn + PL
        block = G_full[s:e, sn:en]
        block_norm = float(np.abs(block).max())
        print(f"    PL {i:2d}->{i+2}: max|G[i,i+2]|={block_norm:.3e}")


if __name__ == "__main__":
    main()
