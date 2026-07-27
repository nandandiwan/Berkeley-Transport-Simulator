"""Inspect QATK's Sigma at high Im(z): does it ~ 0?  If so, the
high-z poles in our M=128/256 Ozaki contour become decoupled
from the lead, leaving only the (i z S - H)^{-1} ≈ S^{-1}/z
high-frequency response, which (with R_p × z_p^2 amplification)
might be where the residue grows.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np

CACHES = {
    64:  Path("/tmp/qatk_sigma_centered_shift/run"),
    128: Path("/tmp/sigma_M128/run"),
    256: Path("/tmp/sigma_M256/run"),
}


def main():
    for M, cache in CACHES.items():
        sL = np.load(cache / "qatk_sigma_L.npy")
        cE = np.load(cache / "qatk_sigma_contour_E.npy")
        # |Sigma| at lowest, mid, and highest contour points (across kpts)
        idx_lo, idx_md, idx_hi = 0, sL.shape[1] // 2, sL.shape[1] - 1
        for label, idx in [("lowest", idx_lo), ("mid", idx_md), ("highest", idx_hi)]:
            f = sL[:, idx]                  # (n_k, n_lead, n_lead)
            print(f"  M={M:>3}  {label:>7}  z={cE[idx]:+.3e}  |sigL|_F mean = "
                  f"{np.mean(np.linalg.norm(f, ord='fro', axis=(1, 2))):.3e}, "
                  f"max = {np.max(np.linalg.norm(f, ord='fro', axis=(1, 2))):.3e}, "
                  f"max|elem|={np.max(np.abs(f)):.3e}")
        print()


if __name__ == "__main__":
    main()
