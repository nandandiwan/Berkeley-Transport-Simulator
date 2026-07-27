"""
Diagnose block-tridiagonal structure of H_dev_k and S_dev_k for the
Si PN-junction TB Hamiltonian.

Berkeley's recursive Green's function (rgf, _retarded_partial_inverse_blocks)
assumes a block-tridiagonal H, S in blocks of size = sigma block size = 80
(= 8 atoms x 10 orbs/atom = 1 PL).  In particular:
    - it KEEPS H[i,i+1], S[i,i+1] as the "upper" coupling block;
    - it ZEROS H[i,j] and S[i,j] for |i-j| >= 2 (no NNN block coupling).

If the underlying TB has non-zero blocks at |i-j| >= 2 (e.g. orbital
overlaps extending beyond one PL), the RGF result will be wrong.

This diagnostic prints the Frobenius norm of every block of H_dev_k[0]
and S_dev_k[0] (k=0 representative k-point) at block sizes:

    bs = 10  (one atom)
    bs = 20  (two atoms)
    bs = 80  (one principal layer = matches Sigma size)

A clean block-tridiagonal H/S has zero off-band blocks. The block size
that gives a clean tridiagonal is the correct RGF block size.

Outputs:
    diagnostics/probe_block_sparsity_atomic.png   (bs=10 heatmap)
    diagnostics/probe_block_sparsity_pl.png       (bs=80 heatmap)
    stdout numerical summary
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR = ROOT / "tests" / "diagnostics"


def block_norms(M, bs):
    """Return (n_blocks, n_blocks) array of Frobenius norms of M's blocks."""
    n = M.shape[0]
    nb = n // bs
    out = np.zeros((nb, nb), dtype=float)
    for i in range(nb):
        for j in range(nb):
            out[i, j] = np.linalg.norm(M[i * bs:(i + 1) * bs,
                                          j * bs:(j + 1) * bs])
    return out


def offband_breakdown(N, label):
    """Print sums of |block|_F by band index (|i-j|=0,1,2,...)."""
    nb = N.shape[0]
    bands = []
    for d in range(nb):
        diag = np.array([N[i, i + d] for i in range(nb - d)])
        bands.append((d, diag.max(), diag.mean(), diag.sum()))
    print(f"\n  {label}: per-off-band statistics (bs={N.shape[0]} blocks)")
    print(f"    {'d':>3s} {'max':>12s} {'mean':>12s} {'sum':>12s}")
    for d, mx, mn, sm in bands[:8]:
        print(f"    {d:>3d} {mx:>12.4e} {mn:>12.4e} {sm:>12.4e}")
    if len(bands) > 8:
        print(f"    ... (showing first 8 of {nb} bands)")
    return bands


def main():
    print("=" * 76)
    print("Block sparsity of H_dev_k, S_dev_k along the transport axis")
    print("=" * 76)

    Hk = np.load(DATA_DIR / "H_device_kstack.npy")
    Sk = np.load(DATA_DIR / "S_device_kstack.npy")
    print(f"  H_dev_k shape: {Hk.shape}")
    print(f"  S_dev_k shape: {Sk.shape}")

    H = Hk[0]
    S = Sk[0]
    n_orb = H.shape[0]
    n_atoms = n_orb // 10
    print(f"  n_orb={n_orb}, n_atoms={n_atoms}, opa=10")

    # -----------------------------------------------------------------
    # 1) Block size = 10 (per atom). Probe |i-j| >= 2 magnitudes.
    # -----------------------------------------------------------------
    print(f"\n  -- bs=10 (one atom): are H, S block-tridiagonal at atomic level?")
    HN10 = block_norms(np.abs(H), 10)
    SN10 = block_norms(np.abs(S), 10)
    print(f"  H_dev_k[0] off-band stats:")
    offband_breakdown(HN10, "|H| atomic-block")
    print(f"  S_dev_k[0] off-band stats:")
    offband_breakdown(SN10, "|S| atomic-block")

    # -----------------------------------------------------------------
    # 2) Block size = 80 (one PL). This is what RGF actually uses.
    # -----------------------------------------------------------------
    print(f"\n  -- bs=80 (one PL = sigma block size): RGF actual blocks")
    HN80 = block_norms(np.abs(H), 80)
    SN80 = block_norms(np.abs(S), 80)
    print(f"  H_dev_k[0] off-band stats:")
    offband_breakdown(HN80, "|H| PL-block")
    print(f"  S_dev_k[0] off-band stats:")
    offband_breakdown(SN80, "|S| PL-block")

    # -----------------------------------------------------------------
    # 3) Spatial heatmaps
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    ax = axes[0, 0]
    im = ax.imshow(np.log10(HN10 + 1e-16), cmap='viridis',
                   vmin=-6, vmax=np.log10(HN10.max() + 1e-16))
    ax.set_title("|H_dev_k[0]| atomic-block (bs=10), log10")
    ax.set_xlabel("atom block (j)")
    ax.set_ylabel("atom block (i)")
    plt.colorbar(im, ax=ax)

    ax = axes[0, 1]
    im = ax.imshow(np.log10(SN10 + 1e-16), cmap='viridis',
                   vmin=-6, vmax=np.log10(SN10.max() + 1e-16))
    ax.set_title("|S_dev_k[0]| atomic-block (bs=10), log10")
    ax.set_xlabel("atom block (j)")
    ax.set_ylabel("atom block (i)")
    plt.colorbar(im, ax=ax)

    ax = axes[1, 0]
    im = ax.imshow(np.log10(HN80 + 1e-16), cmap='viridis',
                   vmin=-6, vmax=np.log10(HN80.max() + 1e-16))
    ax.set_title("|H_dev_k[0]| PL-block (bs=80, RGF), log10")
    ax.set_xlabel("PL block (j)")
    ax.set_ylabel("PL block (i)")
    plt.colorbar(im, ax=ax)

    ax = axes[1, 1]
    im = ax.imshow(np.log10(SN80 + 1e-16), cmap='viridis',
                   vmin=-6, vmax=np.log10(SN80.max() + 1e-16))
    ax.set_title("|S_dev_k[0]| PL-block (bs=80, RGF), log10")
    ax.set_xlabel("PL block (j)")
    ax.set_ylabel("PL block (i)")
    plt.colorbar(im, ax=ax)

    fig.tight_layout()
    out_png = OUT_DIR / "probe_block_sparsity.png"
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"\n  Heatmap -> {out_png}")

    # -----------------------------------------------------------------
    # 4) Quantitative test: ratio of (sum off-tridiag) / (sum tridiag)
    # -----------------------------------------------------------------
    print(f"\n  -- truncation ratio (off-tridiag / tridiag) ---------------")
    for label, N in (("|H| bs=10", HN10), ("|S| bs=10", SN10),
                     ("|H| bs=80", HN80), ("|S| bs=80", SN80)):
        nb = N.shape[0]
        tri = sum(N[i, j] for i in range(nb) for j in range(nb)
                  if abs(i - j) <= 1)
        off = sum(N[i, j] for i in range(nb) for j in range(nb)
                  if abs(i - j) > 1)
        ratio = off / max(tri, 1e-30)
        print(f"    {label:>14s}: tri={tri:.4e}  off_tri={off:.4e}  "
              f"ratio={ratio:.3e}")


if __name__ == "__main__":
    main()
