"""Test bulk-swap at the boundary, using fast RGF for the equilibrium DM.

H_dev is block-tridiagonal with 13 blocks of size 80. RGF computes all
diagonal blocks of G in O(N b^3) per energy = 13 * 80^3 = 6.7M ops
(vs full inversion = 1040^3 = 1.1G ops, 168x speedup).

Compares Berkeley NEGF density (orig vs bulk-swapped lead extension)
to QATK's reference.
"""
from __future__ import annotations
import sys
import json
from pathlib import Path
import time

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from energy_integration import OzakiContour

DATA = ROOT / "data" / "TB_pn_junction_2e19"
NEW = Path("/tmp/qatk_pn_ozaki_M64")
PURE = Path("/tmp/qatk_lead_principal")


N_BLOCK = 80
N_BLOCKS = 13


def _build_atom_offsets(n_atoms, n_orb):
    return np.linspace(0, n_orb, n_atoms + 1).astype(int)


def _extract_block_tridiag(M):
    """Extract the block-tridiagonal structure of M (size = N_BLOCKS*N_BLOCK).

    Returns lists of N_BLOCKS diagonal blocks and N_BLOCKS-1 super- and
    sub-diagonal blocks.
    """
    nb = N_BLOCKS
    n = N_BLOCK
    diag = [M[i*n:(i+1)*n, i*n:(i+1)*n] for i in range(nb)]
    upper = [M[i*n:(i+1)*n, (i+1)*n:(i+2)*n] for i in range(nb - 1)]
    lower = [M[(i+1)*n:(i+2)*n, i*n:(i+1)*n] for i in range(nb - 1)]
    return diag, upper, lower


def _rgf_diagonal_blocks(diag, upper, lower):
    """Standard RGF: returns G_ii (diagonal blocks of inverse).

    diag[i]   = A_ii  (the on-site after subtracting Sigma if at lead)
    upper[i]  = A_{i,i+1}
    lower[i]  = A_{i+1,i}
    """
    nb = len(diag)
    n = diag[0].shape[0]
    I = np.eye(n, dtype=complex)

    g_left = [None] * nb
    g_left[0] = np.linalg.inv(diag[0])
    for i in range(1, nb):
        sigma_l = lower[i-1] @ g_left[i-1] @ upper[i-1]
        g_left[i] = np.linalg.inv(diag[i] - sigma_l)

    G_ii = [None] * nb
    G_ii[nb - 1] = g_left[nb - 1]
    for i in range(nb - 2, -1, -1):
        G_ii[i] = (g_left[i] +
                   g_left[i] @ upper[i] @ G_ii[i+1] @ lower[i] @ g_left[i])
    return G_ii


def _mulliken_from_diag_blocks(G_diag_blocks_per_kE_pq, S_avg, atom_offsets,
                                  baseline=0.5, spin_factor=2.0):
    """Per-atom Mulliken from sum of (w_p G(z_p)) per block.

    G_diag_blocks_per_kE_pq is a list of N_BLOCKS arrays, each (n,n) complex,
    representing sum_{k,E} kw[k] * w[E] * G_block[k,E].
    """
    n_blocks = len(G_diag_blocks_per_kE_pq)
    n = G_diag_blocks_per_kE_pq[0].shape[0]
    n_at = len(atom_offsets) - 1
    occ = np.zeros(n_at)
    for ib in range(n_blocks):
        Gint = G_diag_blocks_per_kE_pq[ib]
        S_b = S_avg[ib*n:(ib+1)*n, ib*n:(ib+1)*n]
        # Mulliken: n_o = baseline - 1/(2 pi) Im[(GS + SG)_oo]
        GS = Gint @ S_b
        SG = S_b @ Gint
        extras = -1.0/(2.0*np.pi) * np.imag(GS + SG)
        diag_o = np.diag(extras)
        # atoms in this block
        for a in range(n_at):
            i, j = atom_offsets[a], atom_offsets[a + 1]
            if ib*n <= i and j <= (ib+1)*n:
                occ[a] = spin_factor * (
                    (j - i) * baseline +
                    float(np.sum(diag_o[i - ib*n: j - ib*n])))
    return occ


def main():
    H_dev = np.load(DATA / "H_device_kstack.npy")
    S_dev = np.load(DATA / "S_device_kstack.npy")
    H_L_pure = np.load(PURE / "H_lead_L_kstack.npy")
    H_R_pure = np.load(PURE / "H_lead_R_kstack.npy")
    qsigL = np.load(NEW / "qatk_sigma_L.npy")
    qsigR = np.load(NEW / "qatk_sigma_R.npy")
    qE = np.load(NEW / "qatk_sigma_contour_E.npy")
    qatk_DM = np.load(NEW / "density_matrix_kstack.npy")
    kw = np.load(NEW / "kweights_xy.npy")

    meta = json.loads((NEW / "contour_metadata.json").read_text())
    Ef = meta["Ef_eV"]
    M = meta["M"]
    baseline = meta["baseline_per_orbital"]

    n_at = 104
    n_k = H_dev.shape[0]
    n_orb = H_dev.shape[1]
    atom_offsets = _build_atom_offsets(n_at, n_orb)
    S_avg = (S_dev * kw[:, None, None]).sum(axis=0)

    kT = 0.0258520
    contour = OzakiContour(mu=Ef, kT=kT, n_poles=int(M))
    _, w_p = contour.points_and_weights()

    print(f"Setup: n_k={n_k}, n_E={qE.shape[0]}, "
          f"n_orb={n_orb}, n_blocks={N_BLOCKS}*{N_BLOCK}", flush=True)

    # Accumulate Gint per block for orig and swap
    Gint_orig = [np.zeros((N_BLOCK, N_BLOCK), dtype=complex) for _ in range(N_BLOCKS)]
    Gint_swap = [np.zeros((N_BLOCK, N_BLOCK), dtype=complex) for _ in range(N_BLOCKS)]

    t0 = time.time()
    for ik in range(n_k):
        H_o = H_dev[ik]
        S_o = S_dev[ik]
        H_s = H_dev[ik].copy()
        H_s[:N_BLOCK, :N_BLOCK] = H_L_pure[ik]
        H_s[-N_BLOCK:, -N_BLOCK:] = H_R_pure[ik]
        for iE in range(qE.shape[0]):
            z = qE[iE]
            w = w_p[iE]
            zSmH_o = z * S_o - H_o
            zSmH_s = z * S_o - H_s
            zSmH_o[:N_BLOCK, :N_BLOCK] -= qsigL[ik, iE]
            zSmH_o[-N_BLOCK:, -N_BLOCK:] -= qsigR[ik, iE]
            zSmH_s[:N_BLOCK, :N_BLOCK] -= qsigL[ik, iE]
            zSmH_s[-N_BLOCK:, -N_BLOCK:] -= qsigR[ik, iE]
            d_o, u_o, l_o = _extract_block_tridiag(zSmH_o)
            d_s, u_s, l_s = _extract_block_tridiag(zSmH_s)
            G_o = _rgf_diagonal_blocks(d_o, u_o, l_o)
            G_s = _rgf_diagonal_blocks(d_s, u_s, l_s)
            for ib in range(N_BLOCKS):
                Gint_orig[ib] += kw[ik] * w * G_o[ib]
                Gint_swap[ib] += kw[ik] * w * G_s[ib]
        print(f"  ik={ik+1}/{n_k}, elapsed={time.time()-t0:.1f}s", flush=True)

    occ_orig = _mulliken_from_diag_blocks(
        Gint_orig, S_avg, atom_offsets, baseline)
    occ_swap = _mulliken_from_diag_blocks(
        Gint_swap, S_avg, atom_offsets, baseline)

    DM_qatk = (qatk_DM * kw[:, None, None]).sum(axis=0)
    occ_qatk = np.zeros(n_at)
    for a in range(n_at):
        i, j = atom_offsets[a], atom_offsets[a + 1]
        occ_qatk[a] = float(np.real(np.trace(DM_qatk[i:j, i:j] @ S_avg[i:j, i:j])))

    err_orig = (occ_orig - occ_qatk) * 1e3
    err_swap = (occ_swap - occ_qatk) * 1e3
    print()
    print(f"max |err| Berkeley orig: {np.max(np.abs(err_orig)):.4f} me/atom")
    print(f"max |err| Berkeley swap: {np.max(np.abs(err_swap)):.4f} me/atom")
    print()
    print("atom | err orig (me) | err swap (me)")
    for a in [0, 1, 2, 3, 4, 5, 6, 7, 50, 51, 52, 95, 96, 97, 98, 99, 100, 101, 102, 103]:
        print(f"  {a:3d} |     {err_orig[a]:+8.3f} |     {err_swap[a]:+8.3f}")

    out_dir = ROOT / "tests" / "diagnostics" / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "bulk_swap_results.npz",
             occ_orig=occ_orig, occ_swap=occ_swap, occ_qatk=occ_qatk,
             err_orig=err_orig, err_swap=err_swap)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z_atoms = np.arange(n_at)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(z_atoms, err_orig, '-o', label=f'Berkeley orig (max={np.max(np.abs(err_orig)):.3f} me)')
    ax.plot(z_atoms, err_swap, '-s', label=f'Berkeley bulk-swap (max={np.max(np.abs(err_swap)):.3f} me)')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel("atom index")
    ax.set_ylabel("density residual (me/atom)")
    ax.legend()
    ax.set_title("Berkeley vs QATK Mulliken: lead-extension bulk-swap test")
    out = out_dir / "berkeley_vs_qatk_bulk_swap.png"
    plt.savefig(out, dpi=120, bbox_inches='tight')
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
