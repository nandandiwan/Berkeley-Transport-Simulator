"""
Compare Berkeley's contour-integrated P(k) with QATK's saved P(k)
on a per-orbital, per-atom, per-k-point basis.

Inputs:
    DFT_data/.../H_device_kstack.npy           Berkeley's H(k)
    DFT_data/.../S_device_kstack.npy           Berkeley's S(k)  [= identity]
    DFT_data/.../density_matrix_kstack.npy     QATK's P(k) (just dumped)
    /tmp/qatk_sigma_centered_shift/run/qatk_sigma_*.npy   Cached Sigma

Outputs:
    diagnostics/probe_density_matrix_compare.npz
    diagnostics/probe_density_matrix_compare.png
    stdout: per-orbital error decomposition

Key questions:
  1. Per-orbital deviation (P_Berk - P_QATK)_diag, summed over k - is it
     concentrated in py (the +7.2 me/atom we saw)?
  2. Off-diagonal P matrix elements that Berkeley's RGF zeros out:
     do they carry a non-trivial part of the QATK P?
  3. Per-k-point breakdown: at which k-points is the error largest?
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

from energy_integration import OzakiContour
from negf_functions import KT
from negf_si import _retarded_partial_inverse_blocks
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
SHIFT_DIR = Path("/tmp/qatk_sigma_centered_shift/run")
OUT_DIR = ROOT / "tests" / "diagnostics"

ORBITAL_LABELS = ['s', 'px', 'py', 'pz',
                  'dxy', 'dyz', 'dzx', 'dx2y2', 'dz2', 's*']


def berkeley_P_block_diag(ik, H_dev_k, S_dev_k, qsigL, qsigR, cE, cw,
                           phi_orb_cen, baseline=0.5, opa=10):
    """Compute Berkeley's contour-integrated P at one k-point, returning
    the BLOCK-DIAGONAL of P at the per-PL block size (80x80) used by RGF.

    Spin-summed: P_full = 2 * (-Im[sum_p w_p G(z_p)]/pi + baseline*I)
    where I is the identity restricted to each PL block.
    """
    H = H_dev_k[ik].astype(np.complex128).copy()
    diag = np.arange(H.shape[0])
    H[diag, diag] -= phi_orb_cen
    S = np.asarray(S_dev_k[ik], dtype=np.complex128)
    n_orb = H.shape[0]
    n_lead = qsigL.shape[-1]
    n_blocks = n_orb // n_lead

    # Accumulate -Im[sum_p w_p G_diag_block] / pi  per PL block
    Gint_diag = [np.zeros((n_lead, n_lead), dtype=np.complex128)
                 for _ in range(n_blocks)]
    for ip in range(len(cE)):
        z = cE[ip]
        dz = cw[ip]
        sigL = qsigL[ik, ip]
        sigR = qsigR[ik, ip]
        diag_b, _, _ = _retarded_partial_inverse_blocks(z, H, S, sigL, sigR,
                                                        eta=0.0)
        for i, blk in enumerate(diag_b):
            Gint_diag[i] += dz * blk

    # P_block = (-Im(Gint_diag) / pi + baseline * I)  -- per spin
    # Spin-double to compare with QATK (which is total).
    P_block = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for i, gd in enumerate(Gint_diag):
        s = i * n_lead
        e = s + n_lead
        block = -1j * gd  # so block = -i Gint  -> Im(Gint) = Re(block)
        # P_per_spin = Re(block)/pi + baseline*I
        # we can keep complex form: P = (-Im(gd)/pi) + baseline * I
        Pblk = (-np.imag(gd) / np.pi) + baseline * np.eye(n_lead)
        P_block[s:e, s:e] = 2.0 * Pblk        # spin-double
    return P_block       # (n_orb, n_orb), block-diagonal only


def main():
    print("=" * 76)
    print("Berkeley contour-P vs QATK converged-P, per k-point")
    print("=" * 76)

    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)
    opa = int(data.orbs_per_atom or 10)

    H_dev_k = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev_k = np.load(DATA_DIR / "S_device_kstack.npy")
    kweights = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    n_k = H_dev_k.shape[0]
    n_orb = H_dev_k.shape[1]
    n_atoms = n_orb // opa

    qsigL = np.load(SHIFT_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(SHIFT_DIR / "qatk_sigma_R.npy")

    P_QATK_stack = np.load(DATA_DIR / "density_matrix_kstack.npy")
    print(f"  P_QATK_stack shape: {P_QATK_stack.shape}")

    phi_qatk_atom = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    Vbi = float(phi_qatk_atom[-8:].mean() - phi_qatk_atom[:8].mean())
    phi_orb_qatk = np.repeat(phi_qatk_atom, opa)
    phi_orb_cen = (phi_orb_qatk - 0.5 * Vbi).astype(np.complex128)
    print(f"  Vbi = {Vbi:+.6f} V, Ef = {Ef:+.6f} eV")

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    print(f"  Ozaki  : {len(cE)} poles, baseline = {oc.baseline_per_orbital}")

    # -----------------------------------------------------------------
    # Per-k-point Berkeley P, compare diag with QATK
    # -----------------------------------------------------------------
    diag_err_per_k = np.zeros((n_k, n_orb), dtype=float)
    diag_Berk = np.zeros((n_k, n_orb), dtype=float)
    diag_QATK = np.zeros((n_k, n_orb), dtype=float)

    for ik in range(n_k):
        print(f"  computing k={ik}...", end='', flush=True)
        P_B = berkeley_P_block_diag(ik, H_dev_k, S_dev_k,
                                     qsigL, qsigR, cE, cw,
                                     phi_orb_cen,
                                     baseline=oc.baseline_per_orbital,
                                     opa=opa)
        d_B = np.real(np.diag(P_B))
        d_Q = np.real(np.diag(P_QATK_stack[ik]))
        diag_err_per_k[ik] = d_B - d_Q
        diag_Berk[ik] = d_B
        diag_QATK[ik] = d_Q
        # Also compute the off-diagonal (block-far-off) norms of QATK P
        # that Berkeley's RGF would NOT capture: blocks beyond NN.
        n_lead = qsigL.shape[-1]
        Pq = P_QATK_stack[ik]
        far_norm = 0.0
        diag_norm = 0.0
        for i in range(n_orb // n_lead):
            for j in range(n_orb // n_lead):
                bs = i * n_lead
                be = bs + n_lead
                cs = j * n_lead
                ce = cs + n_lead
                blk = Pq[bs:be, cs:ce]
                if abs(i - j) > 1:
                    far_norm += np.linalg.norm(blk) ** 2
                else:
                    diag_norm += np.linalg.norm(blk) ** 2
        far_norm = np.sqrt(far_norm)
        diag_norm = np.sqrt(diag_norm)
        print(f" max|d_B-d_Q|={np.abs(diag_err_per_k[ik]).max():.4e}, "
              f"P_QATK far-off-block ratio={far_norm/diag_norm:.4e}")

    # -----------------------------------------------------------------
    # Sum over k weights
    # -----------------------------------------------------------------
    diag_Berk_sum = np.zeros(n_orb)
    diag_QATK_sum = np.zeros(n_orb)
    for ik in range(n_k):
        w = float(kweights[ik])
        diag_Berk_sum += w * diag_Berk[ik]
        diag_QATK_sum += w * diag_QATK[ik]

    # Reshape to (n_atoms, opa)
    nB = diag_Berk_sum.reshape(n_atoms, opa)
    nQ = diag_QATK_sum.reshape(n_atoms, opa)
    err = (nB - nQ) * 1000     # me/orb

    print(f"\n=== Summed-over-k per-orbital error (me/atom) ===")
    print(f"  {'orb':>6s} {'mean':>10s} {'std':>10s}")
    for o in range(10):
        print(f"  {ORBITAL_LABELS[o]:>6s} "
              f"{err[:,o].mean():>+10.3f} {err[:,o].std():>10.3f}")

    print(f"\n  max|delta_diag(P_Berk - P_QATK)| sum over k = "
          f"{np.abs(err).max():.4f} me")

    np.savez(OUT_DIR / "probe_density_matrix_compare.npz",
             diag_Berk_sum=nB, diag_QATK_sum=nQ,
             diag_err_per_k=diag_err_per_k.reshape(n_k, n_atoms, opa))
    print(f"\nSaved -> {OUT_DIR / 'probe_density_matrix_compare.npz'}")

    # -----------------------------------------------------------------
    # Plot per-orbital error per k
    # -----------------------------------------------------------------
    err_per_k_atom = diag_err_per_k.reshape(n_k, n_atoms, opa)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: error vs k for atom 7 (representative)
    ax = axes[0]
    for o in range(10):
        ax.plot(np.arange(n_k), err_per_k_atom[:, 7, o] * 1000,
                'o-', ms=4, label=ORBITAL_LABELS[o])
    ax.set_xlabel('k index')
    ax.set_ylabel(r'$P_{\rm Berk} - P_{\rm QATK}$ at atom 7 (me)')
    ax.set_title("Per-orbital P-error vs k-point at atom 7")
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=7, ncol=2)

    # Right: summed error by orbital, all atoms
    ax = axes[1]
    z_atom = np.load(DATA_DIR / "central_coords_angstrom.npy")[:, 2]
    for o in range(10):
        ax.plot(z_atom, err[:, o], '.-', ms=3, label=ORBITAL_LABELS[o])
    ax.set_xlabel('z (Å)')
    ax.set_ylabel(r'$P_{\rm Berk} - P_{\rm QATK}$ summed over k (me/atom)')
    ax.set_title("Per-orbital P-error vs z (summed over k)")
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=7, ncol=2)

    fig.tight_layout()
    out_png = OUT_DIR / "probe_density_matrix_compare.png"
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"Plot   -> {out_png}")


if __name__ == "__main__":
    main()
