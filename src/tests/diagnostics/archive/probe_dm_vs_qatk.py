#!/usr/bin/env python3
"""Element-wise compare Berkeley contour DM to QATK's stored DM.

Confirms whether H_bare + consistent QATK Sigma reproduces QATK's converged
density matrix (density_matrix_kstack.npy). Berkeley P is per-spin and
block-tridiagonal; QATK P is spin-summed and full, so we compare
2*P_berkeley to P_qatk on the diagonal and nearest-neighbour blocks.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

from bias_parallel_workers import kweighted_equilibrium_observables_pool
from energy_integration import OzakiContour
from negf_functions import KT
from si_data import load_pn_junction_data

D = tests._paths.DATA_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-workers", type=int, default=16)
    args = ap.parse_args()

    data = load_pn_junction_data(str(D))
    opa = int(data.orbs_per_atom or 10)
    H_k = np.load(D / "H_bare_kstack.npy")
    S_k = np.load(D / "S_device_kstack.npy")
    kw = np.load(D / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()
    qsigL = np.load(D / "qatk_sigma_L.npy")
    qsigR = np.load(D / "qatk_sigma_R.npy")

    oc = OzakiContour(mu=float(data.fermi_level_eV), kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    base = oc.baseline_per_orbital
    zero = np.zeros(H_k.shape[1], np.complex128)

    n_orb, P_berk = kweighted_equilibrium_observables_pool(
        H_k, S_k, kw, zero, qsigL, qsigR, cE, cw,
        baseline_per_orbital=base, n_workers=args.n_workers)
    P_berk2 = 2.0 * P_berk  # per-spin -> spin-summed

    # QATK k-weighted DM (spin-summed already)
    Pq = np.load(D / "density_matrix_kstack.npy")
    Pq_w = np.zeros((H_k.shape[1], H_k.shape[1]), np.complex128)
    for ik in range(H_k.shape[0]):
        Pq_w += kw[ik] * Pq[ik]

    # Berkeley baseline 0.5/orb folds into Mulliken, not into P. To compare
    # raw DM diagonals add the (1/2)S^{-1} arc term diag contribution per spin
    # x2: equals diag of S^{-1}. Use Mulliken-space comparison instead.
    Sw = np.zeros_like(Pq_w)
    for ik in range(H_k.shape[0]):
        Sw += kw[ik] * S_k[ik]

    # raw diagonal of DM (electrons per orbital, spin-summed) needs baseline:
    # n_orb_total = 2*(baseline + integral). Compare diag(P S) Mulliken-style.
    dq = np.real(np.diag(Pq_w))
    db = np.real(np.diag(P_berk2)) + 2.0 * base  # add arc baseline (spin-summed)

    def reg(a, name, lo, hi):
        print(f"    {name:10s} q={a[0][lo:hi].mean():+.5f} "
              f"b={a[1][lo:hi].mean():+.5f} "
              f"d(me)={1000*(a[1][lo:hi].mean()-a[0][lo:hi].mean()):+.2f}")

    print("  --- raw DM diagonal per orbital (spin-summed) ---")
    for nm, lo, hi in [("L-ext", 0, 80), ("L-bulk", 160, 240),
                       ("R-bulk", 880, 960), ("R-ext", 960, 1040)]:
        reg((dq, db), nm, lo, hi)

    # Off-diagonal NN-block agreement (Berkeley is tridiagonal): compare the
    # first super-diagonal block on L and R.
    bs = 80
    def block(M, i, j):
        return M[i*bs:(i+1)*bs, j*bs:(j+1)*bs]
    for i in (0, 11):
        bq = block(Pq_w, i, i+1)
        bb = block(P_berk2, i, i+1)
        rel = np.linalg.norm(bb-bq)/max(np.linalg.norm(bq), 1e-30)
        print(f"  NN-block ({i},{i+1}) rel diff = {rel:.4f}  "
              f"||q||={np.linalg.norm(bq):.3f} ||b||={np.linalg.norm(bb):.3f}")

    # per-atom Mulliken sanity
    n_atom = 2.0 * n_orb.reshape(-1, opa).sum(axis=1)
    nq = np.load(D / "mulliken_qatk_per_atom.npy")
    err = (n_atom - nq) * 1000
    print(f"  Mulliken R-bulk d={err[88:96].mean():+.2f} me  "
          f"L-ext d={err[:8].mean():+.2f} me")


if __name__ == "__main__":
    main()
