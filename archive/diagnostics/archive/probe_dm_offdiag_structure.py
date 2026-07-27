#!/usr/bin/env python3
"""Dissect the Berkeley-vs-QATK off-diagonal DM difference at k=0.

Computes Berkeley P at a single k-point and compares its diagonal and
nearest-neighbour blocks to QATK's stored DM, testing whether the residual
is a phase / transpose / conjugate / scale convention rather than physics.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

from energy_integration import OzakiContour
from negf_si import equilibrium_observables_one_k
from negf_functions import KT
from si_data import load_pn_junction_data

D = tests._paths.DATA_DIR


def cmp(name, B, Q):
    nb, nq = np.linalg.norm(B), np.linalg.norm(Q)
    d = lambda X: np.linalg.norm(B - X) / max(nq, 1e-30)
    print(f"  {name}: ||B||={nb:.3f} ||Q||={nq:.3f}")
    print(f"    B - Q       : {d(Q):.4f}")
    print(f"    B - Q^T     : {d(Q.T):.4f}")
    print(f"    B - conj(Q) : {d(np.conj(Q)):.4f}")
    print(f"    B - Q^H     : {d(np.conj(Q.T)):.4f}")
    print(f"    B - (-Q)    : {d(-Q):.4f}")
    # best scalar fit B ~ a*Q
    a = np.vdot(Q, B) / max(np.vdot(Q, Q), 1e-30)
    print(f"    best a (B~aQ): {a:.4f}  resid={np.linalg.norm(B-a*Q)/max(nq,1e-30):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ik", type=int, default=0)
    args = ap.parse_args()
    ik = args.ik

    data = load_pn_junction_data(str(D))
    H_k = np.load(D / "H_bare_kstack.npy")
    S_k = np.load(D / "S_device_kstack.npy")
    qsigL = np.load(D / "qatk_sigma_L.npy")
    qsigR = np.load(D / "qatk_sigma_R.npy")
    Pq = np.load(D / "density_matrix_kstack.npy")[ik]
    oc = OzakiContour(mu=float(data.fermi_level_eV), kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    zero = np.zeros(H_k.shape[1], np.complex128)

    print(f"  k-index {ik}  (kpt likely Gamma if ik=0)")
    print(f"  QATK P[{ik}] Hermitian? "
          f"{np.allclose(Pq, np.conj(Pq.T), atol=1e-6)}  "
          f"max|P-P^H|={np.max(np.abs(Pq-np.conj(Pq.T))):.2e}")

    n_orb, P = equilibrium_observables_one_k(
        H_k[ik], S_k[ik], zero, qsigL[ik], qsigR[ik], cE, cw,
        hermitise=True, baseline_per_orbital=oc.baseline_per_orbital)
    P2 = 2.0 * P  # spin
    print(f"  Berkeley P[{ik}] Hermitian? "
          f"{np.allclose(P2, np.conj(P2.T), atol=1e-6)}  "
          f"max|P-P^H|={np.max(np.abs(P2-np.conj(P2.T))):.2e}")

    bs = 80
    blk = lambda M, i, j: M[i*bs:(i+1)*bs, j*bs:(j+1)*bs]
    # diagonal block (R-bulk, i=11) and its NN coupling
    print("\n  == R-bulk diagonal block (11,11) ==")
    cmp("diag", blk(P2, 11, 11), blk(Pq, 11, 11))
    print("\n  == R NN block (11,12) ==")
    cmp("upper", blk(P2, 11, 12), blk(Pq, 11, 12))
    print("\n  == L NN block (0,1) ==")
    cmp("upper", blk(P2, 0, 1), blk(Pq, 0, 1))

    # Does QATK have weight BEYOND nearest neighbour that Berkeley lacks?
    nb2 = sum(np.linalg.norm(blk(Pq, i, j))
              for i in range(13) for j in range(13) if abs(i-j) >= 2)
    print(f"\n  QATK P |i-j|>=2 total block norm: {nb2:.3f}  "
          f"(Berkeley is strictly tridiagonal)")
    # per-orbital diagonal R vs L
    dq = np.real(np.diag(Pq)); db = np.real(np.diag(P2)) + 2*oc.baseline_per_orbital
    print(f"  diag(P) R-bulk: Q={dq[880:960].mean():.5f} B={db[880:960].mean():.5f}")


if __name__ == "__main__":
    main()
