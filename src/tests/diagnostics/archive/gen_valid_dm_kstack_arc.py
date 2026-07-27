#!/usr/bin/env python3
"""Build a PSD ``density_matrix_kstack`` from the Ozaki pole-sum arc.

Replaces the non-PSD QATK ``density_matrix_kstack.npy`` export (truncated
sparse real-space storage reconstructed to k-space).  Validates at k=0 against
``intrinsic_qatk_dm_full_k0/P_from_arc_k0.npy`` and writes
``intrinsic_qatk/density_matrix_kstack_arc.npy``.

Uses Berkeley ``OzakiContour`` weights (M=64) aligned with
``qatk_sigma_contour_E.npy`` — **not** ``qatk_contour_W_eV.npy`` (48-point
semicircle weights; wrong length for the 64-pole Σ cache).

Run from ``src/``::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/gen_valid_dm_kstack_arc.py
    PROBE_WORKERS=8 PYTHONPATH=.:negf:poisson python tests/diagnostics/gen_valid_dm_kstack_arc.py
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

from energy_integration import OzakiContour
from negf_functions import KT

ROOT = tests._paths.ROOT
QD = ROOT / "tests" / "diagnostics" / "intrinsic_qatk"
REF = ROOT / "tests" / "diagnostics" / "intrinsic_qatk_dm_full_k0" / "P_from_arc_k0.npy"
OUT = QD / "density_matrix_kstack_arc.npy"
E_F = 0.5786711605941421
OPA = 10

_ST: dict = {}


def _init(H, S, sigL, sigR, cE, cW):
    _ST.update(H=H, S=S, sigL=sigL, sigR=sigR, cE=cE, cW=cW)


def _arc_k(ik: int) -> tuple[int, np.ndarray]:
    H = _ST["H"][ik]
    S = _ST["S"][ik]
    sL = _ST["sigL"][ik]
    sR = _ST["sigR"][ik]
    cE = _ST["cE"]
    cW = _ST["cW"]
    nl = sL.shape[-1]
    n = H.shape[0]
    M = np.zeros((n, n), dtype=np.complex128)
    for ip in range(len(cE)):
        z = cE[ip]
        A = z * S - H
        A[:nl, :nl] -= sL[ip]
        A[-nl:, -nl:] -= sR[ip]
        M += cW[ip] * np.linalg.inv(A)
    arc = (M.conj().T - M) / (2.0j * np.pi)
    Sinv = np.linalg.inv(S)
    return ik, 2.0 * arc + Sinv


def _occ_stats(P: np.ndarray) -> tuple[float, float, int, int]:
    w = np.linalg.eigvalsh(0.5 * (P + P.conj().T))
    return (
        float(w.min()),
        float(w.max()),
        int((w < -1e-3).sum()),
        int((w > 2.001).sum()),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qatk-dir", type=Path, default=QD)
    ap.add_argument("--ref", type=Path, default=REF)
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("PROBE_WORKERS", "8")))
    ap.add_argument("--fermi-eV", type=float, default=E_F)
    args = ap.parse_args()

    qd = args.qatk_dir.resolve()
    H = np.load(qd / "H_device_kstack_DM.npy")
    S = np.load(qd / "S_device_kstack_DM.npy")
    cE = np.load(qd / "qatk_sigma_contour_E.npy").astype(np.complex128)
    sigL = np.load(qd / "qatk_sigma_L.npy")
    sigR = np.load(qd / "qatk_sigma_R.npy")
    n_k, n_orb, _ = H.shape
    n_lead = int(sigL.shape[-1])

    oc = OzakiContour(mu=float(args.fermi_eV), kT=KT, n_poles=cE.size)
    cE_ref, cW = oc.points_and_weights()
    pole_err = float(np.max(np.abs(cE - cE_ref)))
    if pole_err > 1e-6:
        raise SystemExit("Contour E mismatch vs OzakiContour: max|d|=%.3e" % pole_err)

    print("=" * 72)
    print("Generate PSD arc density_matrix_kstack")
    print("=" * 72)
    print("  n_k=%d  n_orb=%d  n_lead=%d  n_pole=%d" % (n_k, n_orb, n_lead, cE.size))
    print("  S=I? max|S-I|=%.3e" % float(np.abs(S[0] - np.eye(n_orb)).max()))
    print("  workers=%d" % args.workers)

    t0 = time.time()
    P_stack = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init,
        initargs=(H, S, sigL, sigR, cE, cW),
    ) as pool:
        for ik, P in pool.map(_arc_k, range(n_k)):
            P_stack[ik] = P
    print("  built in %.1fs" % (time.time() - t0))

    Pref = np.load(args.ref.resolve())
    d0 = float(np.linalg.norm(P_stack[0] - Pref))
    print("\n  validate k=0: ||P_stack[0] - P_from_arc_k0|| = %.3e" % d0)
    if d0 > 1e-6:
        print("  WARNING: k=0 mismatch exceeds 1e-6")

    print("\n  PSD check (all k):")
    all_valid = True
    for ik in range(n_k):
        mn, mx, nn, no = _occ_stats(P_stack[ik])
        if nn or no:
            all_valid = False
        if ik < 3 or ik == n_k - 1:
            print("    k=%2d: occ [%+.4f, %+.4f]  #neg=%d  #>2=%d"
                  % (ik, mn, mx, nn, no))
    print("  ALL k PSD valid:", all_valid)

    kw = np.load(qd / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()
    nmull = np.zeros(n_orb)
    for ik in range(n_k):
        nmull += float(kw[ik]) * np.real(np.diag(P_stack[ik] @ S[ik]))
    na = nmull.reshape(n_orb // OPA, OPA).sum(axis=1)
    print("  per-atom charge: min=%.5f max=%.5f mean=%.5f (expect 4.0)"
          % (na.min(), na.max(), na.mean()))

    np.save(args.output.resolve(), P_stack)
    print("\n  WROTE -> %s" % args.output.resolve())
    return 0 if all_valid and d0 < 1e-6 else 1


if __name__ == "__main__":
    raise SystemExit(main())
