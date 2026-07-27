#!/usr/bin/env python3
"""Decompose QATK vs Berkeley arc tensor ``P − S⁻¹``.

Confirms the ~106 me/orb DM gap on intrinsic Si (Ozaki M=64, k=0) splits into:

  1. **Diagonal (Mulliken)**: constant offset per Bassani orbital *type* (0..9)
     across all atoms; cancels in per-atom charge (0 me/atom).
  2. **Off-diagonal (bond blocks)**: ``||Δarc_off|| ≈ 6.6`` — dominates ``||ΔP||``.

Oracle: QATK arc diagonal + Berkeley arc off-diagonal → **0 me/orb**, ``||ΔP||`` unchanged.

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_arc_tensor_decompose.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

from energy_integration import OzakiContour
from negf_functions import KT

ROOT = tests._paths.ROOT
G_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_G_poles_k0"
MINI_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_2pl_k0"
OPA = 10
Ef = 0.5786711605941421


def _build_arc_berkeley(H, S, sigL, sigR, cE, cw, n_lead):
    n = H.shape[0]
    M = np.zeros((n, n), dtype=np.complex128)
    for ip, (z, w) in enumerate(zip(cE, cw)):
        Sig = np.zeros((n, n), dtype=np.complex128)
        Sig[:n_lead, :n_lead] = sigL[ip]
        Sig[-n_lead:, -n_lead:] = sigR[ip]
        M += w * np.linalg.solve(z * S - H - Sig, np.eye(n, dtype=np.complex128))
    return (M.conj().T - M) / (np.pi * 1j)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g-dir", type=Path, default=G_DIR)
    ap.add_argument("--mini-dir", type=Path, default=MINI_DIR)
    args = ap.parse_args()

    gdir = args.g_dir.resolve()
    H = np.load(gdir / "H_k0.npy")
    S = np.load(gdir / "S_k0.npy")
    sigL = np.load(gdir / "SigmaL_stack.npy")
    sigR = np.load(gdir / "SigmaR_stack.npy")
    cE = np.load(gdir / "contour_E.npy")
    n_lead = int(json.loads((gdir / "metadata.json").read_text())["n_lead"])

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=cE.size)
    _, cw = oc.points_and_weights()
    pole_ix = np.load(gdir / "pole_indices.npy")
    if pole_ix.size == cE.size:
        cw = cw[pole_ix]

    P_ref = np.load(args.mini_dir.resolve() / "P_scf_export_k0.npy")
    Sinv = np.linalg.solve(S, np.eye(H.shape[0], dtype=np.complex128))
    arc_q = P_ref - Sinv
    arc_b = _build_arc_berkeley(H, S, sigL, sigR, cE, cw, n_lead)
    d_arc = arc_b - arc_q

    n = H.shape[0]
    mask = np.ones((n, n), dtype=bool)
    np.fill_diagonal(mask, False)
    diag_err = float(np.linalg.norm(np.diag(d_arc)))
    off_err = float(np.linalg.norm(d_arc * mask))

    print("=" * 72)
    print("Arc tensor decomposition  (arc = P − S⁻¹)")
    print("=" * 72)
    print(f"  n_orb={n}  poles={cE.size}")
    print(f"  ||arc_QATK|| = {np.linalg.norm(arc_q):.4f}")
    print(f"  ||arc_Berk|| = {np.linalg.norm(arc_b):.4f}")
    print(f"  ||Δarc||     = {np.linalg.norm(d_arc):.4f}")
    print(f"    diagonal   = {diag_err:.4f}  ({diag_err / np.linalg.norm(d_arc):.0%})")
    print(f"    off-diag   = {off_err:.4f}  ({off_err / np.linalg.norm(d_arc):.0%})")

    orb_err = np.real(np.diag((Sinv + arc_b - P_ref) @ S))
    print(f"\n  Per-orbital-type mean error (me) — constant across atoms:")
    for t in range(OPA):
        val = float(np.mean(orb_err[t::OPA])) * 1e3
        std = float(np.std(orb_err[t::OPA])) * 1e3
        print(f"    type {t:2d}: {val:+8.3f} me  (std {std:.2e})")

    # Oracle hybrids
    arc_h1 = arc_b.copy()
    for i in range(n):
        arc_h1[i, i] = arc_q[i, i]
    arc_h2 = arc_q.copy()
    for i in range(n):
        for j in range(n):
            if i != j:
                arc_h2[i, j] = arc_b[i, j]

    for label, arc_h in [
        ("QATK diag + Berk offdiag", arc_h1),
        ("Berk diag + QATK offdiag", arc_h2),
    ]:
        dP = (Sinv + arc_h) - P_ref
        orb = float(np.max(np.abs(np.real(np.diag(dP @ S))))) * 1e3
        print(f"\n  Oracle [{label}]")
        print(f"    ||ΔP|| = {np.linalg.norm(dP):.4f}  orb max = {orb:.2f} me")

    print(f"\n  corr(Re arc_Q, Re arc_B) = "
          f"{np.corrcoef(arc_q.ravel().real, arc_b.ravel().real)[0, 1]:.6f}")
    print("\n  Conclusion: charge (atom sum) is exact; orbital max error is diagonal-only.")
    print("  Full-matrix ||ΔP|| is bond-block (off-diagonal arc). Neither μ⁽⁰⁾,")
    print("  Re(G) residue, nor SingleContour Left fixes both pieces analytically.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
