#!/usr/bin/env python3
"""Parallel Mulliken convention test: G-integral vs P@S on Ozaki H_DM.

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_mulliken_convention_parallel.py --n-workers 32
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

from bias_parallel_workers import kweighted_equilibrium_observables_pool
from energy_integration import OzakiContour
from negf_functions import KT
from negf_si import equilibrium_observables_one_k, mulliken_from_density_matrix

OZAKI_DIR = tests._paths.ROOT / "data" / "TB_pn_junction_2e19_ozakiM64"
HART = 27.211386245988


def err_stats(phi: np.ndarray, n_atom: np.ndarray, n_ref: np.ndarray) -> dict:
    e = (n_atom - n_ref) * 1000.0
    A = np.vstack([phi, np.ones_like(phi)]).T
    coef, *_ = np.linalg.lstsq(A, e, rcond=None)
    return {
        "max": float(np.max(np.abs(e))),
        "L0": float(e[0]),
        "R103": float(e[-1]),
        "cphi": float(np.corrcoef(phi, e)[0, 1]),
        "resid_rms": float(np.std(e - (coef[0] * phi + coef[1]))),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=OZAKI_DIR)
    ap.add_argument("--n-workers", type=int, default=32)
    args = ap.parse_args()
    D = args.data_dir

    meta = json.loads((D / "metadata.json").read_text())
    Ef = float(meta["fermi_level_eV"])
    opa = int(meta.get("orbs_per_atom", 10))

    H = np.load(D / "H_device_kstack_DM.npy") * HART
    S = np.load(D / "S_device_kstack_DM.npy")
    kw = np.load(D / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()
    phi = np.load(D / "phi_qatk_atom_V.npy")
    Vbi = float(phi[-8:].mean() - phi[:8].mean())
    n_ref = np.load(D / "mulliken_qatk_per_atom.npy")
    qsigL = np.load(D / "qatk_sigma_L.npy")
    qsigR = np.load(D / "qatk_sigma_R.npy")
    shift = -0.5 * Vbi * np.ones(H.shape[1], np.complex128)

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=int(meta.get("ozaki_poles", 64)))
    cE, cw = oc.points_and_weights()
    base = oc.baseline_per_orbital

    print("=" * 76)
    print(f"Mulliken convention test (parallel, {args.n_workers} workers)")
    print("=" * 76)

    t0 = time.perf_counter()
    n_orb, P_kw = kweighted_equilibrium_observables_pool(
        H, S, kw, shift, qsigL, qsigR, cE, cw,
        baseline_per_orbital=base, n_workers=args.n_workers)
    dt = time.perf_counter() - t0
    print(f"  parallel NEGF pass: {dt:.1f} s")

    n_from_G = 2.0 * n_orb.reshape(-1, opa).sum(axis=1)
    sG = err_stats(phi, n_from_G, n_ref)
    print(f"  G-integral (herm=T): max={sG['max']:.3f}  L0={sG['L0']:+.3f}  "
          f"R103={sG['R103']:+.3f}  corr_phi={sG['cphi']:+.3f}  "
          f"resid_rms={sG['resid_rms']:.3f}")

    # P@S Mulliken from k-weighted DM (spin-summed + baseline on diagonal)
    P_full = 2.0 * P_kw + 2.0 * base * np.eye(H.shape[1])
    n_from_P = mulliken_from_density_matrix(P_full, S[0], orbs_per_atom=opa)
    sP = err_stats(phi, n_from_P, n_ref)
    print(f"  P@S + baseline:      max={sP['max']:.3f}  L0={sP['L0']:+.3f}  "
          f"R103={sP['R103']:+.3f}  corr_phi={sP['cphi']:+.3f}  "
          f"resid_rms={sP['resid_rms']:.3f}")

    # k=0 only: hermitise=False for comparison (serial, fast)
    H0 = H[0].copy()
    H0[np.arange(H0.shape[0]), np.arange(H0.shape[0])] -= shift
    for herm in (True, False):
        n_orb0, P0 = equilibrium_observables_one_k(
            H0, S[0], np.zeros(H0.shape[0], np.complex128),
            qsigL[0], qsigR[0], cE, cw,
            hermitise=herm, baseline_per_orbital=base)
        n0 = 2.0 * n_orb0.reshape(-1, opa).sum(axis=1)
        s0 = err_stats(phi, n0, n_ref)
        print(f"  k=0 G herm={herm}:        max={s0['max']:.3f}  L0={s0['L0']:+.3f}  "
              f"R103={s0['R103']:+.3f}  corr_phi={s0['cphi']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
