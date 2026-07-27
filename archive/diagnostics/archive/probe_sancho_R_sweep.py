#!/usr/bin/env python3
"""Find what neutralises the R lead at H_bare (consistent gauge).

Sweeps the right-lead Sancho potential and Ozaki pole count, with the
left lead pinned at phi=0 and H = H_bare (the gauge-consistent device).
Reports per-region dn vs QATK Mulliken.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

ROOT = tests._paths.ROOT

from concurrent.futures import ProcessPoolExecutor

from bias_parallel_workers import (
    _init_sigma_contour_worker,
    kweighted_equilibrium_observables_pool,
    sigma_contour_row_worker,
)
from energy_integration import OzakiContour
from negf_functions import KT
from parallel_pool import clamp_workers
from si_data import lead_principal_layer_blocks_kresolved, load_pn_junction_data

D = tests._paths.DATA_DIR


def _build_berkeley_sigma_cache_contour(blocks, phi_bulk_V, contour_E,
                                        *, n_workers=1):
    """Sancho-Rubio Sigma arc for one lead at lead-bulk potential phi (H -= phi*S)."""
    H00_k, H01_raw, H10_raw, S00_k, S01_raw, S10_raw = blocks
    H01_k = np.asarray(H10_raw, np.complex128)
    H10_k = np.asarray(H01_raw, np.complex128)
    S01_k = np.asarray(S10_raw, np.complex128)
    S10_k = np.asarray(S01_raw, np.complex128)
    H00_k = np.asarray(H00_k, np.complex128)
    S00_k = np.asarray(S00_k, np.complex128)
    n_k, n_lead, _ = H00_k.shape
    n_p = int(np.asarray(contour_E).size)
    sigma_arc = np.zeros((n_k, n_p, n_lead, n_lead), np.complex128)
    phi = float(phi_bulk_V)
    H00p = H00_k - phi * S00_k
    H01p = H01_k - phi * S01_k
    H10p = H10_k - phi * S10_k
    init_args = (H00p, H01p, H10p, S00_k, S01_k, S10_k, np.asarray(contour_E))
    nw = clamp_workers(n_workers, n_k)
    with ProcessPoolExecutor(max_workers=nw,
                             initializer=_init_sigma_contour_worker,
                             initargs=init_args) as pool:
        for ik, row in pool.map(sigma_contour_row_worker, range(n_k),
                                chunksize=1):
            sigma_arc[ik] = row
    return sigma_arc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-workers", type=int, default=16)
    ap.add_argument("--poles", default="64", help="comma list of M values")
    ap.add_argument("--phiR", default="1.0628,1.1108,1.1140",
                    help="comma list of right-lead potentials (V)")
    ap.add_argument("--mu", default="", help="comma list of mu (eV); "
                    "default = data Ef. Sweeps mu at fixed phiR[0].")
    args = ap.parse_args()

    data = load_pn_junction_data(str(D))
    opa = int(data.orbs_per_atom or 10)
    H_k = np.load(D / "H_bare_kstack.npy")
    S_k = np.load(D / "S_device_kstack.npy")
    kw = np.load(D / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()
    n_ref = np.load(D / "mulliken_qatk_per_atom.npy")
    blocks, _kw = lead_principal_layer_blocks_kresolved(data)
    zero_shift = np.zeros(H_k.shape[1], np.complex128)

    poles = [int(x) for x in args.poles.split(",")]
    phiRs = [float(x) for x in args.phiR.split(",")]
    Ef = float(data.fermi_level_eV)
    print(f"  Ef={Ef:.4f}  ref Rext={n_ref[-8:].mean():.5f} "
          f"Lext={n_ref[:8].mean():.5f}")

    if args.mu:
        mus = [float(x) for x in args.mu.split(",")]
        M = poles[0]
        phiR = phiRs[0]
        for mu in mus:
            oc = OzakiContour(mu=mu, kT=KT, n_poles=M)
            cE, cw = oc.points_and_weights()
            base = oc.baseline_per_orbital
            sigL = _build_berkeley_sigma_cache_contour(
                blocks["L"], 0.0, cE, n_workers=args.n_workers)
            sigR = _build_berkeley_sigma_cache_contour(
                blocks["R"], phiR, cE, n_workers=args.n_workers)
            n_orb, _ = kweighted_equilibrium_observables_pool(
                H_k, S_k, kw, zero_shift, sigL, sigR, cE, cw,
                baseline_per_orbital=base, n_workers=args.n_workers)
            n_atom = 2.0 * n_orb.reshape(-1, opa).sum(axis=1)
            err = (n_atom - n_ref) * 1000.0
            print(f"  mu={mu:.4f} (dEf={1000*(mu-Ef):+.1f}mV) | "
                  f"maxall={np.max(np.abs(err)):7.2f} "
                  f"Lext={np.max(np.abs(err[:8])):5.2f}"
                  f"({err[:8].mean():+5.2f}) "
                  f"Lbulk={err[16:24].mean():+6.2f} "
                  f"Rbulk={err[88:96].mean():+6.2f} "
                  f"Rext={err[-8:].mean():+6.2f}")
        return

    for M in poles:
        oc = OzakiContour(mu=float(data.fermi_level_eV), kT=KT, n_poles=M)
        cE, cw = oc.points_and_weights()
        base = oc.baseline_per_orbital
        t0 = time.perf_counter()
        sigL = _build_berkeley_sigma_cache_contour(
            blocks["L"], 0.0, cE, n_workers=args.n_workers)
        print(f"\n  M={M}: built Sancho_L@0 ({time.perf_counter()-t0:.1f}s)")
        for phiR in phiRs:
            tb = time.perf_counter()
            sigR = _build_berkeley_sigma_cache_contour(
                blocks["R"], phiR, cE, n_workers=args.n_workers)
            n_orb, _ = kweighted_equilibrium_observables_pool(
                H_k, S_k, kw, zero_shift, sigL, sigR, cE, cw,
                baseline_per_orbital=base, n_workers=args.n_workers)
            n_atom = 2.0 * n_orb.reshape(-1, opa).sum(axis=1)
            err = (n_atom - n_ref) * 1000.0
            print(f"    phiR={phiR:.4f} | maxall={np.max(np.abs(err)):7.2f} "
                  f"Lext={np.max(np.abs(err[:8])):5.2f} "
                  f"Rbulk_mean={err[88:96].mean():+6.2f} "
                  f"Rext={np.max(np.abs(err[-8:])):6.2f}"
                  f"({err[-8:].mean():+6.2f}) [{time.perf_counter()-tb:.0f}s]")


if __name__ == "__main__":
    main()
