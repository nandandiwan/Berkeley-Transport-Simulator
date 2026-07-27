#!/usr/bin/env python3
"""Fast gauge screen: which H-shift / Sigma pairing neutralises the R lead?

Single-k (or few-k) Ozaki pass at QATK Sigma, sweeping the H diagonal shift
to localise the right-lead over-filling. ~6 s/variant per k-point.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

from bias_parallel_workers import kweighted_equilibrium_observables_pool
from energy_integration import OzakiContour
from negf_functions import KT
from si_data import load_pn_junction_data

D = tests._paths.DATA_DIR


def n_atom_for_shift(H_k, S_k, kw, shift_orb, qsigL, qsigR, cE, cw, baseline,
                     opa, nw):
    n_orb, _ = kweighted_equilibrium_observables_pool(
        H_k, S_k, kw, shift_orb, qsigL, qsigR, cE, cw,
        baseline_per_orbital=baseline, n_workers=nw)
    return 2.0 * n_orb.reshape(-1, opa).sum(axis=1)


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
    n_k = H_k.shape[0]

    phi_q = np.load(D / "phi_qatk_atom_V.npy")
    n_ref = np.load(D / "mulliken_qatk_per_atom.npy")
    qsigL = np.load(D / "qatk_sigma_L.npy")
    qsigR = np.load(D / "qatk_sigma_R.npy")

    oc = OzakiContour(mu=float(data.fermi_level_eV), kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    base = oc.baseline_per_orbital

    arch = np.load(
        "archive/device_sims/plots/bias_sweep/Vbias_p0p0000V/berkeley/"
        "scf_final_bias_adaptiveBC_Vbias_p0p0000V_20260616_184858.npz")
    phi_conv = arch["phi_atom_V"]
    BC_L = float(arch["BC_L_V"])

    phi_q_orb = np.repeat(phi_q, opa).astype(np.complex128)
    good_delta = np.repeat(phi_conv - phi_q - BC_L, opa).astype(np.complex128)

    variants = {
        "A: H_bare (delta=0)": np.zeros(H_k.shape[1], np.complex128),
        "B: H += phi_q  (shift=-phi_q)": -phi_q_orb,
        "C: H -= phi_q  (shift=+phi_q)": phi_q_orb,
        "D: good-run delta": good_delta,
    }

    print(f"  n_k={n_k}   Ef={data.fermi_level_eV:.4f}  workers={args.n_workers}")
    print(f"  ref R ext mean = {n_ref[-8:].mean():.5f}  "
          f"L ext mean = {n_ref[:8].mean():.5f}")
    for name, shift in variants.items():
        t0 = time.perf_counter()
        n_atom = n_atom_for_shift(H_k, S_k, kw, shift, qsigL, qsigR, cE, cw,
                                  base, opa, args.n_workers)
        err = (n_atom - n_ref) * 1000.0
        dt = time.perf_counter() - t0
        print(f"  {name:32s} | maxall={np.max(np.abs(err)):7.2f}  "
              f"Lext={np.max(np.abs(err[:8])):6.2f}({err[:8].mean():+6.2f})  "
              f"Rext={np.max(np.abs(err[-8:])):6.2f}({err[-8:].mean():+6.2f})  "
              f"Rbulk_mean={err[88:96].mean():+6.2f}  [{dt:.1f}s]")


if __name__ == "__main__":
    main()
