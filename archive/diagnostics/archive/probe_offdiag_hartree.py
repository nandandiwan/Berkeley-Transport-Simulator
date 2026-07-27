#!/usr/bin/env python3
"""Test the missing off-diagonal Hartree hypothesis on the R lead.

H_bare carries the Hartree on the DIAGONAL only (R on-site lowered by Vbi)
but the off-diagonal blocks are unshifted, while the lead Sigma is built with
the overlap-weighted shift H01 - phi*S01. This probe adds the off-diagonal
part of -0.5*(Phi S + S Phi) to H_bare (keeping the already-correct diagonal)
and checks whether the R-bulk neutralises.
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
    n_ref = np.load(D / "mulliken_qatk_per_atom.npy")
    phi_q = np.load(D / "phi_qatk_atom_V.npy")
    phi_orb = np.repeat(phi_q, opa).astype(np.complex128)

    oc = OzakiContour(mu=float(data.fermi_level_eV), kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    base = oc.baseline_per_orbital
    qsigL = np.load(D / "qatk_sigma_L.npy")
    qsigR = np.load(D / "qatk_sigma_R.npy")
    zero = np.zeros(H_k.shape[1], np.complex128)

    n_k = H_k.shape[0]
    # Build off-diagonal Hartree correction per k:
    #   corr = -0.5 (Phi S + S Phi), then zero its diagonal (already in H_bare)
    Phi = np.diag(phi_orb)
    H_off = np.empty_like(H_k)
    for ik in range(n_k):
        S = S_k[ik]
        corr = -0.5 * (Phi @ S + S @ Phi)
        di = np.arange(corr.shape[0])
        corr[di, di] = 0.0  # keep H_bare's diagonal Hartree intact
        H_off[ik] = H_k[ik] + corr

    def run(Hin, label):
        t0 = time.perf_counter()
        n_orb, _ = kweighted_equilibrium_observables_pool(
            Hin, S_k, kw, zero, qsigL, qsigR, cE, cw,
            baseline_per_orbital=base, n_workers=args.n_workers)
        n_atom = 2.0 * n_orb.reshape(-1, opa).sum(axis=1)
        err = (n_atom - n_ref) * 1000.0
        print(f"  {label:28s} | maxall={np.max(np.abs(err)):7.2f} "
              f"Lext={np.max(np.abs(err[:8])):5.2f}({err[:8].mean():+5.2f}) "
              f"Rbulk={err[88:96].mean():+6.2f} "
              f"Rext={err[-8:].mean():+6.2f}  [{time.perf_counter()-t0:.0f}s]")

    print(f"  Ef={data.fermi_level_eV:.4f}  ref Rext={n_ref[-8:].mean():.5f}")
    run(H_k, "H_bare (diag Hartree only)")
    run(H_off, "H_bare + offdiag -phi*S")


if __name__ == "__main__":
    main()
