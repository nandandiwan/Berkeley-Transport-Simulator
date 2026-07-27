#!/usr/bin/env python3
"""Fast parallel frozen NEGF on the SELF-CONSISTENT M64 Ozaki dataset.

Tests whether the +35 me R excess is a DATA_DIR cross-run inconsistency
(H_bare, Sigma, DM from different QATK exports) by running the fully
self-consistent /tmp/qatk_pn_ozaki_M64 set (one M64 SCF: H_DM, phi, Sigma,
DM, Mulliken all consistent at Vbi=1.044) through the same pool path.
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
T = Path("/tmp/qatk_pn_ozaki_M64")
HART = 27.211386245988


def regions(err):
    return (f"maxall={np.max(np.abs(err)):7.2f} "
            f"Lext={np.max(np.abs(err[:8])):5.2f}({err[:8].mean():+5.2f}) "
            f"Rbulk={err[88:96].mean():+6.2f} "
            f"Rext={np.max(np.abs(err[-8:])):6.2f}({err[-8:].mean():+6.2f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-workers", type=int, default=16)
    args = ap.parse_args()
    data = load_pn_junction_data(str(D))
    Ef = float(data.fermi_level_eV)
    opa = 10

    H_dm = np.load(T / "H_device_kstack_DM.npy") * HART
    S_dm = np.load(T / "S_device_kstack_DM.npy")
    kw = np.load(T / "kweights_xy.npy").astype(float); kw /= kw.sum()
    phi = np.load(T / "phi_qatk_atom_V.npy")
    Vbi = float(phi[-8:].mean() - phi[:8].mean())
    n_ref = np.load(T / "mulliken_qatk_per_atom.npy")
    qsigL = np.load(T / "qatk_sigma_L.npy")
    qsigR = np.load(T / "qatk_sigma_R.npy")
    qE = np.load(T / "qatk_sigma_contour_E.npy")

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    base = oc.baseline_per_orbital
    # /tmp Sigma is centered gauge: qE = cE - 0.5*Vbi
    print(f"  Ef={Ef:.4f}  Vbi(tmp)={Vbi:.4f}  ref Rext={n_ref[-8:].mean():.5f}")
    print(f"  contour match (cE-0.5Vbi vs qE): "
          f"{np.max(np.abs((cE - 0.5*Vbi) - qE)):.2e}")

    # centered gauge: H_eff = H_DM_eV + 0.5*Vbi (uniform diag), device contour cE
    n_orb_full = H_dm.shape[1]
    shift = -0.5 * Vbi * np.ones(n_orb_full, np.complex128)  # H -= shift => +0.5Vbi

    t0 = time.perf_counter()
    n_orb, _ = kweighted_equilibrium_observables_pool(
        H_dm, S_dm, kw, shift, qsigL, qsigR, cE, cw,
        baseline_per_orbital=base, n_workers=args.n_workers)
    n_atom = 2.0 * n_orb.reshape(-1, opa).sum(axis=1)
    err = (n_atom - n_ref) * 1000.0
    print(f"  H_DM + 0.5Vbi (centered) | {regions(err)}  [{time.perf_counter()-t0:.0f}s]")


if __name__ == "__main__":
    main()
