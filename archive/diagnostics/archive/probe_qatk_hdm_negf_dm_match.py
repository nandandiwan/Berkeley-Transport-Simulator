#!/usr/bin/env python3
"""Berkeley NEGF on QATK converged H_DM vs QATK density_matrix_kstack.

Uses the Ozaki-consistent self-consistent set where H_DM, Sigma, and DM
all come from the same QATK SCF.

Run::

    PYTHONPATH=. python tests/diagnostics/probe_qatk_hdm_negf_dm_match.py --n-workers 16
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
from negf_si import mulliken_from_density_matrix

ROOT = tests._paths.ROOT
OZAKI_DIR = ROOT / "data" / "TB_pn_junction_2e19_ozakiM64"
HART = 27.211386245988


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=OZAKI_DIR)
    ap.add_argument("--n-workers", type=int, default=16)
    args = ap.parse_args()
    D = args.data_dir

    import json
    meta = json.loads((D / "metadata.json").read_text())
    Ef = float(meta["fermi_level_eV"])
    opa = int(meta.get("orbs_per_atom", 10))

    H_dm = np.load(D / "H_device_kstack_DM.npy") * HART
    S_dm = np.load(D / "S_device_kstack_DM.npy")
    kw = np.load(D / "kweights_xy.npy").astype(float); kw /= kw.sum()
    phi = np.load(D / "phi_qatk_atom_V.npy")
    Vbi = float(phi[-8:].mean() - phi[:8].mean())
    P_qatk_k = np.load(D / "density_matrix_kstack.npy")
    n_ref = np.load(D / "mulliken_qatk_per_atom.npy")
    qsigL = np.load(D / "qatk_sigma_L.npy")
    qsigR = np.load(D / "qatk_sigma_R.npy")

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=int(meta.get("ozaki_poles", 64)))
    cE, cw = oc.points_and_weights()
    shift = -0.5 * Vbi * np.ones(H_dm.shape[1], np.complex128)

    print("=" * 76)
    print("QATK converged H_DM + Sigma -> Berkeley NEGF P vs QATK DM")
    print("=" * 76)
    print(f"  dir={D}  Vbi={Vbi:.4f} V  workers={args.n_workers}")

    t0 = time.perf_counter()
    _, P_kw = kweighted_equilibrium_observables_pool(
        H_dm, S_dm, kw, shift, qsigL, qsigR, cE, cw,
        baseline_per_orbital=oc.baseline_per_orbital, n_workers=args.n_workers)
    S0 = S_dm[0]
    Sw = sum(float(kw[ik]) * S_dm[ik] for ik in range(H_dm.shape[0]))
    Sinv = np.linalg.solve(Sw, np.eye(Sw.shape[0], dtype=np.complex128))
    P_berk = 2.0 * np.asarray(P_kw, dtype=np.complex128) + Sinv
    print(f"  NEGF pass: {time.perf_counter() - t0:.1f} s")

    P_qatk_kw = sum(float(kw[ik]) * P_qatk_k[ik] for ik in range(H_dm.shape[0]))
    diff = P_berk - P_qatk_kw
    frob = float(np.linalg.norm(diff))
    frob_rel = frob / max(float(np.linalg.norm(P_qatk_kw)), 1e-30)
    print(f"  ||P_Berk - P_QATK||_F = {frob:.4e}  (rel {frob_rel:.4e})")

    n_from_P = mulliken_from_density_matrix(P_berk, S0, orbs_per_atom=opa)
    err = (n_from_P - n_ref) * 1000.0
    print(f"  Mulliken from P: max|dn| = {np.max(np.abs(err)):.4f} me/atom")
    print(f"  L-ext mean = {err[:8].mean():+.3f} me   R-bulk = {err[88:96].mean():+.3f} me   "
          f"R-ext mean = {err[-8:].mean():+.3f} me")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
