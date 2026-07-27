"""Full dense G^R vs block-RGF G^R → Ozaki DM Mulliken (parallel over k).

Tests whether truncating G to block-tridiagonal (nearest-PL RGF) changes
per-atom charge vs a full ``linalg.inv(zS - H - Sigma)`` at every contour point.

Usage (from ``device_sims/``)::

    OMP_NUM_THREADS=1 NEGF_N_WORKERS=16 python diagnostics/probe_full_g_vs_btd_mulliken.py
    python diagnostics/probe_full_g_vs_btd_mulliken.py --n-k 1 --n-workers 1   # smoke
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from dense_negf import mulliken_population_from_density_matrix
from energy_integration import OzakiContour
from negf_functions import KT
from negf_si import _retarded_partial_inverse_blocks, assemble_block_tridiagonal
from parallel_pool import clamp_workers, default_n_workers
from si_data import load_pn_junction_data

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

DEFAULT_DATA = ROOT / "data" / "TB_pn_junction_2e19_Vbias_p0p0000V"

_WORKER_STATE: dict = {}


def _init_worker(H_dev_k, S_dev_k, qsigL, qsigR, cE, cw, n_lead, opa):
    _WORKER_STATE.clear()
    _WORKER_STATE.update({
        "H_dev_k": np.asarray(H_dev_k, dtype=np.complex128),
        "S_dev_k": np.asarray(S_dev_k, dtype=np.complex128),
        "qsigL": np.asarray(qsigL, dtype=np.complex128),
        "qsigR": np.asarray(qsigR, dtype=np.complex128),
        "cE": np.asarray(cE, dtype=np.complex128),
        "cw": np.asarray(cw, dtype=np.complex128),
        "n_lead": int(n_lead),
        "opa": int(opa),
    })


def _dm_mulliken_atom(H, S, qSL, qSR, *, use_full_inv: bool) -> np.ndarray:
    s = _WORKER_STATE
    cE, cw = s["cE"], s["cw"]
    n_lead = s["n_lead"]
    opa = s["opa"]
    n_orb = H.shape[0]
    n_atoms = n_orb // opa
    I = np.eye(n_orb, dtype=np.complex128)
    M = np.zeros((n_orb, n_orb), dtype=np.complex128)

    for ie, (z, w) in enumerate(zip(cE, cw)):
        if use_full_inv:
            A = z * S - H
            A[:n_lead, :n_lead] -= qSL[ie]
            A[-n_lead:, -n_lead:] -= qSR[ie]
            G = np.linalg.inv(A)
        else:
            gd, gu, gl = _retarded_partial_inverse_blocks(
                z, H, S, qSL[ie], qSR[ie], eta=0.0)
            G = assemble_block_tridiagonal(
                gd, gu, gl, n_orb=n_orb, block_size=n_lead)
        M += w * G

    Sinv = np.linalg.solve(S, I)
    D = (M.conj().T - M) / (2.0 * np.pi * 1j) + 0.5 * Sinv
    n_orb = mulliken_population_from_density_matrix(D, S)
    return (2.0 * n_orb).reshape(n_atoms, opa).sum(axis=1)


def _k_worker(ik: int):
    s = _WORKER_STATE
    ik = int(ik)
    H = s["H_dev_k"][ik]
    S = s["S_dev_k"][ik]
    n_full = _dm_mulliken_atom(H, S, s["qsigL"][ik], s["qsigR"][ik], use_full_inv=True)
    n_btd = _dm_mulliken_atom(H, S, s["qsigL"][ik], s["qsigR"][ik], use_full_inv=False)
    return ik, n_full, n_btd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--n-workers", type=int, default=None)
    p.add_argument("--n-k", type=int, default=None,
                   help="Use first n_k points only (smoke test)")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    data = load_pn_junction_data(data_dir)
    Ef = float(data.fermi_level_eV)
    opa = int(data.orbs_per_atom or 10)
    n_lead = int(data.metadata["n_lead_orbitals"])

    Hk = np.load(data_dir / "H_device_kstack.npy")
    Sk = np.load(data_dir / "S_device_kstack.npy")
    kw = np.load(data_dir / "kweights_xy.npy").astype(float)
    n_qatk = np.load(data_dir / "mulliken_qatk_per_atom.npy")
    qsigL = np.load(data_dir / "qatk_sigma_L.npy")
    qsigR = np.load(data_dir / "qatk_sigma_R.npy")

    n_k_total = Hk.shape[0]
    n_k = n_k_total if args.n_k is None else min(int(args.n_k), n_k_total)
    Hk = Hk[:n_k]
    Sk = Sk[:n_k]
    kw = kw[:n_k]
    qsigL = qsigL[:n_k]
    qsigR = qsigR[:n_k]
    kw = kw / kw.sum()

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    n_atoms = Hk.shape[1] // opa
    n_workers = default_n_workers(args.n_workers)
    nw = clamp_workers(n_workers, n_k)

    print("=" * 72)
    print("Full G inverse vs block-RGF G → Ozaki DM Mulliken")
    print(f"  data     = {data_dir.name}")
    print(f"  n_k      = {n_k} / {n_k_total}   contour pts = {cE.size}")
    print(f"  n_orb    = {Hk.shape[1]}   n_lead = {n_lead}")
    print(f"  workers  = {nw} (requested {n_workers})")
    print("=" * 72)

    t0 = time.time()
    n_full = np.zeros(n_atoms, dtype=np.float64)
    n_btd = np.zeros(n_atoms, dtype=np.float64)

    initargs = (Hk, Sk, qsigL, qsigR, cE, cw, n_lead, opa)
    if nw <= 1:
        _init_worker(*initargs)
        for ik in range(n_k):
            _, nf, nb = _k_worker(ik)
            wf = float(kw[ik])
            n_full += wf * nf
            n_btd += wf * nb
            print(f"  k {ik + 1}/{n_k} done", flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=nw,
            initializer=_init_worker,
            initargs=initargs,
        ) as pool:
            results = list(pool.map(_k_worker, range(n_k), chunksize=1))
        for ik, nf, nb in sorted(results, key=lambda x: x[0]):
            wf = float(kw[ik])
            n_full += wf * nf
            n_btd += wf * nb

    elapsed = time.time() - t0

    def stats(n, label):
        e = (n - n_qatk) * 1e3
        print(f"  {label:22s} max={np.max(np.abs(e)):7.4f} me  "
              f"L0={e[0]:+7.4f}  R-1={e[-1]:+7.4f}  "
              f"bulk={np.max(np.abs(e[8:-8])):7.4f} me")

    print(f"\nDone in {elapsed:.1f}s")
    stats(n_full, "full G inverse")
    stats(n_btd, "block-RGF G")
    diff = (n_full - n_btd) * 1e3
    print(f"  full vs RGF atom diff   max={np.max(np.abs(diff)):7.6f} me  "
          f"RMS={np.sqrt(np.mean(diff ** 2)):7.6f} me")


if __name__ == "__main__":
    main()
