"""Compare Berkeley vs QATK bandstructure eigenvalues (equilibrium).

Requires ``qatk_export_bandstructure_eigs.py`` to have been run first.

Usage (from ``device_sims/``)::

    python diagnostics/compare_bandstructure_qatk_berkeley.py
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from parallel_pool import clamp_workers, default_n_workers

EQ = ROOT / "data" / "TB_pn_junction_2e19"
PLOTS = ROOT / "tests" / "diagnostics" / "plots"

_EIG_STATE: dict = {}


def _berk_evals(H, S):
    from scipy.linalg import eigh
    return np.sort(eigh(H, S, eigvals_only=True).real)


def _init(Hk, Sk):
    _EIG_STATE["Hk"] = Hk
    _EIG_STATE["Sk"] = Sk


def _worker(ik):
    ik = int(ik)
    return ik, _berk_evals(_EIG_STATE["Hk"][ik], _EIG_STATE["Sk"][ik])


def main():
    qatk_path = EQ / "qatk_evals_k.npy"
    if not qatk_path.is_file():
        print("ERROR: run qatk_scripts/qatk_export_bandstructure_eigs.py first")
        return 1

    evals_q = np.load(qatk_path)
    Hk = np.load(EQ / "H_device_kstack.npy")
    Sk = np.load(EQ / "S_device_kstack.npy")
    Ef = json.load(open(EQ / "metadata.json"))["fermi_level_eV"]
    n_k, n_bands = evals_q.shape

    nw = clamp_workers(default_n_workers(16), n_k)
    evals_b = np.zeros_like(evals_q)
    if nw <= 1:
        _init(Hk, Sk)
        for ik in range(n_k):
            _, ev = _worker(ik)
            evals_b[ik] = ev
    else:
        with ProcessPoolExecutor(max_workers=nw, initializer=_init,
                               initargs=(Hk, Sk)) as pool:
            for ik, ev in pool.map(_worker, range(n_k), chunksize=1):
                evals_b[ik] = ev

    diff = evals_b - evals_q
    print("=" * 72)
    print("Bandstructure: Berkeley eigh(H,S) vs QATK eigh(H,S)")
    print(f"  max|ΔE|     = {np.max(np.abs(diff)):.3e} eV")
    print(f"  RMS|ΔE|    = {np.sqrt(np.mean(diff**2)):.3e} eV")
    print(f"  max rel   = {np.max(np.abs(diff)) / (np.max(np.abs(evals_q)) + 1e-30):.3e}")

    if (EQ / "qatk_bandstructure_meta.json").is_file():
        meta = json.load(open(EQ / "qatk_bandstructure_meta.json"))
        print(f"  QATK max|S-I| from live API = {meta.get('max_S_deviation_from_I')}")
        print(f"  QATK max offdiag|S|       = {meta.get('max_S_offdiag')}")
        print(f"  max|H_qatk - H_export|    = {meta.get('max_H_diff_vs_export')}")

    # Gamma point index (closest to 0,0)
    kpts = np.load(EQ / "kpoints_xy.npy")
    ig = int(np.argmin(np.sum(kpts[:, :2] ** 2, axis=1)))
    eq = evals_b[ig]
    below = eq[eq <= Ef]
    above = eq[eq > Ef]
    print(f"  @ nearest-Gamma k={ig}: gap = {above[0]-below[-1]:.4f} eV  Ef={Ef:.4f}")

    PLOTS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    kx = np.arange(n_k)
    for ib in range(0, n_bands, max(1, n_bands // 30)):
        axes[0].plot(kx, evals_q[:, ib], "k-", lw=0.4, alpha=0.7)
        axes[0].plot(kx, evals_b[:, ib], "r--", lw=0.4, alpha=0.5)
    axes[0].axhline(Ef, color="blue", ls=":", lw=0.8)
    axes[0].set_title("Bands: black=QATK  red=Berkeley")
    axes[0].set_ylabel("E (eV)")

    axes[1].hist(diff.ravel() * 1e3, bins=50, color="C0", alpha=0.8)
    axes[1].set_xlabel("ΔE (meV)")
    axes[1].set_title("Berkeley − QATK eigenvalues")
    fig.tight_layout()
    out = PLOTS / "bandstructure_qatk_vs_berkeley_eq.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  plot -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
