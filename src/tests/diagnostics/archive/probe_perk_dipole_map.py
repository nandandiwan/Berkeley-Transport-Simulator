#!/usr/bin/env python3
"""Per-k-point error map: does the φ-dipole come from one k or all k?

Compares Berkeley frozen NEGF at each k-point individually against
QATK's per-k density_matrix_kstack Mulliken (not k-averaged).

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_perk_dipole_map.py --n-workers 32
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401

from energy_integration import OzakiContour
from negf_functions import KT
from negf_si import equilibrium_observables_one_k
from qatk_density import mulliken_orbital_from_P
from parallel_pool import clamp_workers

OZAKI_DIR = tests._paths.ROOT / "data" / "TB_pn_junction_2e19_ozakiM64"
OUT_PNG = tests._paths.ROOT / "tests" / "diagnostics" / "plots" / "perk_dipole_map.png"
HART = 27.211386245988

_PERK_STATE: dict = {}


def _init_perk_worker(H, S, qsigL, qsigR, cE, cw, shift, baseline, opa):
    _PERK_STATE.clear()
    _PERK_STATE.update({
        "H": np.asarray(H, dtype=np.complex128),
        "S": np.asarray(S, dtype=np.complex128),
        "qsigL": np.asarray(qsigL, dtype=np.complex128),
        "qsigR": np.asarray(qsigR, dtype=np.complex128),
        "cE": np.asarray(cE, dtype=np.complex128),
        "cw": np.asarray(cw, dtype=np.complex128),
        "shift": np.asarray(shift, dtype=np.complex128),
        "baseline": float(baseline),
        "opa": int(opa),
    })


def _perk_worker(ik: int):
    s = _PERK_STATE
    ik = int(ik)
    Hk = s["H"][ik].copy()
    di = np.arange(Hk.shape[0])
    Hk[di, di] -= s["shift"]
    n_orb, _ = equilibrium_observables_one_k(
        Hk, s["S"][ik], np.zeros(Hk.shape[0], np.complex128),
        s["qsigL"][ik], s["qsigR"][ik], s["cE"], s["cw"],
        hermitise=True, baseline_per_orbital=s["baseline"])
    opa = s["opa"]
    return ik, 2.0 * np.asarray(n_orb).reshape(-1, opa).sum(axis=1)


def _linear_fit(phi: np.ndarray, err: np.ndarray) -> tuple[float, float, float]:
    A = np.vstack([phi, np.ones_like(phi)]).T
    coef, *_ = np.linalg.lstsq(A, err, rcond=None)
    resid = err - (coef[0] * phi + coef[1])
    return float(coef[0]), float(coef[1]), float(np.std(resid))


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
    kpts = np.load(D / "kpoints_xy.npy")
    phi = np.load(D / "phi_qatk_atom_V.npy")
    Vbi = float(phi[-8:].mean() - phi[:8].mean())
    P_q = np.load(D / "density_matrix_kstack.npy")
    qsigL = np.load(D / "qatk_sigma_L.npy")
    qsigR = np.load(D / "qatk_sigma_R.npy")
    shift = -0.5 * Vbi * np.ones(H.shape[1], np.complex128)

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=int(meta.get("ozaki_poles", 64)))
    cE, cw = oc.points_and_weights()
    base = oc.baseline_per_orbital
    n_k = H.shape[0]
    n_atoms = phi.size

    # QATK per-k Mulliken (spin-summed DM, no extra factor of 2)
    n_qatk_k = np.zeros((n_k, n_atoms), dtype=np.float64)
    for ik in range(n_k):
        n_orb_q = mulliken_orbital_from_P(P_q[ik], S[ik])
        n_qatk_k[ik] = n_orb_q.reshape(-1, opa).sum(axis=1)

    print("=" * 76)
    print(f"Per-k dipole map ({n_k} k-points, {args.n_workers} workers)")
    print("=" * 76)

    t0 = time.perf_counter()
    nw = clamp_workers(args.n_workers, n_k)
    n_berk_k = np.zeros((n_k, n_atoms), dtype=np.float64)
    initargs = (H, S, qsigL, qsigR, cE, cw, shift, base, opa)
    with ProcessPoolExecutor(max_workers=nw, initializer=_init_perk_worker,
                             initargs=initargs) as pool:
        for ik, n_atom in pool.map(_perk_worker, range(n_k), chunksize=1):
            n_berk_k[ik] = n_atom
    print(f"  Berkeley per-k NEGF: {time.perf_counter() - t0:.1f} s")

    err_k = (n_berk_k - n_qatk_k) * 1000.0  # me/atom

    # k-averaged reconstruction check
    n_berk_w = sum(kw[ik] * n_berk_k[ik] for ik in range(n_k))
    n_q_w = sum(kw[ik] * n_qatk_k[ik] for ik in range(n_k))
    n_ref = np.load(D / "mulliken_qatk_per_atom.npy")
    print(f"  k-avg Berkeley max|dn| = {np.max(np.abs((n_berk_w - n_ref)*1e3)):.3f} me")
    print(f"  k-avg QATK DM max|dn|  = {np.max(np.abs((n_q_w - n_ref)*1e3)):.4f} me")

    print(f"\n  {'ik':>3s}  {'kx':>7s}  {'ky':>7s}  {'kw':>8s}  "
          f"{'max|dn|':>8s}  {'L0':>7s}  {'R103':>7s}  {'a_phi':>8s}  {'resid':>7s}")
    a_all, b_all = [], []
    for ik in range(n_k):
        e = err_k[ik]
        a, b, rms = _linear_fit(phi, e)
        a_all.append(a)
        print(f"  {ik:3d}  {kpts[ik,0]:+7.4f}  {kpts[ik,1]:+7.4f}  {kw[ik]:8.5f}  "
              f"{np.max(np.abs(e)):8.3f}  {e[0]:+7.3f}  {e[-1]:+7.3f}  "
              f"{a:+8.4f}  {rms:7.3f}")

    # Weighted k-average of per-k errors (should match k-avg difference)
    err_w = sum(kw[ik] * err_k[ik] for ik in range(n_k))
    aw, bw, rw = _linear_fit(phi, err_w)
    print(f"\n  k-weighted mean error:")
    print(f"    max|dn|={np.max(np.abs(err_w)):.3f}  L0={err_w[0]:+.3f}  "
          f"R103={err_w[-1]:+.3f}  a_phi={aw:+.4f}  resid_rms={rw:.3f}")

    # Is dipole uniform across k? Compare L0 and R103 across k
    L0 = err_k[:, 0]
    R103 = err_k[:, -1]
    print(f"\n  L0 (atom 0) across k:  mean={L0.mean():+.3f}  std={L0.std():.3f}  "
          f"range=[{L0.min():+.3f}, {L0.max():+.3f}]")
    print(f"  R103 across k:         mean={R103.mean():+.3f}  std={R103.std():.3f}  "
          f"range=[{R103.min():+.3f}, {R103.max():+.3f}]")
    print(f"  linear slope a(phi) across k: mean={np.mean(a_all):+.4f}  "
          f"std={np.std(a_all):.4f}")

    worst = int(np.argmax(np.max(np.abs(err_k), axis=1)))
    best = int(np.argmin(np.max(np.abs(err_k), axis=1)))
    print(f"\n  worst k = {worst} (max|dn|={np.max(np.abs(err_k[worst])):.3f} me)")
    print(f"  best  k = {best}  (max|dn|={np.max(np.abs(err_k[best])):.3f} me)")

    # Plot: per-k L0 and R103; k-weighted spatial error; heatmap max|dn| per k
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    ax = axes[0, 0]
    xk = np.arange(n_k)
    ax.bar(xk - 0.15, L0, width=0.3, label="L0 (atom 0)")
    ax.bar(xk + 0.15, R103, width=0.3, label="R103")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("k index")
    ax.set_ylabel("dn (me)")
    ax.set_title("Contact error per k-point")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.scatter(kpts[:, 0], kpts[:, 1], c=np.max(np.abs(err_k), axis=1),
               s=120, cmap="hot", edgecolors="k")
    for ik in range(n_k):
        ax.annotate(str(ik), (kpts[ik, 0], kpts[ik, 1]), fontsize=7, ha="center")
    ax.set_xlabel("kx")
    ax.set_ylabel("ky")
    ax.set_title("max|dn| per k (B-Z grid)")
    ax.set_aspect("equal")

    z = np.load(D / "central_coords_angstrom.npy")[:, 2]
    order = np.argsort(z)
    ax = axes[1, 0]
    for ik in range(n_k):
        ax.plot(z[order], err_k[ik, order], alpha=0.35, lw=0.8)
    ax.plot(z[order], err_w[order], "k-", lw=2, label="k-weighted")
    ax.axhline(0, color="gray", lw=0.4)
    ax.set_xlabel("z (A)")
    ax.set_ylabel("dn (me)")
    ax.set_title("All k curves + k-weighted mean")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.semilogy(np.abs(L0), "C0o-", label="|L0|")
    ax.semilogy(np.abs(R103), "C3s-", label="|R103|")
    ax.set_xlabel("k index")
    ax.set_ylabel("|dn_contact| (me)")
    ax.set_title("Contact magnitude vs k")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=140)
    plt.close(fig)
    print(f"\n  plot -> {OUT_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
