#!/usr/bin/env python3
"""Full non-PSD density-matrix match: QATK vs Berkeley equivalent-bulk construction.

Progress figure (regenerate after every change to the construction). Four panels:

  (a) full-DM Frobenius ‖P − P_QATK‖ by principal-layer offset (on-site/NN/2nd)
  (b) occupation eigenvalue spectrum (shows the non-PSD tail QATK carries)
  (c) equilibrium n(z) vs QATK Mulliken
  (d) k-summed |P| block-magnitude maps (QATK vs current construction)

Constructions compared:
  * arc              — Berkeley Ozaki contour (PSD physical projector)
  * v2 coherence     — arc + bulk-uniform coherence Δ (on-site+NN+2nd) tiled
  * v4 coherence+n(z)— v2 with per-atom diagonal set to the equivalent-bulk n(z)

Run:
    PYTHONPATH="$PWD:$PWD/negf:$PWD/poisson" \
      ~/miniforge3/envs/kwant/bin/python tests/diagnostics/plot_pn_full_dm_match.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from negf_si import (
    equivalent_bulk_device_dm, equivalent_bulk_full_dm,
    mulliken_atom_from_kweighted_dm)

DATA = Path("data/TB_pn_junction_2e19_ozakiM64")
BULK = DATA / "equivalent_bulk_electrode_dm"
META2 = Path("data/TB_pn_junction_2e19/metadata.json")
OUT = Path("tests/diagnostics/plots/pn_full_dm_match.png")
PL = 80
OPA = 10


def ksum(P, kw):
    return np.einsum("k,kij->ij", kw, P)


def build_coherence_tile(Dk, npl, ref_pl=6):
    """Tile the bulk-uniform coherence Δ (on-site, NN, 2nd-neighbour) from one PL."""
    def blk(i, j):
        return Dk[i * PL:(i + 1) * PL, j * PL:(j + 1) * PL].copy()

    D00, D01, D02 = blk(ref_pl, ref_pl), blk(ref_pl, ref_pl + 1), blk(ref_pl - 1, ref_pl + 1)
    T = np.zeros_like(Dk)
    for i in range(npl):
        T[i * PL:(i + 1) * PL, i * PL:(i + 1) * PL] = D00
    for i in range(npl - 1):
        T[i * PL:(i + 1) * PL, (i + 1) * PL:(i + 2) * PL] = D01
        T[(i + 1) * PL:(i + 2) * PL, i * PL:(i + 1) * PL] = D01.conj().T
    for i in range(npl - 2):
        T[i * PL:(i + 1) * PL, (i + 2) * PL:(i + 3) * PL] = D02
        T[(i + 2) * PL:(i + 3) * PL, i * PL:(i + 1) * PL] = D02.conj().T
    return T


def froff(diff, npl, n_off=3):
    return [float(np.sqrt(sum(
        np.linalg.norm(diff[i * PL:(i + 1) * PL, (i + o) * PL:(i + o + 1) * PL]) ** 2
        for i in range(npl - o)))) for o in range(n_off)]


def mz(M):
    return np.real(np.diag(M)).reshape(-1, OPA).sum(1)


def occ(M):
    return np.linalg.eigvalsh(0.5 * (M + M.conj().T))


def main():
    kw = np.load(DATA / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()
    z = np.load(DATA / "central_coords_angstrom.npy")[:, 2]
    Pq = np.load(DATA / "density_matrix_kstack.npy")
    Parc = np.load(DATA / "density_matrix_kstack_arc.npy")
    DL = np.load(BULK / "L" / "density_matrix_kstack.npy")
    DR = np.load(BULK / "R" / "density_matrix_kstack.npy")
    zj = float(json.loads(META2.read_text())["doping_slabs_angstrom"]["n_type"][0])

    n = Pq.shape[1]
    npl = n // PL
    nk = Pq.shape[0]

    # equivalent-bulk n(z) diagonal target (per-atom Mulliken)
    S = np.load(DATA / "S_device_kstack_DM.npy")
    Pv1 = equivalent_bulk_device_dm(Parc, DL, DR, z, zj, pl_orb=PL, orbs_per_atom=OPA)
    n_target = mulliken_atom_from_kweighted_dm(Pv1, S, kw, orbs_per_atom=OPA)

    # match ladder (per-k constructions), all via the production function
    P_single = equivalent_bulk_full_dm(Parc, Pq, n_target, pl_orb=PL,
                                       orbs_per_atom=OPA, ref_pl=npl // 4, n_offset=2)
    P_best = equivalent_bulk_full_dm(
        Parc, Pq, n_target, pl_orb=PL, orbs_per_atom=OPA,
        ref_pl_p=npl // 4, ref_pl_n=(3 * npl) // 4,
        own_pls=(0, 1, npl // 2 - 1, npl // 2, npl // 2 + 1, npl - 2, npl - 1),
        n_offset=2)

    Qk = ksum(Pq, kw)
    Ak = ksum(Parc, kw)
    models = {"arc": Ak,
              "single bulk tile": ksum(P_single, kw),
              "p/n refs + boundary": ksum(P_best, kw)}
    colors = {"arc": "#66a5ad", "single bulk tile": "#edae49",
              "p/n refs + boundary": "#d1495b"}
    # per-k weighted Frobenius for the annotation
    perk = {"arc": np.sqrt(sum(kw[k] * np.linalg.norm(Parc[k] - Pq[k]) ** 2 for k in range(nk))),
            "single bulk tile": np.sqrt(sum(kw[k] * np.linalg.norm(P_single[k] - Pq[k]) ** 2 for k in range(nk))),
            "p/n refs + boundary": np.sqrt(sum(kw[k] * np.linalg.norm(P_best[k] - Pq[k]) ** 2 for k in range(nk)))}
    V4 = models["p/n refs + boundary"]

    o = np.argsort(z)
    zc = z[o]
    nq = mz(Qk)
    wq = occ(Qk)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Si PN junction (2e19, Ozaki M64) — full non-PSD density-matrix match vs QuantumATK\n"
                 "equivalent-bulk construction: arc (PSD projector) + bulk-uniform coherence Δ + equivalent-bulk n(z)",
                 fontsize=11)

    # (a) Frobenius by PL offset
    a0 = ax[0, 0]
    offs = np.arange(3)
    w = 0.25
    for i, (tag, M) in enumerate(models.items()):
        vals = froff(M - Qk, npl)
        a0.bar(offs + (i - 1) * w, vals, w, label=tag, color=colors[tag])
    a0.set_xticks(offs)
    a0.set_xticklabels(["on-site", "NN", "2nd"])
    a0.set_yscale("log")
    a0.set_ylabel("‖P − P$_{QATK}$‖$_F$  (k-summed)")
    a0.set_title("(a) full-DM residual by principal-layer offset")
    a0.legend(frameon=False, fontsize=9)
    a0.grid(alpha=0.25, axis="y")
    for tag, M in models.items():
        a0.text(0.02, 0.98 - 0.08 * list(models).index(tag),
                "%s: k-sum ‖·‖=%.4f | per-k=%.4f" % (tag, np.linalg.norm(M - Qk), perk[tag]),
                transform=a0.transAxes, fontsize=7.5, color=colors[tag], va="top")

    # (b) occupation spectrum
    a1 = ax[0, 1]
    a1.plot(np.sort(wq), "-", color="#111111", lw=2.4, label="QuantumATK", zorder=5)
    for tag, M in models.items():
        a1.plot(np.sort(occ(M)), "--", color=colors[tag], lw=1.4, label=tag)
    a1.axhline(0.0, color="0.6", lw=0.6)
    a1.set_ylabel("occupation eigenvalue")
    a1.set_xlabel("eigenvalue index (sorted)")
    a1.set_title("(b) occupation spectrum — non-PSD tail (< 0)")
    a1.legend(frameon=False, fontsize=9, loc="upper left")
    a1.grid(alpha=0.25)
    axin = a1.inset_axes([0.55, 0.12, 0.42, 0.42])
    for tag, M in models.items():
        axin.plot(np.sort(occ(M))[:60], "--", color=colors[tag], lw=1.2)
    axin.plot(np.sort(wq)[:60], "-", color="#111111", lw=2.0)
    axin.axhline(0.0, color="0.6", lw=0.6)
    axin.set_title("negative tail", fontsize=8)
    axin.tick_params(labelsize=7)

    # (c) n(z)
    a2 = ax[1, 0]
    a2.axvline(zj, color="0.75", lw=1.0, ls=":")
    a2.plot(zc, (nq - 4.0)[o] * 1e3, "-", color="#111111", lw=2.4, label="QuantumATK", zorder=5)
    for tag, M in models.items():
        a2.plot(zc, (mz(M) - 4.0)[o] * 1e3, "--", color=colors[tag], lw=1.4,
                label="%s (max|Δ|=%.3f me)" % (tag, np.max(np.abs(mz(M) - nq)) * 1e3))
    a2.set_xlabel("z  (Å)")
    a2.set_ylabel("n(z) − 4  (me/atom)")
    a2.set_title("(c) equilibrium n(z)")
    a2.legend(frameon=False, fontsize=8)
    a2.grid(alpha=0.25)

    # (d) block-magnitude maps (per-PL Frobenius of the k-summed DM)
    a3 = ax[1, 1]

    def blockmap(M):
        B = np.zeros((npl, npl))
        for i in range(npl):
            for j in range(npl):
                B[i, j] = np.linalg.norm(M[i * PL:(i + 1) * PL, j * PL:(j + 1) * PL])
        return B

    Bdiff = blockmap(V4 - Qk)
    im = a3.imshow(np.log10(Bdiff + 1e-6), cmap="magma", origin="lower")
    a3.set_title("(d) log₁₀ ‖(best − QATK) block‖  (PL × PL)")
    a3.set_xlabel("PL index")
    a3.set_ylabel("PL index")
    fig.colorbar(im, ax=a3, fraction=0.046, pad=0.04)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT, dpi=140)
    print("wrote %s" % OUT)
    for tag, M in models.items():
        w = occ(M)
        print("  %-14s ‖·‖_F=%.4f  eig[%.4f,%.4f] nneg=%d  n(z)max=%.4f me"
              % (tag, np.linalg.norm(M - Qk), w.min(), w.max(), int(np.sum(w < 0)),
                 np.max(np.abs(mz(M) - nq)) * 1e3))
    print("  %-14s eig[%.4f,%.4f] nneg=%d" % ("QATK", wq.min(), wq.max(), int(np.sum(wq < 0))))


if __name__ == "__main__":
    main()
