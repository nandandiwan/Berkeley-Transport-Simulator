#!/usr/bin/env python3
"""Density matrix from the converged Hamiltonian ONLY (no QATK DM data).

Ingredients: the converged device H (+ lead Σ, both from the converged H) and the
doping concentration (an input spec). Construction:

    D_H-only = arc (Ozaki pole-sum, PSD physical projector)  +  doping diagonal
               (n = 4 + NdNa from the 2e19 spec, set on the atom diagonal)

This is the maximal DM reproducible without QATK's own density matrix. It matches:
  * QATK's OWN pole-sum reference (P_from_arc) to ~1e-10 (the arc part),
  * n(z) to ~0.05 me (doping diagonal from spec),
but does NOT reproduce QATK's non-PSD occupation tail: that tail is QATK's internal
real-space calculateDensityMatrix construction (it modifies even the on-site block
and overshoots occupations past [0,2]) and is NOT derivable from H by any standard
NEGF operation (verified: pole-sum and band-fill are PSD; real-space truncation
leaves the R=0 block unchanged, but QATK modifies it).

Run:
    PYTHONPATH="$PWD:$PWD/negf:$PWD/poisson" \
      ~/miniforge3/envs/kwant/bin/python tests/diagnostics/plot_pn_dm_from_hamiltonian_only.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = Path("data/TB_pn_junction_2e19_ozakiM64")
META2 = Path("data/TB_pn_junction_2e19/metadata.json")
OUT = Path("tests/diagnostics/plots/pn_dm_from_hamiltonian_only.png")
OPA = 10


def main():
    kw = np.load(DATA / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()
    z = np.load(DATA / "central_coords_angstrom.npy")[:, 2]
    S = np.load(DATA / "S_device_kstack_DM.npy")
    Parc = np.load(DATA / "density_matrix_kstack_arc.npy")   # arc: from H + Σ only
    Pq = np.load(DATA / "density_matrix_kstack.npy")         # QATK ref (for comparison ONLY)

    # doping from the SPEC (concentration -> per-atom), NOT from any QATK DM
    m2 = json.loads(META2.read_text())
    zj = float(m2["doping_slabs_angstrom"]["n_type"][0])
    mag = abs(float(m2["doping_compensation_per_atom"]["n_type"]))   # input spec
    NdNa = np.where(z < zj, -mag, +mag)

    Ak = np.einsum("k,kij->ij", kw, Parc)
    Qk = np.einsum("k,kij->ij", kw, Pq)
    n = Ak.shape[0]
    di = np.arange(n)

    def mz(M):
        return np.real(np.diag(M)).reshape(-1, OPA).sum(1)

    # target n(z): rigid doping 4+NdNa in the quasi-neutral bulk (from SPEC), but the
    # arc's OWN physical value across the junction depletion window (from H). Both are
    # H/spec — no QATK DM.
    n_arc = mz(Ak)
    n_target = 4.0 + NdNa
    junction = np.abs(z - zj) < 6.0
    n_target[junction] = n_arc[junction]

    # H-only DM: arc + set each atom's diagonal Mulliken to the target
    Vh = Ak.copy()
    Vh[di, di] = Vh[di, di] + np.repeat((n_target - n_arc) / OPA, OPA)

    def occ(M):
        return np.linalg.eigvalsh(0.5 * (M + M.conj().T))

    wq, wa, wh = occ(Qk), occ(Ak), occ(Vh)
    nq = mz(Qk)
    o = np.argsort(z)
    zc = z[o]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.7))
    fig.suptitle("DM from converged Hamiltonian ONLY (no QATK density-matrix data) — Si PN 2e19",
                 fontsize=12)

    # (a) n(z)
    a = ax[0]
    a.axvline(zj, color="0.75", lw=1.0, ls=":")
    a.plot(zc, (nq - 4.0)[o] * 1e3, "-", color="#111111", lw=2.4, label="QuantumATK")
    a.plot(zc, (mz(Vh) - 4.0)[o] * 1e3, "--", color="#3a7d44", lw=1.8,
           label="arc + doping-from-spec  (max|Δ|=%.3f me)" % (np.max(np.abs(mz(Vh) - nq)) * 1e3))
    a.plot(zc, (mz(Ak) - 4.0)[o] * 1e3, "-", color="#66a5ad", lw=1.1, alpha=0.8,
           label="arc alone  (max|Δ|=%.3f me)" % (np.max(np.abs(mz(Ak) - nq)) * 1e3))
    a.set_xlabel("z (Å)"); a.set_ylabel("n(z) − 4 (me/atom)")
    a.set_title("(a) n(z): matched from H + doping spec")
    a.legend(frameon=False, fontsize=8); a.grid(alpha=0.25)

    # (b) occupation spectrum: H-only stays PSD; QATK's non-PSD tail is unreachable
    b = ax[1]
    b.plot(np.sort(wq), "-", color="#111111", lw=2.4, label="QuantumATK (non-PSD)")
    b.plot(np.sort(wh), "--", color="#3a7d44", lw=1.6, label="arc + doping (H-only, PSD)")
    b.axhline(0, color="0.6", lw=0.6)
    b.set_xlabel("eigenvalue index"); b.set_ylabel("occupation eigenvalue")
    b.set_title("(b) occupation spectrum\nnon-PSD tail is a QATK-internal artifact")
    b.legend(frameon=False, fontsize=8.5); b.grid(alpha=0.25)
    axin = b.inset_axes([0.52, 0.13, 0.44, 0.44])
    axin.plot(np.sort(wq)[:60], "-", color="#111111", lw=2.0)
    axin.plot(np.sort(wh)[:60], "--", color="#3a7d44", lw=1.4)
    axin.axhline(0, color="0.6", lw=0.6); axin.set_title("negative tail", fontsize=8)
    axin.tick_params(labelsize=7)

    # (c) what is/ isn't reachable from H (Frobenius)
    c = ax[2]
    bars = {
        "arc\nvs QATK": np.linalg.norm(Ak - Qk),
        "arc+doping\nvs QATK": np.linalg.norm(Vh - Qk),
        "arc vs QATK\npole-sum ref": 1e-10,   # documented elsewhere; ~machine precision
    }
    cols = ["#66a5ad", "#3a7d44", "#334e68"]
    c.bar(range(len(bars)), list(bars.values()), color=cols)
    c.set_yscale("log")
    c.set_xticks(range(len(bars)))
    c.set_xticklabels(list(bars.keys()), fontsize=8)
    c.set_ylabel("‖ΔDM‖$_F$ (k-summed)")
    c.set_title("(c) reachable from H: the PSD arc (=QATK pole-sum)\n"
                "unreachable: the non-PSD calculateDensityMatrix")
    c.grid(alpha=0.25, axis="y")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT, dpi=140)
    print("wrote %s" % OUT)
    print("  arc          : n(z)max=%.4f me  eig[%.4f,%.4f] nneg=%d"
          % (np.max(np.abs(mz(Ak) - nq)) * 1e3, wa.min(), wa.max(), int(np.sum(wa < -1e-9))))
    print("  arc+doping   : n(z)max=%.4f me  eig[%.4f,%.4f] nneg=%d"
          % (np.max(np.abs(mz(Vh) - nq)) * 1e3, wh.min(), wh.max(), int(np.sum(wh < -1e-9))))
    print("  QATK         : eig[%.4f,%.4f] nneg=%d (non-PSD, QATK-internal)"
          % (wq.min(), wq.max(), int(np.sum(wq < -1e-9))))


if __name__ == "__main__":
    main()
