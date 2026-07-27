#!/usr/bin/env python3
"""Decisive: E_F sits in the gap -> QATK's +/-NdNa is rigid doping, not band carriers.

Band-fills the isolated bulk electrode (converged QATK H, phi=0) over (k_xy, k_z) and
plots the integrated electron count N(mu) and DOS. At the device E_F the electrode
holds exactly 4.000 e/atom (gap), so the +/-NdNa QATK reports in n(z) is a rigid
ionized-dopant charge added to the density matrix by hand -- NOT free carriers from
band-filling, and NOT obtainable from the device Green's function (arc). This is why
the honest arc gives ~4.0 at the flat contacts and matching QATK's n(z) requires
adding QATK's rigid doping charge.

Run:
    PYTHONPATH="$PWD:$PWD/negf:$PWD/poisson" \
      ~/miniforge3/envs/kwant/bin/python tests/diagnostics/plot_pn_ef_in_gap.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HART = 27.211386245988
OPA = 10
EF = 0.5786711605941421
KT = 0.025852
BULK = Path("/tmp/qatk_electrode_bulk_scf")
OUT = Path("tests/diagnostics/plots/pn_ef_in_gap.png")


def electrode_levels(side):
    b = BULK / side
    H00 = np.load(b / f"H_lead_{side}_kstack.npy")
    V = np.load(b / f"V_lead_{side}_kstack.npy")
    S00 = np.load(b / f"S_lead_{side}_kstack.npy")
    SV = np.load(b / f"SV_lead_{side}_kstack.npy")
    kw = np.load(b / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()
    scale = HART if np.max(np.abs(H00)) < 3 else 1.0
    H00, V = H00 * scale, V * scale
    nk, norb, _ = H00.shape
    natom = norb // OPA
    nkz = 60
    kzs = np.linspace(-np.pi, np.pi, nkz, endpoint=False)
    eigs, wts = [], []
    for ik in range(nk):
        for kz in kzs:
            Hk = H00[ik] + V[ik] * np.exp(1j * kz) + V[ik].conj().T * np.exp(-1j * kz)
            Sk = S00[ik] + SV[ik] * np.exp(1j * kz) + SV[ik].conj().T * np.exp(-1j * kz)
            if np.max(np.abs(Sk - np.eye(norb))) > 1e-9:
                w = np.linalg.eigvalsh(np.linalg.solve(Sk, Hk))
            else:
                w = np.linalg.eigvalsh(Hk)
            eigs.append(np.real(w))
            wts.append(kw[ik] / nkz)
    return np.concatenate(eigs), np.repeat(wts, norb), natom, nk * nkz


def count(levels, w, natom, mu):
    f = 1.0 / (1.0 + np.exp(np.clip((levels - mu) / KT, -100, 100)))
    return 2.0 * np.sum(w * f) / natom


def main():
    levels, w, natom, _ = electrode_levels("R")  # bands identical L/R
    mus = np.linspace(-2.0, 3.5, 400)
    N = np.array([count(levels, w, natom, m) for m in mus])
    n_at_ef = count(levels, w, natom, EF)

    # DOS (gaussian broadened)
    egrid = np.linspace(-2.0, 3.5, 800)
    sig = 0.05
    dos = np.zeros_like(egrid)
    for e, wi in zip(levels, w):
        dos += wi * np.exp(-0.5 * ((egrid - e) / sig) ** 2)
    dos *= 2.0 / (sig * np.sqrt(2 * np.pi)) / natom

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 5))

    ax0.plot(mus, N, "-", color="#111111", lw=2.2)
    ax0.axvline(EF, color="#d1495b", lw=1.6, ls="--",
                label="device E$_F$ = %.3f eV" % EF)
    ax0.axhline(4.0, color="0.6", lw=0.8, ls=":")
    ax0.axhline(4.0004, color="#3a7d44", lw=0.8, ls=":")
    ax0.plot([EF], [n_at_ef], "o", color="#d1495b", ms=9, zorder=5)
    ax0.annotate("N(E$_F$) = %.4f e/atom\n(exactly neutral — E$_F$ in gap)" % n_at_ef,
                 (EF, n_at_ef), xytext=(EF - 1.9, 4.6), fontsize=10,
                 arrowprops=dict(arrowstyle="->", color="#d1495b"))
    ax0.annotate("4 + NdNa = 4.0004\n(QATK n-contact) needs E$_F$ deep\nin conduction band — it is NOT there",
                 (2.6, 4.0004), xytext=(1.2, 5.4), fontsize=9, color="#3a7d44",
                 arrowprops=dict(arrowstyle="->", color="#3a7d44"))
    ax0.set_xlabel("chemical potential μ (eV)")
    ax0.set_ylabel("electrons / atom")
    ax0.set_title("(a) integrated band-filling of the doped bulk electrode\n"
                  "filling to device E$_F$ gives 4.000 — the ±NdNa is NOT band carriers")
    ax0.set_ylim(0, 8)
    ax0.legend(loc="lower right", frameon=False)
    ax0.grid(alpha=0.25)

    ax1.plot(egrid, dos, "-", color="#334e68", lw=1.6)
    ax1.fill_between(egrid, dos, 0, where=(egrid <= EF), color="#334e68", alpha=0.25,
                     label="occupied (→ 4.000 e/atom)")
    ax1.axvline(EF, color="#d1495b", lw=1.6, ls="--", label="E$_F$ (in gap)")
    ax1.set_xlabel("energy (eV)")
    ax1.set_ylabel("DOS (states / eV / atom)")
    ax1.set_title("(b) electrode DOS — E$_F$ lies in the band gap\n"
                  "QATK adds ±NdNa rigidly to the DM (not via these bands)")
    ax1.legend(frameon=False)
    ax1.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT, dpi=140)
    print("wrote %s" % OUT)
    print("  N(E_F) = %.6f e/atom  (target neutral 4.0)" % n_at_ef)
    gap_lo = levels[levels < EF].max()
    gap_hi = levels[levels > EF].min()
    print("  nearest levels around E_F: %.3f (occ) | E_F=%.3f | %.3f (unocc)"
          % (gap_lo, EF, gap_hi))
    print("  => gap ~%.2f eV, E_F sits inside it" % (gap_hi - gap_lo))


if __name__ == "__main__":
    main()
