#!/usr/bin/env python3
"""Overlay figure: QATK n(z) vs Berkeley (arc + ionized-dopant correction).

No Poisson. Uses the on-disk arc DM (contour of QATK's converged H + cached
Sigma) and doping.device_nz_with_dopant_background, comparing to QATK's exported
per-atom Mulliken.

Run:
    PYTHONPATH="$PWD:$PWD/negf:$PWD/poisson" \
      ~/miniforge3/envs/kwant/bin/python tests/diagnostics/plot_pn_nz_match.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from doping import device_nz_with_dopant_background

DATA = Path("data/TB_pn_junction_2e19_ozakiM64")
META2 = Path("data/TB_pn_junction_2e19/metadata.json")
OUT = Path("tests/diagnostics/plots/pn_nz_match.png")
OPA = 10


def ksum_diag_per_atom(P_kstack, kw):
    w = np.asarray(kw, float)
    w = w / w.sum()
    P = np.einsum("k,kij->ij", w, P_kstack)
    return np.real(np.diag(P)).reshape(-1, OPA).sum(1)


def main():
    kw = np.load(DATA / "kweights_xy.npy")
    n_arc = ksum_diag_per_atom(np.load(DATA / "density_matrix_kstack_arc.npy"), kw)
    mq = np.load(DATA / "mulliken_qatk_per_atom.npy")
    z = np.load(DATA / "central_coords_angstrom.npy")[:, 2]

    m2 = json.loads(META2.read_text())
    z_jun = float(m2["doping_slabs_angstrom"]["n_type"][0])
    mag = abs(float(m2["doping_compensation_per_atom"]["n_type"]))
    NdNa = np.where(z < z_jun, -mag, +mag)

    n_corr = device_nz_with_dopant_background(
        n_arc, NdNa, z, z_jun, n_neutral=4.0, junction_window_ang=6.0)

    o = np.argsort(z)
    zc = z[o]
    dn_corr = (n_corr - mq)[o] * 1e3
    dn_arc = (n_arc - mq)[o] * 1e3
    max_corr = np.max(np.abs(dn_corr))
    max_arc = np.max(np.abs(dn_arc))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(9, 6.5), sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1]})

    # ---- overlay: n(z) as deviation from neutral (me/atom) ----
    ax0.axvline(z_jun, color="0.75", lw=1.0, ls=":", label="p/n junction")
    ax0.plot(zc, (mq - 4.0)[o] * 1e3, "-", color="#111111", lw=2.6,
             label="QuantumATK", zorder=3)
    ax0.plot(zc, (n_corr - 4.0)[o] * 1e3, "--", color="#d1495b", lw=1.8,
             label="Berkeley: arc + dopant  (max |Δ| = %.3f me)" % max_corr,
             zorder=4)
    ax0.plot(zc, (n_arc - 4.0)[o] * 1e3, "-", color="#66a5ad", lw=1.3,
             alpha=0.9, label="Berkeley: arc only  (max |Δ| = %.3f me)" % max_arc,
             zorder=2)
    ax0.set_ylabel("n(z) − 4  (me/atom)")
    ax0.set_title("Si PN junction (2e19, Ozaki M64) — equilibrium n(z) vs QuantumATK\n"
                  "given QuantumATK's converged Hamiltonian (no Poisson)")
    ax0.legend(loc="center", frameon=False, fontsize=9)
    ax0.grid(alpha=0.25)

    # ---- residual ----
    ax1.axvline(z_jun, color="0.75", lw=1.0, ls=":")
    ax1.axhline(0.0, color="0.6", lw=0.6)
    ax1.plot(zc, dn_arc, "-", color="#66a5ad", lw=1.0, alpha=0.8,
             label="arc only")
    ax1.plot(zc, dn_corr, "-", color="#d1495b", lw=1.8, label="arc + dopant")
    ax1.fill_between(zc, dn_corr, 0.0, color="#d1495b", alpha=0.15)
    ax1.set_xlabel("z  (Å)")
    ax1.set_ylabel("Δn = Berkeley − QATK\n(me/atom)")
    ax1.legend(loc="upper center", ncol=2, frameon=False, fontsize=8)
    ax1.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print("wrote %s" % OUT)
    print("  arc only         max|Δn| = %.4f me" % max_arc)
    print("  arc + dopant     max|Δn| = %.4f me" % max_corr)


if __name__ == "__main__":
    main()
