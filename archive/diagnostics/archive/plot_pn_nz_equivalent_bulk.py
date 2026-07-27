#!/usr/bin/env python3
"""n(z) match: QATK vs Berkeley equivalent-bulk device DM (no Poisson).

Reproduces QATK's ``calculateDensityMatrix`` two-probe boundary construction from
the converged H: fill every principal layer with the isolated doped bulk-electrode
DM (the equivalent-bulk carrier density QATK injects at the contacts), and overwrite
the metallurgical-junction PL with the electronic contour (arc) for the depletion dip.

Curves:
  * QATK Mulliken (reference)
  * equivalent-bulk + arc@junction  (the construction)
  * arc only                        (finite-device open-boundary artifact at contacts)
  * tiled bulk only                 (no junction depletion -> sharp step)

Run:
    PYTHONPATH="$PWD:$PWD/negf:$PWD/poisson" \
      ~/miniforge3/envs/kwant/bin/python tests/diagnostics/plot_pn_nz_equivalent_bulk.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from negf_si import equivalent_bulk_device_dm, mulliken_atom_from_kweighted_dm

DATA = Path("data/TB_pn_junction_2e19_ozakiM64")
BULK = DATA / "equivalent_bulk_electrode_dm"
META2 = Path("data/TB_pn_junction_2e19/metadata.json")
OUT = Path("tests/diagnostics/plots/pn_nz_equivalent_bulk.png")
OPA = 10
PL_ORB = 80


def main():
    S = np.load(DATA / "S_device_kstack_DM.npy")
    kw = np.load(DATA / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()
    z = np.load(DATA / "central_coords_angstrom.npy")[:, 2]
    mq = np.load(DATA / "mulliken_qatk_per_atom.npy")

    P_arc = np.load(DATA / "density_matrix_kstack_arc.npy")
    DL = np.load(BULK / "L" / "density_matrix_kstack.npy")
    DR = np.load(BULK / "R" / "density_matrix_kstack.npy")

    z_jun = float(json.loads(META2.read_text())["doping_slabs_angstrom"]["n_type"][0])

    P_eqb = equivalent_bulk_device_dm(
        P_arc, DL, DR, z, z_jun, pl_orb=PL_ORB, orbs_per_atom=OPA)
    # tiled-bulk-only reference: real p/n split, junction_half_pl=-1 so NO PL takes
    # the arc -> pure tiled bulk everywhere (sharp step at the junction).
    P_bulk = equivalent_bulk_device_dm(
        P_arc, DL, DR, z, z_jun, pl_orb=PL_ORB, orbs_per_atom=OPA,
        junction_half_pl=-1)

    n_arc = mulliken_atom_from_kweighted_dm(P_arc, S, kw, orbs_per_atom=OPA)
    n_eqb = mulliken_atom_from_kweighted_dm(P_eqb, S, kw, orbs_per_atom=OPA)
    n_bulk = mulliken_atom_from_kweighted_dm(P_bulk, S, kw, orbs_per_atom=OPA)

    def mx(n):
        return np.max(np.abs(n - mq)) * 1e3

    o = np.argsort(z)
    zc = z[o]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(9, 6.8), sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1]})

    ax0.axvline(z_jun, color="0.75", lw=1.0, ls=":", label="p/n junction")
    ax0.plot(zc, (mq - 4.0)[o] * 1e3, "-", color="#111111", lw=2.8,
             label="QuantumATK", zorder=5)
    ax0.plot(zc, (n_eqb - 4.0)[o] * 1e3, "--", color="#d1495b", lw=1.9,
             label="equiv-bulk + arc@junction  (max |Δ|=%.3f me)" % mx(n_eqb),
             zorder=4)
    ax0.plot(zc, (n_arc - 4.0)[o] * 1e3, "-", color="#66a5ad", lw=1.3, alpha=0.9,
             label="arc only  (max |Δ|=%.3f me)" % mx(n_arc), zorder=2)
    ax0.plot(zc, (n_bulk - 4.0)[o] * 1e3, ":", color="#8a6d3b", lw=1.3, alpha=0.9,
             label="tiled bulk only  (max |Δ|=%.3f me)" % mx(n_bulk), zorder=1)
    ax0.set_ylabel("n(z) − 4  (me/atom)")
    ax0.set_title("Si PN junction (2e19, Ozaki M64) — equilibrium n(z) vs QuantumATK\n"
                  "equivalent-bulk two-probe boundary DM (given converged H, no Poisson)")
    ax0.legend(loc="center", frameon=False, fontsize=8.5)
    ax0.grid(alpha=0.25)

    d_eqb = (n_eqb - mq)[o] * 1e3
    d_arc = (n_arc - mq)[o] * 1e3
    ax1.axvline(z_jun, color="0.75", lw=1.0, ls=":")
    ax1.axhline(0.0, color="0.6", lw=0.6)
    ax1.plot(zc, d_arc, "-", color="#66a5ad", lw=1.0, alpha=0.8, label="arc only")
    ax1.plot(zc, d_eqb, "-", color="#d1495b", lw=1.9, label="equiv-bulk + arc")
    ax1.fill_between(zc, d_eqb, 0.0, color="#d1495b", alpha=0.15)
    ax1.set_xlabel("z  (Å)")
    ax1.set_ylabel("Δn = Berkeley − QATK\n(me/atom)")
    ax1.legend(loc="upper center", ncol=2, frameon=False, fontsize=8)
    ax1.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print("wrote %s" % OUT)
    print("  arc only                 max|Δn| = %.4f me" % mx(n_arc))
    print("  tiled bulk only          max|Δn| = %.4f me" % mx(n_bulk))
    print("  equiv-bulk + arc@junc    max|Δn| = %.4f me" % mx(n_eqb))
    worst = np.argsort(-np.abs(n_eqb - mq))[:4]
    print("  largest residual atoms (equiv-bulk):")
    for i in worst:
        print("    atom %3d  z=%7.2f  Δn=%+.4f me" % (i, z[i], (n_eqb[i] - mq[i]) * 1e3))


if __name__ == "__main__":
    main()
