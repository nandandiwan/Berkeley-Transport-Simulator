#!/usr/bin/env python3
"""Phase 3: land the equilibrium n(z) match vs QATK, given the converged H.

No Poisson. Uses Berkeley's electronic arc Mulliken (from the on-disk arc DM,
which is contour(QATK converged H + cached Sigma)) plus the ionized-dopant
background reference correction (doping.device_nz_with_dopant_background), and
compares to QATK's exported per-atom Mulliken.

Target: max|Δn| ~ 0.05 me/atom (baseline arc residual is 0.34 me).

Run:
    PYTHONPATH="$PWD:$PWD/negf:$PWD/poisson" \
      ~/miniforge3/envs/kwant/bin/python tests/diagnostics/probe_pn_nz_match.py
"""
from __future__ import annotations

import json

import numpy as np

from doping import device_nz_with_dopant_background

DATA = "data/TB_pn_junction_2e19_ozakiM64"
META2 = "data/TB_pn_junction_2e19/metadata.json"  # has doping slabs / junction
ORBS_PER_ATOM = 10


def ksum_diag_per_atom(P_kstack, kw):
    w = np.asarray(kw, float)
    w = w / w.sum()
    P = np.einsum("k,kij->ij", w, P_kstack)
    return np.real(np.diag(P)).reshape(-1, ORBS_PER_ATOM).sum(1)


def main():
    kw = np.load(f"{DATA}/kweights_xy.npy")
    n_arc = ksum_diag_per_atom(np.load(f"{DATA}/density_matrix_kstack_arc.npy"), kw)
    mq = np.load(f"{DATA}/mulliken_qatk_per_atom.npy")
    z = np.load(f"{DATA}/central_coords_angstrom.npy")[:, 2]

    m2 = json.loads(open(META2).read())
    slabs = m2["doping_slabs_angstrom"]
    z_jun = float(slabs["n_type"][0])                       # p/n boundary ~70.6 A
    mag = abs(float(m2["doping_compensation_per_atom"]["n_type"]))  # 4.0039e-4
    NdNa = np.where(z < z_jun, -mag, +mag)                  # p-side <0, n-side >0

    n_corr = device_nz_with_dopant_background(
        n_arc, NdNa, z, z_jun, n_neutral=4.0, junction_window_ang=6.0)

    def stats(tag, n):
        d = (n - mq) * 1e3
        print(f"  {tag:<34s} max|Δn|={np.max(np.abs(d)):7.4f}  "
              f"rms={np.sqrt(np.mean(d**2)):7.4f}  "
              f"L_end={d[0]:+.3f}  R_end={d[-1]:+.3f} me")

    print("=" * 70)
    print("PN 2e19 Ozaki-M64 equilibrium n(z) vs QATK Mulliken (given converged H)")
    print(f"  junction z = {z_jun:.3f} A   |NdNa| = {mag*1e3:.4f} me/atom")
    print("-" * 70)
    stats("arc (electronic only)", n_arc)
    stats("arc + NdNa (naive, double-counts)", n_arc + NdNa)
    stats("4 + NdNa (flat, sharp junction)", 4.0 + NdNa)
    stats("arc + dopant reference correction", n_corr)
    print("=" * 70)
    # where does the residual live?
    d = (n_corr - mq) * 1e3
    worst = np.argsort(-np.abs(d))[:5]
    print("  largest residual atoms (idx, z, Δn me):")
    for i in worst:
        print(f"    atom {i:3d}  z={z[i]:7.2f}  Δn={d[i]:+.4f}  "
              f"(|z-z_jun|={abs(z[i]-z_jun):5.1f})")


if __name__ == "__main__":
    main()
