#!/usr/bin/env python3
"""How QATK 'injects' the +/-NdNa: rigid doping of the electrode DM, not band-filling.

Decomposes QATK's doped bulk-electrode density matrix as
    D_QATK  =  neutral band-fill  +  real-space TB coherence Δ  +  rigid doping
and shows the per-orbital doping distribution (the ∓0.4 me/atom charge QATK adds by
hand, concentrated on the valence sp orbitals). E_F is in the gap so band-filling
gives exactly 4.000; the ±NdNa is a compensation charge imposed on the electrode DM
and grafted onto the device extension as the two-probe boundary condition -- that
boundary graft is the 'charge injection'.

Run:
    PYTHONPATH="$PWD:$PWD/negf:$PWD/poisson" \
      ~/miniforge3/envs/kwant/bin/python tests/diagnostics/plot_pn_charge_injection.py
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
OUT = Path("tests/diagnostics/plots/pn_charge_injection.png")


def bandfill_diag(side, nkz=120):
    b = BULK / side
    Hpl = np.load(b / f"H_lead_{side}_kstack.npy") * HART
    Vpl = np.load(b / f"V_lead_{side}_kstack.npy") * HART
    kw = np.load(b / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()
    kzs = np.linspace(-np.pi, np.pi, nkz, endpoint=False)
    Dd = np.zeros((16, 80))
    for ik in range(16):
        acc = np.zeros(80)
        for kz in kzs:
            Hk = Hpl[ik] + Vpl[ik] * np.exp(1j * kz) + Vpl[ik].conj().T * np.exp(-1j * kz)
            w, V = np.linalg.eigh(0.5 * (Hk + Hk.conj().T))
            f = 1.0 / (1.0 + np.exp(np.clip((w - EF) / KT, -100, 100)))
            acc += np.real(np.einsum("oi,i,oi->o", V, 2.0 * f, V.conj())) / nkz
        Dd[ik] = acc
    return np.einsum("k,ko->o", kw, Dd)[:40]


def qatk_elec_diag(side):
    Dq = np.load(BULK / side / "density_matrix_kstack.npy")
    kw = np.load(BULK / side / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()
    return np.real(np.diag(np.einsum("k,kij->ij", kw, Dq)))


def main():
    bfL, bfR = bandfill_diag("L"), bandfill_diag("R")
    qL, qR = qatk_elec_diag("L"), qatk_elec_diag("R")
    rawL, rawR = qL - bfL, qR - bfR                # coherence + doping
    coherence = 0.5 * (rawL + rawR)                # common part (doping cancels)
    doping = 0.5 * (rawR - rawL)                   # pure doping (coherence cancels)

    orb = np.arange(OPA)
    labels = ["s", "px", "py", "pz", "d", "d", "d", "d", "d", "s*"]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))

    # (a) per-atom charge bar: neutral -> +coherence(=0) -> +doping
    a = ax[0]
    cats = ["neutral\nband-fill", "+ coherence Δ\n(traceless)", "+ rigid doping\n= QATK"]
    nvals = [bfR.reshape(4, OPA).sum(1).mean(),
             (bfR + coherence).reshape(4, OPA).sum(1).mean(),
             qR.reshape(4, OPA).sum(1).mean()]
    a.bar(cats, np.array(nvals) - 4.0, color=["#334e68", "#edae49", "#3a7d44"])
    a.axhline(0, color="0.6", lw=0.6)
    a.set_ylabel("n − 4  (e/atom), n-electrode")
    a.set_title("(a) decomposition of QATK electrode charge\n"
                "coherence is traceless; only rigid doping moves charge")
    for i, v in enumerate(nvals):
        a.text(i, (v - 4.0) + (2e-5 if v >= 4 else -3e-5), "%.4f" % v,
               ha="center", fontsize=8.5)
    a.grid(alpha=0.25, axis="y")

    # (b) per-orbital doping distribution (how the +/-0.4 me is placed)
    b = ax[1]
    b.bar(orb, doping[:OPA] * 1e3, color="#3a7d44")
    b.axhline(0, color="0.6", lw=0.6)
    b.set_xticks(orb)
    b.set_xticklabels(labels, fontsize=8)
    b.set_xlabel("orbital (sp3d5s*)")
    b.set_ylabel("doping charge (me), n-electrode atom")
    b.set_title("(b) rigid doping distribution per orbital\n"
                "sum = +0.40 me/atom (= NdNa), on valence s/p")
    b.text(0.5, 0.92, "Σ = +%.3f me/atom" % (doping[:OPA].sum() * 1e3),
           transform=b.transAxes, ha="center", fontsize=9, color="#3a7d44")
    b.grid(alpha=0.25, axis="y")

    # (c) coherence vs doping magnitude per orbital (log) -- coherence dominates F-norm
    c = ax[2]
    width = 0.4
    c.bar(orb - width / 2, np.abs(coherence[:OPA]) * 1e3, width,
          label="coherence Δ (doping-indep.)", color="#edae49")
    c.bar(orb + width / 2, np.abs(doping[:OPA]) * 1e3, width,
          label="rigid doping", color="#3a7d44")
    c.set_yscale("log")
    c.set_xticks(orb)
    c.set_xticklabels(labels, fontsize=8)
    c.set_xlabel("orbital")
    c.set_ylabel("|charge| per orbital (me)")
    c.set_title("(c) coherence (±15 me) ≫ doping (±0.1 me) per orbital\n"
                "both sum differently: Δ→0/atom, doping→±0.40/atom")
    c.legend(frameon=False, fontsize=8.5)
    c.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(OUT, dpi=140)
    print("wrote %s" % OUT)
    print("  neutral band-fill n-elec /atom = %.6f" % bfR.reshape(4, OPA).sum(1).mean())
    print("  QATK n-elec /atom              = %.6f" % qR.reshape(4, OPA).sum(1).mean())
    print("  coherence Δ /atom (traceless)  = %.6f" % coherence.reshape(4, OPA).sum(1).mean())
    print("  rigid doping /atom             = %+.6f  (NdNa target +4.0e-4)"
          % doping.reshape(4, OPA).sum(1).mean())
    print("  doping per orbital (me): %s" % np.round(doping[:OPA] * 1e3, 3))


if __name__ == "__main__":
    main()
