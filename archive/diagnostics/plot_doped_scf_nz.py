"""Plot the converged doped-SCF electron density n(z) vs QATK.

Reads the arrays saved by ``probe_doped_scf.py`` (``berk_scf_n_atom.npy``,
``berk_scf_phi_atom_V.npy``) and the QATK reference, and renders a two-panel
figure: n(z)-4 (Berkeley SCF vs QATK, with the ±NdNa background) and the
per-atom residual. Run after probe_doped_scf.py:

    python tests/diagnostics/plot_doped_scf_nz.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = (Path(__file__).resolve().parents[2]
        / "data" / "TB_pn_junction_2e19_Vbias_p0p0000V")


def main() -> None:
    z = np.load(DATA / "central_coords_angstrom.npy")[:, 2]
    o = np.argsort(z)
    z = z[o]
    mq = np.load(DATA / "mulliken_qatk_per_atom.npy")[o]
    n_b = np.load(DATA / "berk_scf_n_atom.npy")[o]

    meta = json.loads((DATA / "metadata.json").read_text())
    comp = meta["doping_compensation_per_atom"]
    zj = float(meta["junction_z_angstrom"])
    NdNa = np.where(z < zj, comp["p_type"], comp["n_type"])

    me = lambda x: (x - 4.0) * 1e3          # electrons -> me/atom from neutral
    resid = (n_b - mq) * 1e3
    rms = float(np.sqrt(np.mean(resid ** 2)))
    mx = float(np.abs(resid).max())

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(8.5, 6.0), sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08})

    ax.axhline(0, color="0.85", lw=0.8, zorder=0)
    ax.axvline(zj, color="0.85", lw=0.8, zorder=0)
    ax.plot(z, NdNa * 1e3, ":", color="0.55", lw=1.2,
            label=r"$\pm N_{\rm d/a}$ (ionized dopant)")
    ax.plot(z, me(mq), "o-", ms=3.5, lw=1.0, color="#222222", label="QATK")
    ax.plot(z, me(n_b), "s-", ms=3.0, lw=1.0, color="#d1495b",
            label="Berkeley SCF (equiv-bulk graft)")
    ax.set_ylabel(r"$n(z)-4$  (me / atom)")
    ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title(
        f"Doped PN junction  n(z):  Berkeley SCF vs QATK      "
        f"(rms {rms:.3f} me,  max {mx:.3f} me)", fontsize=10)

    axr.axhline(0, color="0.85", lw=0.8)
    axr.axvline(zj, color="0.85", lw=0.8)
    axr.plot(z, resid, "-", lw=1.0, color="#30638e")
    axr.fill_between(z, resid, 0, color="#30638e", alpha=0.15)
    axr.set_ylabel(r"$\Delta n$ (me)")
    axr.set_xlabel(r"$z$ (Å)")
    axr.set_ylim(-max(0.15, mx * 1.2), max(0.15, mx * 1.2))

    out = Path(__file__).resolve().parent / "doped_scf_nz_vs_qatk.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"n(z) vs QATK  rms={rms:.4f} me  max={mx:.4f} me")
    print(f"figure -> {out}")


if __name__ == "__main__":
    main()
