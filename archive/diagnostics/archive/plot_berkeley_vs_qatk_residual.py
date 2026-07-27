"""Plot the Berkeley NEGF vs QATK Mulliken residual.

The residual is concentrated at the LEAD-DEVICE INTERFACE (atoms 0..7 and
96..103).  Bulk atoms are 1-2 orders of magnitude smaller.  This points
to the Sigma boundary convention as the remaining source of mismatch.
"""
from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NEW_DIR = Path("/tmp/qatk_pn_ozaki_M64")
OUT_DIR = Path(__file__).resolve().parents[2] / \
    "diagnostics" / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    data = np.load(NEW_DIR / "berkeley_vs_qatk_M64.npz")
    phi = data["phi_qatk"]
    n_qatk = data["n_qatk_atom"]
    n_berk = data["n_berkeley_atom"]
    err = data["err_atom_me"]
    Vbi = float(data["Vbi"])

    z = np.arange(len(phi))

    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5),
                              sharex=True,
                              gridspec_kw={"height_ratios": [1.4, 1.4, 1.0]})

    ax = axes[0]
    ax.plot(z, phi, "C0-", lw=1.2, label="phi(z) [V]")
    ax.set_ylabel("phi (V)", color="C0")
    ax.tick_params(axis='y', labelcolor='C0')
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(z, n_qatk, "C3.-", ms=4, lw=0.8,
             label=f"QATK Mulliken (Ozaki M=64)")
    ax2.set_ylabel("Mulliken (e/atom)", color="C3")
    ax2.tick_params(axis='y', labelcolor='C3')
    ax.set_title(f"QATK reference (Ozaki M=64 SCF) -- "
                 f"Vbi = {Vbi:+.4f} V, 416 e total")
    ax.legend(loc="upper left", fontsize=9)
    ax2.legend(loc="upper right", fontsize=9)

    ax = axes[1]
    ax.axhline(0, color="k", lw=0.5)
    ax.plot(z, err, "C2.-", ms=5, lw=0.8,
            label="Berkeley NEGF - QATK Mulliken (me/atom)")
    ax.set_ylabel("residual (me/atom)")
    ax.set_title(f"Forward-pass residual: Berkeley NEGF (Pade Ozaki M=64) "
                 f"+ QATK Sigma + QATK phi  vs  QATK Mulliken")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)
    ax.text(0.02, 0.95,
            f"max |.| = {np.abs(err).max():.4f} me/atom\n"
            f"std     = {err.std():.4f} me/atom\n"
            f"total   = {err.sum():+.4f} me",
            transform=ax.transAxes, va="top", fontsize=9,
            family="monospace",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))

    ax = axes[2]
    ax.axhline(0, color="k", lw=0.5)
    ax.semilogy(z, np.abs(err), "C1.-", ms=4, lw=0.7,
                label="|residual| (me/atom, log scale)")
    ax.set_ylabel("|residual| (me/atom)")
    ax.set_xlabel("atom index")
    ax.legend(loc="lower center", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    ax.set_xlim(-1, len(z))

    fig.suptitle("Berkeley NEGF vs QATK Mulliken: Same Pade Ozaki M=64 "
                 "self-consistent state",
                 y=0.995, fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = OUT_DIR / "berkeley_vs_qatk_residual.png"
    plt.savefig(out_path, dpi=140)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
