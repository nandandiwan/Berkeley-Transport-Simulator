"""
Comprehensive summary of (a), (b), (c) findings for the boundary residual.

Plots:
  Panel 1: Berkeley vs QATK Mulliken residual at QATK converged phi (NEGF side).
  Panel 2: Berkeley Sancho-Rubio vs QATK RecursionSelfEnergy Sigma comparison
           at the contour points (showing 1-2% gap at low Im, vanishing at high Im).
  Panel 3: Berkeley Gaussian-smeared n(z) vs QATK grid EDD n(z) -- the FEM
           translator side spike.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from energy_integration import OzakiContour
from negf_functions import KT
from lead_self_energy import sancho_rubio_leads_from_device_blocks
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
NEW_DIR = Path("/tmp/qatk_pn_ozaki_M64")
OUT = ROOT / "tests" / "diagnostics" / "plots" / "root_cause_summary.png"


def main():
    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)
    phi_qatk = np.load(NEW_DIR / "phi_qatk_atom_V.npy")
    n_qatk_atom = np.load(NEW_DIR / "mulliken_qatk_per_atom.npy")
    H_dev = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev = np.load(DATA_DIR / "S_device_kstack.npy")
    qsigL = np.load(NEW_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(NEW_DIR / "qatk_sigma_R.npy")
    qE = np.load(NEW_DIR / "qatk_sigma_contour_E.npy")

    # Berkeley test_b residual
    test_b = np.load(NEW_DIR / "berkeley_vs_qatk_M64.npz")
    err_atom = test_b["err_atom_me"]

    # Sigma comparison at all 64 points (1 k-point)
    Vbi = float(phi_qatk[-8:].mean() - phi_qatk[:8].mean())
    n_orb = H_dev.shape[1]
    n_lead = 80
    opa = 10
    diag_idx = np.arange(n_orb)
    phi_orb_qatk = np.repeat(phi_qatk, opa)
    phi_orb_cen = (phi_orb_qatk - 0.5 * Vbi).astype(np.complex128)

    H = H_dev[0].astype(np.complex128).copy()
    H[diag_idx, diag_idx] -= phi_orb_cen
    S = S_dev[0].astype(np.complex128)
    sancho_k = sancho_rubio_leads_from_device_blocks(
        qE.real + 0.5*Vbi, H, S, n_lead=n_lead)
    sigma_fn = sancho_k.sigma_fn()

    sigL_err = np.zeros(qE.size)
    sigR_err = np.zeros(qE.size)
    sigL_norm = np.zeros(qE.size)
    sigR_norm = np.zeros(qE.size)
    for iE in range(qE.size):
        cE_at = qE[iE] + 0.5 * Vbi
        sL_brk = sigma_fn(complex(cE_at), "L")
        sR_brk = sigma_fn(complex(cE_at), "R")
        sigL_err[iE] = float(np.abs(sL_brk - qsigL[0, iE]).max())
        sigR_err[iE] = float(np.abs(sR_brk - qsigR[0, iE]).max())
        sigL_norm[iE] = float(np.abs(qsigL[0, iE]).max())
        sigR_norm[iE] = float(np.abs(qsigR[0, iE]).max())

    sigL_rel = sigL_err / np.maximum(sigL_norm, 1e-30)
    sigR_rel = sigR_err / np.maximum(sigR_norm, 1e-30)

    # FEM translator data
    cmp_data = np.load(ROOT / "tests" / "diagnostics" / "plots" /
                        "translator_compare.npz")
    qz = cmp_data["qz"]
    rho_qatk_z = cmp_data["rho_qatk_z"]
    n_berk_z = cmp_data["n_berk_z"]

    # Figure
    fig = plt.figure(figsize=(13, 10))
    gs = fig.add_gridspec(3, 1, hspace=0.42)

    # Panel 1: Mulliken residual (NEGF side)
    ax1 = fig.add_subplot(gs[0])
    z = np.arange(len(err_atom))
    ax1.axhline(0, color='k', lw=0.5)
    ax1.plot(z, err_atom, "C2.-", ms=4, lw=0.7,
             label="Berkeley NEGF - QATK Mulliken (me/atom)")
    ax1.set_ylabel("residual (me/atom)")
    ax1.set_xlabel("atom index")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.set_title(f"(a) NEGF-side: max boundary residual = {np.abs(err_atom).max():.3f} me/atom\n"
                  f"-> root cause: Berkeley Sancho-Rubio Sigma vs QATK RecursionSelfEnergy",
                  fontsize=10)
    ax1.grid(alpha=0.3)
    ax1.text(0.02, 0.95,
             f"max |.| = {np.abs(err_atom).max():.4f} me/atom\n"
             f"std     = {err_atom.std():.4f}\n"
             f"total   = {err_atom.sum():+.3f} me",
             transform=ax1.transAxes, va="top", fontsize=8,
             family="monospace",
             bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))

    # Panel 2: Sigma comparison (NEGF side root cause)
    ax2 = fig.add_subplot(gs[1])
    Im_E = qE.imag
    ax2.semilogx(Im_E, sigL_rel, "C0.-", lw=0.8, ms=3, label="Sigma_L rel diff")
    ax2.semilogx(Im_E, sigR_rel, "C3.-", lw=0.8, ms=3, label="Sigma_R rel diff")
    ax2.axhline(1e-2, color="gray", lw=0.5, ls="--", label="1% reference")
    ax2.axhline(1e-3, color="gray", lw=0.5, ls=":", label="0.1%")
    ax2.set_yscale("log")
    ax2.set_xlabel("Im(contour energy) (eV)")
    ax2.set_ylabel("|Berkeley Sancho - QATK cache| / |QATK|")
    ax2.set_title(f"(a) ROOT CAUSE: 1-2% Sigma disagreement at LOW Im(E) "
                  f"-> propagates to 0.4 me boundary error", fontsize=10)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(alpha=0.3, which="both")
    ax2.set_ylim(1e-6, 0.1)

    # Panel 3: Translator (FEM side spike)
    ax3 = fig.add_subplot(gs[2])
    ax3.plot(qz, rho_qatk_z * 1e6, "C0-", lw=1.2,
             label=f"QATK grid EDD x 1e6 (max={rho_qatk_z.max()*1e6:.2f})")
    ax3.plot(qz, n_berk_z * 1e6, "C1-", lw=1.2,
             label=f"Berkeley Gaussian smear x 1e6 (max={n_berk_z.max()*1e6:.1f})")
    ax3.axhline(0, color="k", lw=0.4)
    ax3.set_xlabel("z (Angstrom)")
    ax3.set_ylabel("z-avg n(z) [10^-6 e/A^3]")
    ax3.set_title(f"(b) FEM TRANSLATOR: Berkeley smear is "
                  f"{n_berk_z.max() / (rho_qatk_z.max() + 1e-30):.0f}x "
                  f"larger magnitude than QATK -- DIFFERENT physical quantities\n"
                  f"-> root cause: Berkeley smears Mulliken (per-atom counts), "
                  f"QATK uses spatial basis-function expansion of P", fontsize=10)
    ax3.legend(loc="lower right", fontsize=8)
    ax3.grid(alpha=0.3)

    fig.suptitle(
        "PN-junction NEGF + FEM artifact diagnosis (QATK Ozaki M=64 reference)",
        fontsize=11, y=0.995)

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(OUT, dpi=130, bbox_inches='tight')
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
