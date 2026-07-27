"""Final diagnosis plot of the boundary-artifact root cause.

Three panels:
  1. NEGF residual:  Berkeley NEGF vs QATK Mulliken @ QATK converged phi
                     -> 0.4 me/atom boundary residual.
  2. Sigma rel-err:  Berkeley Sancho-Rubio vs QATK RecursionSelfEnergy
                     (the cause of panel 1).
  3. FEM validation: phi(z) error of Berkeley FEM(QATK_EDD + per-atom doping)
                     vs phi_QATK -- shows 0.2 mV at boundary (vs 26 mV before)
                     and ~20 mV bulk = FEM-tetrahedra vs QATK-grid floor.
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

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
NEW_DIR = Path("/tmp/qatk_pn_ozaki_M64")
OUT = ROOT / "tests" / "diagnostics" / "plots" / "final_diagnosis.png"

from si_data import load_pn_junction_data
from lead_self_energy import sancho_rubio_leads_from_device_blocks


def main():
    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)
    phi_qatk = np.load(NEW_DIR / "phi_qatk_atom_V.npy")
    test_b = np.load(NEW_DIR / "berkeley_vs_qatk_M64.npz")
    err_atom_me = test_b["err_atom_me"]

    qsigL = np.load(NEW_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(NEW_DIR / "qatk_sigma_R.npy")
    qE = np.load(NEW_DIR / "qatk_sigma_contour_E.npy")
    H_dev = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev = np.load(DATA_DIR / "S_device_kstack.npy")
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
        qE.real + 0.5 * Vbi, H, S, n_lead=n_lead)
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

    fem_data = np.load(ROOT / "tests" / "diagnostics" / "plots" /
                        "fem_qatk_edd_correct.npz")
    z_fem = fem_data["z"]
    phi_qatk_fem = fem_data["phi_qatk"]
    phi_berk_fem = fem_data["phi_berk"]
    err_fem_mV = (phi_berk_fem - phi_qatk_fem) * 1000.0

    # Old Mulliken-smear FEM error (from probe_fem_smear_sigma.py result)
    OLD_BOUNDARY_SPIKE_mV = 26.0
    OLD_BULK_mV = 26.0

    fig = plt.figure(figsize=(13, 11))
    gs = fig.add_gridspec(3, 1, hspace=0.5)

    ax1 = fig.add_subplot(gs[0])
    z = np.arange(len(err_atom_me))
    ax1.axhline(0, color='k', lw=0.5)
    ax1.plot(z, err_atom_me, "C2.-", ms=4, lw=0.7,
             label="(a) Berkeley NEGF - QATK Mulliken (me/atom)")
    ax1.set_ylabel("residual (me/atom)")
    ax1.set_xlabel("atom index")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.set_title(
        f"(a) NEGF side: max residual = {np.abs(err_atom_me).max():.3f} me/atom "
        f"@ boundary -> root cause: Sancho-Rubio vs QATK RecursionSelfEnergy",
        fontsize=10)
    ax1.grid(alpha=0.3)
    ax1.text(0.02, 0.92,
             f"max |.| = {np.abs(err_atom_me).max():.3f} me/atom\n"
             f"std     = {err_atom_me.std():.3f}\n"
             f"total   = {err_atom_me.sum():+.3f} me",
             transform=ax1.transAxes, va="top", fontsize=8,
             family="monospace",
             bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))

    ax2 = fig.add_subplot(gs[1])
    Im_E = qE.imag
    ax2.semilogx(Im_E, sigL_rel, "C0.-", lw=0.8, ms=3, label="Sigma_L rel diff")
    ax2.semilogx(Im_E, sigR_rel, "C3.-", lw=0.8, ms=3, label="Sigma_R rel diff")
    ax2.axhline(1e-2, color="gray", lw=0.5, ls="--", label="1%")
    ax2.set_yscale("log")
    ax2.set_xlabel("Im(contour energy) (eV)")
    ax2.set_ylabel("|Sancho - QATK_cache| / |QATK|")
    ax2.set_title(
        f"(a) ROOT CAUSE: 1-2% Sigma gap at low Im(E) -> "
        f"propagates to 0.4 me/atom boundary residual", fontsize=10)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(alpha=0.3, which="both")
    ax2.set_ylim(1e-6, 0.1)

    ax3 = fig.add_subplot(gs[2])
    ax3.axhline(0, color='k', lw=0.4)
    ax3.axhline(OLD_BOUNDARY_SPIKE_mV, color="C7", lw=0.8, ls=":",
                label=f"OLD Mulliken-smear bulk peak = {OLD_BOUNDARY_SPIKE_mV} mV")
    ax3.axhline(-OLD_BOUNDARY_SPIKE_mV, color="C7", lw=0.8, ls=":")
    ax3.plot(z_fem, err_fem_mV, "C1.-", lw=1, ms=3,
             label=f"NEW: FEM(QATK_EDD + doping) - QATK")
    ax3.set_xlabel("z (Angstrom)")
    ax3.set_ylabel("phi error (mV)")
    ax3.legend(loc="upper right", fontsize=9)
    ax3.grid(alpha=0.3)
    ax3.set_title(
        f"(b) FEM side fix: feeding QATK EDD eliminates boundary spike\n"
        f"NEW boundary err = ({err_fem_mV[0]:+.2f}, {err_fem_mV[-1]:+.2f}) mV  "
        f"(was ~26 mV with spike); bulk = {np.abs(err_fem_mV[5:-5]).max():.1f} mV "
        f"(FEM-tet vs QATK-grid floor)", fontsize=10)

    fig.suptitle(
        "PN-junction artifact diagnosis: NEGF (top 2) and FEM (bottom)",
        fontsize=11, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(OUT, dpi=130, bbox_inches='tight')
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
