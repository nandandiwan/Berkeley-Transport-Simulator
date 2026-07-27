"""Test: swap H_dev's lead-extension with pure-bulk lead H, re-run Berkeley NEGF.

Uses Berkeley's OzakiContour to regenerate the contour weights (kT,mu)
matching the cached Sigma's contour points.
"""
from __future__ import annotations
import sys
from pathlib import Path
import json

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from energy_integration import OzakiContour

DATA = ROOT / "data" / "TB_pn_junction_2e19"
NEW = Path("/tmp/qatk_pn_ozaki_M64")
PURE = Path("/tmp/qatk_lead_principal")


def _build_atom_offsets(n_atoms, n_orb):
    return np.linspace(0, n_orb, n_atoms + 1).astype(int)


def _mulliken_per_atom(DM_real, S_avg, atom_offsets):
    """Apply Berkeley's Mulliken formula (with hermitization).

    n_o = 1/2 - (1/(2 pi)) Im[(Gint S + S Gint)_oo]
    Sum per-atom blocks.
    """
    occ = np.zeros(len(atom_offsets) - 1)
    for a in range(len(atom_offsets) - 1):
        i, j = atom_offsets[a], atom_offsets[a + 1]
        occ[a] = float(np.real(np.trace(DM_real[i:j, i:j] @ S_avg[i:j, i:j])))
    return occ


def _density_matrix_from_contour(H_per_k, S_per_k, sigL, sigR, contour, n_lead, kweights=None):
    """Compute the equilibrium DM via the Padé Ozaki residue sum.

    DM = -(1/pi) Im sum_p w_p G(z_p)   followed by Hermitisation.
    Use cached SigmaL/R: shape (n_k, n_E, n_lead, n_lead).
    """
    z_p, w_p = contour.points_and_weights()
    n_k = H_per_k.shape[0]
    n_orb = H_per_k.shape[1]
    if kweights is None:
        kweights = np.ones(n_k) / n_k
    DM = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for ik in range(n_k):
        Hk = H_per_k[ik]
        Sk = S_per_k[ik]
        for iE, z in enumerate(z_p):
            zSmH = z * Sk - Hk
            zSmH[:n_lead, :n_lead] -= sigL[ik, iE]
            zSmH[-n_lead:, -n_lead:] -= sigR[ik, iE]
            G = np.linalg.inv(zSmH)
            DM += kweights[ik] * w_p[iE] * G
    # Hermitise: D = (D + D^dag)/2 (in mulliken sense via S below)
    return DM


def _mulliken_with_baseline(DM_complex, S_avg, atom_offsets, baseline=0.5,
                             spin_factor=2.0):
    """Berkeley's exact Mulliken: n_o = baseline - 1/(2 pi) Im[(GS + SG)_oo]."""
    GS = DM_complex @ S_avg
    SG = S_avg @ DM_complex
    extras = -1.0/(2.0*np.pi) * np.imag(GS + SG)
    diag = np.diag(extras)  # per-orbital correction
    occ = np.zeros(len(atom_offsets) - 1)
    for a in range(len(atom_offsets) - 1):
        i, j = atom_offsets[a], atom_offsets[a + 1]
        occ[a] = spin_factor * (
            (j - i) * baseline + float(np.sum(diag[i:j])))
    return occ


def main():
    H_dev = np.load(DATA / "H_device_kstack.npy")
    S_dev = np.load(DATA / "S_device_kstack.npy")
    H_L_pure = np.load(PURE / "H_lead_L_kstack.npy")
    H_R_pure = np.load(PURE / "H_lead_R_kstack.npy")
    qsigL = np.load(NEW / "qatk_sigma_L.npy")
    qsigR = np.load(NEW / "qatk_sigma_R.npy")
    qE = np.load(NEW / "qatk_sigma_contour_E.npy")
    qatk_DM = np.load(NEW / "density_matrix_kstack.npy")
    kw = np.load(NEW / "kweights_xy.npy")

    meta = json.loads((NEW / "contour_metadata.json").read_text())
    Ef = meta["Ef_eV"]
    Vbi = meta["Vbi_V"]
    M = meta["M"]
    baseline = meta["baseline_per_orbital"]
    print(f"Ef = {Ef:.6f} eV, Vbi = {Vbi:.4f} V, M = {M}")

    # Reference: QATK Mulliken from cached DM
    n_at = 104
    n_k = H_dev.shape[0]
    n_orb = H_dev.shape[1]
    n_lead = 80
    atom_offsets = _build_atom_offsets(n_at, n_orb)
    S_avg = (S_dev * kw[:, None, None]).sum(axis=0)

    # The contour was generated to match the QATK SCF run; its mu is Ef
    # in the ?-gauge.  qatk_pn_ozaki_scf.py used contour at mu = Ef,
    # kT = 300 K * kB.
    kT = 0.0258520
    contour = OzakiContour(mu=Ef, kT=kT, n_poles=int(M))
    z_p_b, w_p_b = contour.points_and_weights()
    z_p_b_centered = z_p_b - Ef  # centered-gauge; cached qE may be in different gauge
    print(f"Berkeley contour: z_p[:3] = {z_p_b[:3]}")
    print(f"Cached qE      : qE[:3]  = {qE[:3]}")
    # The cached qE seems to have shifted real part: qE.real = 0.0567 = Vbi/2 ?
    # Check: Ef - Vbi/2 = 0.5787 - 0.5220 = 0.0567 -> matches!
    # So cached qE is in "L-lead gauge" (Ef shifted by -Vbi/2).
    # Berkeley uses centered gauge: qE.real = 0.5787 (Ef itself).
    # Difference = Vbi/2 = -0.522 V
    print(f"  Ef - Vbi/2 = {Ef - Vbi/2:.4f}, cached qE.real = {qE[0].real:.4f} -> match? {abs(Ef - Vbi/2 - qE[0].real) < 1e-5}")

    # Use the cached qE directly (since cached Sigma is at those energies).
    # Berkeley's gauge: H_dev as cached has phi_QATK applied (?). Let's just
    # try both and see which gives good density.

    print("\nCompute Berkeley DM using cached qE + Sigma cache...", flush=True)
    print(f"  n_k={n_k}, n_orb={n_orb}, n_E={qE.shape[0]}, "
          f"n_lead={n_lead}", flush=True)
    DM_orig = np.zeros((n_orb, n_orb), dtype=np.complex128)
    DM_swap = np.zeros((n_orb, n_orb), dtype=np.complex128)
    import time
    t0 = time.time()
    for ik in range(n_k):
        H_o = H_dev[ik]
        S_o = S_dev[ik]
        H_s = H_dev[ik].copy()
        H_s[:n_lead, :n_lead] = H_L_pure[ik]
        H_s[-n_lead:, -n_lead:] = H_R_pure[ik]
        for iE in range(qE.shape[0]):
            z = qE[iE]
            w = w_p_b[iE]
            zSmH_o = z * S_o - H_o
            zSmH_s = z * S_o - H_s
            zSmH_o[:n_lead, :n_lead] -= qsigL[ik, iE]
            zSmH_o[-n_lead:, -n_lead:] -= qsigR[ik, iE]
            zSmH_s[:n_lead, :n_lead] -= qsigL[ik, iE]
            zSmH_s[-n_lead:, -n_lead:] -= qsigR[ik, iE]
            G_o = np.linalg.inv(zSmH_o)
            G_s = np.linalg.inv(zSmH_s)
            DM_orig += kw[ik] * w * G_o
            DM_swap += kw[ik] * w * G_s
        print(f"    ik={ik+1}/{n_k} done, elapsed={time.time()-t0:.1f}s",
              flush=True)

    occ_orig = _mulliken_with_baseline(DM_orig, S_avg, atom_offsets, baseline)
    occ_swap = _mulliken_with_baseline(DM_swap, S_avg, atom_offsets, baseline)

    # Reference QATK
    DM_qatk = (qatk_DM * kw[:, None, None]).sum(axis=0)
    occ_qatk = np.zeros(n_at)
    for a in range(n_at):
        i, j = atom_offsets[a], atom_offsets[a + 1]
        occ_qatk[a] = float(np.real(np.trace(DM_qatk[i:j, i:j] @ S_avg[i:j, i:j])))

    print(f"\n[QATK ref] atom 0: {occ_qatk[0]:.6f}, atom 51: {occ_qatk[51]:.6f}")
    print(f"[Berkeley orig] atom 0: {occ_orig[0]:.6f}, atom 51: {occ_orig[51]:.6f}")
    print(f"[Berkeley swap] atom 0: {occ_swap[0]:.6f}, atom 51: {occ_swap[51]:.6f}")

    # Residual
    err_orig = (occ_orig - occ_qatk) * 1e3
    err_swap = (occ_swap - occ_qatk) * 1e3
    print()
    print(f"max |err| Berkeley orig: {np.max(np.abs(err_orig)):.4f} me/atom")
    print(f"max |err| Berkeley swap: {np.max(np.abs(err_swap)):.4f} me/atom")
    print(f"Boundary atoms (0-7) err orig: {err_orig[:8]}")
    print(f"Boundary atoms (0-7) err swap: {err_swap[:8]}")
    print(f"Boundary atoms (96-103) err orig: {err_orig[96:]}")
    print(f"Boundary atoms (96-103) err swap: {err_swap[96:]}")

    # Plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z_atoms = np.arange(n_at)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(z_atoms, err_orig, '-o', label='Berkeley orig - QATK')
    ax.plot(z_atoms, err_swap, '-s', label='Berkeley bulk-swap - QATK')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel("atom index")
    ax.set_ylabel("density residual (me/atom)")
    ax.legend()
    ax.set_title("Effect of swapping lead-ext H to pure-bulk")
    out = ROOT / "tests" / "diagnostics" / "plots" / "berkeley_vs_qatk_bulk_swap.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=120, bbox_inches='tight')
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
