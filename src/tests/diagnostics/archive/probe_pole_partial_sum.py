"""Per-pole partial-sum convergence: accumulate the M=256 Ozaki sum
pole-by-pole and watch the total electron count. If it converges by
pole 64 and stays put, the formula is right and M=128/256 should
match QATK better, not worse. Any divergence after pole 64 is the
numerical bug.

We DO NOT use upper_arc_equilibrium_population_recursive to keep this
self-contained; we just compute G(z_p) directly in dense form with the
cached Sigma, and accumulate the Mulliken trace.
"""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from energy_integration import OzakiContour, ozaki_poles_and_weights
from negf_functions import KT
from si_data import load_pn_junction_data


CACHE = Path("/tmp/sigma_M256/run")
DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"


def main():
    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)
    opa = int(data.orbs_per_atom or 10)
    phi_q = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    Vbi = float(phi_q[-8:].mean() - phi_q[:8].mean())

    H_dev_k = np.load(DATA_DIR / "H_device_kstack.npy").astype(np.complex128)
    S_dev_k = np.load(DATA_DIR / "S_device_kstack.npy").astype(np.complex128)
    kweights = np.load(DATA_DIR / "kweights_xy.npy").astype(float)

    qsigL = np.load(CACHE / "qatk_sigma_L.npy")
    qsigR = np.load(CACHE / "qatk_sigma_R.npy")

    n_k = H_dev_k.shape[0]
    n_orb = H_dev_k.shape[1]
    n_lead = qsigL.shape[2]
    n_atoms = n_orb // opa

    M = 256
    oc = OzakiContour(mu=Ef, kT=KT, n_poles=M)
    cE, cw = oc.points_and_weights()

    phi_orb_qatk = np.repeat(phi_q, opa)
    phi_orb_cen = (phi_orb_qatk - 0.5 * Vbi).astype(np.complex128)

    # Accumulate Gint and total electrons after each pole
    Ms_track = [16, 32, 48, 64, 96, 128, 160, 192, 224, 256]

    # For per-pole tracking we must integrate per-k separately
    Gint_per_k_diag = np.zeros((n_k, n_orb), dtype=np.complex128)
    n_total_track = []
    pole_logs = []

    for ip in range(M):
        z = cE[ip]
        w = cw[ip]
        contrib_diag_k = np.zeros((n_k, n_orb), dtype=np.complex128)
        for ik in range(n_k):
            H = H_dev_k[ik].copy()
            di = np.arange(n_orb)
            H[di, di] -= phi_orb_cen
            S = S_dev_k[ik]
            sigL = qsigL[ik, ip]
            sigR = qsigR[ik, ip]
            zM = z * S - H
            zM[:n_lead, :n_lead] -= sigL
            zM[-n_lead:, -n_lead:] -= sigR
            G = np.linalg.solve(zM, np.eye(n_orb, dtype=np.complex128))
            GS = G @ S
            contrib_diag_k[ik] = w * np.diag(GS)
        Gint_per_k_diag += contrib_diag_k

        # snapshot at tracked Ms
        if (ip + 1) in Ms_track:
            # Mulliken: n_o = baseline + (-Im[Gint_o] / pi)
            # Then * 2 for spin, weighted across k.
            n_orb_total = np.zeros(n_orb)
            for ik in range(n_k):
                n_o = -np.imag(Gint_per_k_diag[ik]) / np.pi + 0.5
                n_orb_total += float(kweights[ik]) * n_o
            n_orb_total = 2.0 * n_orb_total
            tot = n_orb_total.sum()
            per_atom = n_orb_total.reshape(n_atoms, opa).sum(axis=1)
            err_per_atom_max = (per_atom - 8.0).max() if False else 0.0
            print(f"  M_partial = {ip+1:>3}: total = {tot:.6f} e, "
                  f"max per-orbital = {n_orb_total.max():.4f} e, "
                  f"min = {n_orb_total.min():.4f} e")
            n_total_track.append((ip + 1, tot, n_orb_total.copy()))

    # Now show per-orbital error vs partial M
    n_orb_Q_per_atom = np.load(DATA_DIR / "mulliken_qatk_per_orbital.npy")
    n_orb_Q_flat = n_orb_Q_per_atom.flatten()
    print("\n  Per-pole-cutoff convergence (Berk - QATK), per-atom max")
    for K, tot, n_orb_total in n_total_track:
        diff = n_orb_total - n_orb_Q_flat
        per_orb = diff.reshape(n_atoms, opa)
        max_orbital = np.abs(per_orb).max(axis=0)  # per orbital across atoms
        print(f"    M={K:>3}: max|err per orb (s,px,py,pz,d…,s*)| = "
              + ' '.join(f"{x*1000:>+7.2f}" for x in max_orbital) + " me")


if __name__ == "__main__":
    main()
