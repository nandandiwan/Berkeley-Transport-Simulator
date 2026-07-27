"""Check whether M_a is phi-independent.

If M_a is a fixed gauge fingerprint (not phi dependent), then computing
it at a DIFFERENT phi should give the same matrix.

We test 3 phi profiles, against the SAME QATK reference DM:
  phi_a = QATK converged
  phi_b = phi_qatk + uniform 200 mV shift   (changes ONLY the gauge,
                                              not the physical state)
  phi_c = phi_qatk + smooth bump (10% perturbation in junction region)

For each, we compute DM_B(phi) and the per-atom 10x10 block residual
M_a(phi) = mean_k(DM_B(phi) - DM_Q_saved). If M_a stays constant
(within rounding), it is truly phi-independent and can be precomputed
once at SCF startup.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

DATA_DIR  = ROOT / "data" / "TB_pn_junction_2e19"
DUMP_DIR  = Path("/tmp/qatk_semicircle_dump")
SIGMA_DIR = Path("/tmp/qatk_semicircle_dump_centered")
M64_DIR   = Path("/tmp/qatk_pn_ozaki_M64")


def build_DM_one_k(H, S, qsigL_k, qsigR_k, cE, cw, n_lead):
    n_orb = H.shape[0]
    Iorb = np.eye(n_orb, dtype=np.complex128)
    M_acc = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for ie in range(cE.size):
        Sf = np.zeros((n_orb, n_orb), dtype=np.complex128)
        Sf[:n_lead, :n_lead]   = qsigL_k[ie]
        Sf[-n_lead:, -n_lead:] = qsigR_k[ie]
        G = np.linalg.solve(cE[ie] * S - H - Sf, Iorb)
        M_acc += cw[ie] * G
    return (M_acc.conj().T - M_acc) / (2.0 * np.pi * 1j)


def block_M_mean(DM_B_k, P_Q_k, kw, n_atoms, opa):
    diff_avg = np.average(DM_B_k - P_Q_k, axis=0, weights=kw)
    Ma = np.zeros((n_atoms, opa, opa), dtype=np.complex128)
    for a in range(n_atoms):
        s, e = a*opa, (a+1)*opa
        Ma[a] = diff_avg[s:e, s:e]
    return Ma, Ma.mean(axis=0)


def per_atom_mulliken(DM_k, S_k, kw, n_atoms, opa):
    n_orb = DM_k.shape[1]
    n_orb_acc = np.zeros(n_orb, dtype=np.float64)
    for ik in range(DM_k.shape[0]):
        n_orb_acc += float(kw[ik]) * np.real(np.diag(DM_k[ik] @ S_k[ik]))
    return n_orb_acc.reshape(n_atoms, opa).sum(axis=1)


def main():
    H_dev_k = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev_k = np.load(DATA_DIR / "S_device_kstack.npy")
    kw      = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    phi_q   = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    n_qatk  = np.load(M64_DIR / "mulliken_qatk_per_atom.npy")
    P_Q     = np.load(M64_DIR / "density_matrix_kstack.npy")
    cE      = np.load(DUMP_DIR / "qatk_contour_E_eV.npy").astype(np.complex128)
    cw      = np.load(DUMP_DIR / "qatk_contour_W_eV.npy").astype(np.complex128)
    qsigL   = np.load(SIGMA_DIR / "qatk_sigma_L.npy")
    qsigR   = np.load(SIGMA_DIR / "qatk_sigma_R.npy")

    n_k, n_E, n_lead, _ = qsigL.shape
    n_orb   = H_dev_k.shape[1]
    opa     = 10
    n_atoms = n_orb // opa
    Vbi     = float(phi_q[-8:].mean() - phi_q[:8].mean())
    diag    = np.arange(n_orb)

    print("=" * 70)
    print("M_a phi-invariance test")
    print("=" * 70)
    print(f"  V_bi = {Vbi:+.6f} V")
    print()

    # Generate three phi profiles
    bump_z = np.exp(-((np.arange(n_atoms) - 52) / 15.0)**2)
    profiles = [
        ("phi_qatk         ", phi_q.copy()),
        ("phi_qatk + 0.2V  ", phi_q + 0.2),
        ("phi_qatk * 1.1   ", phi_q * 1.1),
        ("phi_qatk + bump  ", phi_q + 0.10 * bump_z),
        ("phi_uniform=Vbi/2", np.full_like(phi_q, 0.5 * Vbi)),
    ]

    M_means = []
    print(f"{'profile':<22s}  {'||M_mean||_F':>14s}  {'spatial spread':>15s}  "
          f"{'tr(M_mean) [me]':>17s}")
    print("-" * 78)
    for label, phi_atom in profiles:
        phi_orb_cen = (np.repeat(phi_atom, opa) - 0.5 * Vbi
                        ).astype(np.complex128)
        DM_B = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)
        for ik in range(n_k):
            H = H_dev_k[ik].astype(np.complex128).copy()
            H[diag, diag] -= phi_orb_cen
            S = S_dev_k[ik].astype(np.complex128)
            DM_B[ik] = build_DM_one_k(
                H, S, qsigL[ik], qsigR[ik], cE, cw, n_lead)
        Ma, Mm = block_M_mean(DM_B, P_Q, kw, n_atoms, opa)
        spread = np.linalg.norm(
            (Ma - Mm[None]).reshape(n_atoms, -1), axis=1).max()
        tr_me = float(np.real(np.trace(Mm))) * 1000.0
        print(f"  {label:<22s}  {np.linalg.norm(Mm):>14.4e}  "
              f"{spread:>15.4e}  {tr_me:>17.4f}")
        M_means.append((label, Mm))

    print()
    print("Pairwise differences ||M_mean(profile_i) - M_mean(phi_qatk)||_F:")
    M0 = M_means[0][1]
    for label, Mm in M_means[1:]:
        d = np.linalg.norm(Mm - M0)
        print(f"  {label:<22s} - phi_qatk       :  {d:.4e}    "
              f"(rel {d/np.linalg.norm(M0):.2%})")

    print()
    print("If all differences are ~0 (or rel << 1%), M_a is phi-independent")
    print("and can be precomputed ONCE at any reasonable phi.")
    print()
    print("Diagnostic per-orbital diag at each profile (me/orbital):")
    for label, Mm in M_means:
        d = np.real(np.diag(Mm)) * 1000.0
        print(f"  {label:<22s}  " + ", ".join(f"{x:+7.3f}" for x in d))


if __name__ == "__main__":
    main()
