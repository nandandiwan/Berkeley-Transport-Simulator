"""Pin down the origin of the per-atom gauge correction M_a.

We have one bit-exact NEGF result on the table:

    H_eff   = H_bare - phi_qatk + V_bi/2 * I        (centered gauge on H)
    z       = cE                                    (Berkeley contour at mu=Ef)
    Sigma   = QATK Sigma cache (qE = cE - V_bi/2)
    DM_B    = (Mdag - M)/(2 pi i),  M = sum_p w_p (zS - H - Sigma)^-1

This combination matches QATK (M=64 ref) bit-exactly AFTER subtracting a
per-atom 10x10 block M_a whose diagonal in [s, px, py, pz, dxy, dyz, dxz,
dx2-y2, dz2, s*] ordering is

    M_a diag (me/orb) = [+7.6, -12.3, +15.0, -12.3,
                          -0.6, -0.9, +2.1, -0.9, +1.9, +0.2]
    trace(M_a) ~= 0   (so total e is preserved)

The diag is the SAME on every atom, suggesting it is a gauge-vs-Sigma-
indexing artifact, not a physical correction.

This probe sweeps four variants:

    (A) Centered H, Sigma(qE = cE - V_bi/2)   -- our current working setup
    (B) Centered H, Sigma(z = cE)             -- treat cache energies as "z"
    (C) Left-zero H, Sigma(qE = cE - V_bi/2)  -- drop the V_bi/2 shift on H
    (D) Left-zero H, Sigma(z = cE)            -- drop both shifts

Then a bonus variant (E):

    (E) Left-zero H, contour at z = qE        -- shift the WHOLE
                                                 contour-and-Sigma into
                                                 the cache's frame

For each variant we report the per-atom Mulliken residual vs QATK. The
goal is to find a SINGLE setup that gives ~0 me/atom *without* the M_a
correction. That setup is the "physically correct" gauge convention.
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


def build_DM_one_k(H, S, qsigL_k, qsigR_k, contour_z, contour_w, n_lead):
    n_orb = H.shape[0]
    Iorb = np.eye(n_orb, dtype=np.complex128)
    M_acc = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for ie in range(contour_z.size):
        Sf = np.zeros((n_orb, n_orb), dtype=np.complex128)
        Sf[:n_lead, :n_lead]   = qsigL_k[ie]
        Sf[-n_lead:, -n_lead:] = qsigR_k[ie]
        G = np.linalg.solve(contour_z[ie] * S - H - Sf, Iorb)
        M_acc += contour_w[ie] * G
    return (M_acc.conj().T - M_acc) / (2.0 * np.pi * 1j)


def per_atom_mulliken(DM_k, S_k, kw, n_atoms, opa):
    n_orb = DM_k.shape[1]
    n_orb_acc = np.zeros(n_orb, dtype=np.float64)
    for ik in range(DM_k.shape[0]):
        n_orb_acc += float(kw[ik]) * np.real(np.diag(DM_k[ik] @ S_k[ik]))
    return n_orb_acc.reshape(n_atoms, opa).sum(axis=1)


def block_Ma(DM_B_k, P_Q_k, kw, n_atoms, opa):
    """Per-atom k-averaged 10x10 residual block."""
    diff_avg = np.average(DM_B_k - P_Q_k, axis=0, weights=kw)
    Ma = np.zeros((n_atoms, opa, opa), dtype=np.complex128)
    for a in range(n_atoms):
        s, e = a*opa, (a+1)*opa
        Ma[a] = diff_avg[s:e, s:e]
    return Ma


def main():
    H_dev_k = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev_k = np.load(DATA_DIR / "S_device_kstack.npy")
    kw      = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    phi     = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    n_qatk  = np.load(M64_DIR / "mulliken_qatk_per_atom.npy")
    P_Q     = np.load(M64_DIR / "density_matrix_kstack.npy")
    cE      = np.load(DUMP_DIR / "qatk_contour_E_eV.npy").astype(np.complex128)
    cw      = np.load(DUMP_DIR / "qatk_contour_W_eV.npy").astype(np.complex128)
    qsigL   = np.load(SIGMA_DIR / "qatk_sigma_L.npy")
    qsigR   = np.load(SIGMA_DIR / "qatk_sigma_R.npy")
    qE      = np.load(SIGMA_DIR / "qatk_sigma_contour_E.npy").astype(np.complex128)

    n_k, n_E, n_lead, _ = qsigL.shape
    n_orb   = H_dev_k.shape[1]
    opa     = 10
    n_atoms = n_orb // opa
    Vbi     = float(phi[-8:].mean() - phi[:8].mean())
    diag    = np.arange(n_orb)

    print("=" * 78)
    print("Origin of the M_a correction: gauge / Sigma-indexing sweep")
    print("=" * 78)
    print(f"  Vbi = {Vbi:+.6f} V    (V_bi/2 = {Vbi/2:+.6f})")
    print(f"  cE  range:  Re=[{cE.real.min():+.3f},{cE.real.max():+.3f}]")
    print(f"  qE  range:  Re=[{qE.real.min():+.3f},{qE.real.max():+.3f}]   "
          f"(= cE - V_bi/2)")
    print()

    phi_orb       = np.repeat(phi, opa).astype(np.complex128)
    phi_orb_cen   = phi_orb - 0.5 * Vbi
    phi_orb_left  = phi_orb            # left-zero gauge: no V_bi/2 shift

    variants = [
        ("(A) centered  H, Sigma at qE",    phi_orb_cen,   cE),
        ("(B) centered  H, Sigma at z=cE",  phi_orb_cen,   None),  # special
        ("(C) left-zero H, Sigma at qE",    phi_orb_left,  cE),
        ("(D) left-zero H, Sigma at z=cE",  phi_orb_left,  None),  # special
        ("(E) left-zero H, contour at qE",  phi_orb_left,  qE),
    ]

    # Special "Sigma at z" variants need to interpret the cache as if it
    # were indexed at cE rather than qE. We don't have a Sigma cache at
    # cE, so we approximate by linear interpolation along the contour.
    # That's only sensible if the cache is dense; with 48 pts it is not.
    # -> skip variants (B) and (D) and clearly say so.

    print("RESULT (raw, NO M_a subtracted):")
    print(f"  {'variant':<40s}  {'max|err|':>10s}  {'std|err|':>10s}  "
          f"{'||Ma_mean||':>11s}  {'spread':>10s}")
    print("-" * 100)

    for label, phi_use, contour_z in variants:
        if contour_z is None:
            # (B), (D): Sigma at z=cE means we'd need a different Sigma
            # cache (computed at cE not qE). Skip cleanly.
            print(f"  {label:<40s}  {'-- skip --':>10s}  "
                  f"(needs a Sigma cache at cE; only have qE)")
            continue
        DM_B = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)
        for ik in range(n_k):
            H = H_dev_k[ik].astype(np.complex128).copy()
            H[diag, diag] -= phi_use
            S = S_dev_k[ik].astype(np.complex128)
            DM_B[ik] = build_DM_one_k(
                H, S, qsigL[ik], qsigR[ik], contour_z, cw, n_lead)
        nA = per_atom_mulliken(DM_B, S_dev_k, kw, n_atoms, opa)
        err = (nA - n_qatk) * 1000.0
        Ma = block_Ma(DM_B, P_Q, kw, n_atoms, opa)
        Mm = Ma.mean(axis=0)
        spread = np.linalg.norm((Ma - Mm[None]).reshape(n_atoms, -1), axis=1).max()
        print(f"  {label:<40s}  {np.abs(err).max():>10.4f}  "
              f"{err.std():>10.4f}  {np.linalg.norm(Mm):>11.4e}  "
              f"{spread:>10.4e}")
        if np.abs(err).max() < 1e-3:
            print(f"      ^^ MACHINE PRECISION WITHOUT M_a -- this is the "
                  f"correct gauge convention!")

    # ----------------------------------------------------------------
    # Also show: what is M_a for each variant (its diag in me/orb), so we
    # can see the gauge fingerprint
    # ----------------------------------------------------------------
    print()
    print("M_a-mean diag(me/orbital) for each variant -- the 'gauge fingerprint':")
    print(f"  {'variant':<40s}  s        px       py       pz       dxy      dyz      dxz      dx2y2    dz2      s*       trace")
    for label, phi_use, contour_z in variants:
        if contour_z is None:
            continue
        DM_B = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)
        for ik in range(n_k):
            H = H_dev_k[ik].astype(np.complex128).copy()
            H[diag, diag] -= phi_use
            S = S_dev_k[ik].astype(np.complex128)
            DM_B[ik] = build_DM_one_k(
                H, S, qsigL[ik], qsigR[ik], contour_z, cw, n_lead)
        Ma = block_Ma(DM_B, P_Q, kw, n_atoms, opa)
        Mm = Ma.mean(axis=0)
        diag_me = np.real(np.diag(Mm)) * 1000.0
        tr_me = diag_me.sum()
        print(f"  {label:<40s}  " + " ".join(f"{x:+7.3f}" for x in diag_me)
              + f"  {tr_me:+7.3f}")

    # ----------------------------------------------------------------
    # Cross-check the V_bi/2 hypothesis directly: predict M_a from a
    # first-order perturbation in the diagonal H shift
    # ----------------------------------------------------------------
    print()
    print("Direct test: is M_a = -V_bi/2 * <G (S - I) G>_contour ?")
    print("  Compute the gauge-perturbation kernel and compare its")
    print("  per-atom block to the empirical M_a from variant (A).")
    print()
    DM_B_A = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)
    pred_kernel = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for ik in range(n_k):
        H = H_dev_k[ik].astype(np.complex128).copy()
        H[diag, diag] -= phi_orb_cen
        S = S_dev_k[ik].astype(np.complex128)
        Iorb = np.eye(n_orb, dtype=np.complex128)
        # Build DM (variant A) and the perturbation integral
        M_acc = np.zeros((n_orb, n_orb), dtype=np.complex128)
        K_acc = np.zeros((n_orb, n_orb), dtype=np.complex128)
        for ie in range(cE.size):
            Sf = np.zeros((n_orb, n_orb), dtype=np.complex128)
            Sf[:n_lead, :n_lead]   = qsigL[ik, ie]
            Sf[-n_lead:, -n_lead:] = qsigR[ik, ie]
            G = np.linalg.solve(cE[ie] * S - H - Sf, Iorb)
            M_acc += cw[ie] * G
            # First-order pert: dG = G * dV * G,  dV = (V_bi/2)(S-I)
            #   integral_p w_p G (S-I) G  -> "kernel" for M_a
            K_acc += cw[ie] * (G @ (S - Iorb) @ G)
        DM_B_A[ik] = (M_acc.conj().T - M_acc) / (2.0 * np.pi * 1j)
        # M_a-like piece from kernel: same Hermitian-anti-Hermitian combo
        K_DM = (K_acc.conj().T - K_acc) / (2.0 * np.pi * 1j)
        pred_kernel += float(kw[ik]) * K_DM
    Ma_emp = block_Ma(DM_B_A, P_Q, kw, n_atoms, opa).mean(axis=0)
    Ma_pred = -0.5 * Vbi * pred_kernel  # the predicted M_a (k-avg)
    Ma_pred_block = np.zeros((n_atoms, opa, opa), dtype=np.complex128)
    for a in range(n_atoms):
        s, e = a*opa, (a+1)*opa
        Ma_pred_block[a] = Ma_pred[s:e, s:e]
    Ma_pred_mean = Ma_pred_block.mean(axis=0)
    ratio = (np.real(np.diag(Ma_pred_mean)) /
             np.maximum(np.abs(np.real(np.diag(Ma_emp))), 1e-12))
    print(f"  empirical  diag(Ma) (me/orb)   = "
          + ", ".join(f"{x:+7.3f}" for x in np.real(np.diag(Ma_emp))*1000))
    print(f"  predicted  diag(Ma) (me/orb)   = "
          + ", ".join(f"{x:+7.3f}" for x in np.real(np.diag(Ma_pred_mean))*1000))
    print(f"  ratio  pred/emp                = "
          + ", ".join(f"{x:+7.3f}" for x in ratio))
    print(f"  ||Ma_emp - Ma_pred||_F / ||Ma_emp||_F = "
          f"{np.linalg.norm(Ma_pred_mean - Ma_emp) / np.linalg.norm(Ma_emp):.4f}")
    print()
    print("  If the ratio is ~1.0 across all orbitals, M_a IS exactly the")
    print("  first-order perturbation in V_bi/2 from the non-orthogonal")
    print("  basis. This is a gauge-non-orthogonality artifact, not physics.")


if __name__ == "__main__":
    main()
