#!/usr/bin/env python3
"""Open-chain and mini-device Ozaki tests (add lead Σ, measure bond-block dP).

Tier 2b on the contour-debug ladder:

1. **Scalar TB chain** + wideband Σ — Ozaki M=64 vs M=1024 reference.
2. **2-atom p-chain** + wideband Σ — complex hopping (Bloch-like).
3. **Intrinsic 2-PL slice (160 orb)** at k=0 — real ``H``, ``Σ`` from
   ``intrinsic_qatk``, compare Berkeley ``P`` to QATK export submatrix.

Splits ``dP`` into on-site diag / within-atom / between-atom (bond) blocks.

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_ozaki_open_chain.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

from energy_integration import OzakiContour
from negf_functions import KT, sancho_rubio
from tests.diagnostics.probe_dm_orbital_compare import _load_h_dm_kstack_eV
from tests.diagnostics.probe_ozaki_matrix_reference import (
    _berkeley_ozaki_density_matrix,
    _two_atom_p_chain,
)

ROOT = tests._paths.ROOT
INTR_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_qatk"
OPA = 10


def _split_dP(dP: np.ndarray, n_atoms: int, opa: int) -> dict[str, float]:
    n_orb = dP.shape[0]
    within = between = 0.0
    for a in range(n_atoms):
        s, e = a * opa, (a + 1) * opa
        blk = dP[s:e, s:e]
        within += float(np.linalg.norm(blk - np.diag(np.diag(blk))) ** 2)
    within = float(np.sqrt(within))
    for a in range(n_atoms):
        for b in range(a + 1, n_atoms):
            sa, ea = a * opa, (a + 1) * opa
            sb, eb = b * opa, (b + 1) * opa
            between += float(np.linalg.norm(dP[sa:ea, sb:eb]) ** 2)
    between = float(np.sqrt(between))
    full = float(np.linalg.norm(dP))
    diag = float(np.linalg.norm(np.diag(dP)))
    return {"full": full, "diag": diag, "within": within, "between": between}


def _ozaki_P_with_sigma(
    H: np.ndarray,
    S: np.ndarray,
    sigL_stack: np.ndarray,
    sigR_stack: np.ndarray,
    *,
    mu: float,
    kT: float,
    n_poles: int,
) -> np.ndarray:
    """Spin-summed P from Ozaki contour with embedded lead Σ(E_p)."""
    n = H.shape[0]
    n_lead_L = sigL_stack.shape[1]
    n_lead_R = sigR_stack.shape[1]
    I = np.eye(n, dtype=np.complex128)
    oc = OzakiContour(mu=mu, kT=kT, n_poles=n_poles)
    cE, cw = oc.points_and_weights()
    M = np.zeros((n, n), dtype=np.complex128)
    for ie, (z, w) in enumerate(zip(cE, cw)):
        Sig = np.zeros((n, n), dtype=np.complex128)
        if n_lead_L:
            Sig[:n_lead_L, :n_lead_L] = sigL_stack[ie]
        if n_lead_R:
            Sig[-n_lead_R:, -n_lead_R:] = sigR_stack[ie]
        G = np.linalg.solve(z * S - H - Sig, I)
        M += w * G
    Sinv = np.linalg.solve(S, I)
    D_ps = (M.conj().T - M) / (2.0 * np.pi * 1j) + 0.5 * Sinv
    return 2.0 * D_ps


def _wideband_sigma_stack(n_lead: int, n_poles: int, *, gamma: float, mu: float, kT: float):
    oc = OzakiContour(mu=mu, kT=kT, n_poles=n_poles)
    cE, _ = oc.points_and_weights()
    n_E = cE.size
    sig = np.zeros((n_E, n_lead, n_lead), dtype=np.complex128)
    for ie in range(n_E):
        sig[ie] = -1j * float(gamma) * np.eye(n_lead, dtype=np.complex128)
    return sig


def _sancho_sigma_stack(
    eps: float,
    t: float,
    n_lead: int,
    n_poles: int,
    *,
    mu: float,
    kT: float,
) -> np.ndarray:
    """1-orbital-per-cell Sancho Σ for semi-infinite chain (n_lead=1)."""
    oc = OzakiContour(mu=mu, kT=kT, n_poles=n_poles)
    cE, _ = oc.points_and_weights()
    alpha = np.array([[eps]], dtype=np.complex128)
    beta = np.array([[t]], dtype=np.complex128)
    n_E = cE.size
    sig = np.zeros((n_E, n_lead, n_lead), dtype=np.complex128)
    for ie, z in enumerate(cE):
        g_s = sancho_rubio(z, alpha, beta, max_iter=2000, tol=1e-14)
        sig[ie, 0, 0] = beta.conj().T @ g_s @ beta
    return sig


def _scalar_chain_hamiltonian(n_sites: int, eps: float, t: float) -> np.ndarray:
    H = np.zeros((n_sites, n_sites), dtype=np.complex128)
    for i in range(n_sites):
        H[i, i] = eps
    for i in range(n_sites - 1):
        H[i, i + 1] = t
        H[i + 1, i] = t
    return H


def _report(
    name: str,
    P_ref: np.ndarray,
    P_test: np.ndarray,
    S: np.ndarray,
    *,
    opa: int,
    label_test: str = "M=64",
    label_ref: str = "M=1024",
):
    n_orb = P_ref.shape[0]
    n_atoms = max(n_orb // opa, 1)
    dP = P_test - P_ref
    sp = _split_dP(dP, n_atoms, opa)
    rel = sp["full"] / max(float(np.linalg.norm(P_ref)), 1e-30)
    tr_d = abs(float(np.real(np.trace((P_test - P_ref) @ S)))) * 1e3
    m_d = float(np.max(np.abs(np.real(np.diag(dP @ S))))) * 1e3
    print(f"\n--- {name}  ({label_test} vs {label_ref}) ---")
    print(f"  ||dP||_F = {sp['full']:.3e}  rel = {rel:.3e}")
    print(f"  split: diag={sp['diag']:.3e}  within={sp['within']:.3e}  "
          f"bond={sp['between']:.3e}")
    print(f"  bond / full = {sp['between']/max(sp['full'],1e-30):.3f}")
    print(f"  Tr(dP·S) = {tr_d:.4f} me   max|diag Mulliken| = {m_d:.4f} me")
    return rel


def _report_vs_qatk(name: str, P_b: np.ndarray, P_q: np.ndarray, S: np.ndarray, opa: int):
    n_atoms = P_b.shape[0] // opa
    dP = P_b - P_q
    sp = _split_dP(dP, n_atoms, opa)
    Sinv = np.linalg.solve(S, np.eye(S.shape[0], dtype=np.complex128))
    dArc = (P_b - Sinv) - (P_q - Sinv)
    sa = _split_dP(dArc, n_atoms, opa)
    tr_d = abs(float(np.real(np.trace(dP @ S)))) * 1e3
    atom_d = float(
        np.max(np.abs(
            np.real(np.diag(dP @ S)).reshape(n_atoms, opa).sum(axis=1)))) * 1e3
    orb_d = float(np.max(np.abs(np.real(np.diag(dP @ S))))) * 1e3
    print(f"\n--- {name}  (Berkeley M=64 vs QATK export) ---")
    print(f"  ||dP||_F = {sp['full']:.3f}  bond = {sp['between']:.3f}  "
          f"bond/full = {sp['between']/max(sp['full'],1e-30):.3f}")
    print(f"  arc ||d|| = {sa['full']:.3f}  arc bond = {sa['between']:.3f}")
    print(f"  Tr(dP·S) = {tr_d:.4f} me  atom max = {atom_d:.4f} me  "
          f"orb max = {orb_d:.2f} me")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mu", type=float, default=0.0)
    ap.add_argument("--M-test", type=int, default=64)
    ap.add_argument("--M-ref", type=int, default=1024)
    ap.add_argument("--tol-rel", type=float, default=1e-6,
                    help="M_test vs M_ref rel error (wideband ~5e-7 at M=64)")
    args = ap.parse_args()

    mu = float(args.mu)
    kT = KT
    M_test = int(args.M_test)
    M_ref = int(args.M_ref)

    print("=" * 76)
    print("Open-chain / mini-device Ozaki tests")
    print(f"  mu = {mu:+.4f} eV   kT = {kT:.6f} eV   M_test={M_test}  M_ref={M_ref}")
    print("=" * 76)

    toy_ok = True

    # ------------------------------------------------------------------
    # 1. Scalar chain + wideband (no Sigma vs with Sigma)
    # ------------------------------------------------------------------
    for n_sites in (4, 8):
        H = _scalar_chain_hamiltonian(n_sites, eps=-0.2, t=-1.0)
        S = np.eye(n_sites, dtype=np.complex128)
        # closed (no leads) — should match M_ref
        P0_ref, _ = _berkeley_ozaki_density_matrix(H, S, mu=mu, kT=kT, n_poles=M_ref)
        P0_test, _ = _berkeley_ozaki_density_matrix(H, S, mu=mu, kT=kT, n_poles=M_test)
        rel = _report(
            f"scalar chain N={n_sites} NO Σ",
            P0_ref, P0_test, S, opa=1,
            label_test=f"M={M_test}", label_ref=f"M={M_ref}",
        )
        toy_ok &= rel < args.tol_rel

        sigL = _wideband_sigma_stack(1, M_ref, gamma=0.5, mu=mu, kT=kT)
        sigR = _wideband_sigma_stack(1, M_ref, gamma=0.5, mu=mu, kT=kT)
        sigL_t = _wideband_sigma_stack(1, M_test, gamma=0.5, mu=mu, kT=kT)
        sigR_t = _wideband_sigma_stack(1, M_test, gamma=0.5, mu=mu, kT=kT)
        P_ref = _ozaki_P_with_sigma(H, S, sigL, sigR, mu=mu, kT=kT, n_poles=M_ref)
        P_test = _ozaki_P_with_sigma(
            H, S, sigL_t, sigR_t, mu=mu, kT=kT, n_poles=M_test)
        rel = _report(
            f"scalar chain N={n_sites} wideband Σ",
            P_ref, P_test, S, opa=1,
            label_test=f"M={M_test}", label_ref=f"M={M_ref}",
        )
        toy_ok &= rel < args.tol_rel

    # ------------------------------------------------------------------
    # 2. Scalar chain + Sancho Σ (physical semi-infinite leads)
    # ------------------------------------------------------------------
    H = _scalar_chain_hamiltonian(6, eps=-0.2, t=-1.0)
    S = np.eye(6, dtype=np.complex128)
    sig_sancho = _sancho_sigma_stack(-0.2, -1.0, 1, M_ref, mu=mu, kT=kT)
    sig_sancho_t = _sancho_sigma_stack(-0.2, -1.0, 1, M_test, mu=mu, kT=kT)
    P_ref = _ozaki_P_with_sigma(H, S, sig_sancho, sig_sancho, mu=mu, kT=kT, n_poles=M_ref)
    P_test = _ozaki_P_with_sigma(
        H, S, sig_sancho_t, sig_sancho_t, mu=mu, kT=kT, n_poles=M_test)
    rel = _report(
        "scalar chain N=6 Sancho Σ",
        P_ref, P_test, S, opa=1,
        label_test=f"M={M_test}", label_ref=f"M={M_ref}",
    )
    toy_ok &= rel < args.tol_rel

    # ------------------------------------------------------------------
    # 3. 2-atom p-chain + wideband (2+2 orbitals)
    # ------------------------------------------------------------------
    for phi_deg in (0, 45):
        H = _two_atom_p_chain(np.deg2rad(phi_deg), t=0.5)
        S = np.eye(4, dtype=np.complex128)
        sigL = _wideband_sigma_stack(2, M_ref, gamma=0.3, mu=mu, kT=kT)
        sigR = _wideband_sigma_stack(2, M_ref, gamma=0.3, mu=mu, kT=kT)
        sigL_t = _wideband_sigma_stack(2, M_test, gamma=0.3, mu=mu, kT=kT)
        sigR_t = _wideband_sigma_stack(2, M_test, gamma=0.3, mu=mu, kT=kT)
        P_ref = _ozaki_P_with_sigma(H, S, sigL, sigR, mu=mu, kT=kT, n_poles=M_ref)
        P_test = _ozaki_P_with_sigma(
            H, S, sigL_t, sigR_t, mu=mu, kT=kT, n_poles=M_test)
        rel = _report(
            f"p-chain φ={phi_deg}° wideband Σ",
            P_ref, P_test, S, opa=2,
            label_test=f"M={M_test}", label_ref=f"M={M_ref}",
        )
        toy_ok &= rel < args.tol_rel

    # ------------------------------------------------------------------
    # 4. Intrinsic 2-PL mini-device (160 orb) at k=0 vs QATK
    # ------------------------------------------------------------------
    if INTR_DIR.is_dir():
        meta = json.loads((INTR_DIR / "metadata.json").read_text())
        Ef = float(meta.get("fermi_level_eV", 0.5786711605941421))
        phi = np.load(INTR_DIR / "phi_qatk_atom_V.npy")
        Vbi = float(phi[-8:].mean() - phi[:8].mean())
        H_k = _load_h_dm_kstack_eV(INTR_DIR, meta)
        S_k = np.load(INTR_DIR / "S_device_kstack_DM.npy")
        P_q = np.load(INTR_DIR / "density_matrix_kstack.npy")
        qsigL = np.load(INTR_DIR / "qatk_sigma_L.npy")
        qsigR = np.load(INTR_DIR / "qatk_sigma_R.npy")
        n_lead = int(qsigL.shape[2])
        n_pl = 2 * n_lead  # two principal layers
        ik = 0
        idx = np.arange(n_pl)
        H = H_k[ik][np.ix_(idx, idx)].copy()
        H[np.arange(n_pl), np.arange(n_pl)] += 0.5 * Vbi
        S = S_k[ik][np.ix_(idx, idx)]
        P_q_sub = P_q[ik][np.ix_(idx, idx)]
        oc = OzakiContour(mu=Ef, kT=kT, n_poles=M_test)
        cE, cw = oc.points_and_weights()
        n_E = cE.size
        sigL = qsigL[ik, :n_E]
        sigR = qsigR[ik, :n_E]
        P_b = _ozaki_P_with_sigma(
            H, S, sigL, sigR, mu=Ef, kT=kT, n_poles=M_test)
        _report_vs_qatk(
            f"intrinsic 2-PL slice (n={n_pl}) k=0", P_b, P_q_sub, S, OPA)

        # Full device k=0 for comparison
        from tests.diagnostics.probe_dm_block_structure import build_DM_one_k
        H_full = H_k[ik].copy()
        diag = np.arange(H_full.shape[0])
        H_full[diag, diag] += 0.5 * Vbi
        P_full, _ = build_DM_one_k(
            H_full, S_k[ik], qsigL[ik], qsigR[ik], cE, cw, n_lead=n_lead)
        _report_vs_qatk(
            f"intrinsic FULL device k=0 (n={H_k.shape[1]})", P_full, P_q[ik], S_k[ik], OPA)
    else:
        print("\n  (skip intrinsic slice — missing intrinsic_qatk)")

    print("\n" + "=" * 76)
    print(f"  Toy open-chain M convergence: {'PASS' if toy_ok else 'FAIL'} "
          f"(tol_rel={args.tol_rel:.0e})")
    print("=" * 76)
    return 0 if toy_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
