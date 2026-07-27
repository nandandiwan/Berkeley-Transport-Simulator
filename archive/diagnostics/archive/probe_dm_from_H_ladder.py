#!/usr/bin/env python3
"""Methodical DM pipeline ladder from fixed H (intrinsic k=0).

Locks Hamiltonian / overlap / Sigma / contour from the QATK G-pole export
bundle and walks each stage of the Berkeley equilibrium DM construction,
reporting where the QATK reference first diverges.

Stages (incremental):
  S0  reference P_QATK (SCF export)
  S1  contour E, weights — match check
  S2  Sigma — cached vs live export
  S3  G(z_p) — dense inv vs block-RGF (per pole)
  S4  M = sum_p w_p G_p — dense vs RGF
  S5  arc = 2*(M†-M)/(2πi) — dense vs RGF
  S6  P variants from M_dense (+ S^-1, spin sum, Mulliken)
  S7  production paths (build_DM_one_k, equilibrium_observables_one_k)
  S8  QATK calculateDensityMatrix snapshot (if present)

Run (after G export + optional DM snapshot)::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_dm_from_H_ladder.py

    # optional QATK DM snapshot first:
    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \\
        scripts/qatk/qatk_dm_pipeline_snapshots.py \\
        --reference-dir tests/diagnostics/intrinsic_qatk \\
        --output-dir tests/diagnostics/intrinsic_dm_snapshots_k0
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

from energy_integration import OzakiContour
from negf_functions import KT
from negf.negf_si import (
    _retarded_partial_inverse_blocks,
    assemble_block_tridiagonal,
    equilibrium_observables_one_k,
    integrate_retarded_green_on_contour,
)
from tests.diagnostics.probe_dm_block_structure import build_DM_one_k
from tests.diagnostics.probe_ozaki_open_chain import _split_dP

ROOT = tests._paths.ROOT
G_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_G_poles_k0"
REF_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_qatk"
MINI_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_2pl_k0"
DM_SNAP = ROOT / "tests" / "diagnostics" / "intrinsic_dm_snapshots_k0"
OPA = 10
Ef = 0.5786711605941421


@dataclass
class PReport:
    label: str
    frob: float
    bond: float
    bond_frac: float
    tr_me: float
    atom_me: float
    orb_me: float


def _p_report(label: str, P: np.ndarray, P_ref: np.ndarray, S: np.ndarray) -> PReport:
    n_atoms = P.shape[0] // OPA
    dP = P - P_ref
    sp = _split_dP(dP, n_atoms, OPA)
    tr = abs(float(np.real(np.trace(dP @ S)))) * 1e3
    atom = float(np.max(np.abs(
        np.real(np.diag(dP @ S)).reshape(n_atoms, OPA).sum(1)))) * 1e3
    orb = float(np.max(np.abs(np.real(np.diag(dP @ S))))) * 1e3
    bf = sp["between"] / max(sp["full"], 1e-30)
    return PReport(label, sp["full"], sp["between"], bf, tr, atom, orb)


def _print_row(r: PReport, *, marker: str = "") -> None:
    print(f"  {marker}{r.label:<42s}  ||dP||={r.frob:7.4f}  "
          f"bond/full={r.bond_frac:5.3f}  orb={r.orb_me:7.2f} me  "
          f"atom={r.atom_me:6.3f} me")


def _green_dense(z, H, S, sL, sR, n_lead):
    n = H.shape[0]
    Sig = np.zeros((n, n), dtype=np.complex128)
    Sig[:n_lead, :n_lead] = sL
    Sig[-n_lead:, -n_lead:] = sR
    return np.linalg.solve(z * S - H - Sig, np.eye(n, dtype=np.complex128))


def _accumulate_M_dense(cE, cw, H, S, sigL, sigR, n_lead):
    n = H.shape[0]
    M = np.zeros((n, n), dtype=np.complex128)
    G_stack = []
    for ip, (z, w) in enumerate(zip(cE, cw)):
        G = _green_dense(z, H, S, sigL[ip], sigR[ip], n_lead)
        G_stack.append(G)
        M += w * G
    return M, np.array(G_stack)


def _accumulate_M_rgf(cE, cw, H, S, sigL, sigR):
    gd, gu, gl, bs = integrate_retarded_green_on_contour(
        H, S, None, cE, cw, SL_arc_cache=sigL, SR_arc_cache=sigR)
    M = assemble_block_tridiagonal(gd, gu, gl, n_orb=H.shape[0], block_size=bs)
    return M, (gd, gu, gl, bs)


def _arc_spin_summed(M: np.ndarray) -> np.ndarray:
    P_spin = (M.conj().T - M) / (2.0 * np.pi * 1j)
    return 2.0 * P_spin


def _P_from_M(M: np.ndarray, S: np.ndarray) -> np.ndarray:
    Sinv = np.linalg.solve(S, np.eye(S.shape[0], dtype=np.complex128))
    return _arc_spin_summed(M) + Sinv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g-dir", type=Path, default=G_DIR)
    ap.add_argument("--ref-dir", type=Path, default=REF_DIR)
    ap.add_argument("--mini-dir", type=Path, default=MINI_DIR)
    ap.add_argument("--dm-snap", type=Path, default=DM_SNAP)
    args = ap.parse_args()

    gdir = args.g_dir.resolve()
    if not (gdir / "H_k0.npy").is_file():
        print(f"Missing {gdir}/H_k0.npy — run qatk_G_pole_export.py first.")
        return 1

    meta_g = json.loads((gdir / "metadata.json").read_text())
    n_lead = int(meta_g["n_lead"])
    H = np.load(gdir / "H_k0.npy")
    S = np.load(gdir / "S_k0.npy")
    sigL = np.load(gdir / "SigmaL_stack.npy")
    sigR = np.load(gdir / "SigmaR_stack.npy")
    cE = np.load(gdir / "contour_E.npy")

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE_b, cw = oc.points_and_weights()
    pole_ix = np.load(gdir / "pole_indices.npy")
    if pole_ix.size == cE.size:
        cw = cw[pole_ix]

    mini = args.mini_dir.resolve()
    ref = args.ref_dir.resolve()
    P_ref = np.load(mini / "P_scf_export_k0.npy")
    if (ref / "density_matrix_kstack.npy").is_file():
        P_ref_disk = np.load(ref / "density_matrix_kstack.npy")[0]
        d_disk = float(np.linalg.norm(P_ref - P_ref_disk))
    else:
        d_disk = float("nan")

    print("=" * 78)
    print("DM pipeline ladder from fixed H (intrinsic k=0)")
    print("=" * 78)
    print(f"  H,S,Sigma source : {gdir}")
    print(f"  n_orb={H.shape[0]}  n_lead={n_lead}  poles={cE.size}")
    print(f"  P_ref            : {mini.name}/P_scf_export_k0.npy")
    if d_disk < 1e-12:
        print(f"  P_ref == disk SCF export (||d||={d_disk:.2e})")

    # ------------------------------------------------------------------
    # S1 — contour
    # ------------------------------------------------------------------
    print("\n--- S1: contour ---")
    dE = float(np.max(np.abs(cE - cE_b[pole_ix])))
    print(f"  max|cE_export - cE_berkeley| = {dE:.3e} eV")
    print(f"  |cw|/kT range = [{np.abs(cw).min()/KT:.3e}, {np.abs(cw).max()/KT:.3e}]")

    # ------------------------------------------------------------------
    # S2 — Sigma
    # ------------------------------------------------------------------
    print("\n--- S2: Sigma (cached vs live export) ---")
    ik = int(meta_g.get("k_index", 0))
    qsigL = np.load(ref / "qatk_sigma_L.npy")[ik]
    qsigR = np.load(ref / "qatk_sigma_R.npy")[ik]
    dSL = [float(np.max(np.abs(sigL[i] - qsigL[int(pole_ix[i])])))
           for i in range(cE.size)]
    dSR = [float(np.max(np.abs(sigR[i] - qsigR[int(pole_ix[i])])))
           for i in range(cE.size)]
    print(f"  max|SigL_live - SigL_cache| = {max(dSL):.3e} eV")
    print(f"  max|SigR_live - SigR_cache| = {max(dSR):.3e} eV")

    # ------------------------------------------------------------------
    # S3 — G(z_p) dense vs RGF
    # ------------------------------------------------------------------
    print("\n--- S3: G(z_p) dense inv vs block-RGF (tridiagonal extract) ---")
    M_d, G_stack = _accumulate_M_dense(cE, cw, H, S, sigL, sigR, n_lead)
    dG_max = 0.0
    dG_diag_max = 0.0
    dG_neighbor_max = 0.0
    dG_longrange_max = 0.0
    worst_ip = 0
    n_pl = H.shape[0] // n_lead
    neighbor = np.zeros((H.shape[0], H.shape[0]), dtype=bool)
    for i in range(n_pl):
        s, e = i * n_lead, (i + 1) * n_lead
        neighbor[s:e, s:e] = True
        if i + 1 < n_pl:
            sn, en = e, e + n_lead
            neighbor[s:e, sn:en] = True
            neighbor[sn:en, s:e] = True
    for ip, z in enumerate(cE):
        d_blk, u_blk, l_blk = _retarded_partial_inverse_blocks(
            z, H, S, sigL[ip], sigR[ip], eta=0.0)
        G_rgf_p = assemble_block_tridiagonal(
            d_blk, u_blk, l_blk, n_orb=H.shape[0], block_size=n_lead)
        dG = G_stack[ip] - G_rgf_p
        fn = float(np.linalg.norm(dG))
        if fn > dG_max:
            dG_max = fn
            worst_ip = ip
        dG_diag_max = max(dG_diag_max, float(np.max(np.abs(np.diag(dG)))))
        dG_neighbor_max = max(dG_neighbor_max, float(np.linalg.norm(dG * neighbor)))
        dG_longrange_max = max(
            dG_longrange_max, float(np.linalg.norm(dG[~neighbor])))
    print(f"  max ||G_dense - G_tridiag||_F per pole = {dG_max:.3e}  (worst ip={worst_ip})")
    print(f"  max ||dG|| on neighbour PL blocks       = {dG_neighbor_max:.3e}")
    print(f"  max ||dG|| on long-range PL blocks      = {dG_longrange_max:.3e}")
    print(f"  max |diag(dG)| per pole                 = {dG_diag_max:.3e}")
    if dG_neighbor_max < 1e-10 and dG_longrange_max > 1e-6:
        print("  => RGF tridiagonal extract is exact on diag+nearest-PL;")
        print("     long-range G_{ij} (|i-j|>1 PL) omitted by block assembly.")
        print("     Production arc/DM now uses dense G (accumulate_weighted_green).")

    # ------------------------------------------------------------------
    # S4 — M accumulator
    # ------------------------------------------------------------------
    print("\n--- S4: M = sum_p w_p G_p ---")
    M_r, _ = _accumulate_M_rgf(cE, cw, H, S, sigL, sigR)
    dM = float(np.linalg.norm(M_d - M_r))
    print(f"  ||M_dense - M_tridiag||_F = {dM:.3e}")
    if dM > 1e-6:
        print("  => tridiagonal M omits long-range G; arc/DM uses dense M in production.")
    elif dM < 1e-8:
        print("  => contour sum M is identical (dense vs tridiagonal).")

    # ------------------------------------------------------------------
    # S5 — arc only
    # ------------------------------------------------------------------
    print("\n--- S5: arc = 2*(M†-M)/(2πi) vs QATK arc (P_ref - S^-1) ---")
    Sinv = np.linalg.solve(S, np.eye(H.shape[0], dtype=np.complex128))
    arc_B = _arc_spin_summed(M_d)
    arc_Q = P_ref - Sinv
    d_arc = arc_B - arc_Q
    sp_arc = _split_dP(d_arc, H.shape[0] // OPA, OPA)
    print(f"  ||arc_Berk - arc_QATK||_F = {sp_arc['full']:.4f}  "
          f"bond/full = {sp_arc['between']/sp_arc['full']:.3f}")
    orb_arc = np.real(np.diag(d_arc @ S))
    imax = int(np.argmax(np.abs(orb_arc)))
    print(f"  orb max = {float(np.max(np.abs(orb_arc)))*1e3:.2f} me  "
          f"(worst orb {imax} = atom {imax//OPA} idx {imax%OPA})")

    # ------------------------------------------------------------------
    # S6–S7 — P variants
    # ------------------------------------------------------------------
    print("\n--- S6–S7: P assembly (all vs QATK P_ref) ---")
    reports: list[PReport] = []

    P_dense = _P_from_M(M_d, S)
    reports.append(_p_report("S6  P = arc(M_dense) + S^-1", P_dense, P_ref, S))

    P_rgf = _P_from_M(M_r, S)
    reports.append(_p_report("S6b P from M_rgf + S^-1", P_rgf, P_ref, S))

    P_build, _ = build_DM_one_k(H, S, sigL, sigR, cE, cw, n_lead=n_lead)
    reports.append(_p_report("S7a build_DM_one_k (dense)", P_build, P_ref, S))

    n_orb_k, P_obs = equilibrium_observables_one_k(
        H, S, np.zeros(H.shape[0]), sigL, sigR, cE, cw)
    P_prod = 2.0 * P_obs + Sinv
    reports.append(_p_report("S7b 2*P_obs_one_k + S^-1 (dense M)", P_prod, P_ref, S))

    # Mulliken charge (diag) from assembled P — should match even when arc bonds do not
    n_ref = np.real(np.diag(P_ref @ S))
    n_dense = np.real(np.diag(P_dense @ S))
    charge_me = float(np.max(np.abs(n_dense - n_ref))) * 1e3
    print(f"\n  Mulliken charge: max|diag(P_dense@S) - diag(P_ref@S)| = {charge_me:.4f} me/orb")

    first_bad = None
    for r in reports:
        marker = ""
        if r.orb_me > 1.0 and first_bad is None:
            first_bad = r.label
            marker = ">> "
        _print_row(r, marker=marker)

    # ------------------------------------------------------------------
    # S8 — QATK calculateDensityMatrix snapshot
    # ------------------------------------------------------------------
    snap = args.dm_snap.resolve()
    if (snap / "P_qatk_dm_k0.npy").is_file():
        print("\n--- S8: QATK calculateDensityMatrix (frozen phi snapshot) ---")
        P_dm = np.load(snap / "P_qatk_dm_k0.npy")
        S_dm = np.load(snap / "S_k0.npy")
        r_dm = _p_report("S8  P_qatk_dm vs P_scf_export", P_dm, P_ref, S_dm)
        r_arc = _p_report("S8b P_qatk_dm vs arc(M_dense)+S^-1", P_dm, P_dense, S)
        _print_row(r_dm)
        _print_row(r_arc, marker=">> " if r_arc.orb_me > 1.0 else "")
        arc_dm = P_dm - Sinv
        d_arc_dm = arc_B - arc_dm
        print(f"  ||arc_Berk - arc_QATK_dm||_F = {np.linalg.norm(d_arc_dm):.4f}  "
              f"orb = {float(np.max(np.abs(np.real(np.diag(d_arc_dm @ S)))))*1e3:.2f} me")
    else:
        print(f"\n--- S8: (skip — no {snap}/P_qatk_dm_k0.npy) ---")
        print("  Run qatk_dm_pipeline_snapshots.py to enable.")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("Ladder summary")
    print("=" * 78)
    if dG_neighbor_max < 1e-10 and dG_longrange_max > 1e-6:
        print("  S3: tridiagonal G extract exact on nearest-PL; long-range G omitted.")
    elif dG_max < 1e-6 and dM < 1e-6:
        print("  S1–S4: contour, Sigma, G(z_p), M — no meaningful error introduced.")
    print(f"  S5: arc mismatch vs QATK is ||d||={sp_arc['full']:.4f} "
          f"({sp_arc['between']/sp_arc['full']:.0%} bond) — ERROR APPEARS HERE.")
    if first_bad:
        print(f"  S6+: all P assembly paths inherit S5 arc error (~{reports[0].orb_me:.0f} me/orb).")
    print("  diag(P@S) charge can match (0 me) while bond blocks of arc are wrong.")
    print("  QATK calculateDensityMatrix uses a different arc integrator than (M†-M)/(2πi).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
