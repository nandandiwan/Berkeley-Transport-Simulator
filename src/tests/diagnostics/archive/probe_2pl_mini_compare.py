#!/usr/bin/env python3
"""Compare Berkeley vs QATK on the intrinsic 2-PL (160-orb) k=0 mini case.

Reads ``tests/diagnostics/intrinsic_2pl_k0/`` from ``qatk_2pl_mini_export.py``
and ``tests/diagnostics/intrinsic_qatk/`` for Sigma + SCF reference.

Reports:
  * QATK live vs SCF export (full and 2-PL)
  * QATK frozen vs SCF export (if present)
  * Berkeley vs QATK on 2-PL with cached QATK Sigma
  * Berkeley 2-PL with Berkeley recursion Sigma vs QATK Sigma
  * P structure split (diag / within-atom / bond)

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_2pl_mini_compare.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

from energy_integration import OzakiContour
from negf_functions import KT
from negf.pn_sigma_cache import build_recursion_sigma_cache
from tests.diagnostics.probe_dm_orbital_compare import _load_h_dm_kstack_eV
from tests.diagnostics.probe_ozaki_open_chain import (
    _ozaki_P_with_sigma,
    _report_vs_qatk,
    _split_dP,
)

ROOT = tests._paths.ROOT
MINI_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_2pl_k0"
REF_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_qatk"
OPA = 10


def _pair_report(label: str, Pa: np.ndarray, Pb: np.ndarray, S: np.ndarray):
    n_orb = Pa.shape[0]
    n_atoms = n_orb // OPA
    dP = Pa - Pb
    sp = _split_dP(dP, n_atoms, OPA)
    tr = abs(float(np.real(np.trace(dP @ S)))) * 1e3
    atom = float(
        np.max(np.abs(
            np.real(np.diag(dP @ S)).reshape(n_atoms, OPA).sum(1)))) * 1e3
    orb = float(np.max(np.abs(np.real(np.diag(dP @ S))))) * 1e3
    print(f"  {label}")
    print(f"    ||dP||={sp['full']:.4f}  bond={sp['between']:.4f}  "
          f"bond/full={sp['between']/max(sp['full'],1e-30):.3f}")
    print(f"    Tr(dP·S)={tr:.4f} me  atom max={atom:.4f} me  orb max={orb:.2f} me")


def _lead_blocks_left_from_2pl(H_2pl: np.ndarray, n_lead: int):
    """Left lead principal-layer blocks from the 2-PL slice."""
    n = int(n_lead)
    H00 = H_2pl[:n, :n]
    H01 = H_2pl[:n, n:2 * n]
    H10 = H_2pl[n:2 * n, :n]
    S00 = np.eye(n, dtype=np.complex128)
    S01 = np.zeros((n, n), dtype=np.complex128)
    S10 = np.zeros((n, n), dtype=np.complex128)
    return (H00[None], H01[None], H10[None], S00[None], S01[None], S10[None])


def _lead_blocks_right_from_full(H_full: np.ndarray, n_lead: int):
    """Right lead blocks: surface PL at [n_lead:2*n_lead] + coupling into device."""
    n = int(n_lead)
    s0, s1, s2 = n, 2 * n, 3 * n
    if H_full.shape[0] < s2:
        raise ValueError("H_full too small for right-lead 3-PL coupling")
    H00 = H_full[s0:s1, s0:s1]
    H01 = H_full[s0:s1, s1:s2]
    H10 = H_full[s1:s2, s0:s1]
    S00 = np.eye(n, dtype=np.complex128)
    S01 = np.zeros((n, n), dtype=np.complex128)
    S10 = np.zeros((n, n), dtype=np.complex128)
    return (H00[None], H01[None], H10[None], S00[None], S01[None], S10[None])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mini-dir", type=Path, default=MINI_DIR)
    ap.add_argument("--ref-dir", type=Path, default=REF_DIR)
    args = ap.parse_args()

    mini = args.mini_dir.resolve()
    ref = args.ref_dir.resolve()

    if not (mini / "P_live_2pl_k0.npy").is_file():
        print(f"Missing {mini}/P_live_2pl_k0.npy")
        print("Run qatk_2pl_mini_export.py first.")
        return 1

    meta = json.loads((mini / "metadata.json").read_text())
    meta_ref = json.loads((ref / "metadata.json").read_text())
    Ef = float(meta_ref.get("fermi_level_eV", 0.5786711605941421))
    n_lead = int(meta.get("n_lead", 80))
    n_2pl = int(meta.get("n_2pl", 2 * n_lead))
    ik = int(meta.get("k_index", 0))

    H2 = np.load(mini / "H_2pl_k0.npy")
    S2 = np.load(mini / "S_2pl_k0.npy")
    P_live_2 = np.load(mini / "P_live_2pl_k0.npy")
    P_scf_2 = np.load(mini / "P_scf_export_2pl_k0.npy")

    qsigL = np.load(ref / "qatk_sigma_L.npy")[ik]
    qsigR = np.load(ref / "qatk_sigma_R.npy")[ik]
    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    n_E = cE.size

    print("=" * 76)
    print("2-PL mini compare (intrinsic k=0)")
    print("=" * 76)
    print(f"  mini dir : {mini}")
    print(f"  n_2pl    : {n_2pl}  n_lead={n_lead}  QATK mode={meta.get('mode')}")

    print("\n--- QATK internal ---")
    _pair_report("live vs scf_export (2-PL)", P_live_2, P_scf_2, S2)
    if (mini / "P_frozen_2pl_k0.npy").is_file():
        P_frz = np.load(mini / "P_frozen_2pl_k0.npy")
        _pair_report("frozen rebuild vs scf_export (2-PL)", P_frz, P_scf_2, S2)
        _pair_report("live vs frozen (2-PL)", P_live_2, P_frz, S2)

    print("\n--- Berkeley vs QATK scf_export (2-PL, QATK Sigma) ---")
    P_b_qsig = _ozaki_P_with_sigma(
        H2, S2, qsigL[:n_E], qsigR[:n_E], mu=Ef, kT=KT, n_poles=64)
    _report_vs_qatk("Berkeley + QATK Σ", P_b_qsig, P_scf_2, S2, OPA)

    print("\n--- Berkeley Sigma variants (2-PL) ---")
    blocks_L = _lead_blocks_left_from_2pl(H2, n_lead)
    H_full_ref = _load_h_dm_kstack_eV(ref, meta_ref)[ik].copy()
    phi = np.load(ref / "phi_qatk_atom_V.npy")
    Vbi = float(phi[-8:].mean() - phi[:8].mean())
    H_full_ref[np.arange(H_full_ref.shape[0]), np.arange(H_full_ref.shape[0])] += 0.5 * Vbi
    blocks_R = _lead_blocks_right_from_full(H_full_ref, n_lead)
    sigL_b = build_recursion_sigma_cache(blocks_L, 0.0, cE)
    sigR_b = build_recursion_sigma_cache(blocks_R, 0.0, cE)
    P_b_bsig = _ozaki_P_with_sigma(
        H2, S2, sigL_b[0], sigR_b[0], mu=Ef, kT=KT, n_poles=64)
    _pair_report("Berkeley Σ vs QATK Σ (same P integrator)", P_b_bsig, P_b_qsig, S2)
    _report_vs_qatk("Berkeley + Berkeley Σ", P_b_bsig, P_scf_2, S2, OPA)

    # Sigma elementwise at first contour point
    dSL = np.max(np.abs(sigL_b[0, 0] - qsigL[0]))
    dSR = np.max(np.abs(sigR_b[0, 0] - qsigR[0]))
    print(f"\n  max|Sigma_Berk - Sigma_QATK| @ E0: L={dSL:.3e}  R={dSR:.3e}")

    # H consistency: live QATK H_2pl vs ref export H_DM slice
    H_ref = _load_h_dm_kstack_eV(ref, meta_ref)[ik]
    idx = np.arange(n_2pl)
    H_ref_sub = H_ref[np.ix_(idx, idx)]
    H_ref_sub = H_ref_sub.copy()
    H_ref_sub[np.arange(n_2pl), np.arange(n_2pl)] += 0.5 * Vbi
    dH = float(np.max(np.abs(H2 - H_ref_sub)))
    print(f"\n  max|H_live_qatk - H_export_DM+0.5Vbi|_2pl = {dH:.3e} eV")

    print("\n--- Interpretation ---")
    print("  If live≈scf_export and Berk≠scf_export: Berkeley contour/Σ integrator.")
    print("  If BerkΣ≈QATKΣ but BerkΣ still ≠ export: not lead Σ cache.")
    print("  If frozen≠scf_export: QATK rebuild pathology (not Berkeley-only).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
