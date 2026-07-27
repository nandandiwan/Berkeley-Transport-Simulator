#!/usr/bin/env python3
"""Full density-matrix P comparison at k=0: Berkeley arc vs QATK P_from_arc.

Mulliken n(z) can match while P differs (intra-atomic redistribution).
This probe tests ||P_Berk - P_QATK|| and separates:

  * P construction (arc integrator) — should be ~1e-10 vs QATK pole sum
  * Mulliken extraction — diag(P@S) per atom
  * legacy density_matrix_kstack — non-PSD, not a valid full-P reference

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_P_matrix_match_k0.py
    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_P_matrix_match_k0.py \\
        --data-dir data/TB_pn_junction_2e19_ozakiM64
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

from energy_integration import OzakiContour
from negf_functions import KT

ROOT = tests._paths.ROOT
INTRINSIC = ROOT / "tests" / "diagnostics" / "intrinsic_qatk"
INTRINSIC_ARC_REF = ROOT / "tests" / "diagnostics" / "intrinsic_qatk_dm_full_k0" / "P_from_arc_k0.npy"
HART = 27.211386245988
OPA = 10
MULLIKEN_TOL_ME = 0.01


def _occ(P: np.ndarray) -> dict:
    w = np.linalg.eigvalsh(0.5 * (P + P.conj().T))
    return {
        "min": float(w.min()),
        "max": float(w.max()),
        "n_neg": int((w < -1e-3).sum()),
        "valid": bool(w.min() > -1e-3 and w.max() < 2.001),
    }


def _arc_k0(Hk, Sk, sL0, sR0, cE, cW, shift, n_lead) -> np.ndarray:
    Hk = Hk.copy()
    n = Hk.shape[0]
    d = np.arange(n)
    Hk[d, d] -= shift
    M = np.zeros((n, n), dtype=np.complex128)
    eye = np.eye(n, dtype=np.complex128)
    for ip in range(cE.size):
        z = cE[ip]
        A = z * Sk - Hk
        A[:n_lead, :n_lead] -= sL0[ip]
        A[-n_lead:, -n_lead:] -= sR0[ip]
        M += cW[ip] * np.linalg.solve(A, eye)
    arc = (M.conj().T - M) / (2.0j * np.pi)
    return 2.0 * arc + np.linalg.inv(Sk)


def _load_h_dm_eV(data_dir: Path, meta: dict) -> np.ndarray:
    H = np.load(data_dir / "H_device_kstack_DM.npy")
    if "Hartree" in str(meta.get("hamiltonian_units", "")) or float(np.max(np.abs(H))) < 3.0:
        return H.astype(np.complex128) * HART
    return H.astype(np.complex128)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=INTRINSIC)
    ap.add_argument("--k-index", type=int, default=0)
    ap.add_argument("--qatk-arc-ref", type=Path, default=None,
                    help="QATK P_from_arc_k0.npy (default intrinsic full_k0 export)")
    ap.add_argument("--mulliken-tol-me", type=float, default=MULLIKEN_TOL_ME)
    args = ap.parse_args()

    D = args.data_dir.resolve()
    meta = json.loads((D / "metadata.json").read_text())
    ik = int(args.k_index)
    Ef = float(meta.get("fermi_level_eV", meta.get("fermi_eV", 0.5786711605941421)))

    H = _load_h_dm_eV(D, meta)
    S = np.load(D / "S_device_kstack_DM.npy")
    sigL = np.load(D / "qatk_sigma_L.npy")
    sigR = np.load(D / "qatk_sigma_R.npy")
    qE = np.load(D / "qatk_sigma_contour_E.npy").astype(np.complex128)
    n_lead = int(sigL.shape[-1])

    phi_path = D / "phi_qatk_atom_V.npy"
    shift = 0.0
    if phi_path.is_file():
        phi = np.load(phi_path)
        Vbi = float(phi[-8:].mean() - phi[:8].mean())
        shift = -0.5 * Vbi

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=int(meta.get("ozaki_poles", 64)))
    cE, cW = oc.points_and_weights()
    if phi_path.is_file():
        gauge_err = float(np.max(np.abs((cE - 0.5 * Vbi) - qE)))
    else:
        gauge_err = float(np.max(np.abs(cE - qE)))

    P_berk = _arc_k0(H[ik], S[ik], sigL[ik], sigR[ik], cE, cW, shift, n_lead)

    arc_ref_path = D / "density_matrix_kstack_arc.npy"
    if arc_ref_path.is_file():
        P_qatk_arc = np.load(arc_ref_path)[ik]
        qatk_arc_src = str(arc_ref_path)
    else:
        ref = args.qatk_arc_ref or INTRINSIC_ARC_REF
        P_qatk_arc = np.load(ref.resolve())
        qatk_arc_src = str(ref)

    P_legacy = np.load(D / "density_matrix_kstack.npy")[ik] if (
        D / "density_matrix_kstack.npy").is_file() else None

    Sk = S[ik]
    d_arc = P_berk - P_qatk_arc
    ob_arc = float(np.max(np.abs(np.real(np.diag(d_arc @ Sk))))) * 1e3
    na_arc = (np.real(np.diag(P_berk @ Sk)) - np.real(np.diag(P_qatk_arc @ Sk)))
    na_arc = na_arc.reshape(-1, OPA).sum(axis=1)
    atom_arc_me = float(np.max(np.abs(na_arc)) * 1e3)

    print("=" * 78)
    print("P matrix match at k=%d" % ik)
    print("=" * 78)
    print("  data     : %s" % D)
    print("  QATK arc : %s" % qatk_arc_src)
    print("  Σ gauge  : max|cE-qE| = %.3e" % gauge_err)
    for label, P in [("Berkeley arc", P_berk), ("QATK arc", P_qatk_arc)]:
        o = _occ(P)
        print("  %-12s PSD [%+.4f,%+.4f] neg=%d" % (label, o["min"], o["max"], o["n_neg"]))

    print("\n  Berkeley vs QATK arc (pole-sum P):")
    print("    ||ΔP||_F     = %.3e" % np.linalg.norm(d_arc))
    print("    max orb me   = %.3f" % ob_arc)
    print("    max atom me  = %.3f" % atom_arc_me)
    p_pass = np.linalg.norm(d_arc) < 1e-6
    print("    P match      : %s" % ("PASS" if p_pass else "FAIL (integrator or H/Σ mismatch)"))

    if P_legacy is not None:
        o = _occ(P_legacy)
        print("\n  legacy density_matrix_kstack[k] (NOT valid full-P ref):")
        print("    PSD [%+.4f,%+.4f] neg=%d  ||P_leg-P_arc||=%.3f" % (
            o["min"], o["max"], o["n_neg"], np.linalg.norm(P_legacy - P_qatk_arc)))
        mull_leg = np.real(np.diag(P_legacy @ Sk)).reshape(-1, OPA).sum(axis=1)
        mull_arc = np.real(np.diag(P_qatk_arc @ Sk)).reshape(-1, OPA).sum(axis=1)
        print("    Mulliken leg vs arc max atom = %.3f me" % (
            np.max(np.abs(mull_leg - mull_arc)) * 1e3))

    n_ref_path = D / "mulliken_qatk_per_atom.npy"
    if n_ref_path.is_file() and phi_path.is_file():
        n_ref = np.load(n_ref_path)
        kw = np.load(D / "kweights_xy.npy").astype(float)
        kw = kw / kw.sum()
        # k=0 slice Mulliken is not k-weighted n(z); use single-k for local check
        n_b = np.real(np.diag(P_berk @ Sk)).reshape(-1, OPA).sum(axis=1)
        err = (n_b - n_ref) * 1e3
        print("\n  Mulliken vs QATK SCF ref (k=0 slice, not kw-avg):")
        print("    max atom |Δ| = %.4f me  (pass if <%s: %s)" % (
            np.max(np.abs(err)), args.mulliken_tol_me,
            "PASS" if np.max(np.abs(err)) < args.mulliken_tol_me else "FAIL"))

    return 0 if p_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
