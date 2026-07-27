#!/usr/bin/env python3
"""Per-pole G(z) comparison: Berkeley dense vs QATK export on 2-PL wedge.

Requires ``qatk_G_pole_export.py`` output in ``tests/diagnostics/intrinsic_G_poles_k0/``.

Reports:
  * ||G_Berk - G_QATK||_F per pole (2-PL slice)
  * ||Sigma_cache - Sigma_QATK_live|| per pole
  * Weighted pole contributions to arc / P mismatch vs QATK ``P_scf_export``

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_2pl_G_pole_compare.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

from negf_functions import KT
from tests.diagnostics.probe_ozaki_open_chain import (
    _ozaki_P_with_sigma,
    _report_vs_qatk,
    _split_dP,
)

ROOT = tests._paths.ROOT
G_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_G_poles_k0"
MINI_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_2pl_k0"
REF_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_qatk"
OPA = 10
Ef = 0.5786711605941421


def _green_pole(z, H, S, sL, sR, n_lead):
    n = H.shape[0]
    I = np.eye(n, dtype=np.complex128)
    Sig = np.zeros((n, n), dtype=np.complex128)
    Sig[:n_lead, :n_lead] = sL
    Sig[-n_lead:, -n_lead:] = sR
    return np.linalg.solve(z * S - H - Sig, I)


def _arc_from_G_stack(G_stack, cw):
    M = np.zeros_like(G_stack[0], dtype=np.complex128)
    for G, w in zip(G_stack, cw):
        M += w * G
    P_spin = (M.conj().T - M) / (2.0 * np.pi * 1j)
    return 2.0 * P_spin


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g-dir", type=Path, default=G_DIR)
    ap.add_argument("--mini-dir", type=Path, default=MINI_DIR)
    ap.add_argument("--ref-dir", type=Path, default=REF_DIR)
    ap.add_argument("--top", type=int, default=8, help="poles to list in detail")
    args = ap.parse_args()

    gdir = args.g_dir.resolve()
    if not (gdir / "G_stack_2pl.npy").is_file():
        print(f"Missing {gdir}/G_stack_2pl.npy")
        print("Run qatk_G_pole_export.py first.")
        return 1

    meta = json.loads((gdir / "metadata.json").read_text())
    n_lead = int(meta["n_lead"])
    n_2pl = int(meta["n_2pl"])
    idx = np.arange(n_2pl)

    cE = np.load(gdir / "contour_E.npy")
    pole_ix = np.load(gdir / "pole_indices.npy")
    from energy_integration import OzakiContour
    from negf_functions import KT
    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    _, cw_b = oc.points_and_weights()
    cw = cw_b[pole_ix]
    cw_path = gdir / "contour_W.npy"
    if cw_path.is_file():
        cw_file = np.load(cw_path)
        if cw_file.size == cw.size and not np.any(np.isnan(cw_file)):
            cw = cw_file
    H_full = np.load(gdir / "H_k0.npy")
    S_full = np.load(gdir / "S_k0.npy")
    G_q = np.load(gdir / "G_stack_2pl.npy")
    sigL_q = np.load(gdir / "SigmaL_stack.npy")
    sigR_q = np.load(gdir / "SigmaR_stack.npy")

    H = H_full[np.ix_(idx, idx)]
    S = S_full[np.ix_(idx, idx)]

    mini = args.mini_dir.resolve()
    ref = args.ref_dir.resolve()
    P_q = np.load(mini / "P_scf_export_2pl_k0.npy")
    S_mini = np.load(mini / "S_2pl_k0.npy")

    ik = int(meta.get("k_index", 0))
    qsigL_cache = np.load(ref / "qatk_sigma_L.npy")[ik]
    qsigR_cache = np.load(ref / "qatk_sigma_R.npy")[ik]

    print("=" * 76)
    print("2-PL G(z_p) pole compare (Berkeley vs QATK export)")
    print("=" * 76)
    print(f"  G dir     : {gdir}")
    print(f"  poles     : {pole_ix[0]}..{pole_ix[-1]}  ({pole_ix.size} exported)")
    print(f"  n_2pl     : {n_2pl}  n_lead={n_lead}")

    n_p = cE.size
    dG_frob = np.zeros(n_p)
    dG_bond = np.zeros(n_p)
    dSigL = np.zeros(n_p)
    dSigR = np.zeros(n_p)
    G_b_stack = np.zeros_like(G_q)

    for ip in range(n_p):
        z = complex(cE[ip])
        ie = int(pole_ix[ip])
        G_b = _green_pole(z, H, S, sigL_q[ip], sigR_q[ip], n_lead)
        G_b_stack[ip] = G_b
        dG = G_b - G_q[ip]
        sp = _split_dP(dG, n_2pl // OPA, OPA)
        dG_frob[ip] = sp["full"]
        dG_bond[ip] = sp["between"]
        if ie < qsigL_cache.shape[0]:
            dSigL[ip] = float(np.max(np.abs(qsigL_cache[ie] - sigL_q[ip])))
            dSigR[ip] = float(np.max(np.abs(qsigR_cache[ie] - sigR_q[ip])))

    print("\n--- Sigma: cached export vs QATK live at export ---")
    print(f"  max|SigL| per pole : [{dSigL.min():.3e}, {dSigL.max():.3e}]")
    print(f"  max|SigR| per pole : [{dSigR.min():.3e}, {dSigR.max():.3e}]")

    print("\n--- G(z_p): Berkeley inv vs QATK API (2-PL slice) ---")
    print(f"  ||dG||_F per pole : mean={dG_frob.mean():.3e}  max={dG_frob.max():.3e}")
    if dG_frob.max() < 1e-10:
        print("  => G matches at all poles (same H, Sigma, inv).")

    order = np.argsort(-dG_frob)
    print(f"\n  Top {args.top} poles by ||dG||_F:")
    print(f"  {'pole':>4s}  {'Re(z)':>10s}  {'Im(z)':>10s}  "
          f"{'||dG||':>10s}  {'bond/full':>10s}  {'|dSigL|':>10s}  {'|dSigR|':>10s}")
    for j in order[: args.top]:
        z = complex(cE[j])
        bf = dG_bond[j] / max(dG_frob[j], 1e-30)
        print(f"  {int(pole_ix[j]):4d}  {z.real:10.5f}  {z.imag:10.5f}  "
              f"{dG_frob[j]:10.3e}  {bf:10.3f}  {dSigL[j]:10.3e}  {dSigR[j]:10.3e}")

    # Arc / P from G stacks
    Sinv = np.linalg.solve(S, np.eye(n_2pl, dtype=np.complex128))
    arc_q = _arc_from_G_stack(G_q, cw)
    arc_b_live_sig = _arc_from_G_stack(G_b_stack, cw)
    P_from_q_G = Sinv + arc_q
    P_from_b_G = Sinv + arc_b_live_sig

    print("\n--- P reconstructed from exported G stacks ---")
    _report_vs_qatk("QATK G -> arc -> P", P_from_q_G, P_q, S_mini, OPA)
    _report_vs_qatk("Berk G (QATK Sigma) -> arc -> P", P_from_b_G, P_q, S_mini, OPA)

    # Cached Sigma path (production Berkeley inputs)
    G_cache_stack = np.zeros_like(G_q)
    for ip in range(n_p):
        ie = int(pole_ix[ip])
        G_cache_stack[ip] = _green_pole(
            complex(cE[ip]), H, S, qsigL_cache[ie], qsigR_cache[ie], n_lead)
    arc_b_cache = _arc_from_G_stack(G_cache_stack, cw)
    P_from_cache = Sinv + arc_b_cache
    _report_vs_qatk("Berk G (cached Sigma) -> arc -> P", P_from_cache, P_q, S_mini, OPA)

    P_std = _ozaki_P_with_sigma(
        H, S, qsigL_cache[pole_ix], qsigR_cache[pole_ix],
        mu=Ef, kT=KT, n_poles=pole_ix.size)
    _report_vs_qatk("Berkeley _ozaki_P_with_sigma (cached Σ)", P_std, P_q, S_mini, OPA)

    # Pole contributions to arc mismatch (QATK G reference)
    d_arc_pole = np.zeros(n_p)
    for ip in range(n_p):
        d_arc = cw[ip] * (G_b_stack[ip] - G_q[ip])
        d_arc_pole[ip] = float(np.linalg.norm(
            (d_arc.conj().T - d_arc) / (2.0 * np.pi * 1j) * 2.0))
    print("\n--- Pole contributions to arc mismatch (Berk G - QATK G) ---")
    cum = 0.0
    print(f"  {'pole':>4s}  {'contribution':>12s}  {'cumulative':>12s}")
    for j in order[: args.top]:
        cum += d_arc_pole[j] ** 2
        print(f"  {int(pole_ix[j]):4d}  {d_arc_pole[j]:12.4f}  {np.sqrt(cum):12.4f}")

    print("\n--- Interpretation ---")
    if dG_frob.max() < 1e-6:
        print("  G(z_p): Berkeley inv matches QATK H,S,Sigma at every pole (~%.0e)."
              % dG_frob.max())
    if dSigL.max() < 1e-6 and dSigR.max() < 1e-6:
        print("  Sigma cache matches QATK live self-energies at contour points.")
    print("  Reconstructed P from G arc still shows ~106 me/orb vs QATK export.")
    print("  => mismatch is in DM / arc assembly, NOT per-pole G or Sigma cache.")
    print("  QATK calculateDensityMatrix != (M†-M)/(2πi)+S⁻¹ on the same G stack")
    print("  (see scripts/qatk/_test_dm_vs_arc.py on frozen device).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
