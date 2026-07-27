#!/usr/bin/env python3
"""Load QATK ``qatk_dm_builder_full_export`` output and compare all P variants.

Run after atkpython export::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_qatk_full_export.py
    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_qatk_full_export.py \\
        --ref-label P_calculateDensityMatrix
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

ROOT = tests._paths.ROOT
DEFAULT_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_qatk_dm_full_k0"
OPA = 10
H_NZ = 1e-12


def _bond_hzero_errors(P: np.ndarray, P_ref: np.ndarray, H: np.ndarray,
                       S: np.ndarray, *, bs: int, npl: int) -> tuple[float, float, float]:
    nat = bs // OPA
    bond_sq = hzero_sq = 0.0
    for pl in range(npl):
        for ia in range(nat):
            for ja in range(nat):
                if ia == ja:
                    continue
                r0 = pl * bs + ia * OPA
                c0 = pl * bs + ja * OPA
                Hblk = H[r0:r0 + OPA, c0:c0 + OPA]
                d = P[r0:r0 + OPA, c0:c0 + OPA] - P_ref[r0:r0 + OPA, c0:c0 + OPA]
                if np.linalg.norm(Hblk) >= H_NZ and abs(ia - ja) == 1:
                    bond_sq += float(np.linalg.norm(d) ** 2)
                elif np.linalg.norm(Hblk) < H_NZ:
                    hzero_sq += float(np.linalg.norm(d) ** 2)
    for pl in range(npl - 1):
        r0 = pl * bs + (nat - 1) * OPA
        c0 = (pl + 1) * bs
        d = P[r0:r0 + OPA, c0:c0 + OPA] - P_ref[r0:r0 + OPA, c0:c0 + OPA]
        bond_sq += float(np.linalg.norm(d) ** 2)
    dP = P - P_ref
    orb = float(np.max(np.abs(np.real(np.diag(dP @ S))))) * 1e3
    return float(np.sqrt(bond_sq)), float(np.sqrt(hzero_sq)), orb


def _diagnose_gfc_pole0(edir: Path) -> None:
    """Post-hoc gfc scaling check on saved 2-PL pole-0 stacks."""
    paths = ("gfcL_stack_2pl.npy", "rhoL_manual_stack_2pl.npy")
    if not all((edir / p).is_file() for p in paths):
        return
    gfc = np.load(edir / "gfcL_stack_2pl.npy")[0]
    doc = np.load(edir / "rhoL_manual_stack_2pl.npy")[0]
    meir = doc * (2.0 * np.pi)  # old export stored doc; meir = doc*2pi if doc was meir/2pi
    # Recompute meir from G if G stack present
    if (edir / "G_stack_2pl.npy").is_file() and (edir / "SigmaL_stack.npy").is_file():
        G = np.load(edir / "G_stack_2pl.npy")[0]
        sL = np.load(edir / "SigmaL_stack.npy")[0]
        g = 1j * (sL - sL.conj().T)
        n = sL.shape[0]
        doc_fresh = G[:, :n] @ g @ G.conj().T[:n, :]
        meir_fresh = doc_fresh / (2.0 * np.pi)
        doc = doc_fresh
        meir = meir_fresh

    print("\n  Pole-0 Left gfc diagnostics (2-PL slice):")
    for label, ref in [
        ("vs QATK doc recipe", doc),
        ("vs Meir-Wingreen/2pi", meir),
    ]:
        d = gfc - ref
        rel = np.linalg.norm(d) / max(np.linalg.norm(ref), 1e-30)
        print(f"    {label:<28s}  max|d|={np.max(np.abs(d)):.3e}  rel={rel:.3%}")
    nz = np.abs(doc) > 1e-12
    if np.any(nz):
        ratio = np.median(np.abs(gfc[nz]) / np.abs(doc[nz]))
        print(f"    median |gfc|/|doc| on support     = {ratio:.4f}")


def _print_reading(meta: dict, edir: Path) -> None:
    norms_scf = meta.get("norms_vs_P_scf_export", {})
    norms_dm = meta.get("norms_vs_P_calculateDensityMatrix", {})
    print("\n  Interpretation:")
    if norms_scf.get("P_calculateDensityMatrix", 0) and norms_scf["P_calculateDensityMatrix"] > 1.0:
        print("    • Frozen-phi calculateDensityMatrix ≠ SCF export P (~21) — expected.")
        print("      Use --ref-label P_calculateDensityMatrix for same-run comparisons.")
    if norms_scf.get("P_from_arc") and norms_scf["P_from_arc"] < 10:
        print("    • P_from_arc vs SCF export (~6.8) = known arc-formula gap (not G).")
    if norms_scf.get("P_from_gfc_sum", 0) > 100:
        print("    • P_from_gfc_sum is huge — Σ w·(GΓG†) is NOT the Ozaki arc integrator.")
        print("      Do not use weighted GFC sum as equilibrium DM.")
    if norms_scf.get("P_from_manual_rho_sum", 0) > 20:
        print("    • P_from_manual_rho_sum (~32) same wrong integrator as Berkeley lead_split.")
    gfc_doc = meta.get("max_gfcL_vs_qatk_doc", meta.get("max_gfcL_vs_manual"))
    if gfc_doc is not None and gfc_doc > 0.01:
        print("    • gfc API vs manual doc recipe max ~%.2e — check inUnitsOf(eV)."
              % gfc_doc)
        print("      Re-export after qatk_dm_builder_full_export.py fix to refresh.")
    elif gfc_doc is not None and gfc_doc < 1e-6:
        print("    • gfc API matches QATK doc recipe (G[:,:n]ΓG†[:n,:]) at all poles.")
    if norms_dm.get("P_from_arc") and norms_dm["P_from_arc"] > 15:
        print("    • Even vs frozen P_dm, arc differs (~21) — calculateDensityMatrix")
        print("      is not the pole-sum arc on this device.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--ref-label", default="P_scf_export")
    args = ap.parse_args()

    edir = args.export_dir.resolve()
    if not edir.is_dir():
        print("Missing export dir: %s" % edir)
        print("Run qatk_dm_builder_full_export.py first.")
        return 1

    meta = json.loads((edir / "metadata.json").read_text())
    H = np.load(edir / "H_k0.npy")
    S = np.load(edir / "S_k0.npy")
    bs = int(meta["n_lead"])
    npl = H.shape[0] // bs

    ref_candidates = {
        "P_scf_export": "P_scf_export_k0.npy",
        "P_calculateDensityMatrix": "P_calculateDensityMatrix_k0.npy",
    }
    ref_key = args.ref_label
    ref_file = ref_candidates.get(ref_key, ref_key)
    P_ref = np.load(edir / ref_file)

    P_variants = [
        ("P_calculateDensityMatrix", "P_calculateDensityMatrix_k0.npy"),
        ("P_from_arc", "P_from_arc_k0.npy"),
        ("P_from_gfc_sum", "P_from_gfc_sum_k0.npy"),
        ("P_from_manual_rho_sum", "P_from_manual_rho_sum_k0.npy"),
    ]

    print("=" * 78)
    print("QATK full export compare  ref=%s" % ref_key)
    print("=" * 78)
    print("  dir=%s  n_orb=%d  poles=%d..%d"
          % (edir, H.shape[0], meta["pole_start"], meta["pole_stop"]))
    for key in ("max_gfcL_vs_qatk_doc", "max_gfcL_vs_manual", "max_gfcR_vs_manual"):
        if key in meta:
            print("  %s = %.3e" % (key, meta[key]))
            break

    print(f"\n  {'variant':<28s}  {'||dP||':>9s}  {'bond':>9s}  "
          f"{'H=0':>9s}  {'orb me':>8s}")
    for label, fname in P_variants:
        path = edir / fname
        if not path.is_file():
            continue
        P = np.load(path)
        bond, h0, orb = _bond_hzero_errors(P, P_ref, H, S, bs=bs, npl=npl)
        print(f"  {label:<28s}  {np.linalg.norm(P - P_ref):9.4f}  "
              f"{bond:9.4f}  {h0:9.4f}  {orb:8.2f}")

    Sinv = np.linalg.solve(S, np.eye(H.shape[0]))
    arc_ref = P_ref - Sinv
    print(f"\n  Arc-only vs ref arc (P_ref - S^-1):")
    for label, fname in [
        ("arc_from_M", "arc_from_M_spin_k0.npy"),
        ("D_gfc_sum (×2)", "D_gfc_sum_spin_k0.npy"),
    ]:
        path = edir / fname
        if not path.is_file():
            continue
        arc = 2.0 * np.load(path)
        print(f"    {label:<28s}  ||darc||={np.linalg.norm(arc - arc_ref):.4f}")

    _diagnose_gfc_pole0(edir)
    _print_reading(meta, edir)

    if (edir / "api_probe.json").is_file():
        probe = json.loads((edir / "api_probe.json").read_text())
        missing = probe.get("missing", [])
        if missing:
            print("\n  API not in this QATK build:", ", ".join(missing))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
