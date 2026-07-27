#!/usr/bin/env python3
"""Summarize ``qatk_dm_k0_variant_audit.py`` output.

Identifies which numpy conversion recipe yields a PSD DM and how each
variant compares to legacy ``density_matrix_kstack`` and ``P_from_arc``.

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_dm_k0_variant_audit.py
    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_dm_k0_variant_audit.py \\
        --audit-dir tests/diagnostics/intrinsic_dm_k0_variant_audit
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

ROOT = tests._paths.ROOT
DEFAULT = ROOT / "tests" / "diagnostics" / "intrinsic_dm_k0_variant_audit"
MULLIKEN_TOL_ME = 0.01


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-dir", type=Path, default=DEFAULT)
    ap.add_argument("--mulliken-tol-me", type=float, default=MULLIKEN_TOL_ME)
    args = ap.parse_args()

    adir = args.audit_dir.resolve()
    summary_path = adir / "variant_summary.json"
    if not summary_path.is_file():
        print("Missing %s" % summary_path)
        print("Run qatk_dm_k0_variant_audit.py with atkpython first.")
        return 1

    summary = json.loads(summary_path.read_text())
    P_legacy = np.load(adir / "P_legacy_kstack_k0.npy")
    S = np.load(adir / "S_canonical_k0.npy")
    P_arc = np.load(adir / "P_from_arc_k0.npy") if (adir / "P_from_arc_k0.npy").is_file() else None

    print("=" * 78)
    print("DM k=0 export variant audit (Berkeley reader)")
    print("=" * 78)
    print("  dir : %s" % adir)
    print("  k   : %d  %s" % (summary["k_index"], summary["kpoint"]))
    leg = summary["legacy_kstack_occ"]
    print("  legacy kstack PSD: min=%+.4f max=%+.4f #neg=%d  valid=%s" % (
        leg["min"], leg["max"], leg["n_neg"], leg["valid"]))

    reps = summary.get("repeat_asarray_frob", [])
    if reps:
        print("  repeat ||dP|| (asarray): %s" % ["%.2e" % r for r in reps])

    print("\n  %-22s  %8s  %8s  %8s  %8s  PSD" % (
        "variant", "||d leg||", "orb me", "mull me", "||d arc||"))
    print("  " + "-" * 72)

    psd_variants = []
    for name, st in sorted(summary["variants"].items()):
        occ = st["occ"]
        arc = st.get("frob_vs_arc")
        arc_s = "%8.3f" % arc if arc is not None else "     n/a"
        psd = "OK" if occ["valid"] else "BAD"
        print("  %-22s  %8.3f  %8.3f  %8.3f  %s  %s" % (
            name,
            st["frob_vs_ref"],
            st["orb_max_me_vs_ref"],
            st["mull_max_me_vs_api"],
            arc_s,
            psd,
        ))
        if occ["valid"]:
            psd_variants.append((name, st))

    print("\n  VERDICT:")
    if leg["valid"]:
        print("  Legacy kstack is already PSD — export bug was elsewhere.")
    else:
        print("  Legacy density_matrix_kstack is NON-PSD at k=0.")
        if not psd_variants:
            print("  No tested variant is PSD — corruption is inside QATK DM storage.")
        else:
            # Mulliken-identical PSD variants
            mull_ok = [v for v in psd_variants if v[1]["mull_max_me_vs_api"] < args.mulliken_tol_me]
            arc_ok = [v for v in psd_variants if v[1].get("frob_vs_arc", 1e9) < 1e-6]
            print("  PSD variants: %s" % ", ".join(v[0] for v in psd_variants))
            if mull_ok:
                print("  PSD + Mulliken API match (<%.2f me): %s" % (
                    args.mulliken_tol_me, ", ".join(v[0] for v in mull_ok)))
            zero_vs_legacy = [v for v in psd_variants if v[1]["frob_vs_ref"] < 1e-10]
            if zero_vs_legacy:
                print("  Same matrix as legacy (||d||<1e-10): %s — bug is NOT numpy conversion."
                      % ", ".join(v[0] for v in zero_vs_legacy))
            elif all(v[1]["mull_max_me_vs_api"] < 1e-6 for v in psd_variants):
                print("  All PSD variants match Mulliken to ~0 me but differ from legacy full P.")
                print("  => legacy kstack corrupts off-diagonal / spectrum; use PSD variant for P compare.")
            if arc_ok:
                print("  Matches P_from_arc: %s" % ", ".join(v[0] for v in arc_ok))

    if P_arc is not None:
        # Berkeley cross-check if arc stack on disk
        print("\n  Berkeley P reference check:")
        for label, fname in [
            ("asarray", "P_variant_asarray_k0.npy"),
            ("toArray_spin_sum", "P_variant_toArray_spin_sum_k0.npy"),
        ]:
            pth = adir / fname
            if pth.is_file():
                P = np.load(pth)
                print("    %-20s  ||P-P_arc||=%.3e  mull max=%.3f me" % (
                    label,
                    np.linalg.norm(P - P_arc),
                    np.max(np.abs(np.real(np.diag((P - P_arc) @ S)))) * 1e3,
                ))

    best = summary.get("best_psd_variant")
    if best:
        print("\n  Recommended P reference variant: %s" % best["name"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
