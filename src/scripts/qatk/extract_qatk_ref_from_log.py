#!/usr/bin/env python3
"""Extract QATK reference data from a converged qatk_PN_junction.py log.

The MullikenPopulation export step crashed, so the npy files were never
written. But the same converged density-matrix report ("DM / DD" table)
was already printed in the SCF log, with one row per central-region
atom. We parse that table and save the per-atom Mulliken populations
plus a small metadata JSON so the rest of the cross-validation pipeline
(probe_poisson_vs_qatk.py, silicon_pn_equilibrium.py compare, etc.) can
run without re-launching atkpython.

Usage:
    python qatk_scripts/extract_qatk_ref_from_log.py \
        --log /tmp/qatk_run_2e19_resume3.log \
        --output-dir DFT_data/TB_pn_junction_2e19/
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

# Each row of the table looks like (note ATK uses Unicode pipes):
#   |   0  Si   [    1.920 ,    0.000 ,    0.679 ]    3.99965  -0.00035   |
ROW = re.compile(
    r"\|\s*(\d+)\s+([A-Za-z][A-Za-z]?)\s+"
    r"\[\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)\s*\]"
    r"\s+([-\d.eE+]+)\s+([-\d.eE+]+)"
)

# "phi(z_avg) end : +0.000, +1.113 V (built-in voltage estimate)"
PHI_LINE = re.compile(
    r"phi\(z_avg\)\s+end\s*:\s*([-\+\d.eE]+)\s*,\s*([-\+\d.eE]+)\s*V")
# "phi range      : [-0.001, +1.113] V"
PHI_RANGE = re.compile(
    r"phi range\s*:\s*\[\s*([-\+\d.eE]+)\s*,\s*([-\+\d.eE]+)\s*\]\s*V")
# "n_atom range   : [-0.0001, +0.0001] e/atom"
N_RANGE = re.compile(
    r"n_atom range\s*:\s*\[\s*([-\+\d.eE]+)\s*,\s*([-\+\d.eE]+)\s*\]")
# "Calculation Converged in 11 steps"
CONVERGED = re.compile(r"Calculation Converged in (\d+) steps")


def parse(log_path: Path):
    rows = []
    phi_left = phi_right = None
    phi_min = phi_max = None
    n_min = n_max = None
    n_steps = None
    for raw in log_path.read_text(errors="replace").splitlines():
        m = ROW.search(raw)
        if m is not None:
            idx = int(m.group(1))
            elem = m.group(2)
            x = float(m.group(3))
            y = float(m.group(4))
            z = float(m.group(5))
            dm = float(m.group(6))
            dd = float(m.group(7))
            rows.append((idx, elem, x, y, z, dm, dd))
            continue
        m = PHI_LINE.search(raw)
        if m is not None:
            phi_left = float(m.group(1))
            phi_right = float(m.group(2))
            continue
        m = PHI_RANGE.search(raw)
        if m is not None:
            phi_min = float(m.group(1))
            phi_max = float(m.group(2))
            continue
        m = N_RANGE.search(raw)
        if m is not None:
            n_min = float(m.group(1))
            n_max = float(m.group(2))
            continue
        m = CONVERGED.search(raw)
        if m is not None:
            n_steps = int(m.group(1))
            continue
    return rows, dict(
        phi_left_V=phi_left, phi_right_V=phi_right,
        phi_min_V=phi_min, phi_max_V=phi_max,
        n_atom_diff_min=n_min, n_atom_diff_max=n_max,
        scf_steps=n_steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--n-atoms-expected", type=int, default=104)
    args = ap.parse_args()

    rows, meta = parse(args.log)
    if not rows:
        raise SystemExit(f"No DM/DD rows found in {args.log}")
    # Keep only the FIRST occurrence per atom index (the final converged
    # report is the LAST one, but ATK prints intermediate updates with
    # the same format - use the LAST occurrence to be safe).
    last_per_idx = {}
    for r in rows:
        last_per_idx[r[0]] = r
    indices = sorted(last_per_idx.keys())
    if max(indices) + 1 != args.n_atoms_expected:
        print(f"  warning: expected {args.n_atoms_expected} atoms, "
              f"got {max(indices) + 1}")

    coords = np.array(
        [last_per_idx[i][2:5] for i in indices], dtype=float)
    elements = np.array([last_per_idx[i][1] for i in indices])
    mulliken = np.array([last_per_idx[i][5] for i in indices], dtype=float)
    dd = np.array([last_per_idx[i][6] for i in indices], dtype=float)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "mulliken_qatk_per_atom.npy", mulliken)
    np.save(args.output_dir / "n_qatk_atom_diff_e.npy", dd)
    np.save(args.output_dir / "central_coords_from_log_A.npy", coords)
    np.save(args.output_dir / "central_elements_from_log.npy", elements)

    out_meta = {
        "source_log": str(args.log),
        "extraction": "parsed from Density Matrix Report (DM, DD)",
        "n_atoms": int(mulliken.size),
        "scf_steps": meta["scf_steps"],
        "Vbi_estimate_V": (
            None if meta["phi_right_V"] is None or meta["phi_left_V"] is None
            else meta["phi_right_V"] - meta["phi_left_V"]),
        "phi_left_z_avg_V": meta["phi_left_V"],
        "phi_right_z_avg_V": meta["phi_right_V"],
        "phi_min_V": meta["phi_min_V"],
        "phi_max_V": meta["phi_max_V"],
        "n_atom_diff_range_e": [
            meta["n_atom_diff_min"], meta["n_atom_diff_max"]],
        "mulliken_min": float(mulliken.min()),
        "mulliken_max": float(mulliken.max()),
        "mulliken_mean": float(mulliken.mean()),
        "DD_min": float(dd.min()),
        "DD_max": float(dd.max()),
        "missing": [
            "phi_qatk_atom_V (per-atom potential)",
            "phi_qatk_grid_V (3D grid)",
            "n_qatk_grid_per_A3 (3D grid)",
        ],
    }
    (args.output_dir / "qatk_log_metadata.json").write_text(
        json.dumps(out_meta, indent=2))

    print(f"Wrote {mulliken.size} atoms to {args.output_dir}/")
    print(f"  mulliken: min={mulliken.min():.5f}  max={mulliken.max():.5f}  "
          f"mean={mulliken.mean():.5f}")
    print(f"  DD     : min={dd.min():+.5f}  max={dd.max():+.5f}")
    if out_meta["Vbi_estimate_V"] is not None:
        print(f"  V_bi   : {out_meta['Vbi_estimate_V']:+.4f} V "
              "(z-averaged phi(z_end) - phi(z_start))")
    print(f"  scf    : converged in {meta['scf_steps']} steps")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
