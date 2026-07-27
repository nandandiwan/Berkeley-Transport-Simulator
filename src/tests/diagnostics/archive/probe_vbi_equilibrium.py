#!/usr/bin/env python
"""Vbi-focused equilibrium SCF using the proven 3D FEM + RGF path.

Two modes:

  qatk-pin
      BC_L = 0, BC_R = QATK extension Vbi (+1113 mV) from electrode dump.
      Full 3D FEM Poisson + NEGF; validates Poisson at correct contacts.

  adaptive (default)
      1. isolated electrode brentq -> initial Vbi ~ +1015 mV
      2. 3D FEM Poisson SCF with P-control on BC_R until right-extension
         Mulliken matches doping (8-atom window, QATK equivalent bulk)
      3. Reports converged Vbi_adapted vs QATK extension ref (+1113 mV)

Outputs:
    plots/vbi_equilibrium_<mode>_<tag>.png
    diagnostics/cache/vbi_equilibrium_<mode>_<tag>.npz
"""
from __future__ import annotations

import argparse
import datetime as _dt
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
EQ_SCRIPT = ROOT / "silicon_pn_equilibrium.py"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=["qatk-pin", "adaptive"], default="adaptive",
        help=("qatk-pin: pin Dirichlet to QATK Vbi (exact by construction); "
              "adaptive: self-consistent Vbi via lead_bulk_scf + adaptive BC "
              "(default)."))
    parser.add_argument("--max-iter", type=int, default=30)
    args = parser.parse_args()

    tag = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    label = f"vbi_{args.mode}_{tag}"

    cmd = [
        sys.executable, "-u", str(EQ_SCRIPT),
        "--label", label,
        "--max-iter", str(args.max_iter),
        "--mode", "gaussian",
    ]
    if args.mode == "qatk-pin":
        cmd += [
            "--vbi-source", "qatk_extension",
            "--no-adaptive-bc",
        ]
    else:
        cmd += [
            "--vbi-source", "lead_bulk_scf",
            "--electrode-scf", "isolated",
            "--adaptive-bc",
            "--adaptive-bc-W", "8",
        ]

    print("=" * 72)
    print(f"Vbi equilibrium probe  mode={args.mode}  tag={tag}")
    print("=" * 72)
    print("Command:", " ".join(cmd))
    print()

    env = dict(__import__("os").environ)
    env["PYTHONPATH"] = f"{ROOT / 'device_sims'}:{ROOT}"

    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
