#!/usr/bin/env python3
"""Batch biased PN junction sweep: QATK export + Σ cache + Berkeley SCF + plots.

Per bias point (V=0 skipped by default; see ``--no-skip-v0``):
  1. QATK device export (``qatk_PN_junction_bias.py``)
  2. QATK Ozaki Σ cache (``qatk_compute_sigma.py`` → ``qatk_sigma_*.npy``)
  3. QATK reference plots (``plot_qatk_bias.py``)
  4. Berkeley SCF: ``lead_bulk_scf`` + adaptive BC + QATK Σ + spill-in + transport

Example (run in tmux; QATK export + Σ per voltage is slow):

    cd ~/Desktop/NEGF_project/Berkeley-Transport-Simulator/src
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
    NEGF_N_WORKERS=32 PYTHONPATH=device_sims:. \\
    nohup python -u device_sims/run_bias_voltage_sweep.py --n-workers 32 \\
      --skip-qatk --skip-qatk-sigma \\
      > device_sims/logs/bias_sweep_full.log 2>&1 &

    # Full sweep (QATK export + Σ where missing):
    PYTHONPATH=device_sims:. python -u device_sims/run_bias_voltage_sweep.py \\
        --n-workers 32 2>&1 | tee device_sims/logs/bias_sweep_full.log

    # Single voltage, Berkeley only:
    PYTHONPATH=device_sims:. python -u device_sims/run_bias_voltage_sweep.py \\
        --skip-qatk --skip-qatk-sigma --voltages 0.1 -0.1
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from bias_qatk_sigma import run_qatk_sigma_cache, sigma_cache_complete
from bias_sweep_common import (
    DEFAULT_VOLTAGES_V,
    SWEEP_ROOT,
    berkeley_output_dir,
    bias_tag,
    data_dir_for_bias,
    qatk_output_dir,
    voltages_for_sweep,
)
from qatk_launch import (
    ATKPYTHON,
    DEFAULT_ATK_N,
    atk_thread_env,
    build_atkpython_cmd,
    qatk_bias_script,
)

PYTHON = Path.home() / ".conda/envs/negf_env/bin/python"
QATK_BIAS_SCRIPT = qatk_bias_script()


def _ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _step_banner(step: int, n_steps: int, title: str) -> None:
    print(f"\n{'─' * 72}", flush=True)
    print(f"[{_ts()}]  STEP {step}/{n_steps}: {title}", flush=True)
    print(f"{'─' * 72}", flush=True)


def _run(
    cmd: list[str],
    *,
    log_path: Path | None = None,
    cwd: Path | None = None,
    env: dict | None = None,
    prefix: str = "",
    stream: bool = True,
):
    print("\n>>", " ".join(str(c) for c in cmd), flush=True)
    t0 = time.time()
    run_env = os.environ.copy()
    run_env["PYTHONUNBUFFERED"] = "1"
    if env is not None:
        run_env.update(env)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w") as logf:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd or ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=run_env,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                logf.write(line)
                logf.flush()
                if stream:
                    tag = f"[{prefix}] " if prefix else "  "
                    print(f"{tag}{line}", end="", flush=True)
            proc.wait()
    else:
        proc = subprocess.run(cmd, cwd=cwd or ROOT, check=False, env=run_env)
    dt = time.time() - t0
    print(f"  finished in {dt:.1f}s  exit={proc.returncode}", flush=True)
    if proc.returncode != 0:
        raise SystemExit(
            f"command failed ({proc.returncode}): {' '.join(map(str, cmd))}")


def _archive_old_plots():
    """Move scattered legacy plots out of device_sims/plots/."""
    plots = _HERE / "plots"
    archive = plots / "_archive_pre_sweep"
    archive.mkdir(parents=True, exist_ok=True)
    keep = {"bias_sweep", "_archive_pre_sweep"}
    for item in sorted(plots.iterdir()):
        if not item.is_dir() or item.name in keep:
            continue
        dest = archive / item.name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(item), str(dest))
        print(f"archived {item.name} -> {dest}")
    for pat in ("scf_*.png", "scf_*.npz"):
        for f in plots.glob(pat):
            dest = archive / f.name
            if f.is_file():
                shutil.move(str(f), str(dest))
                print(f"archived {f.name}")


def run_one_voltage(
    vbias_V: float,
    *,
    sweep_idx: int,
    sweep_total: int,
    skip_qatk: bool,
    skip_qatk_sigma: bool,
    skip_berkeley: bool,
    skip_qatk_plots: bool,
    max_iter: int,
    n_workers: int,
    charge_tol: float,
    scf_tol: float,
    adaptive_bc_tol: float,
    atkpython: Path,
    force_sigma: bool,
    atk_n: int,
):
    tag = bias_tag(vbias_V)
    data_dir = data_dir_for_bias(vbias_V)
    run_dir = SWEEP_ROOT / tag
    berk_dir = berkeley_output_dir(vbias_V)
    qatk_dir = qatk_output_dir(vbias_V)
    log_dir = run_dir / "logs"
    run_dir.mkdir(parents=True, exist_ok=True)
    n_steps = sum([
        not skip_qatk,
        not skip_qatk_sigma,
        not skip_qatk_plots,
        not skip_berkeley,
    ])
    if n_steps == 0:
        n_steps = 1
    step = 0

    print(f"\n{'#' * 72}", flush=True)
    print(f"#  SWEEP {sweep_idx}/{sweep_total}   V_bias = {vbias_V:+.4f} V   tag = {tag}",
          flush=True)
    print(f"#  started {_ts()}", flush=True)
    print(f"#  data_dir  = {data_dir}", flush=True)
    print(f"#  berkeley  = {berk_dir}", flush=True)
    print(f"#  qatk      = {qatk_dir}", flush=True)
    print(f"#  atk_mpi   = {atk_n} rank{'s' if atk_n != 1 else ''}", flush=True)
    print(f"{'#' * 72}", flush=True)

    # --- 1. QATK biased-device export ---------------------------------
    if not skip_qatk:
        step += 1
        _step_banner(step, max(n_steps, 4),
                      f"QATK biased-device SCF export  (V={vbias_V:+.4f} V)")
        if not data_dir.is_dir() or not (data_dir / "H_device_kstack.npy").is_file():
            print(f"  running qatk_PN_junction_bias.py — "
                  f"{atk_n} ATK MPI rank{'s' if atk_n != 1 else ''}",
                  flush=True)
            _run(
                build_atkpython_cmd(
                    QATK_BIAS_SCRIPT,
                    "--conc=2e19",
                    f"--bias={vbias_V:g}",
                    atkpython=atkpython,
                    n_mpi=atk_n,
                ),
                log_path=log_dir / "qatk_export.log",
                prefix="QATK export",
                env=atk_thread_env(),
            )
        else:
            print(f"  SKIP: QATK data already present in {data_dir.name}",
                  flush=True)

    if not data_dir.is_dir():
        raise SystemExit(f"missing data_dir: {data_dir}")

    # --- 2. QATK Recursion Σ on Ozaki M=64 contour --------------------
    if not skip_qatk_sigma:
        step += 1
        _step_banner(step, max(n_steps, 4),
                      "QATK RecursionSelfEnergy Σ cache  (Ozaki M=64)")
        if force_sigma or not sigma_cache_complete(data_dir):
            run_qatk_sigma_cache(
                data_dir, atkpython,
                atk_n=atk_n,
                log_path=log_dir / "qatk_sigma.log",
                stream=True,
            )
        else:
            print(f"  SKIP: QATK Sigma cache already complete in {data_dir.name}",
                  flush=True)

    # --- 3. QATK reference plots --------------------------------------
    if not skip_qatk_plots:
        step += 1
        _step_banner(step, max(n_steps, 4), "QATK reference plots")
        _run(
            [str(PYTHON), "-u", str(_HERE / "plot_qatk_bias.py"),
             "--data-dir", str(data_dir),
             "--output-dir", str(qatk_dir)],
            log_path=log_dir / "qatk_plots.log",
            prefix="QATK plots",
        )

    # --- 4. Berkeley SCF (lead_bulk_scf + adaptive BC + QATK Σ) -------
    if not skip_berkeley:
        step += 1
        _step_banner(step, max(n_steps, 4),
                     "Berkeley SCF  (lead_bulk_scf + adaptive BC + transport)")
        print(f"  workers={n_workers}  max_iter={max_iter}  sigma=qatk_file",
              flush=True)
        print(f"  tol: |dphi|<={scf_tol:.0e} V  |rho|<={charge_tol:.0e} e/atom  "
              f"adaptive-bc<={adaptive_bc_tol:.0e} e/atom",
              flush=True)
        print(f"  expect ~20–25 min; SCF iter lines stream below", flush=True)
        berk_dir.mkdir(parents=True, exist_ok=True)
        _run(
            [str(PYTHON), "-u", str(_HERE / "silicon_pn_bias.py"),
             f"--vbias={vbias_V:g}",
             "--vbi-source=lead_bulk_scf",
             "--adaptive-bc",
             "--mode=slater",
             "--sigma-method=qatk_file",
             "--spill-in",
             "--no-contact-sigma-r",
             "--transport",
             f"--max-iter={max_iter}",
             f"--n-workers={n_workers}",
             f"--charge-tol={charge_tol:g}",
             f"--scf-tol={scf_tol:g}",
             f"--adaptive-bc-tol={adaptive_bc_tol:g}",
             f"--data-dir={data_dir}",
             f"--output-dir={berk_dir}",
             f"--label=adaptiveBC_{tag}"],
            log_path=log_dir / "berkeley_scf.log",
            prefix="Berkeley",
            env={
                "PYTHONPATH": "device_sims:.",
                "NEGF_N_WORKERS": str(n_workers),
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "MPLCONFIGDIR": "/tmp/mpl",
            },
        )

    print(f"\n[{_ts()}]  DONE  V_bias={vbias_V:+.4f} V  ({tag})", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--voltages", type=float, nargs="+",
        default=DEFAULT_VOLTAGES_V,
        help="Bias voltages in V (default: full presentation set).")
    p.add_argument(
        "--skip-v0", action=argparse.BooleanOptionalAction, default=True,
        help=("Omit V=0 from the sweep (default: skip). QATK export + Σ + "
              "Berkeley still run for every other --voltages entry."))
    p.add_argument("--skip-qatk", action="store_true",
                   help="Skip QATK bias export (use existing DFT_data).")
    p.add_argument("--skip-qatk-sigma", action="store_true",
                   help="Skip QATK Sigma cache build (use existing qatk_sigma_*.npy).")
    p.add_argument("--force-sigma", action="store_true",
                   help="Rebuild QATK Sigma even if cache looks complete.")
    p.add_argument("--skip-berkeley", action="store_true")
    p.add_argument("--skip-qatk-plots", action="store_true")
    p.add_argument("--skip-archive", action="store_true",
                   help="Do not move old plots to _archive_pre_sweep.")
    p.add_argument("--max-iter", type=int, default=35)
    p.add_argument("--charge-tol", type=float, default=1.0e-4)
    p.add_argument("--scf-tol", type=float, default=1.0e-5)
    p.add_argument("--adaptive-bc-tol", type=float, default=1.0e-5)
    p.add_argument("--n-workers", type=int, default=32,
                   help="Parallel workers for Berkeley hot paths (default 32).")
    p.add_argument("--atkpython", type=Path, default=ATKPYTHON)
    p.add_argument(
        "--atk-n", type=int, default=DEFAULT_ATK_N,
        help=("MPI ranks for QATK export + Σ cache. "
              f"Default {DEFAULT_ATK_N}. Use 1 for serial atkpython."))
    p.add_argument("--atk-serial", action="store_true",
                   help="Force serial atkpython (same as --atk-n 1).")
    args = p.parse_args()
    voltages = voltages_for_sweep(args.voltages, skip_v0=args.skip_v0)
    atk_n = 1 if args.atk_serial else int(args.atk_n)
    if not voltages:
        raise SystemExit("no voltages to run (empty list after --skip-v0)")

    print(f"\n{'=' * 72}", flush=True)
    print(f"BIAS VOLTAGE SWEEP  started {_ts()}", flush=True)
    print(f"  voltages   : {voltages}", flush=True)
    if args.skip_v0 and any(abs(v) <= 1.0e-12 for v in args.voltages):
        print(f"  (skipped V=0; requested {args.voltages})", flush=True)
    print(f"  n_workers  : {args.n_workers}", flush=True)
    print(f"  atk_mpi    : {atk_n} rank{'s' if atk_n != 1 else ''}", flush=True)
    print(f"  max_iter   : {args.max_iter}", flush=True)
    print(f"  charge_tol : {args.charge_tol:.0e} e/atom", flush=True)
    print(f"  scf_tol    : {args.scf_tol:.0e} V", flush=True)
    print(f"  adaptive_bc: {args.adaptive_bc_tol:.0e} e/atom", flush=True)
    print(f"  output     : {SWEEP_ROOT}", flush=True)
    print(f"{'=' * 72}\n", flush=True)

    if not args.skip_archive:
        _archive_old_plots()

    SWEEP_ROOT.mkdir(parents=True, exist_ok=True)
    summary_lines = [
        "# Bias voltage sweep summary",
        "# lead_bulk_scf + adaptive-bc + sigma=qatk_file + spill-in + mode=slater + transport",
        f"# started {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        f"{'V_bias':>10s}  {'tag':>18s}  {'I_Berk/nA':>14s}  {'I_QATK/nA':>14s}",
    ]

    total = len(voltages)
    for i, vbias_V in enumerate(voltages, start=1):
        run_one_voltage(
            vbias_V,
            sweep_idx=i,
            sweep_total=total,
            skip_qatk=args.skip_qatk,
            skip_qatk_sigma=args.skip_qatk_sigma,
            skip_berkeley=args.skip_berkeley,
            skip_qatk_plots=args.skip_qatk_plots,
            max_iter=args.max_iter,
            n_workers=args.n_workers,
            charge_tol=args.charge_tol,
            scf_tol=args.scf_tol,
            adaptive_bc_tol=args.adaptive_bc_tol,
            atkpython=args.atkpython,
            force_sigma=args.force_sigma,
            atk_n=atk_n,
        )
        berk_npz = berkeley_output_dir(vbias_V) / "results.npz"
        qatk_npz = qatk_output_dir(vbias_V) / "results.npz"
        I_b = I_q = float("nan")
        if berk_npz.is_file():
            d = np_load_scalar(berk_npz, "I_berkeley_A")
            I_b = d if d is not None else float("nan")
        if qatk_npz.is_file():
            d = np_load_scalar(qatk_npz, "I_landauer_A")
            I_q = d if d is not None else float("nan")
        summary_lines.append(
            f"{vbias_V:+10.4f}  {bias_tag(vbias_V):>18s}  "
            f"{I_b*1e9:14.6e}  {I_q*1e9:14.6e}")

    summary_path = SWEEP_ROOT / "sweep_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n")
    print(f"\n[{_ts()}]  Wrote {summary_path}", flush=True)


def np_load_scalar(path: Path, key: str):
    import numpy as np
    try:
        with np.load(path, allow_pickle=True) as z:
            if key not in z.files:
                return None
            return float(np.asarray(z[key]).reshape(()))
    except Exception:
        return None


if __name__ == "__main__":
    main()
