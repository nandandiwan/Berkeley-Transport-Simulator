# -*- coding: utf-8 -*-
"""Phase 2: trace QATK's device DM per SCF iteration -- is it non-PSD from step 1?

Phase 1 (numpy, tests/diagnostics/probe_qatk_dm_leadsplit.py) proved the non-PSD is a
UNIFORM BULK feature of QATK's real-space DM construction (present in the isolated pure-bulk
electrode DM; identical across every device principal layer), NOT a lead/contact graft.

This script confirms that LIVE and per-iteration: it runs the doped Ozaki-M64 device SCF and
extracts the k-summed calculateDensityMatrix occupation eigenvalues after
  step 1        (max_steps=1  -> DM at the FIRST device iteration)
  converged     (max_steps=200)
If the DM is non-PSD already at step 1 (and stays so), the non-PSD is injected by QATK's DM
construction from the start -- not something that "develops" or is grafted at the contacts.
The verbose converged run's log ALSO prints the per-iteration Density Matrix Report
(L-ext / central / R-ext Mulliken), i.e. exactly what happens each iteration.

Run (needs a QATK license; ~8-10 min for both solves)::

    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \\
        scripts/qatk/qatk_scf_iteration_trace.py \\
        --ref-dir data/TB_pn_junction_2e19_ozakiM64 \\
        --concentration 2e19 --ozaki-poles 64 \\
        --output-dir /tmp/qatk_scf_iter_trace
"""
from __future__ import absolute_import

import argparse
import os
import sys
import time

import numpy as np
from NanoLanguage import *  # noqa: F401,F403

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from qatk_pn_ozaki_scf import _build_calculator, _build_device  # noqa: E402
from qatk_dm_psd_audit import _occ_stats, _to_c128  # noqa: E402


def _mp(msg):
    if processIsMaster():  # noqa: F405
        print(msg, flush=True)


def _ksummed_dm(device, kpts, kw):
    """k-weighted calculateDensityMatrix -> single 2-D (spin-summed) matrix."""
    kw = np.asarray(kw, dtype=float)
    kw = kw / kw.sum()
    acc = None
    for ik in range(kpts.shape[0]):
        kpt = tuple(float(x) for x in kpts[ik])
        raw = _to_c128(calculateDensityMatrix(device, kpoint=kpt))  # noqa: F405
        if raw.ndim == 3:            # (spin, n, n) -> spin-sum
            raw = raw.sum(axis=0)
        acc = raw * kw[ik] if acc is None else acc + raw * kw[ik]
    return acc


def _run_at_max_steps(concentration, ozaki_poles, max_steps, tol):
    device = _build_device(concentration)
    device.setCalculator(_build_calculator(
        ozaki_poles=ozaki_poles, max_steps=max_steps, tol=tol))
    t0 = time.time()
    device.update()
    dt = time.time() - t0
    return device, dt


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ref-dir", required=True)
    p.add_argument("--output-dir", default="/tmp/qatk_scf_iter_trace")
    p.add_argument("--concentration", type=float, default=2.0e19)
    p.add_argument("--ozaki-poles", type=int, default=64)
    p.add_argument("--tolerance", type=float, default=1.0e-5)
    p.add_argument("--steps", default="1,200",
                   help="comma list of max_steps values to probe (DM after N steps)")
    args = p.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    kpts = np.load(os.path.join(args.ref_dir, "kpoints_xy.npy")).astype(float)
    kw = np.load(os.path.join(args.ref_dir, "kweights_xy.npy")).astype(float)
    P_disk = None
    disk = os.path.join(args.ref_dir, "density_matrix_kstack.npy")
    if os.path.exists(disk):
        Pk = np.load(disk)
        w = kw / kw.sum()
        P_disk = np.einsum("k,kij->ij", w, Pk)

    _mp("=" * 74)
    _mp("QATK per-iteration DM PSD trace  (Ozaki M=%d, %.1e cm^-3)"
        % (args.ozaki_poles, args.concentration))
    _mp("=" * 74)

    step_list = [int(s) for s in args.steps.split(",") if s.strip()]
    results = {}
    for ms in step_list:
        _mp("\n---- running SCF with max_steps=%d ----" % ms)
        device, dt = _run_at_max_steps(
            args.concentration, args.ozaki_poles, ms, args.tolerance)
        P = _ksummed_dm(device, kpts, kw)
        st = _occ_stats(P)
        results[ms] = st
        np.save(os.path.join(args.output_dir, "P_ksum_maxsteps%d.npy" % ms), P)
        _mp("  [%6.1f s]  k-summed DM: eig[%+.4f, %+.4f]  neg_wt=%.4f  #<0=%d  "
            "trace=%.4f  PSD=%s"
            % (dt, st["min"], st["max"], st["neg_weight"], st["n_neg"],
               st["trace"], st["psd_valid"]))
        if P_disk is not None and ms == max(step_list):
            d = float(np.max(np.abs(P - P_disk)))
            _mp("  max|P_converged - density_matrix_kstack(disk)| = %.3e" % d)

    _mp("\n" + "=" * 74)
    _mp("SUMMARY (is the DM non-PSD from the first iteration?)")
    for ms in step_list:
        st = results[ms]
        _mp("  max_steps=%-4d  eig_min=%+.4f  neg_wt=%.4f  PSD=%s"
            % (ms, st["min"], st["neg_weight"], st["psd_valid"]))
    _mp("If eig_min < 0 already at max_steps=1, the non-PSD is structural in QATK's DM")
    _mp("construction (consistent with the isolated-bulk proof), not a developing/contact effect.")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
