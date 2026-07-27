#!/usr/bin/env python3
"""Compare QATK G^R export vs Berkeley block/dense G and Mulliken paths.

Reads ``qatk_GR_block_mulliken_export.py`` output and (when ``G_*_stack.npy``
present) compares per-pole:

  * ``G_man``     — dense inv from export (SCF H_DM + cached Σ)
  * ``G_api``     — QATK ``calculateRetardedGreenFunction``
  * ``G_berk_dense`` — Berkeley ``dense_retarded_green``
  * ``G_berk_block`` — Berkeley block RGF diagonal blocks assembled

Mulliken paths vs ``density_matrix_kstack`` reference:

  * export: dense_api, dense_man, blocks_api, blocks_man
  * Berkeley: ``integrate_retarded_green_on_contour`` + production pool

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_qatk_GR_block_mulliken.py \\
        --export-dir data/TB_pn_junction_2e19_ozakiM64/qatk_GR_block_mulliken \\
        --reference-dir data/TB_pn_junction_2e19_ozakiM64
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401

ROOT = tests._paths.ROOT
sys.path.insert(0, str(ROOT / "scripts" / "qatk"))
from gr_mulliken_numpy import (  # noqa: E402
    HARTREE_TO_EV,
    assemble_block_tridiagonal,
    extract_nn_pl_blocks,
)

from bias_parallel_workers import kweighted_equilibrium_observables_pool
from dense_negf import dense_retarded_green
from energy_integration import OzakiContour
from negf_functions import KT
from negf_si import _retarded_partial_inverse_blocks
from parallel_pool import clamp_workers

DEFAULT_REF = ROOT / "data" / "TB_pn_junction_2e19_ozakiM64"
DEFAULT_EXPORT = DEFAULT_REF / "qatk_GR_block_mulliken"
OUT_PNG = ROOT / "tests" / "diagnostics" / "plots" / "qatk_GR_block_mulliken.png"
OPA = 10


def _compare_g_stacks(G_ref, H, S, sigL_k, sigR_k, cE, n_lead, label):
    """Per-pole ||G_ref - G_berk|| (dense inv and RGF NN blocks)."""
    n_orb = H.shape[0]
    n_p = cE.size
    d_dense = np.zeros(n_p)
    d_block = np.zeros(n_p)
    for ip, z in enumerate(cE):
        sL = sigL_k[ip]
        sR = sigR_k[ip]
        G_dense = dense_retarded_green(z, H, S, sL, sR, eta=0.0)
        d_dense[ip] = np.linalg.norm(G_ref[ip] - G_dense)
        Gd, Gu, Gl = _retarded_partial_inverse_blocks(z, H, S, sL, sR, eta=0.0)
        G_bt = assemble_block_tridiagonal(
            Gd, Gu, Gl, n_orb=n_orb, block_size=n_lead)
        d, u, l = extract_nn_pl_blocks(G_ref[ip], n_lead, n_orb)
        G_ref_bt = assemble_block_tridiagonal(
            d, u, l, n_orb=n_orb, block_size=n_lead)
        d_block[ip] = np.linalg.norm(G_ref_bt - G_bt)
    return {
        "label": label,
        "max_dense": float(np.max(d_dense)),
        "max_block_nn": float(np.max(d_block)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT)
    ap.add_argument("--reference-dir", type=Path, default=DEFAULT_REF)
    ap.add_argument("--n-workers", type=int, default=16)
    ap.add_argument("--skip-pool", action="store_true",
                    help="skip Berkeley production pool (use export k-weighted Mulliken)")
    ap.add_argument("--g-compare-k", type=int, default=0,
                    help="k-index for per-pole G stack compare (-1=skip)")
    ap.add_argument("--output", type=Path, default=OUT_PNG)
    args = ap.parse_args()

    export_dir = args.export_dir.resolve()
    ref_dir = args.reference_dir.resolve()
    if not export_dir.is_dir():
        print("Missing export dir: %s" % export_dir)
        print("Run qatk_GR_block_mulliken_export.py first (atkpython).")
        return 1

    summary_path = export_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}

    meta = json.loads((ref_dir / "metadata.json").read_text())
    Ef = float(meta["fermi_level_eV"])
    HART = HARTREE_TO_EV
    H_k = np.load(ref_dir / "H_device_kstack_DM.npy").astype(np.complex128) * HART
    S_k = np.load(ref_dir / "S_device_kstack_DM.npy")
    sigL = np.load(ref_dir / "qatk_sigma_L.npy")
    sigR = np.load(ref_dir / "qatk_sigma_R.npy")
    P_k = np.load(ref_dir / "density_matrix_kstack.npy")
    kw = np.load(ref_dir / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()
    phi = np.load(ref_dir / "phi_qatk_atom_V.npy")
    Vbi = float(phi[-8:].mean() - phi[:8].mean())
    n_ref_file = np.load(ref_dir / "mulliken_qatk_per_atom.npy")
    z = np.load(ref_dir / "central_coords_angstrom.npy")[:, 2]

    cE = np.load(export_dir / "contour_E.npy")
    cw = np.load(export_dir / "contour_W.npy")
    oc = OzakiContour(mu=Ef, kT=KT, n_poles=int(meta.get("ozaki_poles", 64)))
    baseline = oc.baseline_per_orbital
    shift_orb = -0.5 * Vbi * np.ones(H_k.shape[1], np.complex128)
    n_lead = int(sigL.shape[-1])

    print("=" * 72)
    print("QATK G^R block Mulliken probe")
    print("=" * 72)
    print("  export : %s" % export_dir)
    print("  ref    : %s" % ref_dir)

    if summary.get("kweighted_max_dn_me"):
        print("\n  From export summary.json (me/atom vs kstack @ k):")
        for k, v in summary["kweighted_max_dn_me"].items():
            print("    %-14s  %.4f" % (k, v))

    # Berkeley production pool vs kstack (optional; ~3 min)
    dn_pool = None
    n_berk_pool = None
    if not args.skip_pool:
        t0 = time.perf_counter()
        cE_prod, cw_prod = oc.points_and_weights()
        n_pool, _ = kweighted_equilibrium_observables_pool(
            H_k, S_k, kw, shift_orb, sigL, sigR, cE_prod, cw_prod,
            baseline_per_orbital=baseline,
            n_workers=clamp_workers(args.n_workers, H_k.shape[0]))
        n_berk_pool = (2.0 * n_pool).reshape(-1, OPA).sum(axis=1)
        dn_pool = (n_berk_pool - n_ref_file) * 1e3
        print("\n  Berkeley pool (block Gint path) vs kstack:")
        print("    max|dn| = %.4f me  (%.1f s)" % (
            np.max(np.abs(dn_pool)), time.perf_counter() - t0))

    # Per-k export Mulliken + G compare when stacks saved
    k_dirs = sorted(export_dir.glob("k[0-9][0-9]"))
    g_reports = []
    for kdir in k_dirs:
        ik = int(kdir.name[1:])
        n_kref = np.load(kdir / "mulliken_kstack_ref.npy")
        for tag in ("dense_man", "blocks_man", "dense_api", "blocks_api"):
            p = kdir / ("mulliken_%s.npy" % tag)
            if p.is_file():
                dn = (np.load(p) - n_kref) * 1e3
                print("  k=%2d %-12s max|dn| = %.4f me" % (ik, tag, np.max(np.abs(dn))))

        g_norm_p = kdir / "G_api_vs_man_dev_norm.npy"
        if not g_norm_p.is_file():
            g_norm_p = kdir / "G_api_vs_man_norm.npy"
        if g_norm_p.is_file():
            gdiff = np.load(g_norm_p)
            print("  k=%2d G_api vs G_dev: max=%.2e mean=%.2e"
                  % (ik, float(np.max(gdiff)), float(np.mean(gdiff))))
        g_scf_p = kdir / "G_scf_vs_dev_norm.npy"
        if g_scf_p.is_file():
            gscf = np.load(g_scf_p)
            print("  k=%2d G_scf vs G_dev: max=%.2e mean=%.2e"
                  % (ik, float(np.max(gscf)), float(np.mean(gscf))))

        g_api_p = kdir / "G_api_stack.npy"
        g_man_p = kdir / "G_man_stack.npy"
        if (g_api_p.is_file() and g_man_p.is_file()
                and args.g_compare_k >= 0 and ik == args.g_compare_k):
            G_api = np.load(g_api_p)
            G_man = np.load(g_man_p)
            H = np.load(kdir / "H_eff.npy")
            S = np.load(kdir / "S.npy")
            sLk = sigL[ik]
            sRk = sigR[ik]
            g_reports.append(_compare_g_stacks(
                G_man, H, S, sLk, sRk, cE, n_lead, "G_man vs berk"))
            g_reports.append(_compare_g_stacks(
                G_api, H, S, sLk, sRk, cE, n_lead, "G_api vs berk"))
            print("\n  k=%d G stack vs Berkeley (max over poles):" % ik)
            for rep in g_reports[-2:]:
                print("    %-16s  ||ΔG||_dense=%.2e  ||ΔG_bt||_nn=%.2e"
                      % (rep["label"], rep["max_dense"], rep["max_block_nn"]))
            d_am = np.array([np.linalg.norm(G_api[i] - G_man[i]) for i in range(len(cE))])
            print("    G_api vs G_man (stack) max=%.2e" % float(np.max(d_am)))

    # k-weighted from export npy if present
    acc = {}
    for tag in ("dense_man", "blocks_man", "kstack"):
        p = export_dir / ("mulliken_kweighted_%s.npy" % tag)
        if p.is_file():
            acc[tag] = np.load(p)
    if "dense_man" in acc and "kstack" in acc:
        dn = (acc["blocks_man"] - acc["kstack"]) * 1e3
        n_plot_berk = acc["blocks_man"]
        n_plot_ref = acc["kstack"]
    elif dn_pool is not None:
        dn = dn_pool
        n_plot_berk = n_berk_pool
        n_plot_ref = n_kstack
    else:
        dn = np.zeros_like(n_ref_file)
        n_plot_berk = n_ref_file
        n_plot_ref = n_ref_file

    order = np.argsort(z)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax = axes[0]
    ax.plot(z[order], n_plot_ref[order], "C3--", lw=1.4, label="QATK kstack ref")
    ax.plot(z[order], n_plot_berk[order], "C0-", lw=1.8, label="Gint Mulliken")
    ax.set_ylabel("n (e/atom)")
    ax.legend()
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot(z[order], dn[order], "C1.-", ms=3)
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("z (Å)")
    ax.set_ylabel("Δn (me/atom)")
    ax.set_title("max |Δn| = %.3f me/atom" % np.max(np.abs(dn)))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("\n  plot -> %s" % args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
