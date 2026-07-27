#!/usr/bin/env python3
"""PN junction: Berkeley arc DM vs QATK converged DM (Ozaki M=64, H_DM).

Mirrors the intrinsic ``gen_valid_dm_kstack_arc`` / PSD validation:

  * Build spin-summed arc ``P_k = 2·arc_spin + S⁻¹`` on converged
    ``H_device_kstack_DM`` with centered Σ gauge (``H_eff = H_DM + 0.5·Vbi``).
  * PSD eigenvalue check on Berkeley arc vs QATK ``density_matrix_kstack``.
  * k-weighted ``‖ΔP‖``, Mulliken n(z), and diagnostic plots.

**Performance:** uses arc-only dense pole sum (64× ``solve`` per k).  Do **not**
call ``equilibrium_observables_one_k`` here — that runs a second full contour
(block Mulliken + dense arc) and roughly doubles runtime.

Parallelism: one process per k-point (``--workers``, default ``min(16, n_k)``).

Run from ``src/``::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_pn_junction_dm_arc_validate.py
    PROBE_WORKERS=16 PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_pn_junction_dm_arc_validate.py --save-stack
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401

from energy_integration import OzakiContour
from negf_functions import KT
from parallel_pool import clamp_workers

ROOT = tests._paths.ROOT
DEFAULT_DIR = ROOT / "data" / "TB_pn_junction_2e19_ozakiM64"
OUT_PNG = ROOT / "tests" / "diagnostics" / "plots" / "pn_junction_dm_arc_validate.png"
HART = 27.211386245988
OPA = 10
MULLIKEN_TOL_ME = 0.01  # do not claim Mulliken match until max|Δn| < this

_ST: dict = {}


def _load_h_dm_eV(data_dir: Path, meta: dict) -> np.ndarray:
    H = np.load(data_dir / "H_device_kstack_DM.npy")
    units = str(meta.get("hamiltonian_units", ""))
    if "Hartree" in units or float(np.max(np.abs(H))) < 3.0:
        return H.astype(np.complex128) * HART
    return H.astype(np.complex128)


def _init_worker(H, S, sigL, sigR, cE, cW, shift, n_lead):
    _ST.update(
        H=H, S=S, sigL=sigL, sigR=sigR, cE=cE, cW=cW,
        shift=shift, n_lead=n_lead)


def _arc_k(ik: int) -> tuple[int, np.ndarray, float]:
    """Arc-only DM at one k (64 dense solves; no block Mulliken pass)."""
    t0 = time.perf_counter()
    Hk = _ST["H"][ik].copy()
    Sk = _ST["S"][ik]
    n = Hk.shape[0]
    d = np.arange(n)
    Hk[d, d] -= _ST["shift"]
    nl = _ST["n_lead"]
    M = np.zeros((n, n), dtype=np.complex128)
    cE, cW = _ST["cE"], _ST["cW"]
    sL, sR = _ST["sigL"][ik], _ST["sigR"][ik]
    eye = np.eye(n, dtype=np.complex128)
    for ip in range(cE.size):
        z = cE[ip]
        A = z * Sk - Hk
        A[:nl, :nl] -= sL[ip]
        A[-nl:, -nl:] -= sR[ip]
        M += cW[ip] * np.linalg.solve(A, eye)
    arc = (M.conj().T - M) / (2.0j * np.pi)
    P = 2.0 * arc + np.linalg.inv(Sk)
    return int(ik), P, time.perf_counter() - t0


def _occ_stats(P: np.ndarray) -> dict:
    w = np.linalg.eigvalsh(0.5 * (P + P.conj().T))
    return {
        "min": float(w.min()),
        "max": float(w.max()),
        "n_neg": int((w < -1e-3).sum()),
        "n_over2": int((w > 2.001).sum()),
        "valid": bool(w.min() > -1e-3 and w.max() < 2.001),
    }


def _kweighted(stack: np.ndarray, kw: np.ndarray) -> np.ndarray:
    out = np.zeros_like(stack[0], dtype=np.complex128)
    for ik in range(stack.shape[0]):
        out += float(kw[ik]) * stack[ik]
    return out


def _mulliken_atom(P: np.ndarray, S: np.ndarray) -> np.ndarray:
    return np.real(np.diag(P @ S)).reshape(-1, OPA).sum(axis=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel k workers (default min(16, n_k) or PROBE_WORKERS)")
    ap.add_argument("--save-stack", action="store_true",
                    help="write density_matrix_kstack_arc.npy")
    ap.add_argument("--k-only", type=int, default=None,
                    help="build only this k index (debug)")
    ap.add_argument("--mulliken-tol-me", type=float, default=MULLIKEN_TOL_ME,
                    help="pass threshold for n(z) match (default 0.01 me/atom)")
    ap.add_argument("--p-ref", choices=("kstack", "arc", "valid"),
                    default="arc",
                    help="QATK P reference: arc stack, legacy kstack, or "
                         "density_matrix_kstack_valid.npy")
    args = ap.parse_args()

    D = args.data_dir.resolve()
    meta = json.loads((D / "metadata.json").read_text())
    Ef = float(meta["fermi_level_eV"])

    H = _load_h_dm_eV(D, meta)
    S = np.load(D / "S_device_kstack_DM.npy")
    P_qatk_legacy = np.load(D / "density_matrix_kstack.npy")
    P_qatk_arc = np.load(D / "density_matrix_kstack_arc.npy") if (
        D / "density_matrix_kstack_arc.npy").is_file() else None
    P_qatk_valid = np.load(D / "density_matrix_kstack_valid.npy") if (
        D / "density_matrix_kstack_valid.npy").is_file() else None
    if args.p_ref == "arc":
        if P_qatk_arc is None:
            raise SystemExit("--p-ref arc requires density_matrix_kstack_arc.npy "
                             "(run with --save-stack or gen_valid_dm_kstack_arc)")
        P_qatk = P_qatk_arc
        p_ref_label = "QATK arc stack"
    elif args.p_ref == "valid":
        if P_qatk_valid is None:
            raise SystemExit("--p-ref valid requires density_matrix_kstack_valid.npy "
                             "(run qatk_export_valid_dm_kstack.py)")
        P_qatk = P_qatk_valid
        p_ref_label = "QATK valid kstack"
    else:
        P_qatk = P_qatk_legacy
        p_ref_label = "QATK legacy kstack (non-PSD)"
    sigL = np.load(D / "qatk_sigma_L.npy")
    sigR = np.load(D / "qatk_sigma_R.npy")
    qE = np.load(D / "qatk_sigma_contour_E.npy").astype(np.complex128)
    kw = np.load(D / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()
    phi = np.load(D / "phi_qatk_atom_V.npy")
    n_ref = np.load(D / "mulliken_qatk_per_atom.npy")
    z = np.load(D / "central_coords_angstrom.npy")[:, 2]
    Vbi = float(phi[-8:].mean() - phi[:8].mean())

    n_k, n_orb, _ = H.shape
    n_lead = int(sigL.shape[-1])
    shift = -0.5 * Vbi * np.ones(n_orb, dtype=np.complex128)

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=int(meta.get("ozaki_poles", 64)))
    cE, cW = oc.points_and_weights()
    gauge_err = float(np.max(np.abs((cE - 0.5 * Vbi) - qE)))

    k_indices = [int(args.k_only)] if args.k_only is not None else list(range(n_k))
    n_tasks = len(k_indices)
    if args.workers is not None:
        nw = int(args.workers)
    elif os.environ.get("PROBE_WORKERS"):
        nw = int(os.environ["PROBE_WORKERS"])
    else:
        cpu = os.cpu_count() or 4
        # Each worker runs 64× O(n³) LAPACK solves; oversubscribing processes
        # (e.g. 16 workers on 8 cores) thrashes cache and is *slower*.
        nw = min(8, n_tasks, max(1, cpu // 2))
    nw = clamp_workers(nw, n_tasks)

    print("=" * 78)
    print("PN junction DM arc validation (Ozaki M=64, converged H_DM)")
    print("=" * 78)
    print(f"  data    : {D}")
    print(f"  Ef={Ef:.5f} eV  Vbi={Vbi:.5f} V  poles={cE.size}  k={n_k}")
    print(f"  Σ gauge : max|cE-0.5Vbi - qE| = {gauge_err:.3e}")
    print(f"  S=I?    : max|S-I| = {float(np.abs(S[0] - np.eye(n_orb)).max()):.3e}")
    print(f"  P ref   : {p_ref_label}")
    print(f"  workers : {nw}  (arc-only: {cE.size} dense solves per k, no block Mulliken)")
    print(f"  Mulliken pass threshold: < {args.mulliken_tol_me:.2f} me/atom vs QATK ref")

    t0 = time.time()
    P_arc = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)
    k_times: dict[int, float] = {}
    with ProcessPoolExecutor(
        max_workers=nw,
        initializer=_init_worker,
        initargs=(H, S, sigL, sigR, cE, cW, shift, n_lead),
    ) as pool:
        futures = {pool.submit(_arc_k, ik): ik for ik in k_indices}
        done = 0
        for fut in as_completed(futures):
            ik, Pk, dt_k = fut.result()
            P_arc[ik] = Pk
            k_times[ik] = dt_k
            done += 1
            print(f"    k={ik:2d} done  ({dt_k:.1f}s)  [{done}/{n_tasks}]", flush=True)

    wall = time.time() - t0
    per_k = [k_times[ik] for ik in k_indices if ik in k_times]
    print(f"  wall time: {wall:.1f}s  (mean {np.mean(per_k):.1f}s/k, "
          f"max {np.max(per_k):.1f}s/k)")

    # PSD per k
    leg_bad = sum(1 for ik in range(n_k) if not _occ_stats(P_qatk_legacy[ik])["valid"])
    if leg_bad:
        print(f"\n  legacy density_matrix_kstack: {leg_bad}/{n_k} k-slices non-PSD "
              f"(do not use for full-P compare)")
    print("\n  PSD occupations [0,2] per k (%s):" % p_ref_label)
    bad_q, bad_a = 0, 0
    frob_k = np.zeros(n_k)
    for ik in k_indices:
        sq = _occ_stats(P_qatk[ik])
        sa = _occ_stats(P_arc[ik])
        if not sq["valid"]:
            bad_q += 1
        if not sa["valid"]:
            bad_a += 1
        frob_k[ik] = float(np.linalg.norm(P_arc[ik] - P_qatk[ik]))
        if ik < 3 or ik == n_k - 1:
            print(f"    k={ik:2d}  QATK [{sq['min']:+.4f},{sq['max']:+.4f}] "
                  f"#neg={sq['n_neg']:3d} #>2={sq['n_over2']:3d}  |  "
                  f"arc [{sa['min']:+.4f},{sa['max']:+.4f}] "
                  f"#neg={sa['n_neg']:3d} #>2={sa['n_over2']:3d}  "
                  f"||dP||={frob_k[ik]:.3f}")
    if len(k_indices) == n_k:
        print(f"  non-PSD k-slices: QATK {bad_q}/{n_k}  arc {bad_a}/{n_k}")

    if len(k_indices) == n_k:
        Pq_w = _kweighted(P_qatk, kw)
        Pa_w = _kweighted(P_arc, kw)
        Sw = _kweighted(S, kw)
    else:
        ik = k_indices[0]
        Pq_w = P_qatk[ik]
        Pa_w = P_arc[ik]
        Sw = S[ik]
        print(f"\n  (k-only={ik}: slice comparison, not k-average)")
    dP = Pa_w - Pq_w
    n_arc = _mulliken_atom(Pa_w, Sw)
    n_q = _mulliken_atom(Pq_w, Sw)
    err_atom = (n_arc - n_ref) * 1e3
    err_vs_q = (n_arc - n_q) * 1e3

    print("\n  k-weighted full matrix:" if len(k_indices) == n_k else "\n  k-slice matrix:")
    print(f"    ||P_arc - P_QATK||_F = {np.linalg.norm(dP):.4f}")
    print(f"    max orb Mulliken |Δ| = "
          f"{np.max(np.abs(np.real(np.diag(dP @ Sw))))*1e3:.2f} me/orb")
    print(f"    max atom Mulliken |Δ| vs QATK P ref = {np.max(np.abs(err_vs_q)):.3f} me/atom")
    print(f"    max atom Mulliken |Δ| vs QATK mulliken ref = {np.max(np.abs(err_atom)):.3f} me/atom")
    tol = float(args.mulliken_tol_me)
    mull_pass = float(np.max(np.abs(err_atom))) < tol
    print(f"\n  Mulliken n(z) match (<{tol:.2f} me/atom): "
          f"{'PASS' if mull_pass else 'FAIL'}  (max={np.max(np.abs(err_atom)):.4f} me)")
    if not mull_pass:
        worst = int(np.argmax(np.abs(err_atom)))
        print(f"    worst atom {worst} at z={z[worst]:.2f} Å: "
              f"arc={n_arc[worst]:.6f} ref={n_ref[worst]:.6f}")
    print(f"    Tr(P S) arc={np.real(np.trace(Pa_w @ Sw)):.5f}  "
          f"QATK={np.real(np.trace(Pq_w @ Sw)):.5f}")

    if args.save_stack and len(k_indices) == n_k:
        out = D / "density_matrix_kstack_arc.npy"
        np.save(out, P_arc)
        print(f"\n  WROTE {out}")

    # Plot
    order = np.argsort(z)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0, 0]
    ax.plot(z[order], n_ref[order], "k-", lw=1.5, label="QATK Mulliken (SCF)")
    ax.plot(z[order], n_q[order], "C3--", lw=1.2, label="QATK DM kstack")
    ax.plot(z[order], n_arc[order], "C0.-", ms=3,
            label=f"Berkeley arc ({np.max(np.abs(err_atom)):.3f} me vs ref)")
    ax.set_ylabel("n (e/atom)")
    ax.set_title("Per-atom Mulliken n(z)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(z[order], err_vs_q[order], "C1.-", ms=3, label="arc − QATK P ref")
    ax.plot(z[order], err_atom[order], "C0.-", ms=3, alpha=0.6, label="arc − QATK ref")
    ax.axhline(0, color="k", lw=0.4)
    ax.axhline(tol, color="C2", ls="--", lw=0.8, label=f"±{tol:.2f} me")
    ax.axhline(-tol, color="C2", ls="--", lw=0.8)
    ax.set_xlabel("z (Å)")
    ax.set_ylabel("Δn (me/atom)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    if len(k_indices) == n_k:
        ax.bar(np.arange(n_k), frob_k, color="C0", alpha=0.8)
        ax.set_xlabel("k index")
        ax.set_ylabel("||P_arc − P_QATK||_F")
        ax.set_title("Per-k Frobenius error")
        ax.grid(alpha=0.3, axis="y")

    ax = axes[1, 1]
    sq0 = _occ_stats(P_qatk[0])
    sa0 = _occ_stats(P_arc[0])
    labels = ["QATK k=0", "arc k=0"]
    mins = [sq0["min"], sa0["min"]]
    maxs = [sq0["max"], sa0["max"]]
    x = np.arange(2)
    ax.bar(x - 0.15, mins, 0.3, label="eig min")
    ax.bar(x + 0.15, maxs, 0.3, label="eig max")
    ax.axhline(0, color="k", lw=0.4)
    ax.axhline(2, color="k", lw=0.4, ls="--")
    ax.set_xticks(x, labels)
    ax.set_ylabel("occupation eigenvalue")
    ax.set_title("PSD spectrum k=0")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    fig.suptitle(
        f"PN 2e19 Ozaki M64  ||ΔP||_kw={np.linalg.norm(dP):.2f}  "
        f"QATK non-PSD k={bad_q}/{n_k if len(k_indices) == n_k else '?'}",
        fontsize=11,
    )
    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  plot -> {OUT_PNG}")

    return 0 if mull_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
