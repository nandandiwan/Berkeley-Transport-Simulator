"""
Edge n(z) spike diagnostics — local phi vs Sigma gauge mismatch.

The bias driver uses::

    delta_phi = phi_iter - (phi_qatk + BC_L)     # orbital profile on H
    Sigma     = fixed QATK cache (QATK lead bulk at phi_L=0, phi_R=Vbi)

At SCF convergence ``delta_phi -> 0`` in the bulk when ``phi_iter`` tracks the
translated QATK profile.  Edge spikes appear when **local** ``phi(atom_0)``
drifts below ``phi_qatk(atom_0)+BC_L`` while Sigma still describes the QATK
lead — the FEM Dirichlet face + evanescent Sigma coupling amplifies a ~30 mV
local mismatch into ~1–2 me/atom on atoms 0 / -1.

This script:
  1. Confirms the reference (QATK Sigma, delta_phi=0).
  2. Separates **uniform gauge shift** (bulk-breaking) from **local contact drift**.
  3. Sweeps synthetic left-contact phi bump vs edge Mulliken error.
  4. Tests a **contact-local Sigma shift** (recursion L at z+dphi_L, QATK R).

Outputs in ``device_sims/diagnostics/``.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from bias_parallel_workers import _init_negf_ozaki_k_worker, negf_ozaki_k_worker
from energy_integration import OzakiContour
from negf_functions import KT
from negf_si import upper_arc_equilibrium_population_recursive
from parallel_pool import clamp_workers, default_n_workers
from pn_sigma_cache import build_recursion_sigma_cache
from si_data import lead_principal_layer_blocks_kresolved, load_pn_junction_data

OUT = ROOT / "tests" / "diagnostics"
DEFAULT_DATA = ROOT / "data" / "TB_pn_junction_2e19_Vbias_p0p1000V"


def negf_n_atom(
    H_dev_k, S_dev_k, kweights, qsigL, qsigR, cE, cw, baseline, opa,
    *, delta_phi_orb=None, n_workers: int = 32,
) -> np.ndarray:
    n_k, n_orb = H_dev_k.shape[:2]
    n_atoms = n_orb // opa
    dphi = (np.zeros(n_orb, dtype=np.complex128) if delta_phi_orb is None
            else np.asarray(delta_phi_orb, dtype=np.complex128))
    acc = np.zeros(n_orb, dtype=np.float64)
    nw = clamp_workers(n_workers, n_k)
    if nw <= 1:
        for ik in range(n_k):
            H = H_dev_k[ik].astype(np.complex128).copy()
            if np.any(dphi != 0):
                H[np.arange(n_orb), np.arange(n_orb)] -= dphi
            n_k_orb = upper_arc_equilibrium_population_recursive(
                H, S_dev_k[ik],
                sigma_fn=lambda *a, **kw_: (_ for _ in ()).throw(RuntimeError()),
                contour_E=cE, contour_weights=cw, eta=0.0,
                population_model="mulliken",
                SL_arc_cache=qsigL[ik], SR_arc_cache=qsigR[ik],
                hermitise=True, baseline_per_orbital=baseline,
            )
            acc += float(kweights[ik]) * n_k_orb
    else:
        with ProcessPoolExecutor(
            max_workers=nw,
            initializer=_init_negf_ozaki_k_worker,
            initargs=(
                H_dev_k, S_dev_k, qsigL, qsigR, cE, cw, baseline, kweights,
            ),
        ) as pool:
            tasks = [(ik, dphi) for ik in range(n_k)]
            for part in pool.map(negf_ozaki_k_worker, tasks, chunksize=1):
                acc += part
    return 2.0 * acc.reshape(n_atoms, opa).sum(axis=1)


def make_local_drift(
    phi_qatk_atom: np.ndarray,
    opa: int,
    *,
    BC_L: float,
    left_bump_V: float = 0.0,
    right_bump_V: float = 0.0,
    left_atoms: int = 2,
    right_atoms: int = 2,
    right_vbi_res_V: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (phi_berk_atom, delta_phi_orb) in driver convention."""
    phi_berk = phi_qatk_atom.copy() + BC_L
    phi_berk[:left_atoms] += left_bump_V
    phi_berk[-right_atoms:] += right_bump_V
    phi_ref_orb = np.repeat(phi_qatk_atom + BC_L, opa)
    phi_berk_orb = np.repeat(phi_berk, opa)
    delta = phi_berk_orb - phi_ref_orb
    if abs(right_vbi_res_V) > 0:
        delta[-8 * opa:] -= right_vbi_res_V
    return phi_berk, delta.astype(np.complex128)


def edge_err(n: np.ndarray, n_ref: np.ndarray) -> dict:
    e = (n - n_ref) * 1e3
    return {
        "max": float(np.max(np.abs(e))),
        "rms": float(np.sqrt(np.mean(e ** 2))),
        "L0": float(e[0]),
        "L1": float(e[1]),
        "Rm1": float(e[-1]),
        "Rm2": float(e[-2]),
        "bulk": float(np.max(np.abs(e[8:-8]))),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--phi-L", type=float, default=-0.0648)
    p.add_argument("--phi-R", type=float, default=1.2308)
    p.add_argument("--bump-mV", type=float, nargs="+",
                   default=[0, 10, 20, 30, 40, 50],
                   help="Left-contact phi bumps to sweep (mV).")
    p.add_argument("--n-workers", type=int, default=None,
                   help="k-parallel NEGF workers (default: NEGF_N_WORKERS env or 32).")
    args = p.parse_args()
    n_workers = default_n_workers(args.n_workers if args.n_workers is not None else 32)

    data_dir = Path(args.data_dir)
    tag = data_dir.name
    print("=" * 72)
    print("Edge spike — local phi vs Sigma gauge")
    print(f"  data: {data_dir}")
    print("=" * 72)

    data = load_pn_junction_data(data_dir)
    Ef = float(data.fermi_level_eV)
    opa = int(data.orbs_per_atom or 10)
    H_dev_k = np.load(data_dir / "H_device_kstack.npy")
    S_dev_k = np.load(data_dir / "S_device_kstack.npy")
    kweights = np.load(data_dir / "kweights_xy.npy").astype(float)
    n_qatk = np.load(data_dir / "mulliken_qatk_per_atom.npy")
    phi_qatk = np.load(data_dir / "phi_qatk_atom_V.npy")
    n_atoms = H_dev_k.shape[1] // opa

    Vbi_qatk = float(phi_qatk[-8:].mean() - phi_qatk[:8].mean())
    BC_L = float(args.phi_L)
    BC_R = float(args.phi_R)
    dVbi = (BC_R - BC_L) - Vbi_qatk

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    cE = np.asarray(cE, dtype=np.complex128)
    cw = np.asarray(cw, dtype=np.complex128)
    qsigL_q = np.load(data_dir / "qatk_sigma_L.npy")
    qsigR_q = np.load(data_dir / "qatk_sigma_R.npy")

    z = (np.load(data_dir / "atom_z_angstrom.npy")
         if (data_dir / "atom_z_angstrom.npy").is_file()
         else np.arange(n_atoms, dtype=float))

    n_k = int(H_dev_k.shape[0])
    kw = dict(H_dev_k=H_dev_k, S_dev_k=S_dev_k, kweights=kweights,
              cE=cE, cw=cw, baseline=oc.baseline_per_orbital, opa=opa,
              n_workers=n_workers)

    print(f"  n_k={n_k}  n_atoms={n_atoms}  Ef={Ef:+.4f} eV")
    print(f"  NEGF workers      : {clamp_workers(n_workers, n_k)} "
          f"(requested {n_workers}, cap n_k={n_k})")
    print(f"  Vbi_qatk={Vbi_qatk:+.4f} V  BC_L/R={BC_L:+.4f}/{BC_R:+.4f} V")
    print(f"  dVbi (Berkeley-QATK) = {dVbi*1e3:+.1f} mV")
    print(f"  QATK phi(L ext)={phi_qatk[:8].mean()*1e3:+.1f} mV  "
          f"phi(R ext)={phi_qatk[-8:].mean()*1e3:+.1f} mV")
    print(f"  Berkeley ref phi(L)={BC_L*1e3:+.1f} mV  "
          f"phi(R)={BC_R*1e3:+.1f} mV")

    # --- Phase 1: reference & uniform gauge (misleading bulk shift) --------
    print("\n--- Phase 1: reference vs uniform gauge shift ---")
    t0 = time.time()
    n_ref = negf_n_atom(qsigL=qsigL_q, qsigR=qsigR_q, delta_phi_orb=None, **kw)
    st_ref = edge_err(n_ref, n_qatk)
    print(f"  REF delta=0           : max={st_ref['max']:.3f} me  "
          f"L0={st_ref['L0']:+.2f}  bulk={st_ref['bulk']:.3f}  "
          f"({time.time()-t0:.1f}s)")

    _, d_uniform = make_local_drift(phi_qatk, opa, BC_L=BC_L)
    d_uniform[:] = -BC_L  # wrong: uniform -BC_L on all orbitals (old probe B)
    t0 = time.time()
    n_uni = negf_n_atom(qsigL=qsigL_q, qsigR=qsigR_q, delta_phi_orb=d_uniform, **kw)
    st_uni = edge_err(n_uni, n_qatk)
    print(f"  UNIFORM dphi=-BC_L    : max={st_uni['max']:.3f} me  "
          f"L0={st_uni['L0']:+.2f}  bulk={st_uni['bulk']:.3f}  "
          f"({time.time()-t0:.1f}s)  [bulk-breaking gauge artefact]")

    # Driver convention at convergence: delta=0 with translated ref
    _, d_conv = make_local_drift(phi_qatk, opa, BC_L=BC_L)
    t0 = time.time()
    n_conv = negf_n_atom(qsigL=qsigL_q, qsigR=qsigR_q, delta_phi_orb=d_conv, **kw)
    st_conv = edge_err(n_conv, n_qatk)
    print(f"  CONVERGED delta=0     : max={st_conv['max']:.3f} me  "
          f"L0={st_conv['L0']:+.2f}  ({time.time()-t0:.1f}s)")

    # --- Phase 2: local contact bump sweep ---------------------------------
    print("\n--- Phase 2: local left-contact phi bump (fixed QATK Sigma) ---")
    print(f"  {'bump/mV':>8s}  {'L0/me':>8s}  {'L1/me':>8s}  "
          f"{'bulk/me':>8s}  {'max/me':>8s}")
    bump_mV = [float(x) for x in args.bump_mV]
    sweep_L0, sweep_max, sweep_bulk = [], [], []
    n_sweep: dict[float, np.ndarray] = {}
    for bm in bump_mV:
        bV = bm * 1e-3
        _, delta = make_local_drift(
            phi_qatk, opa, BC_L=BC_L, left_bump_V=bV,
            right_vbi_res_V=dVbi if bm == 0 else 0.0)
        if bm == 0:
            _, delta = make_local_drift(
                phi_qatk, opa, BC_L=BC_L, right_vbi_res_V=dVbi)
        t0 = time.time()
        n_b = negf_n_atom(qsigL=qsigL_q, qsigR=qsigR_q, delta_phi_orb=delta, **kw)
        st = edge_err(n_b, n_qatk)
        sweep_L0.append(st["L0"])
        sweep_max.append(st["max"])
        sweep_bulk.append(st["bulk"])
        n_sweep[bm] = n_b
        print(f"  {bm:8.1f}  {st['L0']:+8.2f}  {st['L1']:+8.2f}  "
              f"{st['bulk']:8.3f}  {st['max']:8.3f}  ({time.time()-t0:.1f}s)")

    # --- Phase 3: contact-local Sigma shift fix at 30 mV bump --------------
    bump_test = 30.0
    bV = bump_test * 1e-3
    phi_berk, delta_loc = make_local_drift(
        phi_qatk, opa, BC_L=BC_L, left_bump_V=bV, right_vbi_res_V=dVbi)
    drift_L = float(np.mean(phi_berk[:8] - (phi_qatk[:8] + BC_L)))

    print(f"\n--- Phase 3: fixes at +{bump_test:.0f} mV left bump "
          f"(drift_L={drift_L*1e3:+.1f} mV vs translated QATK) ---")
    blocks, _ = lead_principal_layer_blocks_kresolved(data)
    t0 = time.time()
    qsigL_shift = build_recursion_sigma_cache(
        blocks["L"], 0.0, cE, energy_shift_V=drift_L)
    print(f"  built L Sigma (phi_lead=0, E+={drift_L*1e3:+.1f} mV) "
          f"in {time.time()-t0:.1f}s")

    t0 = time.time()
    n_broken = negf_n_atom(qsigL=qsigL_q, qsigR=qsigR_q, delta_phi_orb=delta_loc, **kw)
    st_broken = edge_err(n_broken, n_qatk)
    print(f"  QATK Sigma (broken)   : L0={st_broken['L0']:+.2f} me  "
          f"max={st_broken['max']:.3f}  ({time.time()-t0:.1f}s)")

    t0 = time.time()
    n_hybrid = negf_n_atom(qsigL=qsigL_shift, qsigR=qsigR_q, delta_phi_orb=delta_loc, **kw)
    st_hybrid = edge_err(n_hybrid, n_qatk)
    print(f"  hybrid L-shift Sigma: L0={st_hybrid['L0']:+.2f} me  "
          f"max={st_hybrid['max']:.3f}  ({time.time()-t0:.1f}s)")

    # Extension overwrite (cosmetic mask used in some drivers)
    n_ext = n_broken.copy()
    W = 2
    n_bulk_L = float(np.mean(n_qatk[:8]))
    n_bulk_R = float(np.mean(n_qatk[-8:]))
    n_ext[:W] = n_bulk_L
    n_ext[-W:] = n_bulk_R
    st_ext = edge_err(n_ext, n_qatk)
    print(f"  + extension pin W=2 : L0={st_ext['L0']:+.2f} me  "
          f"max={st_ext['max']:.3f}  (post-process mask only)")

    # --- Plots -------------------------------------------------------------
    OUT.mkdir(parents=True, exist_ok=True)
    vbias = "p0.1" if "p0p1000" in tag else tag

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0, 0]
    ax.plot(z, phi_qatk * 1e3, "k-", lw=1.5, label=r"$\phi_{\rm QATK}$")
    ax.plot(z, (phi_qatk + BC_L) * 1e3, "C0--", lw=1.2,
            label=r"$\phi_{\rm QATK}+BC_L$")
    ax.plot(z, phi_berk * 1e3, "C3.-", ms=3,
            label=rf"$\phi_{{\rm berk}}$ (+{bump_test:.0f} mV L bump)")
    ax.set_ylabel(r"$\phi$ (mV)")
    ax.set_xlabel("z (Å)")
    ax.set_title("Potential profiles (gauge + local drift)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(bump_mV, sweep_L0, "o-", label="atom 0")
    ax.axhline(st_ref["L0"], color="k", ls=":", alpha=0.5, label="ref L0")
    ax.set_xlabel("left-contact phi bump (mV)")
    ax.set_ylabel(r"$n_0 - n_{\rm QATK}$ (me/atom)")
    ax.set_title("Edge spike vs local phi bump\n(fixed QATK Sigma)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(z, n_qatk, "k-", lw=2, alpha=0.85, label="QATK n(z)")
    ax.plot(z, n_ref, "C2:", lw=1.2, label="Berkeley REF")
    ax.plot(z, n_sweep.get(30.0, n_broken), "C1.-", ms=3,
            label=f"+30 mV bump, QATK Sigma")
    ax.plot(z, n_hybrid, "C4.-", ms=3, label="+30 mV, hybrid L Sigma")
    ax.set_xlabel("z (Å)")
    ax.set_ylabel(r"$n$ (e/atom)")
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.3)
    ax.set_title("n(z) profiles")

    ax = axes[1, 1]
    for label, n, c in [
        ("REF", n_ref, "C2"),
        (f"+{bump_test:.0f}mV QATK", n_broken, "C1"),
        (f"+{bump_test:.0f}mV hybrid", n_hybrid, "C4"),
        ("+pin W=2", n_ext, "C5"),
    ]:
        mask = (z <= z[7]) | (z >= z[-8])
        ax.plot(z[mask], (n - n_qatk)[mask] * 1e3, ".-", ms=4, color=c,
                label=label)
    ax.axhline(0, color="k", ls=":", alpha=0.4)
    ax.set_xlabel("z (Å)")
    ax.set_ylabel(r"$n - n_{\rm QATK}$ (me/atom)")
    ax.set_title("Edge zoom")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    fig.suptitle(f"Edge spike diagnostics  {tag}  BC_L={BC_L*1e3:+.0f} mV",
                 fontsize=11)
    fig.tight_layout()
    fig_path = OUT / "probe_edge_spike_local_phi.png"
    fig.savefig(fig_path, dpi=140)
    plt.close(fig)

    # Sensitivity bulk vs edge
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(bump_mV, sweep_L0, "o-", label=r"atom 0 ($n-n_{\rm QATK}$)")
    ax.plot(bump_mV, sweep_bulk, "s--", label="bulk max (atoms 8:-8)")
    ax.set_xlabel("synthetic left-contact phi bump (mV)")
    ax.set_ylabel("error (me/atom)")
    ax.set_title("Local phi drift: edge vs bulk (fixed QATK Sigma)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "probe_edge_spike_sensitivity.png", dpi=140)
    plt.close(fig)

    summary = [
        "# Edge n(z) spike — local phi / Sigma gauge",
        f"# data: {data_dir}",
        f"# BC_L={BC_L:+.5f} V  BC_R={BC_R:+.5f} V  dVbi={dVbi*1e3:+.1f} mV",
        "",
        "## Mechanism",
        "- Driver: delta_phi = phi_iter - (phi_qatk + BC_L) on H; Sigma fixed.",
        "- At convergence delta_phi~0 in bulk; edge spikes need LOCAL phi drift",
        "  at atoms 0/-1 while Sigma stays at QATK lead bulk.",
        "- Uniform -BC_L on all orbitals breaks bulk (~13 me) — NOT the SCF path.",
        "",
        "## Phase 1",
        f"REF (delta=0):        max={st_ref['max']:.3f} me  L0={st_ref['L0']:+.2f}",
        f"UNIFORM -BC_L:        max={st_uni['max']:.3f} me  (artefact)",
        f"CONVERGED delta=0:    max={st_conv['max']:.3f} me",
        "",
        "## Phase 2 bump sweep (fixed QATK Sigma)",
    ]
    for bm, l0, mx, bk in zip(bump_mV, sweep_L0, sweep_max, sweep_bulk):
        summary.append(
            f"  bump={bm:5.1f} mV: L0={l0:+6.2f} me  bulk={bk:.3f} me  max={mx:.3f} me")
    summary += [
        "",
        f"## Phase 3 @ +{bump_test:.0f} mV bump",
        f"QATK Sigma:           L0={st_broken['L0']:+.2f} me",
        f"Hybrid L-shift Sigma: L0={st_hybrid['L0']:+.2f} me",
        f"Extension pin W=2:    L0={st_ext['L0']:+.2f} me (cosmetic)",
        "",
        "## Recommended fix direction",
        "1. Minimize local phi drift: PHI_EXTENSION_BC (already on), tighter FEM",
        "2. Contact-local Sigma: rebuild L Sigma at E + (phi_L_ext - phi_QATK_L)",
        "   per SCF iter when |drift| > few mV (not global BC energy shift).",
        "3. Do NOT apply uniform gauge shift to Sigma — breaks bulk density.",
    ]
    sum_path = OUT / "probe_edge_spike_summary.txt"
    sum_path.write_text("\n".join(summary) + "\n")

    np.savez(
        OUT / "probe_edge_spike_local_phi.npz",
        z=z, n_qatk=n_qatk, phi_qatk=phi_qatk, n_ref=n_ref,
        bump_mV=np.array(bump_mV), sweep_L0=np.array(sweep_L0),
        n_broken=n_broken, n_hybrid=n_hybrid,
    )
    print(f"\n  saved -> {fig_path}")
    print(f"  saved -> {OUT / 'probe_edge_spike_sensitivity.png'}")
    print(f"  saved -> {sum_path}")


if __name__ == "__main__":
    main()
