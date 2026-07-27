"""
Sigma–phi gauge mismatch diagnostics for the biased PN junction.

The bias driver (``silicon_pn_bias.py``) applies ``delta_phi`` to ``H`` but
keeps the QATK Σ cache fixed at the HDF5 lead bulk potential.  This probe
isolates edge Mulliken spikes by comparing:

  A) QATK Σ + delta_phi=0 at QATK phi          (reference, should match QATK n)
  B) QATK Σ + Berkeley delta_phi convention    (current lead_bulk_scf path)
  C) Berkeley recursion Σ at phi_L/phi_R       (phi-matched leads)
  D) C + synthetic +30 mV left-contact phi bump  (stress test)

Outputs PNGs and ``probe_sigma_phi_gauge.npz`` in ``device_sims/diagnostics/``.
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
# path: tests._paths

from energy_integration import OzakiContour
from negf_functions import KT
from negf_si import upper_arc_equilibrium_population_recursive
from pn_sigma_cache import (
    build_phi_matched_sigma_caches,
    build_recursion_sigma_cache,
    qatk_gauge_sigma_shifts,
)
from si_data import lead_principal_layer_blocks_kresolved, load_pn_junction_data

OUT_DIR = ROOT / "tests" / "diagnostics"
DEFAULT_DATA = ROOT / "data" / "TB_pn_junction_2e19_Vbias_p0p1000V"


def _negf_density(
    H_dev_k,
    S_dev_k,
    kweights,
    qsigL,
    qsigR,
    cE,
    cw,
    baseline,
    opa,
    *,
    delta_phi_orb=None,
) -> np.ndarray:
    """Ozaki equilibrium density; optional orbital ``delta_phi`` on H diagonal."""
    n_k, n_orb = H_dev_k.shape[:2]
    n_atoms = n_orb // opa
    n_orb_acc = np.zeros(n_orb, dtype=np.float64)
    dphi = (np.zeros(n_orb, dtype=np.complex128) if delta_phi_orb is None
            else np.asarray(delta_phi_orb, dtype=np.complex128))
    for ik in range(n_k):
        H = H_dev_k[ik].astype(np.complex128).copy()
        if dphi is not None and np.any(dphi != 0):
            H[np.arange(n_orb), np.arange(n_orb)] -= dphi
        S = np.asarray(S_dev_k[ik], dtype=np.complex128)
        n_orb_k = upper_arc_equilibrium_population_recursive(
            H, S,
            sigma_fn=lambda *a, **kw_: (_ for _ in ()).throw(
                RuntimeError("cache only")),
            contour_E=cE,
            contour_weights=cw,
            eta=0.0,
            population_model="mulliken",
            SL_arc_cache=qsigL[ik],
            SR_arc_cache=qsigR[ik],
            hermitise=True,
            baseline_per_orbital=baseline,
        )
        n_orb_acc += float(kweights[ik]) * n_orb_k
    return 2.0 * n_orb_acc.reshape(n_atoms, opa).sum(axis=1)


def _edge_stats(n: np.ndarray, n_ref: np.ndarray, *, w: int = 4) -> dict:
    err = (n - n_ref) * 1e3
    left = err[:w]
    right = err[-w:]
    return {
        "max_abs_me": float(np.max(np.abs(err))),
        "rms_me": float(np.sqrt(np.mean(err ** 2))),
        "left_max_me": float(np.max(np.abs(left))),
        "right_max_me": float(np.max(np.abs(right))),
        "left_edge_me": float(err[0]),
        "right_edge_me": float(err[-1]),
    }


def _plot_panel(
    z,
    n_qatk,
    results: dict[str, np.ndarray],
    out_path: Path,
    *,
    title: str,
):
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.2, 1.0, 0.9]))
    ax = axes[0]
    ax.plot(z, n_qatk, "k-", lw=2, alpha=0.85, label="QATK Mulliken")
    colors = plt.cm.tab10(np.linspace(0, 0.7, len(results)))
    for (label, n), c in zip(results.items(), colors):
        ax.plot(z, n, ".-", ms=3, lw=1.2, color=c, label=label)
    ax.set_ylabel(r"$n$ (e/atom)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title(title)

    ax = axes[1]
    for (label, n), c in zip(results.items(), colors):
        ax.plot(z, (n - n_qatk) * 1e3, ".-", ms=3, lw=1.2, color=c,
                label=label)
    ax.axhline(0.0, color="k", ls=":", alpha=0.4)
    ax.set_ylabel(r"$n - n_{\rm QATK}$ (me/atom)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
  # zoom edges
    mask = (z <= z[7]) | (z >= z[-8])
    for (label, n), c in zip(results.items(), colors):
        ax.plot(z[mask], (n - n_qatk)[mask] * 1e3, ".-", ms=4, lw=1.4,
                color=c, label=label)
    ax.axhline(0.0, color="k", ls=":", alpha=0.4)
    ax.set_xlabel("z (Å)")
    ax.set_ylabel(r"edge zoom (me/atom)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--phi-L", type=float, default=None,
                   help="Berkeley lead-bulk phi_L (V); default from metadata")
    p.add_argument("--phi-R", type=float, default=None,
                   help="Berkeley lead-bulk phi_R (V)")
    p.add_argument("--contact-bump-mV", type=float, default=30.0,
                   help="Synthetic left-contact phi bump for stress test")
    p.add_argument("--skip-recursion-build", action="store_true",
                   help="Skip slow recursion Σ build (tests A,B only)")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    print("=" * 72)
    print("Sigma–phi gauge mismatch probe")
    print(f"  data_dir = {data_dir}")
    print("=" * 72)

    data = load_pn_junction_data(data_dir)
    Ef = float(data.fermi_level_eV)
    opa = int(data.orbs_per_atom or 10)

    H_dev_k = np.load(data_dir / "H_device_kstack.npy")
    S_dev_k = np.load(data_dir / "S_device_kstack.npy")
    kweights = np.load(data_dir / "kweights_xy.npy").astype(float)
    n_qatk = np.load(data_dir / "mulliken_qatk_per_atom.npy")
    phi_qatk_atom = np.load(data_dir / "phi_qatk_atom_V.npy")
    n_atoms = H_dev_k.shape[1] // opa
    n_k = H_dev_k.shape[0]

    Vbi_qatk = float(phi_qatk_atom[-8:].mean() - phi_qatk_atom[:8].mean())
    phi_qatk_orb = np.repeat(phi_qatk_atom, opa)

    md = data.metadata or {}
    phi_L = args.phi_L
    phi_R = args.phi_R
    if phi_L is None or phi_R is None:
        # Typical lead_bulk_scf brentq values at +0.1 V (override with CLI).
        phi_L = -0.0648 if phi_L is None else phi_L
        phi_R = 1.2308 if phi_R is None else phi_R

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    cE = np.asarray(cE, dtype=np.complex128)
    cw = np.asarray(cw, dtype=np.complex128)

    qsigL_q = np.load(data_dir / "qatk_sigma_L.npy")
    qsigR_q = np.load(data_dir / "qatk_sigma_R.npy")
    qE = np.load(data_dir / "qatk_sigma_contour_E.npy")
    if not np.allclose(qE, cE, atol=1e-9):
        raise SystemExit("QATK sigma contour mismatch vs Berkeley Ozaki")

    z_path = data_dir / "atom_z_angstrom.npy"
    if z_path.is_file():
        z = np.load(z_path)
    else:
        z = np.arange(n_atoms, dtype=float)

    print(f"  n_k={n_k}, n_atoms={n_atoms}, Ef={Ef:+.4f} eV")
    print(f"  Vbi_qatk={Vbi_qatk:+.4f} V")
    print(f"  Berkeley phi_L/R = {phi_L:+.4f} / {phi_R:+.4f} V")
    print(f"  Vbi_berkeley     = {phi_R - phi_L:+.4f} V  "
          f"(gap vs QATK {(phi_R - phi_L - Vbi_qatk)*1e3:+.1f} mV)")

    kw = dict(
        H_dev_k=H_dev_k, S_dev_k=S_dev_k, kweights=kweights,
        cE=cE, cw=cw, baseline=oc.baseline_per_orbital, opa=opa,
    )

    results: dict[str, np.ndarray] = {}
    stats: dict[str, dict] = {}

    # --- A: QATK phi, QATK Sigma (reference) ----------------------------
    print("\n[A] QATK phi, QATK Sigma, delta_phi=0")
    t0 = time.time()
    n_A = _negf_density(qsigL=qsigL_q, qsigR=qsigR_q, delta_phi_orb=None, **kw)
    print(f"    {time.time() - t0:.1f}s  max|err|="
          f"{_edge_stats(n_A, n_qatk)['max_abs_me']:.3f} me/atom")
    results["A: QATK Σ, Δφ=0"] = n_A
    stats["A"] = _edge_stats(n_A, n_qatk)

    # --- B: Berkeley delta_phi convention + fixed QATK Sigma (current) ----
    BC_L = phi_L
    phi_qatk_gauge = phi_qatk_orb + BC_L
    delta_berk = np.zeros_like(phi_qatk_orb)
    # Mimic converged Berkeley phi: bulk follows QATK+gauge, contacts drift.
    delta_berk[:] = 0.0  # at QATK phi profile, only gauge offset in reference
    # Current driver: delta = phi_iter - phi_qatk_gauge; at QATK phi iter:
    delta_B = phi_qatk_orb - phi_qatk_gauge  # = -BC_L uniform

    print("\n[B] Berkeley gauge ref + QATK Sigma (uniform delta_phi = -BC_L)")
    t0 = time.time()
    n_B = _negf_density(
        qsigL=qsigL_q, qsigR=qsigR_q, delta_phi_orb=delta_B, **kw)
    print(f"    {time.time() - t0:.1f}s")
    results["B: QATK Σ, gauge Δφ"] = n_B
    stats["B"] = _edge_stats(n_B, n_qatk)

    # --- B2: delta_phi from Vbi residual on right lead -------------------
    dVbi = (phi_R - phi_L) - Vbi_qatk
    delta_B2 = phi_qatk_orb - phi_qatk_gauge
    # Right extension sees extra phi_R mismatch vs QATK's phi_R = Vbi_qatk
    right_ext = slice(-8 * opa, None)
    delta_B2[right_ext] -= dVbi
    print(f"\n[B2] B + right-lead Vbi residual Δφ_R = {dVbi*1e3:+.1f} mV")
    t0 = time.time()
    n_B2 = _negf_density(
        qsigL=qsigL_q, qsigR=qsigR_q, delta_phi_orb=delta_B2, **kw)
    stats["B2"] = _edge_stats(n_B2, n_qatk)
    print(f"    {time.time() - t0:.1f}s  edge L/R = "
          f"{stats['B2']['left_edge_me']:+.2f} / "
          f"{stats['B2']['right_edge_me']:+.2f} me")
    results["B2: QATK Σ + Vbi res"] = n_B2

    qsigL_rec = qsigR_rec = None
    if not args.skip_recursion_build:
        blocks, _ = lead_principal_layer_blocks_kresolved(data)
        phi_L_lead, dE_L, phi_R_lead, dE_R = qatk_gauge_sigma_shifts(
            phi_L, phi_R, Vbi_qatk)
        print(f"\n[E] Phi-matched recursion Σ (QATK lead frame)")
        print(f"    L: phi_lead={phi_L_lead:+.4f}, energy_shift={dE_L:+.4f} V")
        print(f"    R: phi_lead={phi_R_lead:+.4f}, energy_shift={dE_R:+.4f} V")
        t0 = time.time()
        qsigL_m, qsigR_m = build_phi_matched_sigma_caches(
            blocks["L"], blocks["R"], cE, phi_L, phi_R, Vbi_qatk)
        print(f"    built in {time.time() - t0:.1f}s")

        print("[E] matched Σ + delta_phi=0 (QATK phi on H)")
        t0 = time.time()
        n_E = _negf_density(
            qsigL=qsigL_m, qsigR=qsigR_m, delta_phi_orb=None, **kw)
        stats["E"] = _edge_stats(n_E, n_qatk)
        print(f"    {time.time() - t0:.1f}s  max|err|={stats['E']['max_abs_me']:.3f} me")
        results["E: matched Σ, Δφ=0"] = n_E

        print("[E2] matched Σ + Berkeley gauge delta (uniform -BC_L)")
        t0 = time.time()
        n_E2 = _negf_density(
            qsigL=qsigL_m, qsigR=qsigR_m, delta_phi_orb=delta_B, **kw)
        stats["E2"] = _edge_stats(n_E2, n_qatk)
        print(f"    {time.time() - t0:.1f}s  max|err|={stats['E2']['max_abs_me']:.3f} me")
        results["E2: matched+gauge Δφ"] = n_E2

        print("[E3] matched Σ + Vbi residual on right extension")
        t0 = time.time()
        n_E3 = _negf_density(
            qsigL=qsigL_m, qsigR=qsigR_m, delta_phi_orb=delta_B2, **kw)
        stats["E3"] = _edge_stats(n_E3, n_qatk)
        print(f"    {time.time() - t0:.1f}s  L/R edge = "
              f"{stats['E3']['left_edge_me']:+.2f} / "
              f"{stats['E3']['right_edge_me']:+.2f} me")
        results["E3: matched+Vbi res"] = n_E3

        # --- D: synthetic contact phi bump --------------------------------
        bump = args.contact_bump_mV * 1e-3
        phi_bump_atom = phi_qatk_atom.copy()
        phi_bump_atom[:2] += bump
        phi_bump_orb = np.repeat(phi_bump_atom, opa)
        delta_D = phi_bump_orb - phi_qatk_gauge
        delta_D[right_ext] -= dVbi

        print(f"\n[D] +{args.contact_bump_mV:.0f} mV left-contact bump, "
              f"QATK Σ (fixed)")
        t0 = time.time()
        n_Dq = _negf_density(
            qsigL=qsigL_q, qsigR=qsigR_q, delta_phi_orb=delta_D, **kw)
        stats["D_qatk"] = _edge_stats(n_Dq, n_qatk)
        print(f"    {time.time() - t0:.1f}s  L edge = "
              f"{stats['D_qatk']['left_edge_me']:+.2f} me")
        results["D: bump + QATK Σ"] = n_Dq

        phi_L_bump = float(np.mean(phi_bump_atom[:8]))
        _, dE_L_bump, _, dE_R_bump = qatk_gauge_sigma_shifts(
            phi_L_bump, phi_R, Vbi_qatk)
        print(f"[D2] same bump, matched Σ with shift_L={dE_L_bump:+.4f} V")
        t0 = time.time()
        qsigL_bump = build_recursion_sigma_cache(
            blocks["L"], phi_L_lead, cE, energy_shift_V=dE_L_bump)
        n_Dm = _negf_density(
            qsigL=qsigL_bump, qsigR=qsigR_m, delta_phi_orb=delta_D, **kw)
        stats["D_matched"] = _edge_stats(n_Dm, n_qatk)
        print(f"    {time.time() - t0:.1f}s  L edge = "
              f"{stats['D_matched']['left_edge_me']:+.2f} me "
              f"(was {stats['D_qatk']['left_edge_me']:+.2f} with QATK Σ)")
        results["D2: bump + matched Σ"] = n_Dm

        # Legacy C (wrong pairing) kept for contrast
        print(f"\n[C-legacy] recursion Σ at phi_L/R on H without gauge "
              f"(known wrong pairing)")
        t0 = time.time()
        qsigL_rec = build_recursion_sigma_cache(blocks["L"], phi_L, cE)
        qsigR_rec = build_recursion_sigma_cache(blocks["R"], phi_R, cE)
        n_C = _negf_density(
            qsigL=qsigL_rec, qsigR=qsigR_rec, delta_phi_orb=None, **kw)
        stats["C_legacy"] = _edge_stats(n_C, n_qatk)
        print(f"    {time.time() - t0:.1f}s  max|err|="
              f"{stats['C_legacy']['max_abs_me']:.1f} me (expected bad)")
        results["C-legacy: wrong pairing"] = n_C

    # --- Summary table ----------------------------------------------------
    print("\n" + "=" * 72)
    print(f"{'case':<28s}  {'max|err|':>9s}  {'L edge':>9s}  {'R edge':>9s}  "
          f"{'L max4':>9s}  {'R max4':>9s}")
    for key, st in stats.items():
        print(f"  {key:<26s}  {st['max_abs_me']:9.3f}  "
              f"{st['left_edge_me']:+9.3f}  {st['right_edge_me']:+9.3f}  "
              f"{st['left_max_me']:9.3f}  {st['right_max_me']:9.3f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _plot_panel(
        z, n_qatk, results,
        OUT_DIR / "probe_sigma_phi_gauge_nz.png",
        title=(f"Sigma–phi gauge probe  V_bias=+0.1 V  "
               f"phi_L={phi_L:+.3f} phi_R={phi_R:+.3f} V"),
    )

    # Bar chart: edge errors only
    fig, ax = plt.subplots(figsize=(10, 4))
    labels = list(stats.keys())
    left_e = [stats[k]["left_edge_me"] for k in labels]
    right_e = [stats[k]["right_edge_me"] for k in labels]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, left_e, w, label="atom 0")
    ax.bar(x + w / 2, right_e, w, label="atom -1")
    ax.axhline(0.0, color="k", ls=":", alpha=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel(r"edge $n - n_{\rm QATK}$ (me/atom)")
    ax.set_title("Edge atom error by case")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "probe_sigma_phi_gauge_edges.png", dpi=140)
    plt.close(fig)

    np.savez(
        OUT_DIR / "probe_sigma_phi_gauge.npz",
        z=z, n_qatk=n_qatk, phi_qatk_atom=phi_qatk_atom,
        phi_L=phi_L, phi_R=phi_R, Vbi_qatk=Vbi_qatk,
        **{f"n_{k}": v for k, v in results.items()},
    )
    print(f"\n  saved -> {OUT_DIR / 'probe_sigma_phi_gauge_nz.png'}")
    print(f"  saved -> {OUT_DIR / 'probe_sigma_phi_gauge_edges.png'}")


if __name__ == "__main__":
    main()
