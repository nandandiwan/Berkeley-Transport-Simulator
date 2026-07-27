"""Run Berkeley NEGF at QATK's exact phi using DoubleContour and compare
per-orbital occupations to QATK.

DoubleContour (Brandbyge / TranSIESTA / QATK SemiCircleContour-like):
  arc from E_min to E_split = mu - n_kT_below*kT  (f ≈ 1 here),
  plus real axis from E_split to mu + n_kT_above*kT (Fermi tail with f).

This sidesteps the M=128/256 instability of the pure Ozaki contour and
matches QATK's contour topology directly.

Inputs:
  /tmp/sigma_dc/inputs/contour_E.npy           (cE_shifted, 80 pts)
  /tmp/sigma_dc/inputs/contour_weights.npy     (cw, 80 pts)
  /tmp/sigma_dc/run/qatk_sigma_*.npy           (cached QATK Sigma)
  DFT_data/.../mulliken_qatk_per_orbital.npy   (QATK ground truth)

Outputs:
  diagnostics/probe_doublecontour_vs_qatk.npz
  diagnostics/probe_doublecontour_vs_qatk.png
  stdout: per-orbital and per-atom error analysis
"""
from __future__ import annotations
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from energy_integration import DoubleContour
from negf_functions import KT
from negf_si import upper_arc_equilibrium_population_recursive
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR = ROOT / "tests" / "diagnostics"

import argparse
_p = argparse.ArgumentParser()
_p.add_argument("--n-arc", type=int, default=48)
_p.add_argument("--n-real", type=int, default=32)
_p.add_argument("--cache-tag", type=str, default="dc",
                help="/tmp/sigma_<tag>/run cache directory")
_args, _unk = _p.parse_known_args()

SIGMA_DIR = Path(f"/tmp/sigma_{_args.cache_tag}/run")
INPUT_DIR = Path(f"/tmp/sigma_{_args.cache_tag}/inputs")

ORBITAL_LABELS = ['s', 'px', 'py', 'pz',
                  'dxy', 'dyz', 'dzx', 'dx2y2', 'dz2', 's*']


def main():
    print("=" * 78)
    print("Berkeley DoubleContour at QATK exact phi  vs  QATK DM (per-orbital)")
    print("=" * 78)

    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)
    opa = int(data.orbs_per_atom or 10)
    phi_q = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    Vbi = float(phi_q[-8:].mean() - phi_q[:8].mean())
    print(f"  E_F = {Ef:+.6f} eV, Vbi = {Vbi:+.6f} V")

    H_dev_k = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev_k = np.load(DATA_DIR / "S_device_kstack.npy")
    kweights = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    n_k = H_dev_k.shape[0]
    n_orb = H_dev_k.shape[1]
    n_atoms = n_orb // opa

    cE_shift = np.load(INPUT_DIR / "contour_E.npy")
    qsigL = np.load(SIGMA_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(SIGMA_DIR / "qatk_sigma_R.npy")
    qE_cache = np.load(SIGMA_DIR / "qatk_sigma_contour_E.npy")
    if not np.allclose(qE_cache, cE_shift, atol=1e-9):
        raise SystemExit("Cache contour mismatch with input contour!")

    # Build contours WITH and WITHOUT apply_fermi_on_arc using the *same*
    # Sigma cache (the cache only depends on cE, not weights).
    E_min = cE_shift.real.min() + 0.5 * Vbi    # centered-gauge E_min
    n_arc = int(_args.n_arc)
    n_real = int(_args.n_real)
    print(f"  n_arc = {n_arc}, n_real = {n_real}")
    contours = {}
    for tag, apply_f in [("apply_fermi_on_arc=True", True),
                         ("apply_fermi_on_arc=False", False)]:
        dc = DoubleContour(
            E_min=E_min, mu=Ef, kT=KT,
            n_pts_arc=n_arc, n_pts_real=n_real,
            n_kT_below=5.0, n_kT_above=20.0, eta_real=1e-3,
            apply_fermi_on_arc=apply_f,
        )
        cE_loc, cw_loc = dc.points_and_weights()
        # check the points match the cache (centered-gauge)
        cE_ref = cE_shift + 0.5 * Vbi
        if not np.allclose(cE_loc, cE_ref, atol=1e-9):
            raise SystemExit(f"  contour points mismatch ({tag})")
        contours[tag] = cw_loc
    cw = contours["apply_fermi_on_arc=True"]      # default weights
    print(f"  Built two weight sets (apply_fermi_on_arc True/False), "
          f"sharing same {cE_shift.size} contour points.")
    print(f"  Contour: {cE_shift.size} points "
          f"(arc + real-axis Fermi)")
    print(f"  cE_shift range: real [{cE_shift.real.min():+.3e},"
          f" {cE_shift.real.max():+.3e}]  imag "
          f"[{cE_shift.imag.min():+.3e}, {cE_shift.imag.max():+.3e}] eV")
    print(f"  cE (centered-gauge): real "
          f"[{cE_shift.real.min()+0.5*Vbi:+.3e},"
          f" {cE_shift.real.max()+0.5*Vbi:+.3e}]")

    cE = cE_shift + 0.5 * Vbi

    phi_orb_qatk = np.repeat(phi_q, opa)
    phi_orb_cen = (phi_orb_qatk - 0.5 * Vbi).astype(np.complex128)

    def negf_with_weights(cw_use):
        n_orb_acc = np.zeros(n_orb, dtype=np.float64)
        for ik in range(n_k):
            H = H_dev_k[ik].astype(np.complex128).copy()
            di = np.arange(n_orb)
            H[di, di] -= phi_orb_cen
            S = np.asarray(S_dev_k[ik], dtype=np.complex128)
            n_orb_k = upper_arc_equilibrium_population_recursive(
                H, S,
                sigma_fn=lambda *a, **kw_: (
                    _ for _ in ()).throw(RuntimeError("cache only")),
                contour_E=cE, contour_weights=cw_use,
                eta=0.0,
                population_model="mulliken",
                SL_arc_cache=qsigL[ik], SR_arc_cache=qsigR[ik],
                hermitise=True,
                baseline_per_orbital=0.0,
            )
            n_orb_acc += float(kweights[ik]) * n_orb_k
        return (2.0 * n_orb_acc).reshape(n_atoms, opa)

    print(f"\n  Running NEGF with two weight choices...")
    n_orb_full_T = negf_with_weights(contours["apply_fermi_on_arc=True"])
    n_orb_full_F = negf_with_weights(contours["apply_fermi_on_arc=False"])
    print(f"  Berkeley DC (apply_fermi_on_arc=True):  total = {n_orb_full_T.sum():.6f}")
    print(f"  Berkeley DC (apply_fermi_on_arc=False): total = {n_orb_full_F.sum():.6f}")

    n_orb_Q = np.load(DATA_DIR / "mulliken_qatk_per_orbital.npy")
    print(f"  QATK total electrons:                   = {n_orb_Q.sum():.6f}")

    # The False variant should be the cleaner one (arc cleanly captures
    # the closed-contour spectral integral without enclosing Pade poles).
    n_orb_full = n_orb_full_F

    # ---- per-orbital error ----------------------------------------
    err_T = (n_orb_full_T - n_orb_Q) * 1000        # me/orbital
    print(f"\n  --- WITH  apply_fermi_on_arc -----------------------")
    print("  per-orb mean (me): " +
          " ".join(f"{m:>+7.3f}" for m in err_T.mean(axis=0)))
    print(f"  per-atom err: mean={err_T.sum(axis=1).mean():+.3f}, "
          f"max|err|={np.abs(err_T.sum(axis=1)).max():.3f} me")

    err = (n_orb_full - n_orb_Q) * 1000            # me/orbital  (False variant)
    means = err.mean(axis=0)
    stds = err.std(axis=0)
    maxs = np.abs(err).max(axis=0)
    per_atom_err = err.sum(axis=1)               # me/atom

    print(f"\n  --- WITHOUT apply_fermi_on_arc (preferred): "
          f"Per-orbital error (Berk DC - QATK), me/orbital:")
    print("  " + "metric".ljust(10) + " | " +
          " ".join(f"{l:>8s}" for l in ORBITAL_LABELS))
    print("  " + "mean".ljust(10) + " | " +
          " ".join(f"{m:>+8.3f}" for m in means))
    print("  " + "std".ljust(10) + " | " +
          " ".join(f"{s:>8.3f}" for s in stds))
    print("  " + "max|err|".ljust(10) + " | " +
          " ".join(f"{m:>8.3f}" for m in maxs))

    print(f"\n  Per-atom error (sum over orbitals): mean = "
          f"{per_atom_err.mean():+.3f} me, max|err| = "
          f"{np.abs(per_atom_err).max():.3f} me")

    # ---- compare with old M=64 Ozaki result -----------------------
    print(f"\n  --- For reference (Ozaki M=64) the per-orbital errors were ---")
    print("  " + "mean".ljust(10) + " | " +
          "   +3.668   -5.936   +7.229   -5.937   -0.276   -0.412   "
          "+1.028   -0.412   +0.951   +0.101")
    print("  per-atom max ~ 0.375 me")

    # ---- save -----------------------------------------------------
    np.savez(OUT_DIR / "probe_doublecontour_vs_qatk.npz",
             n_orb_DC=n_orb_full, n_orb_Q=n_orb_Q, err=err)
    print(f"\n  Saved -> {OUT_DIR / 'probe_doublecontour_vs_qatk.npz'}")

    # ---- plot -----------------------------------------------------
    z_atom = np.load(DATA_DIR / "central_coords_angstrom.npy")[:, 2]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    ax = axes[0]
    ax.plot(z_atom, n_orb_full.sum(axis=1), 'b.-', ms=4, lw=1,
            label='Berkeley DoubleContour')
    ax.plot(z_atom, n_orb_Q.sum(axis=1), 'r.-', ms=4, lw=1,
            label='QATK (DM Mulliken)')
    ax.set_xlabel('z (Å)')
    ax.set_ylabel('n per atom (e)')
    ax.set_title("Per-atom population")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.plot(z_atom, per_atom_err, 'g.-', ms=4, lw=1)
    ax.axhline(0.0, color='k', ls=':', alpha=0.5)
    ax.set_xlabel('z (Å)')
    ax.set_ylabel(r'$n_{\rm Berk\,DC} - n_{\rm QATK}$ (me / atom)')
    ax.set_title("Per-atom error")
    ax.grid(alpha=0.3)

    ax = axes[2]
    bar_x = np.arange(opa)
    width = 0.35
    ax.bar(bar_x - width/2, means, width, color='C0', label='mean (me)')
    ax.bar(bar_x + width/2, maxs, width, color='C3', alpha=0.7,
           label='max|err| (me)')
    ax.set_xticks(bar_x)
    ax.set_xticklabels(ORBITAL_LABELS, rotation=45)
    ax.axhline(0.0, color='k', ls=':', alpha=0.5)
    ax.set_ylabel('me')
    ax.set_title("Per-orbital error stats")
    ax.grid(alpha=0.3, axis='y')
    ax.legend()

    fig.tight_layout()
    out_png = OUT_DIR / "probe_doublecontour_vs_qatk.png"
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"  Plot   -> {out_png}")


if __name__ == "__main__":
    main()
