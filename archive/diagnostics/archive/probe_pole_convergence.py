"""
Pole-convergence study: re-compute Berkeley NEGF per-orbital Mulliken
at QATK exact phi for M = {64, 128, 256} Ozaki poles, and compare
each to QATK's converged DM-derived per-orbital Mulliken.

If Berkeley's Ozaki contour is just truncation-limited, the per-orbital
error should DECREASE roughly geometrically with M.

If the error does NOT decrease with M, the contour formulation has a
systematic bug (gauge/baseline/sign mismatch) that more poles will not
fix.

Inputs:
    DFT_data/.../mulliken_qatk_per_orbital.npy  (QATK ground truth)
    /tmp/qatk_sigma_centered_shift/run/         (M=64 cache)
    /tmp/sigma_M128/run/                        (M=128 cache)
    /tmp/sigma_M256/run/                        (M=256 cache, optional)

Outputs:
    diagnostics/probe_pole_convergence.npz
    diagnostics/probe_pole_convergence.png
    stdout: per-M per-orbital error summary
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

from energy_integration import OzakiContour
from negf_functions import KT
from negf_si import upper_arc_equilibrium_population_recursive
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR = ROOT / "tests" / "diagnostics"

ORBITAL_LABELS = ['s', 'px', 'py', 'pz',
                  'dxy', 'dyz', 'dzx', 'dx2y2', 'dz2', 's*']

CACHE_DIRS = {
    64: Path("/tmp/qatk_sigma_centered_shift/run"),
    128: Path("/tmp/sigma_M128/run"),
    256: Path("/tmp/sigma_M256/run"),
}


def negf_at_qatk_phi(M: int, cache_dir: Path):
    """Run Berkeley NEGF at QATK phi with M poles, return per-orbital
    spin-summed n (shape (n_atoms, opa))."""
    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)
    opa = int(data.orbs_per_atom or 10)
    phi_qatk_atom_V = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    Vbi = float(phi_qatk_atom_V[-8:].mean() - phi_qatk_atom_V[:8].mean())

    H_dev_k = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev_k = np.load(DATA_DIR / "S_device_kstack.npy")
    kweights = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    n_k = H_dev_k.shape[0]
    n_atoms = H_dev_k.shape[1] // opa

    qsigL = np.load(cache_dir / "qatk_sigma_L.npy")
    qsigR = np.load(cache_dir / "qatk_sigma_R.npy")
    qE_shift = np.load(cache_dir / "qatk_sigma_contour_E.npy")

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=M)
    cE, cw = oc.points_and_weights()
    delta = np.max(np.abs((cE - 0.5 * Vbi) - qE_shift))
    if delta > 1e-9:
        raise SystemExit(
            f"  M={M}: cache pole convention mismatch: max_delta={delta:.3e}")

    print(f"  M={M}, n_poles={qsigL.shape[1]}, baseline={oc.baseline_per_orbital}")
    phi_orb_qatk = np.repeat(phi_qatk_atom_V, opa)
    phi_orb_cen = (phi_orb_qatk - 0.5 * Vbi).astype(np.complex128)

    n_orb_acc = np.zeros(H_dev_k.shape[1], dtype=np.float64)
    for ik in range(n_k):
        H = H_dev_k[ik].astype(np.complex128).copy()
        diag = np.arange(H.shape[0])
        H[diag, diag] -= phi_orb_cen
        S = np.asarray(S_dev_k[ik], dtype=np.complex128)
        n_orb_k = upper_arc_equilibrium_population_recursive(
            H, S,
            sigma_fn=lambda *a, **kw_: (
                _ for _ in ()).throw(RuntimeError("cache only")),
            contour_E=cE, contour_weights=cw,
            eta=0.0,
            population_model="mulliken",
            SL_arc_cache=qsigL[ik], SR_arc_cache=qsigR[ik],
            hermitise=True,
            baseline_per_orbital=oc.baseline_per_orbital,
        )
        n_orb_acc += float(kweights[ik]) * n_orb_k
    n_orb_full = 2.0 * n_orb_acc            # spin-summed
    return n_orb_full.reshape(n_atoms, opa)


def main():
    print("=" * 76)
    print("Pole-convergence test (Berkeley Ozaki vs QATK DM)")
    print("=" * 76)

    n_orb_Q = np.load(DATA_DIR / "mulliken_qatk_per_orbital.npy")
    print(f"  QATK per-orb: shape={n_orb_Q.shape}, "
          f"sum={n_orb_Q.sum():.6f}")

    results = {}
    for M, cache_dir in CACHE_DIRS.items():
        if not cache_dir.exists() or not (cache_dir / "qatk_sigma_L.npy").exists():
            print(f"  M={M}: cache missing at {cache_dir}, skipping")
            continue
        try:
            n_orb_M = negf_at_qatk_phi(M, cache_dir)
            results[M] = n_orb_M
            sum_e = n_orb_M.sum()
            err = (n_orb_M - n_orb_Q) * 1000        # me/orb
            print(f"  M={M}: total electrons = {sum_e:.6f}, "
                  f"max|err per orbital| = {np.abs(err).max():.3f} me, "
                  f"mean per-orb error per atom (over all 1040 orb) = "
                  f"{err.mean():+.3f} me")
        except Exception as exc:
            print(f"  M={M}: failed: {exc}")

    # ---- per-orbital error mean ± std vs M ----
    print(f"\n  Per-orbital error (Berk - QATK), me/orb, mean across 104 atoms")
    print("  " + "M".rjust(4) + "  | " + " ".join(f"{l:>8s}" for l in ORBITAL_LABELS)
          + " | per-atom err mean, max")
    Ms = sorted(results.keys())
    err_records = {}
    for M in Ms:
        err = (results[M] - n_orb_Q) * 1000
        means = err.mean(axis=0)
        per_atom = err.sum(axis=1)
        err_records[M] = (err, means, per_atom)
        print(f"  {M:>4d}  | " +
              " ".join(f"{m:>+8.3f}" for m in means)
              + f" | {per_atom.mean():>+8.3f}, "
                f"{np.abs(per_atom).max():>8.3f}")

    # ---- per-orbital std ----
    print(f"\n  Per-orbital error STDDEV across 104 atoms (me)")
    print("  " + "M".rjust(4) + "  | " + " ".join(f"{l:>8s}" for l in ORBITAL_LABELS))
    for M in Ms:
        err = err_records[M][0]
        stds = err.std(axis=0)
        print(f"  {M:>4d}  | " +
              " ".join(f"{s:>8.3f}" for s in stds))

    # ---- save -----------------------------------------------------------
    save_dict = {f"n_orb_M{M}": v for M, v in results.items()}
    save_dict["n_orb_Q"] = n_orb_Q
    np.savez(OUT_DIR / "probe_pole_convergence.npz", **save_dict)
    print(f"\n  Saved -> {OUT_DIR / 'probe_pole_convergence.npz'}")

    # ---- plot --------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    z_atom = np.load(DATA_DIR / "central_coords_angstrom.npy")[:, 2]

    # left: per-atom error vs z, one curve per M
    ax = axes[0]
    for M in Ms:
        per_atom = err_records[M][2]
        ax.plot(z_atom, per_atom, '.-', ms=4, lw=1, label=f'M={M}')
    ax.axhline(0.0, color='k', ls=':', alpha=0.5)
    ax.set_xlabel('z (Å)')
    ax.set_ylabel(r'$n_{\rm Berk} - n_{\rm QATK}$ per atom (me)')
    ax.set_title("Per-atom error vs z")
    ax.grid(alpha=0.3)
    ax.legend(loc='best')

    # right: max|per-orb error| vs M, one curve per orbital
    ax = axes[1]
    for o in range(10):
        peaks = [np.abs(err_records[M][0][:, o]).max() for M in Ms]
        ax.semilogy(Ms, peaks, 'o-', label=ORBITAL_LABELS[o])
    ax.set_xlabel('Ozaki pole count M')
    ax.set_ylabel('max|err per orb| across atoms (me)')
    ax.set_title("Per-orbital convergence with M")
    ax.set_xscale('log', base=2)
    ax.set_xticks(Ms)
    ax.set_xticklabels([str(M) for M in Ms])
    ax.grid(alpha=0.3, which='both')
    ax.legend(loc='best', fontsize=7, ncol=2)

    fig.tight_layout()
    out_png = OUT_DIR / "probe_pole_convergence.png"
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"  Plot   -> {out_png}")


if __name__ == "__main__":
    main()
