#!/usr/bin/env python3
"""Fast frozen one-shot NEGF on the Ozaki-consistent reference.

This is the canonical "no-SCF, converged-input" validation.  It loads the
self-consistent Ozaki M=64 dataset (H_DM, S_DM, phi, Sigma, DM, Mulliken all
from ONE QATK Ozaki SCF) and runs a single parallel Berkeley NEGF pass.

Key vs the old probe: it uses the converged Fock ``H_device_kstack_DM`` (in
Hartree -> eV), NOT ``H_bare`` (which was SemiCircle-converged and mismatched
Berkeley's Ozaki contour by ~35 me on the n-side).

Run::

    PYTHONPATH=. python tests/diagnostics/probe_frozen_ozaki_consistent.py --n-workers 16
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401

from bias_parallel_workers import kweighted_equilibrium_observables_pool
from energy_integration import OzakiContour
from negf_functions import KT

ROOT = tests._paths.ROOT
OZAKI_DIR = ROOT / "data" / "TB_pn_junction_2e19_ozakiM64"
OUT_PNG = ROOT / "tests" / "diagnostics" / "plots" / "frozen_ozaki_consistent.png"
HART = 27.211386245988


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=OZAKI_DIR)
    ap.add_argument("--n-workers", type=int, default=16)
    args = ap.parse_args()
    D = args.data_dir

    import json
    meta = json.loads((D / "metadata.json").read_text())
    Ef = float(meta["fermi_level_eV"])
    opa = int(meta.get("orbs_per_atom", 10))

    H_dm = np.load(D / "H_device_kstack_DM.npy") * HART  # Hartree -> eV
    S_dm = np.load(D / "S_device_kstack_DM.npy")
    kw = np.load(D / "kweights_xy.npy").astype(float); kw /= kw.sum()
    phi = np.load(D / "phi_qatk_atom_V.npy")
    Vbi = float(phi[-8:].mean() - phi[:8].mean())
    n_ref = np.load(D / "mulliken_qatk_per_atom.npy")
    qsigL = np.load(D / "qatk_sigma_L.npy")
    qsigR = np.load(D / "qatk_sigma_R.npy")
    qE = np.load(D / "qatk_sigma_contour_E.npy")
    z = np.load(D / "central_coords_angstrom.npy")[:, 2]
    n_k, n_orb, _ = H_dm.shape

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=int(meta.get("ozaki_poles", 64)))
    cE, cw = oc.points_and_weights()
    base = oc.baseline_per_orbital
    gauge_err = float(np.max(np.abs((cE - 0.5 * Vbi) - qE)))

    print("=" * 76)
    print("Frozen one-shot NEGF on Ozaki-consistent reference (converged H_DM)")
    print("=" * 76)
    print(f"  dir   : {D}")
    print(f"  Ef={Ef:.5f} eV  Vbi={Vbi:.5f} V  poles={len(cE)}  k={n_k}")
    print(f"  centered-gauge contour match (cE-0.5Vbi vs qE): {gauge_err:.2e}")
    assert gauge_err < 1e-6, "Sigma contour gauge mismatch"

    # centered gauge: H_eff = H_DM_eV + 0.5*Vbi  =>  shift passed as -0.5*Vbi
    shift = -0.5 * Vbi * np.ones(n_orb, np.complex128)

    t0 = time.perf_counter()
    n_orb_arr, _ = kweighted_equilibrium_observables_pool(
        H_dm, S_dm, kw, shift, qsigL, qsigR, cE, cw,
        baseline_per_orbital=base, n_workers=args.n_workers)
    n_atom = 2.0 * n_orb_arr.reshape(-1, opa).sum(axis=1)
    err = (n_atom - n_ref) * 1000.0
    dt = time.perf_counter() - t0

    print(f"  NEGF pass: {dt:.0f} s")
    print(f"  total electrons : Berkeley {n_atom.sum():.5f}  QATK {n_ref.sum():.5f}")
    print(f"  max|dn|         : {np.max(np.abs(err)):.3f} me/atom")
    print(f"  L-ext mean      : {err[:8].mean():+.3f} me   "
          f"R-ext mean: {err[-8:].mean():+.3f} me")
    print(f"  R-bulk mean     : {err[88:96].mean():+.3f} me")

    order = np.argsort(z)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax = axes[0]
    ax.plot(z[order], n_ref[order], "k-", lw=1.6, label="QATK Mulliken (Ozaki SCF)")
    ax.plot(z[order], n_atom[order], "C0.-", ms=3,
            label=f"Berkeley frozen ({np.max(np.abs(err)):.2f} me max)")
    ax.set_ylabel("n (e/atom)"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title("Frozen one-shot vs QATK (Ozaki-consistent converged H_DM)")
    ax = axes[1]
    ax.plot(z[order], err[order], "C1.-", ms=3)
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("z (A)"); ax.set_ylabel("dn (me/atom)"); ax.grid(alpha=0.3)
    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=140)
    plt.close(fig)
    print(f"  plot -> {OUT_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
