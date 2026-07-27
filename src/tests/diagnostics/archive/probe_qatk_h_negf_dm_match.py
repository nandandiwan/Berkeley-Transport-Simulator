#!/usr/bin/env python3
"""Berkeley NEGF density matrix vs QATK ``density_matrix_kstack.npy``.

Single parallel NEGF pass at QATK phi (~2 min with 8 workers).

Run::

    PYTHONPATH=. negf_env/bin/python tests/diagnostics/probe_qatk_h_negf_dm_match.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401

ROOT = tests._paths.ROOT

from bias_parallel_workers import kweighted_equilibrium_observables_pool
from energy_integration import OzakiContour
from negf_functions import KT
from negf_si import (
    mulliken_atom_from_kweighted_dm,
    mulliken_from_density_matrix,
)
from qatk_density import load_qatk_mulliken_from_dm
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
QATK_SIGMA_DIR = DATA_DIR
OUT_DIR = ROOT / "tests" / "diagnostics"
OUT_PNG = OUT_DIR / "plots" / "qatk_h_negf_dm_match.png"


def main() -> int:
    print("=" * 76)
    print("QATK H(k) + cached Sigma -> Berkeley NEGF P vs QATK density_matrix_kstack")
    print("=" * 76)

    data = load_pn_junction_data(str(DATA_DIR))
    Ef = float(data.fermi_level_eV)
    opa = int(data.orbs_per_atom or 10)

    H_k = np.load(DATA_DIR / "H_bare_kstack.npy")
    S_k = np.load(DATA_DIR / "S_device_kstack.npy")
    kw = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    kw = kw / np.sum(kw)
    n_k, n_orb, _ = H_k.shape

    qsigL = np.load(QATK_SIGMA_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(QATK_SIGMA_DIR / "qatk_sigma_R.npy")
    P_qatk_k = np.load(DATA_DIR / "density_matrix_kstack.npy")

    phi_atom = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    Vbi = float(phi_atom[-8:].mean() - phi_atom[:8].mean())
    # delta gauge at QATK phi: H = H_bare (pairs with absolute Sigma cache).
    phi_shift = np.zeros(opa * len(phi_atom), dtype=np.complex128)

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    print(f"  n_k={n_k}, Vbi={Vbi:+.4f} V, poles={len(cE)}, workers=8")
    print(f"  Sigma             : {QATK_SIGMA_DIR} (absolute gauge)")
    print(f"  H shift           : delta (0 at QATK phi)")

    t0 = time.perf_counter()
    _, P_kw = kweighted_equilibrium_observables_pool(
        H_k, S_k, kw, phi_shift, qsigL, qsigR, cE, cw,
        baseline_per_orbital=oc.baseline_per_orbital, n_workers=8)
    P_kw_spin = 2.0 * np.asarray(P_kw, dtype=np.complex128)
    print(f"  NEGF pass done in {time.perf_counter() - t0:.1f} s")

    P_qatk_kw = sum(float(kw[ik]) * P_qatk_k[ik] for ik in range(n_k))
    diff_P = P_kw_spin - P_qatk_kw
    frob = float(np.linalg.norm(diff_P))
    frob_rel = frob / max(float(np.linalg.norm(P_qatk_kw)), 1.0e-30)
    print(f"  ||P_Berk - P_QATK||_F = {frob:.4e}  (rel {frob_rel:.4e})")

    n_qatk_dm, _ = load_qatk_mulliken_from_dm(DATA_DIR, orbs_per_atom=opa)
    n_from_P_berk = mulliken_from_density_matrix(P_kw_spin, S_k[0], orbs_per_atom=opa)
    err_mull = (n_from_P_berk - n_qatk_dm) * 1000.0
    print(f"  Mulliken from P  max = {np.max(np.abs(err_mull)):.4f} me/atom")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT_DIR / "probe_qatk_h_negf_dm_match.npz",
        P_berk=P_kw_spin, P_qatk=P_qatk_kw,
        n_berk=n_from_P_berk, n_qatk=n_qatk_dm,
        frob=frob, frob_rel=frob_rel,
    )

    z = np.load(DATA_DIR / "central_coords_angstrom.npy")[:, 2]
    order = np.argsort(z)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax = axes[0]
    ax.plot(z[order], n_qatk_dm[order], "k-", lw=1.6, label="QATK Mulliken (DM)")
    ax.plot(z[order], n_from_P_berk[order], "C0.-", ms=3,
            label=f"Berkeley P@S ({np.max(np.abs(err_mull)):.2f} me max)")
    ax.set_ylabel(r"$n$ (e/atom)")
    ax.legend()
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot(z[order], err_mull[order], "C1.-", ms=3)
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("z (Å)")
    ax.set_ylabel(r"$\Delta n$ (me/atom)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=140)
    plt.close(fig)
    print(f"  Plot -> {OUT_PNG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
