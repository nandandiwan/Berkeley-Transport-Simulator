#!/usr/bin/env python3
"""Plot k-weighted Mulliken n(z): Berkeley arc vs QATK P_from_arc on SCF H_DM.

Both curves use the **same converged inputs** from ``TB_pn_junction_2e19_ozakiM64``:

  * ``H_device_kstack_DM.npy`` (Ozaki SCF, Hartree → eV)
  * ``S_device_kstack_DM.npy``
  * ``qatk_sigma_{L,R}.npy`` + centered Σ gauge (``H_eff`` diagonal shift)
  * Centered-gauge contour ``qatk_sigma_contour_E.npy`` (= Ozaki ``cE − 0.5·Vbi``)
    with Berkeley Ozaki weights

QATK ``P_from_arc`` must come from ``qatk_dm_builder_full_export.py`` with
``--use-scf-kstack --all-k`` (atkpython).

Run::

    # 1) QATK pole-sum on SCF H (once, ~10 min)
    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \\
        scripts/qatk/qatk_dm_builder_full_export.py \\
        --reference-dir data/TB_pn_junction_2e19_ozakiM64 \\
        --output-dir data/TB_pn_junction_2e19_ozakiM64/qatk_arc_scfH \\
        --concentration 2e19 --use-scf-kstack --all-k

    # 2) Plot
    PYTHONPATH=.:negf:poisson python tests/diagnostics/plot_pn_mulliken_berk_vs_qatk_arc.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401

from energy_integration import OzakiContour
from negf_functions import KT

ROOT = tests._paths.ROOT
DEFAULT_DIR = ROOT / "data" / "TB_pn_junction_2e19_ozakiM64"
DEFAULT_QATK = DEFAULT_DIR / "qatk_arc_scfH"
OUT_PNG = ROOT / "tests" / "diagnostics" / "plots" / "pn_mulliken_berk_vs_qatk_arc.png"
HART = 27.211386245988
OPA = 10


def _load_h_dm_eV(data_dir: Path, meta: dict) -> np.ndarray:
    H = np.load(data_dir / "H_device_kstack_DM.npy").astype(np.complex128)
    if "Hartree" in str(meta.get("hamiltonian_units", "")) or float(np.max(np.abs(H))) < 3.0:
        return H * HART
    return H


def _arc_k(Hk, Sk, sLk, sRk, cE, cW, shift: float, n_lead: int) -> np.ndarray:
    Hk = Hk.copy()
    n = Hk.shape[0]
    Hk[np.arange(n), np.arange(n)] -= shift
    M = np.zeros((n, n), dtype=np.complex128)
    eye = np.eye(n, dtype=np.complex128)
    for ip in range(cE.size):
        z = cE[ip]
        A = z * Sk - Hk
        A[:n_lead, :n_lead] -= sLk[ip]
        A[-n_lead:, -n_lead:] -= sRk[ip]
        M += cW[ip] * np.linalg.solve(A, eye)
    return 2.0 * (M.conj().T - M) / (2.0j * np.pi) + np.linalg.inv(Sk)


def _mulliken_atom_kweighted(P_stack, S_stack, kw: np.ndarray) -> np.ndarray:
    n_orb = P_stack.shape[1]
    acc = np.zeros(n_orb, dtype=np.float64)
    for ik in range(P_stack.shape[0]):
        acc += float(kw[ik]) * np.real(np.diag(P_stack[ik] @ S_stack[ik]))
    return acc.reshape(-1, OPA).sum(axis=1)


def _build_berkeley_arc_stack(D: Path, meta: dict) -> np.ndarray:
    H = _load_h_dm_eV(D, meta)
    S = np.load(D / "S_device_kstack_DM.npy")
    sigL = np.load(D / "qatk_sigma_L.npy")
    sigR = np.load(D / "qatk_sigma_R.npy")
    phi = np.load(D / "phi_qatk_atom_V.npy")
    Vbi = float(phi[-8:].mean() - phi[:8].mean())
    shift = -0.5 * Vbi
    n_lead = int(sigL.shape[-1])
    Ef = float(meta["fermi_level_eV"])
    qE = np.load(D / "qatk_sigma_contour_E.npy").astype(np.complex128)
    oc = OzakiContour(mu=Ef, kT=KT, n_poles=int(meta.get("ozaki_poles", 64)))
    cE_ref, cW = oc.points_and_weights()
    cE = qE
    gauge_err = float(np.max(np.abs((cE_ref - 0.5 * Vbi) - qE)))
    if gauge_err > 1e-6:
        raise ValueError("qatk_sigma_contour_E vs cE-0.5*Vbi: max|d|=%.3e" % gauge_err)
    n_k = H.shape[0]
    P = np.zeros((n_k, H.shape[1], H.shape[2]), dtype=np.complex128)
    for ik in range(n_k):
        P[ik] = _arc_k(H[ik], S[ik], sigL[ik], sigR[ik], cE, cW, shift, n_lead)
    return P


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--qatk-dir", type=Path, default=DEFAULT_QATK,
                    help="atkpython export with --use-scf-kstack --all-k")
    ap.add_argument("--output", type=Path, default=OUT_PNG)
    args = ap.parse_args()

    D = args.data_dir.resolve()
    meta = json.loads((D / "metadata.json").read_text())
    kw = np.load(D / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()
    z = np.load(D / "central_coords_angstrom.npy")[:, 2]
    S = np.load(D / "S_device_kstack_DM.npy")

    print("Building Berkeley P_arc on SCF H_DM (centered-gauge contour) ...")
    P_berk = _build_berkeley_arc_stack(D, meta)
    n_berk = _mulliken_atom_kweighted(P_berk, S, kw)

    qdir = args.qatk_dir.resolve()
    qstack_path = qdir / "P_from_arc_scf_kstack.npy"
    if not qstack_path.is_file():
        print("Missing %s" % qstack_path)
        print("Run atkpython qatk_dm_builder_full_export.py with --use-scf-kstack --all-k")
        return 1

    P_qatk = np.load(qstack_path)
    n_qatk = _mulliken_atom_kweighted(P_qatk, S, kw)

    dP = P_berk - P_qatk
    dn = (n_berk - n_qatk) * 1e3
    print("  ||P_Berk - P_QATK||_F (k-weighted) = %.6e" % np.linalg.norm(
        sum(kw[ik] * dP[ik] for ik in range(P_berk.shape[0]))))
    print("  max |Δn| (me/atom) = %.6f" % np.max(np.abs(dn)))

    order = np.argsort(z)
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    ax = axes[0]
    ax.plot(z[order], n_berk[order], "C0-", lw=1.8, label="Berkeley arc (SCF H_DM)")
    ax.plot(z[order], n_qatk[order], "C3--", lw=1.4,
            label="QATK P_from_arc (SCF H_DM, atkpython)")
    ax.set_ylabel("n (e/atom)")
    ax.set_title("PN 2e19 Ozaki M64 — Mulliken n(z), k-weighted")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(z[order], dn[order], "C1.-", ms=3)
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("z (Å)")
    ax.set_ylabel("Δn (me/atom)\nBerkeley − QATK")
    ax.set_title("max |Δn| = %.3f me/atom" % np.max(np.abs(dn)))
    ax.grid(alpha=0.3)

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("  plot -> %s" % args.output)
    return 0 if np.max(np.abs(dn)) < 1e-6 else 1


if __name__ == "__main__":
    raise SystemExit(main())
