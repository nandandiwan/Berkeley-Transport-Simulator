#!/usr/bin/env python3
"""Arc-term DM diagnosis: per-k parity, dense vs block-RGF, Mulliken formulas.

Three tests on intrinsic (or any Ozaki reference bundle):

1. Per-k ``||arc_B(k) - arc_Q(k)||_F`` where ``arc = P - S^{-1}``.
2. Dense full inverse vs block-RGF arc ``P`` at selected k-points.
3. Formula (ii) Mulliken ``-Im((GS+SG)/2)/pi`` vs ``diag(P@S)`` from same ``M_acc``.

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_dm_arc_diagnosis.py \\
        --data-dir tests/diagnostics/intrinsic_qatk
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
from negf.negf_si import (
    assemble_block_tridiagonal,
    equilibrium_observables_one_k,
    integrate_retarded_green_on_contour,
)

ROOT = tests._paths.ROOT
DEFAULT_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_qatk"
CACHE = ROOT / "tests" / "diagnostics" / "cache"
OUT_DIR = ROOT / "tests" / "diagnostics" / "plots"
HART = 27.211386245988
ORB_LABELS = ["s", "px", "py", "pz", "dxy", "dyz", "dxz", "dx2-y2", "dz2", "s*"]
OPA = 10


def _load_h_kstack_eV(data_dir: Path, meta: dict) -> np.ndarray:
    H = np.load(data_dir / "H_device_kstack_DM.npy")
    units = str(meta.get("hamiltonian_units", ""))
    if "Hartree" in units:
        return H.astype(np.complex128) * HART
    if units.startswith("eV"):
        return H.astype(np.complex128)
    if float(np.max(np.abs(H))) < 3.0:
        return H.astype(np.complex128) * HART
    return H.astype(np.complex128)


def _heff(H: np.ndarray, *, use_h_dm: bool, Vbi: float, phi_orb_cen: np.ndarray) -> np.ndarray:
    H = np.asarray(H, dtype=np.complex128).copy()
    d = np.arange(H.shape[0])
    if use_h_dm:
        H[d, d] += 0.5 * Vbi
    else:
        H[d, d] -= phi_orb_cen
    return H


def _arc_from_spin_summed_p(P_spin: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Spin-summed arc part: ``2 P_per_spin`` (no ``S^{-1}``)."""
    return 2.0 * np.asarray(P_spin, dtype=np.complex128)


def _dense_arc(
    H: np.ndarray,
    S: np.ndarray,
    qsigL_k: np.ndarray,
    qsigR_k: np.ndarray,
    cE: np.ndarray,
    cw: np.ndarray,
    *,
    n_lead: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (arc_spin_summed, M_acc) via dense inversion."""
    n_orb = H.shape[0]
    I = np.eye(n_orb, dtype=np.complex128)
    M_acc = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for ie, (z, w) in enumerate(zip(cE, cw)):
        Sigma = np.zeros((n_orb, n_orb), dtype=np.complex128)
        Sigma[:n_lead, :n_lead] = qsigL_k[ie]
        Sigma[-n_lead:, -n_lead:] = qsigR_k[ie]
        G = np.linalg.solve(z * S - H - Sigma, I)
        M_acc += w * G
    P_spin = (M_acc.conj().T - M_acc) / (2.0 * np.pi * 1j)
    return _arc_from_spin_summed_p(P_spin, S), M_acc


def _block_arc(
    H: np.ndarray,
    S: np.ndarray,
    qsigL_k: np.ndarray,
    qsigR_k: np.ndarray,
    cE: np.ndarray,
    cw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (arc_spin_summed, M_acc) via block-RGF contour integral."""
    sigma_fn = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("cache"))
    Gd, Gu, Gl, bs = integrate_retarded_green_on_contour(
        H, S, sigma_fn, cE, cw, eta=0.0,
        SL_arc_cache=qsigL_k, SR_arc_cache=qsigR_k)
    M_acc = assemble_block_tridiagonal(Gd, Gu, Gl, n_orb=H.shape[0], block_size=bs)
    _, P_spin = equilibrium_observables_one_k(
        H, S, np.zeros(H.shape[0], dtype=np.complex128),
        qsigL_k, qsigR_k, cE, cw,
        hermitise=True, baseline_per_orbital=0.0, eta=0.0)
    return _arc_from_spin_summed_p(P_spin, S), M_acc


def _mulliken_formula_ii(M: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Spin-summed Mulliken from ``-Im((MS+SM)/2)/pi + 0.5`` per spin."""
    MS = M @ S
    SM = S @ M
    n_spin = -np.imag(np.diag(0.5 * (MS + SM))) / np.pi + 0.5
    return 2.0 * n_spin


def _mulliken_from_p(P: np.ndarray, S: np.ndarray) -> np.ndarray:
    return np.real(np.diag(P @ S))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--k-samples", type=int, default=4,
                    help="k-points for dense vs block test (evenly spaced)")
    args = ap.parse_args()
    data_dir = args.data_dir.resolve()
    tag = data_dir.name
    meta = json.loads((data_dir / "metadata.json").read_text())

    H_k = _load_h_kstack_eV(data_dir, meta)
    S_k = np.load(data_dir / "S_device_kstack_DM.npy")
    P_q = np.load(data_dir / "density_matrix_kstack.npy")
    phi = np.load(data_dir / "phi_qatk_atom_V.npy")
    qsigL = np.load(data_dir / "qatk_sigma_L.npy")
    qsigR = np.load(data_dir / "qatk_sigma_R.npy")
    kw = np.load(data_dir / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()
    kpts = np.load(data_dir / "kpoints_xy.npy")

    n_k, n_orb, _ = H_k.shape
    n_lead = int(qsigL.shape[2])
    n_atoms = n_orb // OPA
    Vbi = float(phi[-8:].mean() - phi[:8].mean())
    Ef = float(meta.get("fermi_level_eV", 0.5786711605941421))
    use_h_dm = (data_dir / "H_device_kstack_DM.npy").is_file()
    phi_orb_cen = (np.repeat(phi, OPA) - 0.5 * Vbi).astype(np.complex128)

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=int(meta.get("ozaki_poles", 64)))
    cE, cw = oc.points_and_weights()

    dm_cache = CACHE / f"DM_B_{tag}.npy"
    if dm_cache.is_file():
        print(f"Loading cached DM_B from {dm_cache}")
        DM_B = np.load(dm_cache)
    else:
        print("Building DM_B (dense, all k) — may take ~1 min...")
        DM_B = np.zeros_like(P_q)
        for ik in range(n_k):
            H = _heff(H_k[ik], use_h_dm=use_h_dm, Vbi=Vbi, phi_orb_cen=phi_orb_cen)
            arc, _ = _dense_arc(H, S_k[ik], qsigL[ik], qsigR[ik], cE, cw, n_lead=n_lead)
            Sinv = np.linalg.solve(S_k[ik], np.eye(n_orb, dtype=np.complex128))
            DM_B[ik] = arc + Sinv

    # ------------------------------------------------------------------
    # Test 1: per-k arc Frobenius
    # ------------------------------------------------------------------
    print("\n" + "=" * 76)
    print("TEST 1: per-k arc = P - S^{-1}  Frobenius norm")
    print("=" * 76)
    frob_arc = np.zeros(n_k)
    frob_full = np.zeros(n_k)
    for ik in range(n_k):
        Sinv = np.linalg.solve(S_k[ik], np.eye(n_orb, dtype=np.complex128))
        arc_B = DM_B[ik] - Sinv
        arc_Q = P_q[ik] - Sinv
        frob_arc[ik] = float(np.linalg.norm(arc_B - arc_Q))
        frob_full[ik] = float(np.linalg.norm(DM_B[ik] - P_q[ik]))
    worst_k = int(np.argmax(frob_arc))
    best_k = int(np.argmin(frob_arc))
    print(f"  arc  Frobenius: min={frob_arc.min():.4e} @ k={best_k}  "
          f"max={frob_arc.max():.4e} @ k={worst_k}  "
          f"mean={frob_arc.mean():.4e}")
    print(f"  full Frobenius: min={frob_full.min():.4e}  max={frob_full.max():.4e}")
    print(f"  k-point spread in arc error: {(frob_arc.max()-frob_arc.min())/frob_arc.mean():.2%}")
    for ik in range(n_k):
        kx, ky, kz = kpts[ik]
        print(f"    k={ik:2d}  ({kx:+.4f},{ky:+.4f},{kz:+.4f})  "
              f"w={kw[ik]:.4f}  ||d arc||={frob_arc[ik]:.4e}  ||dP||={frob_full[ik]:.4e}")

    # ------------------------------------------------------------------
    # Test 2: dense vs block-RGF arc at sampled k
    # ------------------------------------------------------------------
    sample_ks = sorted(set([0, worst_k, best_k] + list(
        np.linspace(0, n_k - 1, args.k_samples, dtype=int))))
    print("\n" + "=" * 76)
    print("TEST 2: dense vs block-RGF arc  (||arc_dense - arc_block||, vs QATK)")
    print("=" * 76)
    t2_rows = []
    for ik in sample_ks:
        H = _heff(H_k[ik], use_h_dm=use_h_dm, Vbi=Vbi, phi_orb_cen=phi_orb_cen)
        S = S_k[ik]
        arc_d, _ = _dense_arc(H, S, qsigL[ik], qsigR[ik], cE, cw, n_lead=n_lead)
        arc_b, _ = _block_arc(H, S, qsigL[ik], qsigR[ik], cE, cw)
        Sinv = np.linalg.solve(S, np.eye(n_orb, dtype=np.complex128))
        arc_q = P_q[ik] - Sinv
        d_db = float(np.linalg.norm(arc_d - arc_b))
        d_dq = float(np.linalg.norm(arc_d - arc_q))
        d_bq = float(np.linalg.norm(arc_b - arc_q))
        m_d = _mulliken_from_p(arc_d + Sinv, S).reshape(n_atoms, OPA).sum(1)
        m_q = _mulliken_from_p(P_q[ik], S).reshape(n_atoms, OPA).sum(1)
        t2_rows.append((ik, d_db, d_dq, d_bq, np.max(np.abs(m_d - m_q)) * 1e3))
        print(f"  k={ik:2d}: ||dense-block||={d_db:.4e}  "
              f"||dense-Q||={d_dq:.4e}  ||block-Q||={d_bq:.4e}  "
              f"atom max|dn| dense={t2_rows[-1][4]:.4f} me")

    # ------------------------------------------------------------------
    # Test 3: formula (ii) vs diag(P@S) from same M_acc
    # ------------------------------------------------------------------
    print("\n" + "=" * 76)
    print("TEST 3: Mulliken formula (ii) vs diag(P@S)  [same M_acc, per k]")
    print("=" * 76)
    orb_err_ii_vs_p = []
    orb_err_ii_vs_q = []
    atom_err_ii_vs_q = []
    for ik in sample_ks:
        H = _heff(H_k[ik], use_h_dm=use_h_dm, Vbi=Vbi, phi_orb_cen=phi_orb_cen)
        S = S_k[ik]
        _, M = _dense_arc(H, S, qsigL[ik], qsigR[ik], cE, cw, n_lead=n_lead)
        Sinv = np.linalg.solve(S, np.eye(n_orb, dtype=np.complex128))
        P_spin = (M.conj().T - M) / (2.0 * np.pi * 1j)
        P_tot = 2.0 * P_spin + Sinv
        n_ii = _mulliken_formula_ii(M, S)
        n_p = _mulliken_from_p(P_tot, S)
        n_q = _mulliken_from_p(P_q[ik], S)
        e_ii_p = (n_ii - n_p) * 1e3
        e_ii_q = (n_ii - n_q) * 1e3
        orb_err_ii_vs_p.append(float(np.max(np.abs(e_ii_p))))
        orb_err_ii_vs_q.append(float(np.max(np.abs(e_ii_q))))
        atom_err_ii_vs_q.append(float(
            np.max(np.abs(e_ii_q.reshape(n_atoms, OPA).sum(1)))))
        print(f"  k={ik:2d}: max|ii - P@S|_orb = {orb_err_ii_vs_p[-1]:.4f} me/orb  "
              f"max|ii - QATK|_orb = {orb_err_ii_vs_q[-1]:.4f} me/orb  "
              f"max|ii - QATK|_atom = {atom_err_ii_vs_q[-1]:.4f} me/atom")
        if ik == sample_ks[0]:
            m_ii = n_ii.reshape(n_atoms, OPA)
            m_p = n_p.reshape(n_atoms, OPA)
            m_qatk = n_q.reshape(n_atoms, OPA)
            d_ii_p = (m_ii - m_p) * 1e3
            print(f"         orbital mean |ii-P@S| (me): "
                  f"{ {ORB_LABELS[j]: float(np.mean(np.abs(d_ii_p[:, j]))) for j in range(OPA)} }")

    # k-weighted summary for test 3
    n_ii_kw = np.zeros(n_orb)
    n_p_kw = np.zeros(n_orb)
    n_q_kw = np.zeros(n_orb)
    for ik in range(n_k):
        H = _heff(H_k[ik], use_h_dm=use_h_dm, Vbi=Vbi, phi_orb_cen=phi_orb_cen)
        S = S_k[ik]
        _, M = _dense_arc(H, S, qsigL[ik], qsigR[ik], cE, cw, n_lead=n_lead)
        Sinv = np.linalg.solve(S, np.eye(n_orb, dtype=np.complex128))
        P_spin = (M.conj().T - M) / (2.0 * np.pi * 1j)
        P_tot = 2.0 * P_spin + Sinv
        w = float(kw[ik])
        n_ii_kw += w * _mulliken_formula_ii(M, S)
        n_p_kw += w * _mulliken_from_p(P_tot, S)
        n_q_kw += w * _mulliken_from_p(P_q[ik], S)
    print(f"\n  k-weighted (all {n_k} k): max|ii-P@S|_orb = "
          f"{np.max(np.abs(n_ii_kw - n_p_kw))*1e3:.4f} me/orb")
    print(f"  k-weighted: max|ii-QATK|_orb = {np.max(np.abs(n_ii_kw - n_q_kw))*1e3:.4f} me/orb")
    print(f"  k-weighted: max|ii-QATK|_atom = "
          f"{np.max(np.abs((n_ii_kw-n_q_kw).reshape(n_atoms,OPA).sum(1)))*1e3:.4f} me/atom")
    print(f"  k-weighted: max|P@S-QATK|_orb = "
          f"{np.max(np.abs(n_p_kw - n_q_kw))*1e3:.4f} me/orb")

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(f"Arc DM diagnosis ({tag})", fontsize=12)

    ax = axes[0, 0]
    ax.bar(np.arange(n_k), frob_arc, color="C0", alpha=0.8)
    ax.axhline(frob_arc.mean(), color="C3", ls="--", label=f"mean={frob_arc.mean():.2f}")
    ax.set_xlabel("k index")
    ax.set_ylabel("||arc_B - arc_Q||_F")
    ax.set_title("Test 1: per-k arc error")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[0, 1]
    x = [r[0] for r in t2_rows]
    ax.plot(x, [r[1] for r in t2_rows], "o-", label="dense vs block")
    ax.plot(x, [r[2] for r in t2_rows], "s-", label="dense vs QATK")
    ax.plot(x, [r[3] for r in t2_rows], "^-", label="block vs QATK")
    ax.set_xlabel("k index")
    ax.set_ylabel("Frobenius norm")
    ax.set_title("Test 2: arc path comparison")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(x, orb_err_ii_vs_p, "o-", label="ii vs P@S")
    ax.plot(x, orb_err_ii_vs_q, "s-", label="ii vs QATK")
    ax.set_xlabel("k index")
    ax.set_ylabel("max |Δn| (me/orb)")
    ax.set_title("Test 3: Mulliken formula (ii) orbital error")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    p_mean = ((n_p_kw - n_q_kw).reshape(n_atoms, OPA) * 1e3).mean(axis=0)
    ii_mean = ((n_ii_kw - n_q_kw).reshape(n_atoms, OPA) * 1e3).mean(axis=0)
    bx = np.arange(OPA)
    w = 0.35
    ax.bar(bx - w / 2, p_mean, w, label="P@S - QATK", alpha=0.8)
    ax.bar(bx + w / 2, ii_mean, w, label="formula(ii) - QATK", alpha=0.8)
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xticks(bx)
    ax.set_xticklabels(ORB_LABELS, rotation=45, ha="right")
    ax.set_ylabel("mean Δn (me/orb)")
    ax.set_title("k-weighted orbital residual by type")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    out_png = OUT_DIR / f"probe_dm_arc_diagnosis_{tag}.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)

    np.savez(
        OUT_DIR / f"probe_dm_arc_diagnosis_{tag}.npz",
        frob_arc=frob_arc, frob_full=frob_full, kpoints=kpts, kw=kw,
        n_ii_kw=n_ii_kw, n_p_kw=n_p_kw, n_q_kw=n_q_kw,
    )
    print(f"\n  plot -> {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
