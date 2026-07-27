#!/usr/bin/env python3
"""Systematically test QATK-style DM extras against exported arc / P.

Uses fixed QATK ``H, S, Σ, G`` at k=0 (``intrinsic_G_poles_k0``).  Reference
``P_scf_export`` and ``arc_QATK = P − S⁻¹`` from ``intrinsic_2pl_k0`` or
``intrinsic_qatk_extras_k0`` (after ``qatk_arc_mu0_export.py``).

Extras screened (spin-summed ``P``):

  1. Berkeley ``(M†−M)/(πi) + S⁻¹`` — dense and block-RGF ``M``
  2. Mulliken-consistent ``−Im((MS+SM)/2)/π`` full matrix (form ii)
  3. Ozaki ``S⁻¹ − 4kT Σ R Re G`` and Hermitised ``Re[(G+G†)/2]``
  4. Ozaki Eq. (13) pole sum ``Im[−4iβ Σ GR]`` with / without ``μ⁽⁰⁾``
  5. ``μ⁽⁰⁾`` at ``z=iR`` — interpolated Σ, QATK-exported Σ/G, R sweep
  6. Left-only vs symmetrised Σ on the arc (Berkeley proxy)

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_qatk_extras_match.py

After optional QATK export::

    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \\
        scripts/qatk/qatk_arc_mu0_export.py \\
        --reference-dir tests/diagnostics/intrinsic_qatk \\
        --output-dir tests/diagnostics/intrinsic_qatk_extras_k0
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

from energy_integration import OzakiContour, ozaki_poles_and_weights
from negf.negf_si import (
    assemble_block_tridiagonal,
    integrate_retarded_green_on_contour,
)
from negf_functions import KT
from tests.diagnostics.probe_ozaki_open_chain import _split_dP

ROOT = tests._paths.ROOT
G_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_G_poles_k0"
MINI_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_2pl_k0"
EXTRAS_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_qatk_extras_k0"
OPA = 10
Ef = 0.5786711605941421


@dataclass
class Row:
    name: str
    frob: float
    arc_frob: float
    bond_frac: float
    orb_me: float
    atom_me: float


def _metrics(P: np.ndarray, P_ref: np.ndarray, S: np.ndarray) -> tuple[float, ...]:
    n_atoms = P.shape[0] // OPA
    dP = P - P_ref
    sp = _split_dP(dP, n_atoms, OPA)
    Sinv = np.linalg.solve(S, np.eye(S.shape[0], dtype=np.complex128))
    arc_f = float(np.linalg.norm((P - Sinv) - (P_ref - Sinv)))
    orb = float(np.max(np.abs(np.real(np.diag(dP @ S))))) * 1e3
    atom = float(np.max(np.abs(
        np.real(np.diag(dP @ S)).reshape(n_atoms, OPA).sum(1)))) * 1e3
    bf = sp["between"] / max(sp["full"], 1e-30)
    return sp["full"], arc_f, bf, orb, atom


def _row(name: str, P: np.ndarray, P_ref: np.ndarray, S: np.ndarray) -> Row:
    f, af, bf, orb, atom = _metrics(P, P_ref, S)
    return Row(name, f, af, bf, orb, atom)


def _green(z, H, S, sL, sR, n_lead):
    n = H.shape[0]
    Sig = np.zeros((n, n), dtype=np.complex128)
    Sig[:n_lead, :n_lead] = sL
    Sig[-n_lead:, -n_lead:] = sR
    return np.linalg.solve(z * S - H - Sig, np.eye(n, dtype=np.complex128))


def _sigma_interp(z, sigL_stack, sigR_stack, cE):
    im = np.imag(cE)
    zim = float(np.imag(z))
    if zim <= im[0]:
        return sigL_stack[0], sigR_stack[0]
    if zim >= im[-1]:
        return sigL_stack[-1], sigR_stack[-1]
    j = int(np.searchsorted(im, zim))
    t = (zim - im[j - 1]) / max(im[j] - im[j - 1], 1e-30)
    sL = (1 - t) * sigL_stack[j - 1] + t * sigL_stack[j]
    sR = (1 - t) * sigR_stack[j - 1] + t * sigR_stack[j]
    return sL, sR


def _embed_sigma(n, n_lead, sL, sR):
    Sig = np.zeros((n, n), dtype=np.complex128)
    Sig[:n_lead, :n_lead] = sL
    Sig[-n_lead:, -n_lead:] = sR
    return Sig


def _M_dense(cE, cw, H, S, sigL, sigR, n_lead):
    M = np.zeros_like(H, dtype=np.complex128)
    for ip, (z, w) in enumerate(zip(cE, cw)):
        M += w * _green(z, H, S, sigL[ip], sigR[ip], n_lead)
    return M


def _M_rgf(cE, cw, H, S, sigL, sigR):
    gd, gu, gl, bs = integrate_retarded_green_on_contour(
        H, S, None, cE, cw, SL_arc_cache=sigL, SR_arc_cache=sigR)
    return assemble_block_tridiagonal(gd, gu, gl, n_orb=H.shape[0], block_size=bs)


def _P_berkeley(M, S):
    Sinv = np.linalg.solve(S, np.eye(S.shape[0], dtype=np.complex128))
    return (M.conj().T - M) / (np.pi * 1j) + Sinv


def _P_form_ii(M, S):
    """Full-matrix Mulliken-consistent: ``2·(−Im((MS+SM)/2)/π + ½S⁻¹)``."""
    Sinv = np.linalg.solve(S, np.eye(S.shape[0], dtype=np.complex128))
    MS = M @ S
    SM = S @ M
    core = -np.imag(0.5 * (MS + SM)) / np.pi
    return 2.0 * core.astype(np.complex128) + Sinv


def _P_ozaki_re(G_stack, R_p, S, *, hermitise: bool = False):
    acc = np.zeros_like(G_stack[0], dtype=np.float64)
    for ip in range(G_stack.shape[0]):
        G = G_stack[ip]
        if hermitise:
            G = 0.5 * (G + G.conj().T)
        acc += float(R_p[ip]) * np.real(G)
    Sinv = np.linalg.solve(S, np.eye(S.shape[0], dtype=np.complex128))
    return Sinv + (-4.0 * KT * acc).astype(np.complex128)


def _P_ozaki_eq13(G_stack, R_p, S, mu0=None):
    beta = 1.0 / KT
    acc = np.zeros_like(G_stack[0], dtype=np.complex128)
    for ip in range(G_stack.shape[0]):
        acc += G_stack[ip] * float(R_p[ip])
    poles = np.imag(-4.0j * beta * acc).astype(np.complex128)
    if mu0 is None:
        return poles
    return mu0 + poles


def _build_G_stack(cE, H, S, sigL, sigR, n_lead):
    return np.array([
        _green(complex(z), H, S, sigL[ip], sigR[ip], n_lead)
        for ip, z in enumerate(cE)
    ])


def _print_table(title: str, rows: list[Row]) -> None:
    print(f"\n{'=' * 82}")
    print(title)
    print(f"{'=' * 82}")
    print(f"  {'variant':<46s}  {'||dP||':>7s}  {'||darc||':>8s}  "
          f"{'bond':>5s}  {'orb me':>8s}")
    best = min(rows, key=lambda r: r.frob)
    for r in rows:
        mark = " <<" if r.name == best.name else ""
        print(f"  {r.name:<46s}  {r.frob:7.4f}  {r.arc_frob:8.4f}  "
              f"{r.bond_frac:5.3f}  {r.orb_me:8.2f}{mark}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g-dir", type=Path, default=G_DIR)
    ap.add_argument("--mini-dir", type=Path, default=MINI_DIR)
    ap.add_argument("--extras-dir", type=Path, default=EXTRAS_DIR)
    ap.add_argument("--skip-rgf", action="store_true",
                    help="skip slow block-RGF M (full device)")
    args = ap.parse_args()

    gdir = args.g_dir.resolve()
    H = np.load(gdir / "H_k0.npy")
    S = np.load(gdir / "S_k0.npy")
    sigL = np.load(gdir / "SigmaL_stack.npy")
    sigR = np.load(gdir / "SigmaR_stack.npy")
    cE = np.load(gdir / "contour_E.npy")
    n_lead = int(json.loads((gdir / "metadata.json").read_text())["n_lead"])

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=cE.size)
    _, cw = oc.points_and_weights()
    pole_ix = np.load(gdir / "pole_indices.npy")
    if pole_ix.size == cE.size:
        cw = cw[pole_ix]
    z_p, R_p = ozaki_poles_and_weights(cE.size)

    mini = args.mini_dir.resolve()
    P_ref = np.load(mini / "P_scf_export_k0.npy")
    Sinv = np.linalg.solve(S, np.eye(H.shape[0], dtype=np.complex128))
    arc_ref = P_ref - Sinv

    extras = args.extras_dir.resolve()
    mu0_qatk = None
    mu0_sigL = mu0_sigR = None
    if (extras / "mu0_matrix_k0.npy").is_file():
        mu0_qatk = np.load(extras / "mu0_matrix_k0.npy")
    if (extras / "SigmaL_mu0.npy").is_file():
        mu0_sigL = np.load(extras / "SigmaL_mu0.npy")
        mu0_sigR = np.load(extras / "SigmaR_mu0.npy")
    if (extras / "arc_qatk_k0.npy").is_file():
        arc_file = np.load(extras / "arc_qatk_k0.npy")
        d_arc_file = float(np.linalg.norm(arc_file - arc_ref))
        print(f"  arc export vs P_scf−S⁻¹: ||d||={d_arc_file:.3e}")

    print("=" * 82)
    print("QATK extras match screen (fixed H, Σ, k=0)")
    print("=" * 82)
    print(f"  n_orb={H.shape[0]}  poles={cE.size}  μ={Ef:.6f} eV")
    print(f"  ||arc_ref|| = {np.linalg.norm(arc_ref):.4f}")

    G_stack = _build_G_stack(cE, H, S, sigL, sigR, n_lead)
    M_d = _M_dense(cE, cw, H, S, sigL, sigR, n_lead)

    rows: list[Row] = []
    rows.append(_row("1a Berkeley dense M", _P_berkeley(M_d, S), P_ref, S))
    rows.append(_row("1b form-ii −Im((MS+SM)/2)/π", _P_form_ii(M_d, S), P_ref, S))
    rows.append(_row("2a Ozaki S⁻¹−4kTΣR ReG", _P_ozaki_re(G_stack, R_p, S), P_ref, S))
    rows.append(_row("2b Ozaki + Herm ReG", _P_ozaki_re(G_stack, R_p, S, hermitise=True),
                     P_ref, S))

    if not args.skip_rgf:
        print("  building M via block-RGF ...", flush=True)
        M_r = _M_rgf(cE, cw, H, S, sigL, sigR)
        rows.append(_row("1c Berkeley RGF M", _P_berkeley(M_r, S), P_ref, S))
        rows.append(_row("1d form-ii RGF M", _P_form_ii(M_r, S), P_ref, S))

    # Eq. (13) pole-only and + μ⁽⁰⁾ variants
    rows.append(_row("3a Eq13 poles only (no S⁻¹)",
                     _P_ozaki_eq13(G_stack, R_p, S), P_ref, S))
    for R in (1e3, 1e4, 1e5):
        z = 1j * R
        sL, sR = _sigma_interp(z, sigL, sigR, cE)
        mu0 = z * _green(z, H, S, sL, sR, n_lead)
        P = _P_ozaki_eq13(G_stack, R_p, S, mu0=mu0) + Sinv
        rows.append(_row(f"3b Eq13+μ⁽⁰⁾ interp R={R:.0e}+S⁻¹", P, P_ref, S))

    if mu0_qatk is not None:
        P = _P_ozaki_eq13(G_stack, R_p, S, mu0=mu0_qatk) + Sinv
        rows.append(_row("3c Eq13+μ⁽⁰⁾ QATK export +S⁻¹", P, P_ref, S))
        P2 = mu0_qatk + _P_berkeley(M_d, S) - Sinv  # replace arc baseline?
        rows.append(_row("3d μ⁽⁰⁾_QATK + arc_Berk", P2, P_ref, S))

    if mu0_sigL is not None:
        z = 1j * float(np.load(extras / "mu0_R_eV.npy"))
        mu0_live = z * _green(z, H, S, mu0_sigL, mu0_sigR, n_lead)
        P = _P_ozaki_eq13(G_stack, R_p, S, mu0=mu0_live) + Sinv
        rows.append(_row("3e Eq13+μ⁽⁰⁾ QATK Σ@iR +S⁻¹", P, P_ref, S))

    # Left-only Σ proxy (zero right lead on arc)
    sigR0 = np.zeros_like(sigR)
    M_left = _M_dense(cE, cw, H, S, sigL, sigR0, n_lead)
    rows.append(_row("4a left-only Σ on arc", _P_berkeley(M_left, S), P_ref, S))

    # Symmetrised arc: average left-routed and right-routed
    sigL0 = np.zeros_like(sigL)
    M_right = _M_dense(cE, cw, H, S, sigL0, sigR, n_lead)
    M_sym = 0.5 * (M_left + M_right)
    rows.append(_row("4b avg(left,right) Σ arc", _P_berkeley(M_sym, S), P_ref, S))

    _print_table("P vs P_scf_export", rows)

    # Arc-only table
    print(f"\n{'=' * 82}")
    print("Arc tensor (P − S⁻¹) vs QATK arc")
    print(f"{'=' * 82}")
    arc_rows = []
    for r in rows:
        # recover P from row name isn't stored — recompute best few
        pass
    variants_arc = {
        "Berkeley dense": _P_berkeley(M_d, S) - Sinv,
        "form-ii": _P_form_ii(M_d, S) - Sinv,
        "Ozaki ReG": _P_ozaki_re(G_stack, R_p, S) - Sinv,
    }
    if mu0_qatk is not None:
        variants_arc["Eq13 poles+μ⁽⁰⁾ QATK"] = (
            _P_ozaki_eq13(G_stack, R_p, S, mu0=mu0_qatk))
    aq = float(np.linalg.norm(arc_ref))
    print(f"  {'variant':<28s}  {'||darc||':>8s}  {'rel':>6s}  {'corr':>8s}")
    va = arc_ref.ravel().real
    for name, arc in variants_arc.items():
        d = arc - arc_ref
        vb = arc.ravel().real
        corr = (np.corrcoef(va, vb)[0, 1]
                if np.std(va) > 0 and np.std(vb) > 0 else float("nan"))
        print(f"  {name:<28s}  {np.linalg.norm(d):8.4f}  "
              f"{np.linalg.norm(d)/max(aq,1e-30):6.3f}  {corr:8.4f}")

    best = min(rows, key=lambda r: r.frob)
    print(f"\n  Best overall: {best.name}  (||dP||={best.frob:.4f}, "
          f"orb={best.orb_me:.2f} me)")
    if best.orb_me > 10.0:
        print("  => No extra closes the gap yet; run qatk_arc_mu0_export.py for live μ⁽⁰⁾.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
