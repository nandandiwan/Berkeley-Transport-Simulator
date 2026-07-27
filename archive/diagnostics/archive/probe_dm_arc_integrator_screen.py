#!/usr/bin/env python3
"""Compare DM integrators: Berkeley vs Ozaki (2007) Eq. (13) vs QATK.

Uses fixed ``H, S, Σ`` from ``intrinsic_G_poles_k0`` (QATK live export at k=0).
Reference ``P`` targets:

  * ``P_scf_export`` — QATK Ozaki SCF disk export (canonical)
  * ``P_qatk_dm`` — ``calculateDensityMatrix`` on frozen-phi device (snapshot)
  * ``P_live`` — fresh SCF ``calculateDensityMatrix`` (2-PL mini export)

Formulas (spin-summed ``P``, units eV):

  **A — Berkeley (current)**
      ``P = 2·[(M†−M)/(2πi) + ½S⁻¹]``  with ``M = Σ_p w_p G(z_p)``,
      ``w_p = 2πi·kT·R_p``.

  **B — Ozaki PRB 75, 035123 Eq. (13), pole sum only**
      ``P_poles = Im[−4iβ Σ_p G(α_p) R_p]``, ``α_p = μ + i z_p kT``,
      ``β = 1/kT``.

  **C — Ozaki Eq. (13) + μ⁽⁰⁾**
      ``P = μ⁽⁰⁾ + P_poles`` with ``μ⁽⁰⁾ ≈ iR·G(iR)`` (large ``R``).

  **D — ``OzakiContour`` doc in codebase**
      per-spin ``D = ½S⁻¹ + 2kT Σ R_p Re G`` → ``P = S⁻¹ + 4kT Σ R_p Re G``.

  **E — doc + Hermitian ``Re G``**
      ``P = S⁻¹ + 4kT Σ R_p Re[(G+G†)/2]``.

  **F — poles + ½S⁻¹ per spin (no μ⁽⁰⁾)**
      ``P = P_poles + S⁻¹``  (treats baseline like Berkeley arc-at-∞).

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_dm_arc_integrator_screen.py
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

from energy_integration import OzakiContour, ozaki_poles_and_weights
from negf.negf_si import mulliken_from_green_integral
from negf_functions import KT
from tests.diagnostics.probe_ozaki_open_chain import _split_dP

ROOT = tests._paths.ROOT
G_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_G_poles_k0"
MINI_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_2pl_k0"
DM_SNAP = ROOT / "tests" / "diagnostics" / "intrinsic_dm_snapshots_k0"
OPA = 10
Ef = 0.5786711605941421
MU0_R_EV = 1.0e4  # Ozaki large-R estimate for μ⁽⁰⁾ ≈ iR G(iR)


@dataclass
class Row:
    name: str
    frob: float
    bond_frac: float
    orb_me: float
    atom_me: float
    tr_me: float
    arc_frob: float


def _metrics(P: np.ndarray, P_ref: np.ndarray, S: np.ndarray) -> tuple[float, ...]:
    n_atoms = P.shape[0] // OPA
    dP = P - P_ref
    sp = _split_dP(dP, n_atoms, OPA)
    tr = abs(float(np.real(np.trace(dP @ S)))) * 1e3
    atom = float(np.max(np.abs(
        np.real(np.diag(dP @ S)).reshape(n_atoms, OPA).sum(1)))) * 1e3
    orb = float(np.max(np.abs(np.real(np.diag(dP @ S))))) * 1e3
    bf = sp["between"] / max(sp["full"], 1e-30)
    return sp["full"], bf, orb, atom, tr


def _arc_frob(P: np.ndarray, P_ref: np.ndarray, S: np.ndarray) -> float:
    Sinv = np.linalg.solve(S, np.eye(S.shape[0], dtype=np.complex128))
    return float(np.linalg.norm((P - Sinv) - (P_ref - Sinv)))


def _green(z, H, S, sL, sR, n_lead):
    n = H.shape[0]
    Sig = np.zeros((n, n), dtype=np.complex128)
    Sig[:n_lead, :n_lead] = sL
    Sig[-n_lead:, -n_lead:] = sR
    return np.linalg.solve(z * S - H - Sig, np.eye(n, dtype=np.complex128))


def _build_G_stack(cE, H, S, sigL, sigR, n_lead):
    stack = []
    for ip in range(cE.size):
        stack.append(_green(complex(cE[ip]), H, S, sigL[ip], sigR[ip], n_lead))
    return np.array(stack)


def _sigma_at_z(z, sigL_stack, sigR_stack, cE):
    """Linear interp Σ(z) along contour Im(z) (for μ⁽⁰⁾ only)."""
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


def _mu0_matrix(H, S, sigL_stack, sigR_stack, cE, n_lead, R_eV: float):
    z = 1j * float(R_eV)
    sL, sR = _sigma_at_z(z, sigL_stack, sigR_stack, cE)
    G = _green(z, H, S, sL, sR, n_lead)
    return z * G


def _row(name: str, P: np.ndarray, P_ref: np.ndarray, S: np.ndarray) -> Row:
    f, bf, orb, atom, tr = _metrics(P, P_ref, S)
    return Row(name, f, bf, orb, atom, tr, _arc_frob(P, P_ref, S))


def _print_table(title: str, rows: list[Row], ref_label: str) -> None:
    print(f"\n{'=' * 78}")
    print(f"{title}  (ref = {ref_label})")
    print(f"{'=' * 78}")
    print(f"  {'variant':<42s}  {'||dP||':>7s}  {'bond':>5s}  "
          f"{'orb me':>8s}  {'||darc||':>8s}")
    best = min(rows, key=lambda r: r.frob)
    for r in rows:
        mark = " <<" if r.name == best.name else ""
        print(f"  {r.name:<42s}  {r.frob:7.4f}  {r.bond_frac:5.3f}  "
              f"{r.orb_me:8.2f}  {r.arc_frob:8.4f}{mark}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g-dir", type=Path, default=G_DIR)
    ap.add_argument("--mu0-R-eV", type=float, default=MU0_R_EV)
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
    z_p, R_p = ozaki_poles_and_weights(cE.size)
    beta = 1.0 / KT

    G_stack = _build_G_stack(cE, H, S, sigL, sigR, n_lead)
    M = np.zeros_like(H, dtype=np.complex128)
    for ip, w in enumerate(cw):
        M += w * G_stack[ip]
    Sinv = np.linalg.solve(S, np.eye(H.shape[0], dtype=np.complex128))

    # --- Formula variants ---
    P_berk = 2.0 * ((M.conj().T - M) / (2.0 * np.pi * 1j) + 0.5 * Sinv)

    acc_oz = np.zeros_like(H, dtype=np.complex128)
    for ip in range(cE.size):
        acc_oz += G_stack[ip] * float(R_p[ip])
    P_poles = np.imag(-4.0j * beta * acc_oz).astype(np.complex128)

    mu0 = _mu0_matrix(H, S, sigL, sigR, cE, n_lead, args.mu0_R_eV)
    P_oz_mu0 = mu0 + P_poles

    acc_re = np.zeros_like(H, dtype=np.float64)
    for ip in range(cE.size):
        acc_re += float(R_p[ip]) * np.real(G_stack[ip])
    P_doc = Sinv + (4.0 * KT) * acc_re.astype(np.complex128)

    acc_re_h = np.zeros_like(H, dtype=np.complex128)
    for ip in range(cE.size):
        G = G_stack[ip]
        acc_re_h += float(R_p[ip]) * 0.5 * (G + G.conj().T)
    P_doc_h = Sinv + (4.0 * KT) * acc_re_h

    P_poles_Sinv = P_poles + Sinv

    # Ozaki comment in ozaki_poles_and_weights: n = -2kT Σ R_p Re G (spin-summed arc)
    acc_n = np.zeros_like(H, dtype=np.float64)
    for ip in range(cE.size):
        acc_n += float(R_p[ip]) * np.real(G_stack[ip])
    arc_oz_re = (-2.0 * KT * acc_n).astype(np.complex128)
    P_oz_re = Sinv + arc_oz_re

    variants = {
        "A Berkeley (M†−M)/(2πi)+½S⁻¹": P_berk,
        "B Ozaki Eq13 Im[-4iβΣGR] + S⁻¹": P_poles + Sinv,
        "C Ozaki Eq13 + μ⁽⁰⁾ + S⁻¹": P_oz_mu0 + Sinv,
        "D codebase S⁻¹+4kTΣR ReG": P_doc,
        "E codebase S⁻¹+4kTΣR Re(Gh)": P_doc_h,
        "G ozaki -2kTΣR ReG + S⁻¹": P_oz_re,
    }

    arc_variants = {
        "A Berkeley arc": P_berk - Sinv,
        "B Im[-4iβΣGR]": np.imag(-4.0j * beta * acc_oz).astype(np.complex128),
        "G -2kTΣR ReG": arc_oz_re,
    }

    refs: dict[str, np.ndarray] = {
        "P_scf_export": np.load(MINI_DIR / "P_scf_export_k0.npy"),
    }
    if (MINI_DIR / "P_live_k0.npy").is_file():
        refs["P_live"] = np.load(MINI_DIR / "P_live_k0.npy")
    if (DM_SNAP / "P_qatk_dm_k0.npy").is_file():
        refs["P_qatk_dm"] = np.load(DM_SNAP / "P_qatk_dm_k0.npy")

    print("=" * 78)
    print("DM arc integrator screen (fixed QATK H, Σ, k=0)")
    print("=" * 78)
    print(f"  n_orb={H.shape[0]}  n_lead={n_lead}  poles={cE.size}  μ={Ef:.6f} eV")
    print(f"  μ⁽⁰⁾ uses R={args.mu0_R_eV:.1e} eV, Σ interpolated on contour")

    # Cross-check: Mulliken from M vs diag(P@S) for Berkeley
    n_m = mulliken_from_green_integral(M, S, hermitise=True)
    print(f"\n  Mulliken from M (herm): max|n - diag(P_berk@S)| = "
          f"{np.max(np.abs(n_m - np.real(np.diag(P_berk @ S))))*1e3:.4f} me/orb")

    for ref_name, P_ref in refs.items():
        rows = [_row(k, P, P_ref, S) for k, P in variants.items()]
        _print_table("P vs " + ref_name, rows, ref_name)

    P_scf = refs["P_scf_export"]
    arc_q = P_scf - Sinv
    print(f"\n{'=' * 78}")
    print("Arc tensor only (P − S⁻¹) vs QATK scf_export arc")
    print(f"{'=' * 78}")
    print(f"  {'variant':<28s}  {'||darc||':>8s}  {'rel':>6s}  {'orb me':>8s}")
    aq_norm = float(np.linalg.norm(arc_q))
    for name, arc in arc_variants.items():
        d = arc - arc_q
        orb = float(np.max(np.abs(np.real(np.diag(d @ S))))) * 1e3
        rel = float(np.linalg.norm(d)) / max(aq_norm, 1e-30)
        print(f"  {name:<28s}  {np.linalg.norm(d):8.4f}  {rel:6.3f}  {orb:8.2f}")
    va = arc_q.ravel().real
    vb = arc_variants["A Berkeley arc"].ravel().real
    if np.std(va) > 0 and np.std(vb) > 0:
        print(f"  corr(Re arc_QATK, Re arc_Berk) = {np.corrcoef(va, vb)[0,1]:.6f}")

    # Head-to-head: arc formulas vs Berkeley arc
    print(f"\n{'=' * 78}")
    print("Arc tensor cross-check vs Berkeley A")
    arc_ref = arc_variants["A Berkeley arc"]
    for name, arc in arc_variants.items():
        if name.startswith("A "):
            continue
        sp = _split_dP(arc - arc_ref, H.shape[0] // OPA, OPA)
        print(f"  {name:<28s}  ||darc||={sp['full']:.4f}")

    # QATK internal: scf vs dm snapshot vs live
    print(f"\n{'=' * 78}")
    print("QATK internal references")
    print(f"{'=' * 78}")
    P_scf = refs["P_scf_export"]
    for label, key in [("dm_snapshot", "P_qatk_dm"), ("live", "P_live")]:
        if key not in refs:
            continue
        r = _row(label, refs[key], P_scf, S)
        print(f"  {label} vs scf_export: ||dP||={r.frob:.4f}  orb={r.orb_me:.2f} me")

    print(f"\n{'=' * 78}")
    print("Reading the screen")
    print(f"{'=' * 78}")
    print("  If B/C/D/E beat A on P_scf_export, switch Berkeley to that Ozaki/QATK form.")
    print("  If all analytic forms tie but QATK dm differs, QATK uses extra logic")
    print("  (SingleContour Left, spill-in Gint@S, or different μ⁽⁰⁾ evaluation).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
