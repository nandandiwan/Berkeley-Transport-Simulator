#!/usr/bin/env python3
"""Screen OpenMX-style DM assembly: overlap support, μ⁽⁰⁾, spill-in.

Tests combinations of:

  1. **Support mask** on arc — overlap / Hamiltonian / OpenMX union
  2. **μ⁽⁰⁾** — OpenMX Eq. (26) ``+(1/4)·iR·G(iR)`` (QATK export or Berkeley)
  3. **Spill-in** — OpenMX ``n_cc + n_sc + n_ss`` block policy on arc

Reference: ``P_scf_export_k0.npy`` (canonical QATK SCF DM).

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_openmx_threefold_dm.py --two-pl
    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_openmx_threefold_dm.py
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

from energy_integration import OzakiContour
from negf.negf_si import (
    equilibrium_density_matrix_from_arc,
    equilibrium_density_matrix_openmx_assembly,
    hamiltonian_atom_block_support_mask,
    intrinsic_regions_by_pl,
    openmx_spill_in_arc_mask,
    openmx_zeroth_moment_green,
    spin_summed_equilibrium_density_matrix,
)
from negf_functions import KT

ROOT = tests._paths.ROOT
G_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_G_poles_k0"
MINI_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_2pl_k0"
FULL_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_qatk_dm_full_k0"
EXTRAS_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_qatk_extras_k0"
OPA = 10
Ef = 0.5786711605941421
H_NZ = 1e-12


@dataclass
class Row:
    label: str
    full: float
    bond: float
    hzero: float
    orb_me: float
    arc_h0: float


def _errors(P: np.ndarray, P_ref: np.ndarray, H: np.ndarray, S: np.ndarray,
            *, bs: int, npl: int) -> tuple[float, float, float, float]:
    nat = bs // OPA
    bond_sq = hzero_sq = 0.0
    for pl in range(npl):
        for ia in range(nat):
            for ja in range(nat):
                if ia == ja:
                    continue
                r0 = pl * bs + ia * OPA
                c0 = pl * bs + ja * OPA
                Hblk = H[r0:r0 + OPA, c0:c0 + OPA]
                d = P[r0:r0 + OPA, c0:c0 + OPA] - P_ref[r0:r0 + OPA, c0:c0 + OPA]
                if np.linalg.norm(Hblk) >= H_NZ and abs(ia - ja) == 1:
                    bond_sq += float(np.linalg.norm(d) ** 2)
                elif np.linalg.norm(Hblk) < H_NZ:
                    hzero_sq += float(np.linalg.norm(d) ** 2)
    for pl in range(npl - 1):
        r0 = pl * bs + (nat - 1) * OPA
        c0 = (pl + 1) * bs
        d = P[r0:r0 + OPA, c0:c0 + OPA] - P_ref[r0:r0 + OPA, c0:c0 + OPA]
        bond_sq += float(np.linalg.norm(d) ** 2)
    dP = P - P_ref
    orb = float(np.max(np.abs(np.real(np.diag(dP @ S))))) * 1e3
    return (
        float(np.linalg.norm(dP)),
        float(np.sqrt(bond_sq)),
        float(np.sqrt(hzero_sq)),
        orb,
    )


def _arc_h0_norm(P: np.ndarray, H: np.ndarray, S: np.ndarray, *, bs: int, npl: int) -> float:
    Sinv = np.linalg.solve(S, np.eye(H.shape[0], dtype=np.complex128))
    arc = P - Sinv
    nat = bs // OPA
    sq = 0.0
    for pl in range(npl):
        for ia in range(nat):
            for ja in range(nat):
                if ia == ja:
                    continue
                r0 = pl * bs + ia * OPA
                c0 = pl * bs + ja * OPA
                if np.linalg.norm(H[r0:r0 + OPA, c0:c0 + OPA]) >= H_NZ:
                    continue
                blk = arc[r0:r0 + OPA, c0:c0 + OPA]
                sq += float(np.linalg.norm(blk) ** 2)
    return float(np.sqrt(sq))


def _row(label: str, P: np.ndarray, P_ref: np.ndarray, H, S, *, bs, npl) -> Row:
    f, b, h, o = _errors(P, P_ref, H, S, bs=bs, npl=npl)
    return Row(label, f, b, h, o, _arc_h0_norm(P, H, S, bs=bs, npl=npl))


def _print_table(title: str, rows: list[Row]) -> None:
    print(f"\n{'=' * 88}")
    print(title)
    print(f"{'=' * 88}")
    print(f"  {'model':<36s}  {'||dP||':>8s}  {'bond':>8s}  {'H=0':>8s}  "
          f"{'orb me':>8s}  {'arc_H0':>8s}")
    best = min(rows, key=lambda r: r.full)
    for r in rows:
        mark = " <<" if r.label == best.label else ""
        print(f"  {r.label:<36s}  {r.full:8.4f}  {r.bond:8.4f}  {r.hzero:8.4f}  "
              f"{r.orb_me:8.2f}  {r.arc_h0:8.4f}{mark}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g-dir", type=Path, default=G_DIR)
    ap.add_argument("--mini-dir", type=Path, default=MINI_DIR)
    ap.add_argument("--full-dir", type=Path, default=FULL_DIR)
    ap.add_argument("--extras-dir", type=Path, default=EXTRAS_DIR)
    ap.add_argument("--two-pl", action="store_true")
    ap.add_argument("--ext-pl", type=int, default=4,
                    help="extension PL count each side (13-PL full device)")
    args = ap.parse_args()

    gdir = args.g_dir.resolve()
    mini = args.mini_dir.resolve()

    if args.two_pl:
        H = np.load(mini / "H_2pl_k0.npy")
        S = np.load(mini / "S_2pl_k0.npy")
        P_ref = np.load(mini / "P_scf_export_2pl_k0.npy")
        sigL = np.load(gdir / "SigmaL_stack.npy")[:, :H.shape[0] // 2, :H.shape[0] // 2]
        sigR = np.load(gdir / "SigmaR_stack.npy")[:, :H.shape[0] // 2, :H.shape[0] // 2]
        scope = "2-PL"
        ext_pl = 1
    else:
        H = np.load(gdir / "H_k0.npy")
        S = np.load(gdir / "S_k0.npy")
        P_ref = np.load(mini / "P_scf_export_k0.npy")
        sigL = np.load(gdir / "SigmaL_stack.npy")
        sigR = np.load(gdir / "SigmaR_stack.npy")
        scope = "full"
        ext_pl = int(args.ext_pl)

    meta = json.loads((gdir / "metadata.json").read_text())
    bs = int(meta["n_lead"])
    npl = H.shape[0] // bs
    left, scatter, right = intrinsic_regions_by_pl(H.shape[0], npl, ext_pl)

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=sigL.shape[0])
    cE, cw = oc.points_and_weights()
    pole_ix = np.load(gdir / "pole_indices.npy")
    if pole_ix.size == cE.size:
        cw = cw[pole_ix]

    mu0_qatk = None
    for d in (args.full_dir.resolve(), args.extras_dir.resolve()):
        p = d / "mu0_matrix_k0.npy"
        if p.is_file():
            mu0_qatk = np.load(p)
            if args.two_pl:
                mu0_qatk = mu0_qatk[:H.shape[0], :H.shape[0]]
            break

    mu0_berk = openmx_zeroth_moment_green(
        H, S, None, cE, SL_arc_cache=sigL, SR_arc_cache=sigR)
    if mu0_qatk is not None:
        mu0_scale = np.linalg.norm(mu0_qatk) / max(np.linalg.norm(mu0_berk), 1e-30)
    else:
        mu0_scale = None

    arc_kw = dict(
        H=H, S=S, sigma_fn=None, contour_E=cE, contour_weights=cw,
        SL_arc_cache=sigL, SR_arc_cache=sigR, representation="dense")
    openmx_kw = dict(
        arc_kw, left_orb=left, scatter_orb=scatter, right_orb=right, ext_pl=ext_pl)

    print("=" * 88)
    print("OpenMX threefold DM screen  scope=%s  n_pl=%d  ext_pl=%d" % (scope, npl, ext_pl))
    print("=" * 88)
    print("  μ⁽⁰⁾ Berkeley ||μ||=%.4e" % np.linalg.norm(mu0_berk))
    if mu0_qatk is not None:
        print("  μ⁽⁰⁾ QATK export ||μ||=%.4e  (scale vs Berkeley %.1f× — export units suspect)"
              % (np.linalg.norm(mu0_qatk), mu0_scale))
    print("  QATK arc H=0 spurious (ref): %.4e" % _arc_h0_norm(
        P_ref, H, S, bs=bs, npl=npl))

    rows: list[Row] = []

    # Baseline
    arc = equilibrium_density_matrix_from_arc(**arc_kw)
    Sinv = np.linalg.solve(S, np.eye(H.shape[0], dtype=np.complex128))
    P_base = spin_summed_equilibrium_density_matrix(arc, S)
    rows.append(_row("0 dense arc (baseline)", P_base, P_ref, H, S, bs=bs, npl=npl))

    # --- Single knobs ---
    for sup in ("overlap", "hamiltonian", "openmx"):
        P = equilibrium_density_matrix_openmx_assembly(**openmx_kw, support=sup)
        rows.append(_row("1 support=%s" % sup, P, P_ref, H, S, bs=bs, npl=npl))

    if mu0_berk is not None:
        P = equilibrium_density_matrix_openmx_assembly(
            **openmx_kw, support="none", mu0=mu0_berk)
        rows.append(_row("2 mu0 only (Berkeley 0.25)", P, P_ref, H, S, bs=bs, npl=npl))

        P = equilibrium_density_matrix_openmx_assembly(
            **openmx_kw, support="none", mu0_compute=True)
        rows.append(_row("2b mu0_compute (Berkeley 0.25)", P, P_ref, H, S, bs=bs, npl=npl))

    P = equilibrium_density_matrix_openmx_assembly(**openmx_kw, spill_in="openmx")
    rows.append(_row("3 spill_in=openmx only", P, P_ref, H, S, bs=bs, npl=npl))

    # --- Pairs ---
    P = equilibrium_density_matrix_openmx_assembly(
        **openmx_kw, support="hamiltonian", spill_in="openmx")
    rows.append(_row("4 H-mask + spill_in", P, P_ref, H, S, bs=bs, npl=npl))

    if mu0_berk is not None:
        P = equilibrium_density_matrix_openmx_assembly(
            **openmx_kw, support="hamiltonian", mu0=mu0_berk)
        rows.append(_row("5 H-mask + mu0", P, P_ref, H, S, bs=bs, npl=npl))

        P = equilibrium_density_matrix_openmx_assembly(
            **openmx_kw, support="none", spill_in="openmx", mu0=mu0_berk)
        rows.append(_row("6 spill_in + mu0", P, P_ref, H, S, bs=bs, npl=npl))

    # --- All three ---
    if mu0_berk is not None:
        P = equilibrium_density_matrix_openmx_assembly(
            **openmx_kw, support="hamiltonian", spill_in="openmx", mu0=mu0_berk)
        rows.append(_row("7 H-mask + spill + mu0 (all three)", P, P_ref, H, S,
                         bs=bs, npl=npl))

        P = equilibrium_density_matrix_openmx_assembly(
            **openmx_kw, support="openmx", spill_in="openmx", mu0=mu0_berk)
        rows.append(_row("8 openmx union + spill + mu0", P, P_ref, H, S,
                         bs=bs, npl=npl))

    _print_table("vs QATK P_scf_export", rows)

    # Mask diagnostics
    hmask = hamiltonian_atom_block_support_mask(H)
    smask = openmx_spill_in_arc_mask(
        H.shape[0], H, left, scatter, right)
    arc_q = P_ref - Sinv
    print("\n  Mask coverage on QATK arc (|arc| frobenius):")
    print("    full arc                     ||arc||=%.4f" % np.linalg.norm(arc_q))
    print("    on H-mask support            ||arc||=%.4f" % np.linalg.norm(
        arc_q[hmask]))
    print("    on spill_in mask             ||arc||=%.4f" % np.linalg.norm(
        arc_q[smask]))
    print("    outside H-mask (QATK should~0)||arc||=%.4f" % np.linalg.norm(
        arc_q[~hmask]))

    print("\n  Reading:")
    print("    • H-mask zeros spurious arc on H=0 blocks (QATK ref arc_H0=0).")
    print("    • spill_in removes extension↔extension leakage (OpenMX n_cc/n_sc/n_ss).")
    print("    • μ⁽⁰⁾ is optional; QATK P_from_arc export omits it (still ||dP||≈6.8).")
    print("    • Best so far is usually spill_in alone; μ⁽⁰⁾ does not close bond-block gap.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
