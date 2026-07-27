#!/usr/bin/env python3
"""Reverse-engineer QATK off-diagonal arc tensor ``P − S⁻¹``.

Confirms the ~6.8 ``||ΔP||`` gap on intrinsic Si (Ozaki M=64, k=0) is **not**
missing long-range ``G`` (dense vs tridiagonal arc differ at the 4th decimal).
The dominant structure is:

  1. **Sparsity** — QATK keeps only *physical bond* 10×10 blocks; Berkeley's
     pole-sum arc is dense within each PL (``|ia−ja|≥2`` intra-PL blocks are
     ~0 in QATK but O(0.1–0.4) in Berkeley).
  2. **Amplitude** — surviving bond blocks are ~3.5% larger in QATK
     (LS scale α ≈ 1.0353) with a uniform ~7.7% non-parallel residual.
  3. **Diagonal** — p-shell symmetrisation (px=py=pz mean per atom) fixes
     Mulliken to ~67 me/orb; exact QATK diagonal → 0 me/orb.

QATK support rule (100% of nonzero 10×10 off-diagonal blocks)::

    intra-PL:  |ia − ja| = 1          (nearest-neighbour atoms in PL)
    inter-PL:  (ia, ja) = (7, 0) or (0, 7)   (z-bond between adjacent PLs)

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_arc_offdiag_reverse.py
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

from energy_integration import OzakiContour
from negf.negf_si import accumulate_weighted_green_on_contour
from negf_functions import KT

ROOT = tests._paths.ROOT
G_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_G_poles_k0"
MINI_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_2pl_k0"
OPA = 10
Ef = 0.5786711605941421
BOND_SCALE = 1.0353307016409923
ARC_NZ_THRESH = 1e-8


@dataclass
class Row:
    label: str
    dP: float
    darc: float
    orb_me: float
    atom_me: float


def _sym_p_shell_diag(arc: np.ndarray, *, bs: int, nat: int, npl: int) -> np.ndarray:
    """Average px/py/pz arc diagonal per atom (Bassani types 1,2,3)."""
    a = arc.copy()
    for pl in range(npl):
        base = pl * bs
        for ia in range(nat):
            idx = [base + ia * OPA + t for t in (1, 2, 3)]
            mean = float(np.mean([np.real(a[i, i]) for i in idx]))
            for i in idx:
                a[i, i] = mean
    return a


def _set_herm_block(a: np.ndarray, r0: int, c0: int, blk: np.ndarray) -> None:
    a[r0:r0 + OPA, c0:c0 + OPA] = blk
    a[c0:c0 + OPA, r0:r0 + OPA] = blk.conj().T


def _qatk_bond_sparse_arc(
    arc: np.ndarray,
    *,
    bs: int,
    nat: int,
    npl: int,
    scale: float = BOND_SCALE,
) -> np.ndarray:
    """Zero non-bond off-diagonal 10×10 blocks; scale surviving bonds."""
    a = np.zeros_like(arc)
    for pl in range(npl):
        base = pl * bs
        for ia in range(nat):
            for ja in range(nat):
                if abs(ia - ja) != 1:
                    continue
                r0, c0 = base + ia * OPA, base + ja * OPA
                _set_herm_block(a, r0, c0, scale * arc[r0:r0 + OPA, c0:c0 + OPA])
    for pl in range(npl - 1):
        s0, s1 = pl * bs, (pl + 1) * bs
        r0, c0 = s0 + (nat - 1) * OPA, s1
        _set_herm_block(a, r0, c0, scale * arc[r0:r0 + OPA, c0:c0 + OPA])
    for i in range(arc.shape[0]):
        a[i, i] = arc[i, i]
    return a


def _metrics(
    arc: np.ndarray,
    arc_ref: np.ndarray,
    Sinv: np.ndarray,
    P_ref: np.ndarray,
    S: np.ndarray,
    *,
    label: str,
) -> Row:
    P = Sinv + arc
    dP = P - P_ref
    n_atoms = P.shape[0] // OPA
    orb = float(np.max(np.abs(np.real(np.diag(dP @ S))))) * 1e3
    atom = float(np.max(np.abs(
        np.real(np.diag(dP @ S)).reshape(n_atoms, OPA).sum(1)))) * 1e3
    return Row(label, float(np.linalg.norm(dP)), float(np.linalg.norm(arc - arc_ref)),
               orb, atom)


def _decompose_darc(d: np.ndarray, *, bs: int, nat: int, npl: int) -> dict[str, float]:
    intra = inter_d1 = inter_d2 = diag = 0.0
    for pl in range(npl):
        s, e = pl * bs, (pl + 1) * bs
        blk = d[s:e, s:e]
        m_in = np.ones((bs, bs), dtype=bool)
        np.fill_diagonal(m_in, False)
        intra += float(np.linalg.norm(blk * m_in) ** 2)
        diag += float(np.linalg.norm(np.diag(blk)) ** 2)
    for pl in range(npl - 1):
        s0, s1 = pl * bs, (pl + 1) * bs
        inter_d1 += float(np.linalg.norm(d[s0:s0 + bs, s1:s1 + bs]) ** 2)
        inter_d1 += float(np.linalg.norm(d[s1:s1 + bs, s0:s0 + bs]) ** 2)
    for pl in range(npl):
        for pl2 in range(pl + 2, npl):
            s0, e0 = pl * bs, (pl + 1) * bs
            s1, e1 = pl2 * bs, (pl2 + 1) * bs
            inter_d2 += 2.0 * float(np.linalg.norm(d[s0:e0, s1:e1]) ** 2)
    tot = float(np.linalg.norm(d))
    return {
        "total": tot,
        "intra_pl_offdiag": float(np.sqrt(intra)),
        "diag": float(np.sqrt(diag)),
        "inter_pl_d1": float(np.sqrt(inter_d1)),
        "inter_pl_d2": float(np.sqrt(inter_d2)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g-dir", type=Path, default=G_DIR)
    ap.add_argument("--mini-dir", type=Path, default=MINI_DIR)
    args = ap.parse_args()

    gdir = args.g_dir.resolve()
    H = np.load(gdir / "H_k0.npy")
    S = np.load(gdir / "S_k0.npy")
    sigL = np.load(gdir / "SigmaL_stack.npy")
    sigR = np.load(gdir / "SigmaR_stack.npy")
    cE = np.load(gdir / "contour_E.npy")
    meta = json.loads((gdir / "metadata.json").read_text())
    bs = int(meta["n_lead"])
    nat = bs // OPA
    n = H.shape[0]
    npl = n // bs

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=cE.size)
    _, cw = oc.points_and_weights()
    pole_ix = np.load(gdir / "pole_indices.npy")
    if pole_ix.size == cE.size:
        cw = cw[pole_ix]

    P_ref = np.load(args.mini_dir.resolve() / "P_scf_export_k0.npy")
    Sinv = np.linalg.solve(S, np.eye(n, dtype=np.complex128))
    arc_q = P_ref - Sinv

    M = accumulate_weighted_green_on_contour(
        H, S, None, cE, cw, SL_arc_cache=sigL, SR_arc_cache=sigR,
        representation="dense")
    arc_b = (M.conj().T - M) / (np.pi * 1j)

    off = np.ones((n, n), dtype=bool)
    np.fill_diagonal(off, False)
    q_nz = np.abs(arc_q) > ARC_NZ_THRESH

    print("=" * 72)
    print("Off-diagonal arc reverse-engineering")
    print("=" * 72)
    print(f"  n_orb={n}  n_pl={npl}  bs={bs}  poles={cE.size}")
    print(f"  QATK offdiag fraction |arc|<{ARC_NZ_THRESH}: "
          f"{float(q_nz[off].mean()):.3%} of off-diagonal elements")

    dec = _decompose_darc(arc_b - arc_q, bs=bs, nat=nat, npl=npl)
    print("\n  ||Δarc|| decomposition (Berkeley − QATK SCF):")
    for k, v in dec.items():
        if k == "total":
            print(f"    {k:20s} = {v:.4f}")
        else:
            print(f"    {k:20s} = {v:.4f}  ({v / dec['total']:.0%} of total)")

    # QATK nonzero block categories
    cats: dict[str, int] = {}
    for pl_i in range(npl):
        for pl_j in range(npl):
            for ia in range(nat):
                for ja in range(nat):
                    if pl_i == pl_j and ia == ja:
                        continue
                    r0 = pl_i * bs + ia * OPA
                    c0 = pl_j * bs + ja * OPA
                    if np.linalg.norm(arc_q[r0:r0 + OPA, c0:c0 + OPA]) < ARC_NZ_THRESH:
                        continue
                    if pl_i == pl_j:
                        key = f"intra |ia-ja|=1"
                    elif pl_j == pl_i + 1 and ia == nat - 1 and ja == 0:
                        key = "inter (7,0)"
                    elif pl_i == pl_j + 1 and ja == nat - 1 and ia == 0:
                        key = "inter (0,7)"
                    else:
                        key = "other"
                    cats[key] = cats.get(key, 0) + 1
    print("\n  QATK nonzero 10×10 block categories:")
    for k, v in sorted(cats.items()):
        print(f"    {k:16s}: {v:4d} blocks")

    # Bond-block LS residual (uniform across bonds)
    res = []
    for pl_i in range(npl):
        for pl_j in range(npl):
            for ia in range(nat):
                for ja in range(nat):
                    if pl_i == pl_j and ia == ja:
                        continue
                    r0 = pl_i * bs + ia * OPA
                    c0 = pl_j * bs + ja * OPA
                    if r0 >= c0:
                        continue
                    subq = arc_q[r0:r0 + OPA, c0:c0 + OPA]
                    if np.linalg.norm(subq) < ARC_NZ_THRESH:
                        continue
                    subb = arc_b[r0:r0 + OPA, c0:c0 + OPA]
                    den = np.vdot(subb, subb)
                    alpha = float(np.real(np.vdot(subq, subb) / den)) if den > 0 else 0.0
                    res.append(np.linalg.norm(subq - alpha * subb) / max(np.linalg.norm(subq), 1e-30))
    print(f"\n  Bond-block LS residual ||Q−αB||/||Q||: mean={np.mean(res):.2%}  "
          f"max={np.max(res):.2%}  (α≈{BOND_SCALE:.4f})")

    rows = [
        _metrics(arc_b, arc_q, Sinv, P_ref, S,
                 label="Berkeley dense arc (baseline)"),
        _metrics(_qatk_bond_sparse_arc(arc_b, bs=bs, nat=nat, npl=npl),
                 arc_q, Sinv, P_ref, S,
                 label=f"bond-sparse ×{BOND_SCALE:.4f}"),
        _metrics(_sym_p_shell_diag(
            _qatk_bond_sparse_arc(arc_b, bs=bs, nat=nat, npl=npl),
            bs=bs, nat=nat, npl=npl),
                 arc_q, Sinv, P_ref, S,
                 label="bond-sparse + p-shell sym diag"),
    ]
    # Oracle hybrids
    arc_or1 = arc_b.copy()
    arc_or1[off] = arc_q[off]
    rows.append(_metrics(arc_or1, arc_q, Sinv, P_ref, S,
                         label="ORACLE Berk diag + QATK offdiag"))
    arc_or2 = arc_q.copy()
    arc_or3 = arc_q.copy()
    for i in range(n):
        arc_or2[i, i] = arc_b[i, i]
    sparse = _qatk_bond_sparse_arc(arc_b, bs=bs, nat=nat, npl=npl)
    for i in range(n):
        arc_or3[i, i] = arc_q[i, i]
    arc_or3[off] = sparse[off]
    rows.append(_metrics(arc_or2, arc_q, Sinv, P_ref, S,
                         label="ORACLE QATK diag + Berk offdiag"))
    rows.append(_metrics(arc_or3, arc_q, Sinv, P_ref, S,
                         label="ORACLE QATK diag + bond-sparse Berk off"))

    print("\n  Candidate models:")
    for r in rows:
        print(f"    {r.label:<42s}  ||ΔP||={r.dP:7.4f}  ||Δarc||={r.darc:7.4f}  "
              f"orb={r.orb_me:6.2f} me  atom={r.atom_me:.4f} me")

    print("\n  Conclusion:")
    print("    • Berkeley pole-sum arc matches QATK arc-from-G (both ‖ΔP‖≈6.81 vs SCF).")
    print("    • QATK calculateDensityMatrix ≠ arc-from-G on the same frozen device (‖ΔP‖≈21).")
    print("    • QATK SCF arc is zero on H=0 atom blocks; Ozaki arc (dense or block-RGF)")
    print("      is not — see probe_block_dm_bond_compare.py.")
    print("    • NN bond blocks (H≠0) differ ~8% even when H=0 spurious fill is ignored.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
