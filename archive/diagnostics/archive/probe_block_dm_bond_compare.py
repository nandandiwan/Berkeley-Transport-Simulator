#!/usr/bin/env python3
"""Compare Berkeley DM builders vs QATK bond blocks (no ad-hoc masking).

Tests whether QATK ``P_scf_export`` matches:

  * dense Ozaki arc ``(M†−M)/(πi) + S⁻¹``  (current production)
  * overlap-masked arc (OpenMX PAO support)
  * OpenMX Ozaki pole sum + μ⁽⁰⁾ (Eq. 26)
  * equilibrium ``D^L + D^R`` from ``G Γ^s G†`` on the contour
  * block-tridiagonal ``M`` arc (RGF ``G`` blocks only)
  * arc rebuilt from exported QATK ``G(z_p)`` stack (isolates G vs assembly)

Reports errors on:

  * **bond** 10×10 blocks where ``H ≠ 0`` (intra-PL ``|ia−ja|=1``, inter-PL ``(7,0)``)
  * **non-bond** blocks where ``H = 0`` (intra-PL ``|ia−ja|≥2``)

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_block_dm_bond_compare.py --two-pl
    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_block_dm_bond_compare.py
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
    equilibrium_density_matrix_from_block_integral,
    equilibrium_density_matrix_from_green_stack,
    equilibrium_density_matrix_from_lead_split,
    equilibrium_density_matrix_from_openmx_ozaki_poles,
    equilibrium_density_matrix_from_overlap_masked_arc,
)
from negf_functions import KT

ROOT = tests._paths.ROOT
G_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_G_poles_k0"
MINI_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_2pl_k0"
EXTRAS_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_qatk_extras_k0"
OPA = 10
Ef = 0.5786711605941421
H_NZ = 1e-12


@dataclass
class BondRow:
    label: str
    bond_err: float
    hzero_err: float
    full_err: float
    orb_me: float


def _classify_atom_pairs(nat: int) -> dict[str, list[tuple[int, int]]]:
    bonds: list[tuple[int, int]] = []
    hzero: list[tuple[int, int]] = []
    for ia in range(nat):
        for ja in range(nat):
            if ia == ja:
                continue
            if abs(ia - ja) == 1:
                bonds.append((ia, ja))
            else:
                hzero.append((ia, ja))
    return {"bond_intra": bonds, "hzero_intra": hzero}


def _errors_vs_qatk(P: np.ndarray, P_ref: np.ndarray, H: np.ndarray, S: np.ndarray,
                    *, bs: int, npl: int, label: str) -> BondRow:
    nat = bs // OPA
    cats = _classify_atom_pairs(nat)
    bond_sq = hzero_sq = 0.0

    for pl in range(npl):
        for ia, ja in cats["bond_intra"]:
            r0 = pl * bs + ia * OPA
            c0 = pl * bs + ja * OPA
            if np.linalg.norm(H[r0:r0 + OPA, c0:c0 + OPA]) < H_NZ:
                continue
            d = P[r0:r0 + OPA, c0:c0 + OPA] - P_ref[r0:r0 + OPA, c0:c0 + OPA]
            bond_sq += float(np.linalg.norm(d) ** 2)

        for ia, ja in cats["hzero_intra"]:
            r0 = pl * bs + ia * OPA
            c0 = pl * bs + ja * OPA
            if np.linalg.norm(H[r0:r0 + OPA, c0:c0 + OPA]) > H_NZ:
                continue
            d = P[r0:r0 + OPA, c0:c0 + OPA] - P_ref[r0:r0 + OPA, c0:c0 + OPA]
            hzero_sq += float(np.linalg.norm(d) ** 2)

    for pl in range(npl - 1):
        r0 = pl * bs + (nat - 1) * OPA
        c0 = (pl + 1) * bs
        d = P[r0:r0 + OPA, c0:c0 + OPA] - P_ref[r0:r0 + OPA, c0:c0 + OPA]
        bond_sq += float(np.linalg.norm(d) ** 2)

    dP = P - P_ref
    orb = float(np.max(np.abs(np.real(np.diag(dP @ S))))) * 1e3
    return BondRow(
        label,
        float(np.sqrt(bond_sq)),
        float(np.sqrt(hzero_sq)),
        float(np.linalg.norm(dP)),
        orb,
    )


def _spurious_norm(P: np.ndarray, H: np.ndarray, *, bs: int, npl: int) -> float:
    """Frobenius norm of ``P`` offdiag blocks where ``H`` atom-block is zero."""
    nat = bs // OPA
    sq = 0.0
    for pl_i in range(npl):
        for pl_j in range(npl):
            for ia in range(nat):
                for ja in range(nat):
                    if pl_i == pl_j and ia == ja:
                        continue
                    r0 = pl_i * bs + ia * OPA
                    c0 = pl_j * bs + ja * OPA
                    if np.linalg.norm(H[r0:r0 + OPA, c0:c0 + OPA]) >= H_NZ:
                        continue
                    blk = P[r0:r0 + OPA, c0:c0 + OPA]
                    sq += float(np.linalg.norm(blk) ** 2)
    return float(np.sqrt(sq))


def _print_rows(title: str, rows: list[BondRow]) -> None:
    print(f"\n{'=' * 78}")
    print(title)
    print(f"{'=' * 78}")
    print(f"  {'model':<28s}  {'bond||d||':>9s}  {'H=0||d||':>9s}  "
          f"{'full||dP||':>9s}  {'orb me':>8s}")
    best = min(rows, key=lambda r: r.full_err)
    for r in rows:
        mark = " <<" if r.label == best.label else ""
        print(f"  {r.label:<28s}  {r.bond_err:9.4f}  {r.hzero_err:9.4f}  "
              f"{r.full_err:9.4f}  {r.orb_me:8.2f}{mark}")


def _green_pole(z, H, S, sL, sR, n_lead):
    n = H.shape[0]
    I = np.eye(n, dtype=np.complex128)
    Sig = np.zeros((n, n), dtype=np.complex128)
    Sig[:n_lead, :n_lead] = sL
    Sig[-n_lead:, -n_lead:] = sR
    return np.linalg.solve(z * S - H - Sig, I)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g-dir", type=Path, default=G_DIR)
    ap.add_argument("--mini-dir", type=Path, default=MINI_DIR)
    ap.add_argument("--extras-dir", type=Path, default=EXTRAS_DIR)
    ap.add_argument("--two-pl", action="store_true",
                    help="use 2-PL slice (160 orb) instead of full device")
    args = ap.parse_args()

    gdir = args.g_dir.resolve()
    mini = args.mini_dir.resolve()
    extras = args.extras_dir.resolve()

    if args.two_pl:
        H = np.load(mini / "H_2pl_k0.npy")
        S = np.load(mini / "S_2pl_k0.npy")
        P_ref = np.load(mini / "P_scf_export_2pl_k0.npy")
        sigL_full = np.load(gdir / "SigmaL_stack.npy")
        sigR_full = np.load(gdir / "SigmaR_stack.npy")
        n2 = H.shape[0]
        n_lead = n2 // 2
        sigL = sigL_full[:, :n_lead, :n_lead]
        sigR = sigR_full[:, :n_lead, :n_lead]
        scope = "2-PL (160 orb)"
        g_stack_path = gdir / "G_stack_2pl.npy"
    else:
        H = np.load(gdir / "H_k0.npy")
        S = np.load(gdir / "S_k0.npy")
        P_ref = np.load(mini / "P_scf_export_k0.npy")
        sigL = np.load(gdir / "SigmaL_stack.npy")
        sigR = np.load(gdir / "SigmaR_stack.npy")
        n_lead = int(json.loads((gdir / "metadata.json").read_text())["n_lead"])
        scope = "full device (1040 orb)"
        g_stack_path = None

    meta = json.loads((gdir / "metadata.json").read_text())
    bs = int(meta["n_lead"])
    npl = H.shape[0] // bs

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=sigL.shape[0])
    cE, cw = oc.points_and_weights()
    pole_ix = np.load(gdir / "pole_indices.npy")
    if pole_ix.size == cE.size:
        cw = cw[pole_ix]

    mu0_qatk = None
    mu0_R = 1e4
    if (extras / "mu0_matrix_k0.npy").is_file():
        mu0_qatk = np.load(extras / "mu0_matrix_k0.npy")
        if args.two_pl:
            mu0_qatk = mu0_qatk[:H.shape[0], :H.shape[0]]
    if (extras / "metadata.json").is_file():
        mu0_R = float(json.loads((extras / "metadata.json").read_text()).get(
            "mu0_R_eV", mu0_R))

    print("=" * 78)
    print("Block DM vs QATK bond-block compare")
    print("=" * 78)
    print(f"  scope={scope}  n_pl={npl}  bs={bs}  poles={cE.size}")

    Sinv = np.linalg.solve(S, np.eye(H.shape[0], dtype=np.complex128))
    arc_q = P_ref - Sinv
    print(f"\n  QATK arc spurious (H=0 blocks): ||arc||={_spurious_norm(arc_q, H, bs=bs, npl=npl):.4e}")

    common = dict(
        H=H, S=S, sigma_fn=None, contour_E=cE, contour_weights=cw,
        SL_arc_cache=sigL, SR_arc_cache=sigR)

    builders: dict[str, object] = {
        "dense_arc": lambda: (
            2.0 * equilibrium_density_matrix_from_arc(**common, representation="dense")
            + Sinv),
        "overlap_arc": lambda: equilibrium_density_matrix_from_overlap_masked_arc(
            **common, representation="dense"),
        "openmx_poles": lambda: equilibrium_density_matrix_from_openmx_ozaki_poles(
            **common, mu0_R_eV=mu0_R),
        "openmx_mu0_qatk": lambda: equilibrium_density_matrix_from_openmx_ozaki_poles(
            **common, mu0=mu0_qatk, mu0_R_eV=mu0_R)
            if mu0_qatk is not None else None,
        "lead_split_2pi": lambda: equilibrium_density_matrix_from_lead_split(
            **common, spectral_factor="2pi"),
        "lead_split_2pii": lambda: equilibrium_density_matrix_from_lead_split(
            **common, spectral_factor="2pii"),
        "blockM_arc": lambda: equilibrium_density_matrix_from_block_integral(
            **common, convention="arc_from_M"),
        "block_D_int": lambda: equilibrium_density_matrix_from_block_integral(
            **common, convention="G_integral"),
    }

    if g_stack_path is not None and g_stack_path.is_file():
        G_q = np.load(g_stack_path)
        builders["arc_from_qatk_G"] = lambda: equilibrium_density_matrix_from_green_stack(
            G_q, cw, S)
        G_b = np.array([
            _green_pole(complex(z), H, S, sigL[ip], sigR[ip], n_lead)
            for ip, z in enumerate(cE)
        ])
        builders["arc_from_berk_G"] = lambda: equilibrium_density_matrix_from_green_stack(
            G_b, cw, S)
        dG_max = float(np.max(np.linalg.norm(G_b - G_q, axis=(1, 2))))
        print(f"\n  G(z_p) Berkeley vs QATK export: max pole ||dG||_F = {dG_max:.3e}")

    built: dict[str, np.ndarray] = {}
    rows: list[BondRow] = []
    spurious: list[tuple[str, float]] = []
    for name, fn in builders.items():
        P = fn()
        if P is None:
            continue
        built[name] = P
        rows.append(_errors_vs_qatk(P, P_ref, H, S, bs=bs, npl=npl, label=name))
        spurious.append((name, _spurious_norm(P - Sinv, H, bs=bs, npl=npl)))

    _print_rows("vs QATK P_scf_export", rows)

    print(f"\n  Spurious arc on H=0 blocks (model intrinsic, no masking):")
    for name, val in spurious:
        print(f"    {name:<28s}  ||arc_H0||={val:.4f}")

    if "arc_from_qatk_G" in built and "dense_arc" in built:
        d_arc = built["arc_from_qatk_G"] - built["dense_arc"]
        d_vs_scf = built["arc_from_qatk_G"] - P_ref
        print(f"\n  G isolation (same arc formula, different G source):")
        print(f"    ||P(qatk G) − P(berk G)||     = {np.linalg.norm(d_arc):.4e}")
        print(f"    ||P(qatk G) − P_scf_export||  = {np.linalg.norm(d_vs_scf):.4f}")
        print(f"    ||P(dense_arc) − P_scf_export|| = {built['dense_arc'].shape and np.linalg.norm(built['dense_arc'] - P_ref):.4f}")

    # Example NN bond block (PL0, atoms 0–1)
    r0, c0 = 0, OPA
    print(f"\n  Example bond block (PL0 atoms 0,1):")
    print(f"    {'model':<28s}  {'||B||':>8s}  {'||Q||':>8s}  {'rel||d||':>8s}")
    Bq = arc_q[r0:r0 + OPA, c0:c0 + OPA]
    for name, P in built.items():
        arc = P - Sinv
        B = arc[r0:r0 + OPA, c0:c0 + OPA]
        rel = np.linalg.norm(B - Bq) / max(np.linalg.norm(Bq), 1e-30)
        print(f"    {name:<28s}  {np.linalg.norm(B):8.4f}  {np.linalg.norm(Bq):8.4f}  {rel:8.2%}")

    print(f"\n  Example H=0 block (PL0 atoms 0,2):")
    r0, c0 = 0, 2 * OPA
    print(f"    {'model':<28s}  {'||B||':>8s}  {'||Q||':>8s}")
    Bq = arc_q[r0:r0 + OPA, c0:c0 + OPA]
    for name, P in built.items():
        arc = P - Sinv
        B = arc[r0:r0 + OPA, c0:c0 + OPA]
        print(f"    {name:<28s}  {np.linalg.norm(B):8.4f}  {np.linalg.norm(Bq):8.4f}")

    print("\n  Reading:")
    print("    • G is NOT the gap: QATK G + arc formula ≈ Berkeley arc (‖ΔP‖ ~ 0).")
    print("    • QATK SCF P ≠ arc-from-G for either G source (same ‖ΔP‖).")
    print("    • overlap_arc needs sparse S: with S=I only diagonal survives → bonds die.")
    print("    • lead_split zeros most H=0 fill but does not match bonds or SCF P.")
    print("    • openmx_poles (Eq.13+μ⁽⁰⁾) uses different spin/S⁻¹ convention — not a match.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
