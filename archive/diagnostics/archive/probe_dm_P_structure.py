#!/usr/bin/env python3
"""Per-k density-matrix structure: Berkeley vs QATK (intrinsic / doped).

Splits ``dP = P_Berk − P_QATK`` into:

  * on-site diagonal (Mulliken-visible)
  * within-atom off-diagonal (10×10 block, not diag)
  * between-atom blocks (bond / hopping sectors)

Also reports arc term ``(P − S⁻¹)`` and charge metrics ``Tr(P·S)``.

Default k sample: corners vs interior families (0, 5, 9, 15).

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_dm_P_structure.py

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_dm_P_structure.py \\
        --data-dir data/TB_pn_junction_2e19_ozakiM64 --rebuild
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

from energy_integration import OzakiContour
from negf_functions import KT
from tests.diagnostics.probe_dm_block_structure import build_DM_one_k
from tests.diagnostics.probe_dm_orbital_compare import _load_h_dm_kstack_eV

ROOT = tests._paths.ROOT
DEFAULT_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_qatk"
CACHE = ROOT / "tests" / "diagnostics" / "cache"
OPA = 10
K_SAMPLE = (0, 5, 9, 15)
ORB_P = slice(1, 4)


def _split_dP(dP: np.ndarray, n_atoms: int, opa: int) -> dict[str, float]:
    n_orb = dP.shape[0]
    diag = np.diag(dP)
    diag_norm = float(np.linalg.norm(diag))
    within = 0.0
    between = 0.0
    for a in range(n_atoms):
        s, e = a * opa, (a + 1) * opa
        blk = dP[s:e, s:e]
        within += float(np.linalg.norm(blk - np.diag(np.diag(blk))) ** 2)
    within = float(np.sqrt(within))
    for a in range(n_atoms):
        for b in range(a + 1, n_atoms):
            sa, ea = a * opa, (a + 1) * opa
            sb, eb = b * opa, (b + 1) * opa
            between += float(np.linalg.norm(dP[sa:ea, sb:eb]) ** 2)
    between = float(np.sqrt(between))
    full = float(np.linalg.norm(dP))
    mask = np.ones((n_orb, n_orb), bool)
    np.fill_diagonal(mask, False)
    offdiag = float(np.linalg.norm(dP[mask]))
    return {
        "full": full,
        "diag": diag_norm,
        "offdiag": offdiag,
        "within_atom_offdiag": within,
        "between_atom": between,
    }


def _charge_metrics(P: np.ndarray, S: np.ndarray, n_atoms: int, opa: int) -> dict:
    m_orb = np.real(np.diag(P @ S))
    m_atom = m_orb.reshape(n_atoms, opa).sum(axis=1)
    return {
        "tr_PS": float(np.real(np.trace(P @ S))),
        "m_atom_sum": float(m_atom.sum()),
        "m_orb": m_orb,
        "m_atom": m_atom,
    }


def _analyze_k(
    ik: int,
    Pb: np.ndarray,
    Pq: np.ndarray,
    S: np.ndarray,
    n_atoms: int,
    opa: int,
    kpt: np.ndarray,
) -> dict:
    dP = Pb - Pq
    Sinv = np.linalg.solve(S, np.eye(S.shape[0], dtype=np.complex128))
    dArc = (Pb - Sinv) - (Pq - Sinv)
    cb = _charge_metrics(Pb, S, n_atoms, opa)
    cq = _charge_metrics(Pq, S, n_atoms, opa)
    sp = _split_dP(dP, n_atoms, opa)
    sa = _split_dP(dArc, n_atoms, opa)
    d_orb = (cb["m_orb"] - cq["m_orb"]) * 1e3
    d_atom = (cb["m_atom"] - cq["m_atom"]) * 1e3
    # mean on-atom 10×10 block of arc diff (real part diag p-shell)
    mean_blk = np.zeros((opa, opa))
    for a in range(n_atoms):
        s, e = a * opa, (a + 1) * opa
        mean_blk += dArc[s:e, s:e].real / n_atoms
    p_me = np.diag(mean_blk)[ORB_P] * 1e3
    return {
        "ik": ik,
        "kpt": kpt.tolist(),
        "tr_diff_me": abs(cb["tr_PS"] - cq["tr_PS"]) * 1e3,
        "atom_max_me": float(np.max(np.abs(d_atom))),
        "orb_max_me": float(np.max(np.abs(d_orb))),
        "p_shell_me": p_me,
        "P_split": sp,
        "arc_split": sa,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument(
        "--rebuild", action="store_true",
        help="Recompute DM_B (slow); default uses cache if present",
    )
    ap.add_argument("--k", type=int, nargs="*", default=None,
                    help="k indices (default: 0 5 9 15)")
    args = ap.parse_args()

    data_dir = args.data_dir.resolve()
    tag = data_dir.name
    meta = json.loads((data_dir / "metadata.json").read_text())
    Ef = float(meta.get("fermi_level_eV", 0.5786711605941421))
    phi = np.load(data_dir / "phi_qatk_atom_V.npy")
    Vbi = float(phi[-8:].mean() - phi[:8].mean())

    H_k = _load_h_dm_kstack_eV(data_dir, meta)
    S_k = np.load(data_dir / "S_device_kstack_DM.npy")
    P_q = np.load(data_dir / "density_matrix_kstack.npy")
    qsigL = np.load(data_dir / "qatk_sigma_L.npy")
    qsigR = np.load(data_dir / "qatk_sigma_R.npy")
    kpts = np.load(data_dir / "kpoints_xy.npy")
    n_k, n_orb, _ = H_k.shape
    n_atoms = n_orb // OPA
    n_lead = int(qsigL.shape[2])
    diag_idx = np.arange(n_orb)

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=int(meta.get("ozaki_poles", 64)))
    cE, cw = oc.points_and_weights()

    cache_path = CACHE / f"DM_B_{tag}.npy"
    if args.rebuild or not cache_path.is_file():
        print(f"  Building DM_B at all {n_k} k-points (dense)...")
        DM_B = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)
        for ik in range(n_k):
            H = np.asarray(H_k[ik], dtype=np.complex128).copy()
            H[diag_idx, diag_idx] += 0.5 * Vbi
            DM_B[ik], _ = build_DM_one_k(
                H, S_k[ik], qsigL[ik], qsigR[ik], cE, cw, n_lead=n_lead)
            if (ik + 1) % 4 == 0 or ik == 0:
                print(f"    k {ik + 1}/{n_k} done")
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, DM_B)
        print(f"  saved -> {cache_path}")
    else:
        DM_B = np.load(cache_path)
        print(f"  loaded DM_B <- {cache_path}")

    k_list = list(args.k if args.k is not None else K_SAMPLE)

    print("=" * 76)
    print(f"Per-k P structure  ({tag})")
    print(f"  Vbi = {Vbi:+.6f} V   Ef = {Ef:+.6f} eV   Ozaki M = {oc.n_poles}")
    print("=" * 76)

    rows = []
    for ik in k_list:
        rows.append(_analyze_k(
            ik, DM_B[ik], P_q[ik], S_k[ik], n_atoms, OPA, kpts[ik]))

    hdr = (f"  {'k':>3s}  {'TrΔ':>7s}  {'atom':>7s}  {'orb':>7s}  "
           f"{'||dP||':>7s}  {'diag':>6s}  {'bond':>6s}  "
           f"{'px':>7s}  {'py':>7s}  {'pz':>7s}")
    print("\n  Mulliken + full P split (me / Frobenius):")
    print(hdr)
    for r in rows:
        sp = r["P_split"]
        p = r["p_shell_me"]
        print(
            f"  {r['ik']:3d}  {r['tr_diff_me']:7.4f}  {r['atom_max_me']:7.4f}  "
            f"{r['orb_max_me']:7.2f}  {sp['full']:7.3f}  {sp['diag']:6.3f}  "
            f"{sp['between_atom']:6.3f}  {p[0]:+7.2f}  {p[1]:+7.2f}  {p[2]:+7.2f}")

    print("\n  Arc term (P − S⁻¹) split:")
    print(f"  {'k':>3s}  {'||dArc||':>8s}  {'diag':>6s}  {'within':>6s}  {'bond':>6s}")
    for r in rows:
        sa = r["arc_split"]
        print(
            f"  {r['ik']:3d}  {sa['full']:8.3f}  {sa['diag']:6.3f}  "
            f"{sa['within_atom_offdiag']:6.3f}  {sa['between_atom']:6.3f}")

    print("\n  k-point coordinates:")
    for r in rows:
        print(f"    k={r['ik']:2d}  {r['kpt']}")

    # All-k summary
    atom_all = []
    orb_all = []
    for ik in range(n_k):
        r = _analyze_k(
            ik, DM_B[ik], P_q[ik], S_k[ik], n_atoms, OPA, kpts[ik])
        atom_all.append(r["atom_max_me"])
        orb_all.append(r["orb_max_me"])
    print("\n  All 16 k:")
    print(f"    atom max: min={min(atom_all):.4f}  max={max(atom_all):.4f} me")
    print(f"    orb  max: min={min(orb_all):.2f}  max={max(orb_all):.2f} me")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
