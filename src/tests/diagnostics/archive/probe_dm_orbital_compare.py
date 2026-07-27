#!/usr/bin/env python3
"""Orbital-resolved density-matrix comparison: Berkeley vs QATK.

Primary metric: per-orbital Mulliken from DM,

    m_orb = Re diag(P @ S)   (spin-summed P on Berkeley side)

Compare at fixed converged inputs (Ozaki M=64 reference):

  * ``P_qatk_scf``   — exported from converged SCF
  * ``P_qatk_frozen`` — optional second QATK solve (``qatk_frozen_dm_second_solve.py``)
  * ``P_berkeley``   — Berkeley Ozaki contour + cached QATK Sigma on ``H_DM``

Also reports integration / charge bookkeeping:

  * total Tr(P S) vs 416 e
  * p-side vs n-side extension Mulliken sums (doping imbalance)
  * intrinsic vs doped cases side-by-side when data present

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_dm_orbital_compare.py \\
        --n-workers 16

    # after QATK second solve:
    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_dm_orbital_compare.py \\
        --qatk-frozen-dir /tmp/qatk_frozen_dm_2e19_M64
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

from bias_parallel_workers import kweighted_equilibrium_observables_pool
from energy_integration import OzakiContour
from negf_functions import KT
from si_data import device_central_region_partitions, load_pn_junction_data

ROOT = tests._paths.ROOT
OZAKI_DIR = ROOT / "data" / "TB_pn_junction_2e19_ozakiM64"
INTR_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_qatk"
PN_META_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR = ROOT / "tests" / "diagnostics" / "plots"
HART = 27.211386245988
ORB_LABELS = ["s", "px", "py", "pz", "dxy", "dyz", "dzx", "dx2-y2", "dz2", "s*"]


def _load_h_dm_kstack_eV(data_dir: Path, meta: dict) -> np.ndarray:
    """Return ``H_device_kstack_DM`` in eV (handles Hartree vs eV exports)."""
    H = np.load(data_dir / "H_device_kstack_DM.npy")
    units = str(meta.get("hamiltonian_units", ""))
    if "Hartree" in units:
        return H.astype(np.complex128) * HART
    if units.startswith("eV"):
        return H.astype(np.complex128)
    # Legacy intrinsic export: already eV (diag ~20); Ozaki doped: Hartree (max|H|~1).
    if float(np.max(np.abs(H))) < 3.0:
        return H.astype(np.complex128) * HART
    return H.astype(np.complex128)


def _resolve_fermi_eV(meta: dict) -> float:
    if "fermi_level_eV" in meta:
        return float(meta["fermi_level_eV"])
    return 0.5786711605941421


def _kweighted_p_stack(P_k: np.ndarray, kw: np.ndarray) -> np.ndarray:
    P = np.zeros_like(P_k[0], dtype=np.complex128)
    for ik in range(P_k.shape[0]):
        P += float(kw[ik]) * P_k[ik]
    return P


def _mulliken_orb(P: np.ndarray, S: np.ndarray, opa: int) -> np.ndarray:
    """Per-orbital Mulliken, shape (n_atoms, opa)."""
    m = np.real(np.diag(P @ S))
    return m.reshape(-1, opa)


def _mulliken_atom(m_orb: np.ndarray) -> np.ndarray:
    return m_orb.sum(axis=1)


def _kweighted_s_inverse(S_k: np.ndarray, kw: np.ndarray) -> np.ndarray:
    S_w = np.zeros_like(S_k[0], dtype=np.complex128)
    for ik in range(S_k.shape[0]):
        S_w += float(kw[ik]) * S_k[ik]
    return np.linalg.solve(S_w, np.eye(S_w.shape[0], dtype=np.complex128))


def _berkeley_spin_summed_p(
    H_k, S_k, kw, shift, qsigL, qsigR, cE, cw, baseline, n_workers,
) -> np.ndarray:
    """Spin-summed equilibrium DM comparable to QATK ``calculateDensityMatrix``.

    Berkeley stores per-spin ``P_k = (M† - M)/(2πi)``.  The Ozaki closed-contour
  arc contributes ``(1/2) S^{-1}`` per spin, so the QATK-comparable object is

        P_total = 2 P_per_spin + S^{-1}
    """
    _, P_per_spin_kw = kweighted_equilibrium_observables_pool(
        H_k, S_k, kw, shift, qsigL, qsigR, cE, cw,
        baseline_per_orbital=baseline, n_workers=n_workers)
    Sinv = _kweighted_s_inverse(S_k, kw)
    return 2.0 * np.asarray(P_per_spin_kw, dtype=np.complex128) + Sinv


def _region_stats(
    m_orb: np.ndarray,
    parts,
    phi: np.ndarray | None = None,
) -> dict:
    m_atom = _mulliken_atom(m_orb)
    out = {}
    for name, idx in (
        ("L_ext", parts.left_extension_atoms),
        ("scatter", parts.scattering_atoms),
        ("R_ext", parts.right_extension_atoms),
    ):
        idx = np.asarray(idx)
        out[f"{name}_sum"] = float(m_atom[idx].sum())
        out[f"{name}_mean"] = float(m_atom[idx].mean())
        out[f"{name}_n_atoms"] = int(idx.size)
    if phi is not None:
        out["Vbi_V"] = float(phi[-8:].mean() - phi[:8].mean())
    out["total_e"] = float(m_atom.sum())
    return out


def _compare_case(
    label: str,
    data_dir: Path,
    parts,
    *,
    n_workers: int,
    qatk_frozen_dir: Path | None = None,
    use_h_dm: bool = True,
) -> dict:
    meta = json.loads((data_dir / "metadata.json").read_text())
    Ef = _resolve_fermi_eV(meta)
    opa = int(meta.get("orbs_per_atom", 10))
    phi = np.load(data_dir / "phi_qatk_atom_V.npy")
    Vbi = float(phi[-8:].mean() - phi[:8].mean())
    kw = np.load(data_dir / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()

    if use_h_dm and (data_dir / "H_device_kstack_DM.npy").is_file():
        H_k = _load_h_dm_kstack_eV(data_dir, meta)
        S_k = np.load(data_dir / "S_device_kstack_DM.npy")
        shift = -0.5 * Vbi * np.ones(H_k.shape[1], np.complex128)
        h_tag = "H_DM+0.5Vbi"
    elif (data_dir / "H_bare_kstack.npy").is_file():
        H_k = np.load(data_dir / "H_bare_kstack.npy")
        S_k = np.load(data_dir / "S_bare_kstack.npy")
        shift = np.zeros(H_k.shape[1], np.complex128)
        h_tag = "H_bare"
    else:
        raise FileNotFoundError(
            f"No H_device_kstack_DM.npy or H_bare_kstack.npy in {data_dir}")

    P_q_k = np.load(data_dir / "density_matrix_kstack.npy")
    qsigL = np.load(data_dir / "qatk_sigma_L.npy")
    qsigR = np.load(data_dir / "qatk_sigma_R.npy")

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=int(meta.get("ozaki_poles", 64)))
    cE, cw = oc.points_and_weights()

    P_q = _kweighted_p_stack(P_q_k, kw)
    S0 = S_k[0]
    m_q = _mulliken_orb(P_q, S0, opa)

    P_b = _berkeley_spin_summed_p(
        H_k, S_k, kw, shift, qsigL, qsigR, cE, cw,
        oc.baseline_per_orbital, n_workers)
    m_b = _mulliken_orb(P_b, S0, opa)

    d_orb = m_b - m_q
    dP = P_b - P_q

    result = {
        "label": label,
        "data_dir": str(data_dir),
        "h_tag": h_tag,
        "Vbi_V": Vbi,
        "Ef_eV": Ef,
        "m_qatk_orb": m_q,
        "m_berk_orb": m_b,
        "d_orb_me": d_orb * 1e3,
        "d_atom_me": _mulliken_atom(d_orb) * 1e3,
        "frob_P": float(np.linalg.norm(dP)),
        "frob_P_rel": float(np.linalg.norm(dP) / max(np.linalg.norm(P_q), 1e-30)),
        "max_orb_me": float(np.max(np.abs(d_orb)) * 1e3),
        "rms_orb_me": float(np.sqrt(np.mean(d_orb.ravel() ** 2)) * 1e3),
        "tr_PS_qatk": float(np.real(np.trace(P_q @ S0))),
        "tr_PS_berk": float(np.real(np.trace(P_b @ S0))),
        "stats_qatk": _region_stats(m_q, parts, phi),
        "stats_berk": _region_stats(m_b, parts, phi),
    }

    if qatk_frozen_dir is not None and (
            qatk_frozen_dir / "density_matrix_kstack.npy").is_file():
        P_f_k = np.load(qatk_frozen_dir / "density_matrix_kstack.npy")
        S_f = np.load(qatk_frozen_dir / "S_device_kstack_DM.npy")
        P_f = _kweighted_p_stack(P_f_k, kw)
        m_f = _mulliken_orb(P_f, S_f[0], opa)
        d_scf_frozen = P_f - P_q
        result["m_frozen_orb"] = m_f
        result["frob_P_scf_vs_frozen"] = float(np.linalg.norm(d_scf_frozen))
        result["max_orb_me_scf_vs_frozen"] = float(
            np.max(np.abs(m_f - m_q)) * 1e3)
        result["frob_P_berk_vs_frozen"] = float(np.linalg.norm(P_b - P_f))
        result["max_orb_me_berk_vs_frozen"] = float(
            np.max(np.abs(m_b - m_f)) * 1e3)

    z = np.load(
        data_dir / "central_coords_angstrom.npy"
        if (data_dir / "central_coords_angstrom.npy").is_file()
        else PN_META_DIR / "central_coords_angstrom.npy")
    result["z"] = z[:, 2]
    return result


def _print_case(r: dict) -> None:
    print(f"\n{'=' * 76}")
    print(f"  {r['label']}  ({r['h_tag']})  Vbi={r['Vbi_V']:+.4f} V")
    print(f"{'=' * 76}")
    print(f"  ||P_Berk - P_QATK||_F = {r['frob_P']:.4e}  (rel {r['frob_P_rel']:.4e})")
    print(f"  orbital Mulliken: max={r['max_orb_me']:.4f} me/orb  "
          f"rms={r['rms_orb_me']:.4f} me/orb")
    print(f"  per-atom Mulliken: max={np.max(np.abs(r['d_atom_me'])):.4f} me/atom")
    print(f"  Tr(P S) QATK={r['tr_PS_qatk']:.6f}  Berk={r['tr_PS_berk']:.6f}  "
          f"Δ={r['tr_PS_berk']-r['tr_PS_qatk']:+.4e} e")
    sq, sb = r["stats_qatk"], r["stats_berk"]
    print(f"  L-ext mean n: QATK={sq['L_ext_mean']:.6f}  Berk={sb['L_ext_mean']:.6f}  "
          f"Δ={(sb['L_ext_mean']-sq['L_ext_mean'])*1e3:+.3f} me")
    print(f"  R-ext mean n: QATK={sq['R_ext_mean']:.6f}  Berk={sb['R_ext_mean']:.6f}  "
          f"Δ={(sb['R_ext_mean']-sq['R_ext_mean'])*1e3:+.3f} me")
    if "frob_P_scf_vs_frozen" in r:
        print(f"  ||P_SCF - P_frozen||_F = {r['frob_P_scf_vs_frozen']:.4e}  "
              f"(max orb {r['max_orb_me_scf_vs_frozen']:.4f} me)")
        print(f"  ||P_Berk - P_frozen||_F = {r['frob_P_berk_vs_frozen']:.4e}  "
              f"(max orb {r['max_orb_me_berk_vs_frozen']:.4f} me)")


def _plot_case(r: dict, out_prefix: Path) -> None:
    z = r["z"]
    order = np.argsort(z)
    d_orb = r["d_orb_me"]
    n_atoms, opa = d_orb.shape

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0, 0]
    im = ax.imshow(
        d_orb[order].T, aspect="auto", cmap="RdBu_r",
        vmin=-np.percentile(np.abs(d_orb), 99),
        vmax=+np.percentile(np.abs(d_orb), 99))
    ax.set_yticks(range(opa))
    ax.set_yticklabels(ORB_LABELS, fontsize=8)
    ax.set_xlabel("atom index (z-sorted)")
    ax.set_title(f"{r['label']}: (P_Berk − P_QATK) Mulliken me/orb")
    plt.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[0, 1]
    ax.plot(z[order], r["d_atom_me"][order], "C1.-", ms=3)
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("z (Å)")
    ax.set_ylabel("Δn (me/atom)")
    ax.set_title("Atom sum over orbitals")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for j, lab in enumerate(ORB_LABELS):
        ax.plot(z[order], d_orb[order, j], lw=0.8, alpha=0.7, label=lab)
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("z (Å)")
    ax.set_ylabel("Δm (me/orb)")
    ax.set_title("Per-orbital error vs z")
    ax.legend(fontsize=6, ncol=2, loc="upper left")
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    phi_path = Path(r["data_dir"]) / "phi_qatk_atom_V.npy"
    if phi_path.is_file():
        phi = np.load(phi_path)
        ax2 = ax.twinx()
        ax.plot(z[order], r["d_atom_me"][order], "C1.-", ms=3, label="Δn atom")
        ax2.plot(z[order], phi[order], "C2--", ms=2, alpha=0.6, label="φ")
        ax.set_xlabel("z (Å)")
        ax.set_ylabel("Δn (me/atom)", color="C1")
        ax2.set_ylabel("φ (V)", color="C2")
        ax.set_title("Δn vs φ overlay")
    ax.grid(alpha=0.3)

    fig.suptitle(
        f"{r['label']}  max_orb={r['max_orb_me']:.2f} me  "
        f"||ΔP||={r['frob_P']:.2e}",
        fontsize=11)
    fig.tight_layout()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_prefix.with_suffix(".png"), dpi=140)
    plt.close(fig)

    np.savez(
        out_prefix.with_suffix(".npz"),
        **{k: v for k, v in r.items() if isinstance(v, np.ndarray)},
        label=r["label"],
        frob_P=r["frob_P"],
        max_orb_me=r["max_orb_me"],
        tr_PS_qatk=r["tr_PS_qatk"],
        tr_PS_berk=r["tr_PS_berk"],
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=OZAKI_DIR)
    ap.add_argument("--intrinsic-dir", type=Path, default=INTR_DIR)
    ap.add_argument("--qatk-frozen-dir", type=Path, default=None)
    ap.add_argument("--n-workers", type=int, default=16)
    ap.add_argument("--skip-intrinsic", action="store_true")
    args = ap.parse_args()

    parts = device_central_region_partitions(
        load_pn_junction_data(PN_META_DIR), method="electrode_length")

    print("=" * 76)
    print("Orbital-resolved DM comparison (Berkeley P vs QATK P)")
    print("=" * 76)

    cases = []
    if args.data_dir.is_dir():
        cases.append(_compare_case(
            "doped 2e19 Ozaki M64",
            args.data_dir, parts,
            n_workers=args.n_workers,
            qatk_frozen_dir=args.qatk_frozen_dir,
            use_h_dm=True,
        ))

    if (not args.skip_intrinsic
            and args.intrinsic_dir.is_dir()
            and (args.intrinsic_dir / "density_matrix_kstack.npy").is_file()):
        cases.append(_compare_case(
            "intrinsic conc=0 Ozaki M64",
            args.intrinsic_dir, parts,
            n_workers=args.n_workers,
            use_h_dm=True,
        ))

    for r in cases:
        _print_case(r)
        tag = r["label"].replace(" ", "_").replace("=", "")
        _plot_case(r, OUT_DIR / f"dm_orbital_{tag}")

    if len(cases) >= 2:
        d_doped = cases[0]["max_orb_me"]
        d_int = cases[1]["max_orb_me"]
        print(f"\n{'=' * 76}")
        print("  INTRINSIC vs DOPED (integration / BC hypothesis)")
        print(f"{'=' * 76}")
        print(f"  intrinsic max|Δm|_orb = {d_int:.4f} me/orb")
        print(f"  doped     max|Δm|_orb = {d_doped:.4f} me/orb")
        print(f"  intrinsic Tr(PS) mismatch = "
              f"{cases[1]['tr_PS_berk']-cases[1]['tr_PS_qatk']:+.4e} e")
        print(f"  doped     Tr(PS) mismatch = "
              f"{cases[0]['tr_PS_berk']-cases[0]['tr_PS_qatk']:+.4e} e")
        if d_int < 0.01 and d_doped > 0.1:
            print("\n  => intrinsic matches at orbital level; doped does not.")
            print("     Total electron count (Tr PS) still conserved on both sides.")
            print("     Error is redistribution (φ dipole), not missing states from")
            print("     integration bounds — otherwise intrinsic would also fail.")

    print(f"\n  plots -> {OUT_DIR}/dm_orbital_*.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
