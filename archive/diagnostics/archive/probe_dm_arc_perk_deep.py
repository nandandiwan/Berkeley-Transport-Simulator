#!/usr/bin/env python3
"""Deep per-k arc block analysis and P-construction variant screen.

Extends ``probe_dm_arc_diagnosis.py``:

1. On-atom 10x10 ``arc_B - arc_Q`` blocks at k=0,5,9,15 vs k-weighted mean.
2. Pattern correlation across k (is px/py/pz split the same shape everywhere?).
3. Alternate arc DM formulas from the same ``G(z_p)`` stack vs QATK ``P(k)``.

Run::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_dm_arc_perk_deep.py \\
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

from energy_integration import OzakiContour, ozaki_poles_and_weights
from negf_functions import KT

ROOT = tests._paths.ROOT
DEFAULT_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_qatk"
CACHE = ROOT / "tests" / "diagnostics" / "cache"
OUT_DIR = ROOT / "tests" / "diagnostics" / "plots"
HART = 27.211386245988
ORB_LABELS = ["s", "px", "py", "pz", "dxy", "dyz", "dxz", "dx2-y2", "dz2", "s*"]
OPA = 10
P_IDX = slice(1, 4)
K_SAMPLE = (0, 5, 9, 15)
ATOM_SAMPLE = (0, 50, 80, 103)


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


def _heff(H: np.ndarray, *, Vbi: float) -> np.ndarray:
    H = np.asarray(H, dtype=np.complex128).copy()
    H[np.arange(H.shape[0]), np.arange(H.shape[0])] += 0.5 * Vbi
    return H


def _green_stack(
    H: np.ndarray,
    S: np.ndarray,
    qsigL_k: np.ndarray,
    qsigR_k: np.ndarray,
    cE: np.ndarray,
    cw: np.ndarray,
    *,
    n_lead: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (G_stack[nE,n,n], M_acc) with ``M_acc = sum_p w_p G_p``."""
    n_orb = H.shape[0]
    I = np.eye(n_orb, dtype=np.complex128)
    n_E = cE.size
    G_stack = np.zeros((n_E, n_orb, n_orb), dtype=np.complex128)
    M_acc = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for ie, (z, w) in enumerate(zip(cE, cw)):
        Sig = np.zeros((n_orb, n_orb), dtype=np.complex128)
        Sig[:n_lead, :n_lead] = qsigL_k[ie]
        Sig[-n_lead:, -n_lead:] = qsigR_k[ie]
        G = np.linalg.solve(z * S - H - Sig, I)
        G_stack[ie] = G
        M_acc += w * G
    return G_stack, M_acc


def _arc_variants(
    G_stack: np.ndarray,
    M_acc: np.ndarray,
    S: np.ndarray,
    cE: np.ndarray,
    *,
    kT: float,
) -> dict[str, np.ndarray]:
    """Spin-summed arc matrices (no ``S^{-1}``) from one k-point Green stack."""
    n_E = G_stack.shape[0]
    z_p, R_p = ozaki_poles_and_weights(n_E)

    # Standard Berkeley: P_spin = (M†-M)/(2πi), arc = 2*P_spin
    P_spin_std = (M_acc.conj().T - M_acc) / (2.0 * np.pi * 1j)
    arc_std = 2.0 * P_spin_std

    # Element Im(M)/pi  (formula iii style, per spin then x2)
    arc_im = 2.0 * (-np.imag(M_acc) / np.pi).astype(np.complex128)

    # Ozaki doc: D_arc_per_spin = (2/beta) sum R_p Re G = 2*kT sum R_p Re G
    acc_re = np.zeros_like(M_acc, dtype=np.float64)
    for ie in range(n_E):
        acc_re += float(R_p[ie]) * np.real(G_stack[ie])
    arc_re_elem = (2.0 * kT) * acc_re
    arc_re_elem = arc_re_elem.astype(np.complex128)

    # Hermitian symmetrise Re-G sum: kT * sum R_p (G + G†)
    acc_sym = np.zeros_like(M_acc, dtype=np.complex128)
    for ie in range(n_E):
        G = G_stack[ie]
        acc_sym += float(R_p[ie]) * (G + G.conj().T)
    arc_re_sym = (kT) * acc_sym  # spin-summed: factor 2 already in 2*kT*... wait
    arc_re_sym = (2.0 * kT) * 0.5 * acc_sym  # = kT * sum R_p (G+G†)

    # Symmetrised standard P
    arc_Psym = 0.5 * (arc_std + arc_std.conj().T)

    # Mulliken-consistent arc from -2*kT*sum R_p Re(GS) — build diagonal only
    # (full matrix proxy: use Re(G) same as arc_re_elem for off-diagonal test)

    return {
        "std_MdagM": arc_std,
        "im_M_over_pi": arc_im,
        "re_G_elem": arc_re_elem,
        "re_G_sym": arc_re_sym,
        "std_P_sym": arc_Psym,
    }


def _on_atom_mean_block(delta: np.ndarray, n_atoms: int, opa: int) -> np.ndarray:
    out = np.zeros((opa, opa), dtype=np.float64)
    for a in range(n_atoms):
        s, e = a * opa, (a + 1) * opa
        out += np.real(delta[s:e, s:e])
    return out / n_atoms


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    va = a.ravel().astype(np.float64)
    vb = b.ravel().astype(np.float64)
    if np.std(va) < 1e-30 or np.std(vb) < 1e-30:
        return float("nan")
    return float(np.corrcoef(va, vb)[0, 1])


def _mulliken_orb(P: np.ndarray, S: np.ndarray) -> np.ndarray:
    return np.real(np.diag(P @ S))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    args = ap.parse_args()
    data_dir = args.data_dir.resolve()
    tag = data_dir.name
    meta = json.loads((data_dir / "metadata.json").read_text())

    H_k = _load_h_kstack_eV(data_dir, meta)
    S_k = np.load(data_dir / "S_device_kstack_DM.npy")
    P_q = np.load(data_dir / "density_matrix_kstack.npy")
    qsigL = np.load(data_dir / "qatk_sigma_L.npy")
    qsigR = np.load(data_dir / "qatk_sigma_R.npy")
    kw = np.load(data_dir / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()
    kpts = np.load(data_dir / "kpoints_xy.npy")

    n_k, n_orb, _ = H_k.shape
    n_atoms = n_orb // OPA
    n_lead = int(qsigL.shape[2])
    phi = np.load(data_dir / "phi_qatk_atom_V.npy")
    Vbi = float(phi[-8:].mean() - phi[:8].mean())
    Ef = float(meta.get("fermi_level_eV", 0.5786711605941421))

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=int(meta.get("ozaki_poles", 64)))
    cE, cw = oc.points_and_weights()

    dm_cache = CACHE / f"DM_B_{tag}.npy"
    DM_B = np.load(dm_cache) if dm_cache.is_file() else None
    if DM_B is None:
        raise SystemExit(f"Missing {dm_cache}; run probe_dm_block_structure first")

    # ------------------------------------------------------------------
    # Per-k arc blocks
    # ------------------------------------------------------------------
    print("=" * 76)
    print(f"Per-k arc block analysis ({tag})")
    print("=" * 76)

    arc_diff_k = {}
    M_mean_k = {}
    frob_k = {}
    for ik in range(n_k):
        Sinv = np.linalg.solve(S_k[ik], np.eye(n_orb, dtype=np.complex128))
        d = (DM_B[ik] - Sinv) - (P_q[ik] - Sinv)
        arc_diff_k[ik] = d
        M_mean_k[ik] = _on_atom_mean_block(d, n_atoms, OPA)
        frob_k[ik] = float(np.linalg.norm(d))

    # k-weighted mean block
    d_kw = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for ik in range(n_k):
        d_kw += float(kw[ik]) * arc_diff_k[ik]
    M_kw = _on_atom_mean_block(d_kw, n_atoms, OPA)

    print("\n  On-atom mean arc block (me), p-subspace diagonal:")
    print(f"  {'k':>4s}  {'px':>8s}  {'py':>8s}  {'pz':>8s}  {'||d||_F':>10s}")
    for ik in list(K_SAMPLE) + ["kw"]:
        if ik == "kw":
            blk = M_kw
            fk = float(np.linalg.norm(d_kw))
            label = "kw"
        else:
            blk = M_mean_k[ik]
            fk = frob_k[ik]
            label = str(ik)
        d = np.diag(blk)[P_IDX] * 1e3
        print(f"  {label:>4s}  {d[0]:+8.3f}  {d[1]:+8.3f}  {d[2]:+8.3f}  {fk:10.4e}")

    print("\n  Pattern correlation of on-atom mean blocks (real part, 100 elems):")
    ref = M_mean_k[0]
    for ik in K_SAMPLE[1:]:
        c = _corr(ref, M_mean_k[ik])
        ratio = frob_k[ik] / frob_k[0]
        print(f"    corr(k0, k{ik}) = {c:.6f}   ||d_k||/||d_k0|| = {ratio:.4f}")
    print(f"    corr(k0, k-weighted mean) = {_corr(ref, M_kw):.6f}")

    # Scale-adjusted: if pattern identical, d_k ≈ scale * d_0
    for ik in (5, 9):
        alpha = float(np.vdot(ref.ravel(), M_mean_k[ik].ravel())
                      / np.vdot(ref.ravel(), ref.ravel()))
        resid = M_mean_k[ik] - alpha * ref
        print(f"    k{ik} best-fit scale vs k0: alpha={alpha:.4f}  "
              f"||resid||/||d_k||={np.linalg.norm(resid)/frob_k[ik]*n_atoms**0.5:.4e}")

    # Atom spread at fixed k
    print(f"\n  Spatial spread at k=5: ||M_a - M_mean||_F")
    M5_mean = M_mean_k[5]
    spreads = []
    for a in ATOM_SAMPLE:
        s, e = a * OPA, (a + 1) * OPA
        Ma = arc_diff_k[5][s:e, s:e].real
        spreads.append(float(np.linalg.norm(Ma - M5_mean)))
        diag_p = np.diag(Ma)[P_IDX] * 1e3
        print(f"    atom {a:3d}: ||Ma-M_mean||={spreads[-1]:.4e}  "
              f"diag_p=[{diag_p[0]:+.2f},{diag_p[1]:+.2f},{diag_p[2]:+.2f}] me")

    # P construction variants: one pass over all k
    print("\n" + "=" * 76)
    print("Arc formula variant screen vs QATK P(k)  [dense G stack]")
    print("=" * 76)

    variant_names = (
        "std_MdagM", "im_M_over_pi", "re_G_elem", "re_G_sym", "std_P_sym")
    variant_kw_orb = {name: np.zeros(n_orb) for name in variant_names}
    row_buf = {name: [] for name in variant_names}

    for ik in range(n_k):
        H = _heff(H_k[ik], Vbi=Vbi)
        S = S_k[ik]
        G_stack, M_acc = _green_stack(
            H, S, qsigL[ik], qsigR[ik], cE, cw, n_lead=n_lead)
        Sinv = np.linalg.solve(S, np.eye(n_orb, dtype=np.complex128))
        arc_q = P_q[ik] - Sinv
        variants = _arc_variants(G_stack, M_acc, S, cE, kT=KT)
        w = float(kw[ik])
        for name in variant_names:
            arc = variants[name]
            variant_kw_orb[name] += w * _mulliken_orb(arc + Sinv, S)
            if ik in K_SAMPLE:
                row_buf[name].append(float(np.linalg.norm(arc - arc_q)))

    n_q_kw = np.zeros(n_orb)
    for ik in range(n_k):
        n_q_kw += float(kw[ik]) * _mulliken_orb(P_q[ik], S_k[ik])

    print(f"  {'variant':<16s}  " + "  ".join(f"k={ik:2d} ||d||" for ik in K_SAMPLE)
          + "  k-wt orb max")
    for name in variant_names:
        orb_max = float(np.max(np.abs(variant_kw_orb[name] - n_q_kw)) * 1e3)
        cols = "  ".join(f"{v:8.4e}" for v in row_buf[name])
        print(f"  {name:<16s}  {cols}  {orb_max:8.3f} me/orb")

    # Orbital p-shell pattern at k=5 for each variant
    ik = 5
    H = _heff(H_k[ik], Vbi=Vbi)
    S = S_k[ik]
    G_stack, M_acc = _green_stack(
        H, S, qsigL[ik], qsigR[ik], cE, cw, n_lead=n_lead)
    Sinv = np.linalg.solve(S, np.eye(n_orb, dtype=np.complex128))
    arc_q = P_q[ik] - Sinv
    variants = _arc_variants(G_stack, M_acc, S, cE, kT=KT)
    n_q = _mulliken_orb(P_q[ik], S)
    print(f"\n  k={ik} orbital mean |arc variant - QATK| (me) on p shell:")
    for name in variant_names:
        d_orb = (_mulliken_orb(variants[name] + Sinv, S) - n_q) * 1e3
        p_mean = d_orb.reshape(n_atoms, OPA)[:, 1:4].mean(axis=0)
        print(f"    {name:<16s}  px={p_mean[0]:+.2f}  py={p_mean[1]:+.2f}  "
              f"pz={p_mean[2]:+.2f}  max_orb={np.max(np.abs(d_orb)):.2f}")

    # H consistency: exported H(k) from DM stack vs Heff used
    print("\n" + "=" * 76)
    print("H(k) consistency check (exported H_DM vs Heff shift)")
    print("=" * 76)
    for ik in (0, 5):
        Hraw = H_k[ik]
        Heff = _heff(H_k[ik], Vbi=Vbi)
        print(f"  k={ik}: max|Heff-Hraw|_diag = "
              f"{np.max(np.abs(np.diag(Heff)-np.diag(Hraw))):.4e} eV  "
              f"(expect 0.5*Vbi={0.5*Vbi:.4e})")

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.suptitle(f"Per-k arc blocks ({tag})", fontsize=12)

    panels = list(K_SAMPLE) + ["kw"]
    for ax, panel in zip(axes.ravel(), panels):
        if panel == "kw":
            blk = M_kw * 1e3
            title = "k-weighted mean"
        else:
            blk = M_mean_k[panel] * 1e3
            kx, ky, _ = kpts[panel]
            title = f"k={panel} ({kx:+.2f},{ky:+.2f})"
        im = ax.imshow(blk, cmap="RdBu_r", vmin=-15, vmax=15)
        ax.set_xticks(range(OPA))
        ax.set_yticks(range(OPA))
        ax.set_xticklabels(ORB_LABELS, rotation=55, ha="right", fontsize=7)
        ax.set_yticklabels(ORB_LABELS, fontsize=7)
        ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
    fig.tight_layout()
    out_png = OUT_DIR / f"probe_dm_arc_perk_deep_{tag}.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)

    # Variant bar chart
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    names = list(variant_kw_orb.keys())
    x = np.arange(len(names))
    orb_errs = [float(np.max(np.abs(variant_kw_orb[n] - n_q_kw)) * 1e3) for n in names]
    atom_errs = [
        float(np.max(np.abs(
            (variant_kw_orb[n] - n_q_kw).reshape(n_atoms, OPA).sum(1)))) * 1e3
        for n in names]
    ax2.bar(x - 0.2, orb_errs, 0.4, label="max orb (me)", alpha=0.85)
    ax2.bar(x + 0.2, atom_errs, 0.4, label="max atom (me)", alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=25, ha="right")
    ax2.set_ylabel("error vs QATK")
    ax2.set_title("Arc formula variants (k-weighted Mulliken)")
    ax2.legend()
    ax2.grid(alpha=0.3, axis="y")
    fig2.tight_layout()
    out_png2 = OUT_DIR / f"probe_dm_arc_variants_{tag}.png"
    fig2.savefig(out_png2, dpi=140)
    plt.close(fig2)

    np.savez(
        OUT_DIR / f"probe_dm_arc_perk_deep_{tag}.npz",
        M_mean_k=np.stack([M_mean_k[k] for k in sorted(M_mean_k)]),
        M_kw=M_kw,
        k_sample=np.array(K_SAMPLE),
        frob_k=np.array([frob_k[k] for k in sorted(frob_k)]),
    )
    print(f"\n  plots -> {out_png}")
    print(f"         -> {out_png2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
