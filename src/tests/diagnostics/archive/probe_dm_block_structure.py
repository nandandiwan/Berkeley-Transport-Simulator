"""Definitive Berkeley vs QATK DM elementwise comparison.

Builds Berkeley's full DM at a matched-Ozaki setup and saves DM_B to disk.
Then compares against QATK's saved DM and prints the structure of the on-atom
10x10 diagonal block of (DM_B - DM_QATK) for several representative atoms.

Goal: find what kind of rotation/permutation/normalisation maps Berkeley's
on-atom DM block to QATK's.

Run (intrinsic, zero doping)::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_dm_block_structure.py \\
        --data-dir tests/diagnostics/intrinsic_qatk

Run (doped Ozaki M=64 reference)::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_dm_block_structure.py \\
        --data-dir data/TB_pn_junction_2e19_ozakiM64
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
ROOT = tests._paths.ROOT
# path: tests._paths

from energy_integration import OzakiContour
from negf_functions import KT


DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
DEFAULT_OZAKI = ROOT / "data" / "TB_pn_junction_2e19_ozakiM64"
INTR_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_qatk"
CACHE = ROOT / "tests" / "diagnostics" / "cache"
OUT_DIR = ROOT / "tests" / "diagnostics" / "plots"
HART = 27.211386245988
CACHE.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

ORB_LABELS = ['s', 'px', 'py', 'pz',
              'dxy', 'dyz', 'dxz', 'dx2y2', 'dz2', 's*']
P_IDX = (1, 2, 3)  # px, py, pz within 10-orbital atom block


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


def _p_rotation_matrix(kind: str) -> np.ndarray:
    """3x3 rotation / permutation on (px, py, pz) subspace."""
    if kind == "identity":
        return np.eye(3)
    if kind == "swap_xz":
        R = np.zeros((3, 3))
        R[0, 2] = 1.0
        R[1, 1] = 1.0
        R[2, 0] = 1.0
        return R
    if kind == "swap_xy":
        R = np.zeros((3, 3))
        R[0, 1] = 1.0
        R[1, 0] = 1.0
        R[2, 2] = 1.0
        return R
    if kind == "rot_z_90":
        c, s = 0.0, 1.0
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    if kind == "rot_z_180":
        return np.diag([-1.0, -1.0, 1.0])
    raise ValueError(kind)


def _atom_block_rotation(opa: int, p_rot: np.ndarray) -> np.ndarray:
    """10x10 unitary-ish rotation acting only on px/py/pz."""
    U = np.eye(opa, dtype=np.complex128)
    for i, pi in enumerate(P_IDX):
        for j, pj in enumerate(P_IDX):
            U[pi, pj] = p_rot[i, j]
    return U


def _apply_atom_rotation(P: np.ndarray, U: np.ndarray, opa: int) -> np.ndarray:
    """Apply the same on-atom rotation to every atom block of P."""
    n_orb = P.shape[0]
    n_atoms = n_orb // opa
    out = np.zeros_like(P)
    for a in range(n_atoms):
        s, e = a * opa, (a + 1) * opa
        blk = P[s:e, s:e]
        out[s:e, s:e] = U @ blk @ U.conj().T
        # cross-atom blocks unchanged on diagonal analysis; skip off-block
    # preserve off-diagonal coupling between atoms
    for i in range(n_orb):
        for j in range(n_orb):
            if i // opa == j // opa:
                continue
            out[i, j] = P[i, j]
    return out


def _best_p_rotation_search(
    DM_B_avg: np.ndarray,
    DM_Q_avg: np.ndarray,
    *,
    opa: int,
) -> tuple[str, float, np.ndarray]:
    """Try px/py/pz rotations; return best label and post-rot ||ΔP|| on blocks."""
    kinds = ["identity", "swap_xz", "swap_xy", "rot_z_90", "rot_z_180"]
    best_kind = kinds[0]
    best_norm = float("inf")
    best_U = np.eye(opa, dtype=np.complex128)
    n_atoms = DM_B_avg.shape[0] // opa
    for kind in kinds:
        U = _atom_block_rotation(opa, _p_rotation_matrix(kind))
        DM_B_rot = _apply_atom_rotation(DM_B_avg, U, opa)
        diff = 0.0
        for a in range(n_atoms):
            s, e = a * opa, (a + 1) * opa
            diff += float(np.linalg.norm(DM_B_rot[s:e, s:e] - DM_Q_avg[s:e, s:e]) ** 2)
        frob = float(np.sqrt(diff))
        if frob < best_norm:
            best_norm = frob
            best_kind = kind
            best_U = U
    return best_kind, best_norm, best_U


def build_DM_one_k(H, S, SL_arc, SR_arc, cE, cw, n_lead=80, hermitise=True):
    """Build Berkeley's DM at one k-point via full dense inverse.

    Returns (DM_B, M_acc) where:
      DM_B is the spin-summed DM (i.e., 2 * D_per_spin) of shape (n_orb, n_orb).
      M_acc = sum_p w_p G(z_p) is the raw contour accumulator.
    """
    n_orb = H.shape[0]
    Iorb = np.eye(n_orb, dtype=np.complex128)

    M_acc = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for ie, (z, w) in enumerate(zip(cE, cw)):
        Sigma_full = np.zeros((n_orb, n_orb), dtype=np.complex128)
        Sigma_full[:n_lead, :n_lead] = SL_arc[ie]
        Sigma_full[-n_lead:, -n_lead:] = SR_arc[ie]
        M = z * S - H - Sigma_full
        G = np.linalg.solve(M, Iorb)
        M_acc += w * G

    if hermitise:
        DM_per_spin = (1.0 / (2.0 * np.pi * 1j)) * (M_acc.conj().T - M_acc)
    else:
        DM_per_spin = -(1.0 / np.pi) * np.imag(M_acc)
        DM_per_spin = DM_per_spin.astype(np.complex128)

    Sinv = np.linalg.solve(S, Iorb)
    DM_per_spin = DM_per_spin + 0.5 * Sinv

    return 2.0 * DM_per_spin, M_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-dir", type=Path, default=DEFAULT_OZAKI,
        help="Ozaki reference bundle (intrinsic_qatk or ozakiM64)",
    )
    ap.add_argument(
        "--tag", type=str, default=None,
        help="Output filename tag (default: data-dir name)",
    )
    args = ap.parse_args()
    data_dir = args.data_dir.resolve()
    tag = args.tag or data_dir.name.replace(" ", "_")
    meta_path = data_dir / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}

    print("=" * 80)
    print(f"Berkeley vs QATK DM elementwise comparison ({tag})")
    print("=" * 80)

    P_qatk = np.load(data_dir / "density_matrix_kstack.npy")
    S_dev = np.load(data_dir / "S_device_kstack_DM.npy")
    phi_qatk = np.load(data_dir / "phi_qatk_atom_V.npy")
    qsigL = np.load(data_dir / "qatk_sigma_L.npy")
    qsigR = np.load(data_dir / "qatk_sigma_R.npy")
    qE = np.load(data_dir / "qatk_sigma_contour_E.npy")
    kw = np.load(data_dir / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()

    n_qatk_atom = np.load(data_dir / "mulliken_qatk_per_atom.npy")
    n_qatk_orb_path = data_dir / "mulliken_qatk_per_orbital.npy"
    n_qatk_orb = (np.load(n_qatk_orb_path)
                  if n_qatk_orb_path.is_file() else None)

    if (data_dir / "H_device_kstack_DM.npy").is_file():
        H_dev = _load_h_kstack_eV(data_dir, meta)
        h_source = "H_device_kstack_DM"
    else:
        H_dev = np.load(DATA_DIR / "H_device_kstack.npy")
        h_source = "H_device_kstack (bare)"

    n_k = H_dev.shape[0]
    N_orb = H_dev.shape[1]
    n_atoms = N_orb // 10
    opa = 10
    n_lead = qsigL.shape[2]
    Ef = float(meta.get("fermi_level_eV", 0.5786711605941421))
    Vbi = float(phi_qatk[-8:].mean() - phi_qatk[:8].mean())
    print(f"  data_dir={data_dir}")
    print(f"  H source={h_source}")
    print(f"  n_k={n_k}, N_orb={N_orb}, n_atoms={n_atoms}, opa={opa}, "
          f"n_lead={n_lead}")
    print(f"  Ef={Ef:+.6f} eV   Vbi={Vbi:+.6f} V")

    use_h_dm = h_source.startswith("H_device_kstack_DM")
    phi_orb_qatk = np.repeat(phi_qatk, opa)
    phi_orb_cen = (phi_orb_qatk - 0.5 * Vbi).astype(np.complex128)

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=int(meta.get("ozaki_poles", 64)))
    cE_b, cw_b = oc.points_and_weights()
    cE_check = cE_b - 0.5 * Vbi
    diff_E = float(np.max(np.abs(cE_check - qE)))
    print(f"  Ozaki points: |cE - 0.5*Vbi - qE_cached| max = {diff_E:.4e}")
    if diff_E > 1e-9:
        raise SystemExit("Shifted Ozaki points DON'T match QATK Sigma cache E!")

    # Build Berkeley DM at every k, accumulate
    print("\n  Building Berkeley DM (full dense inverse, per k):")
    DM_B = np.zeros((n_k, N_orb, N_orb), dtype=np.complex128)
    Macc_all = np.zeros((n_k, N_orb, N_orb), dtype=np.complex128)
    Frob_per_k = np.zeros(n_k)
    diag_idx = np.arange(N_orb)
    for ik in range(n_k):
        H = np.asarray(H_dev[ik], dtype=np.complex128).copy()
        S = np.asarray(S_dev[ik], dtype=np.complex128)
        if use_h_dm:
            H[diag_idx, diag_idx] += 0.5 * Vbi
        else:
            H[diag_idx, diag_idx] -= phi_orb_cen
        DM_B[ik], Macc_all[ik] = build_DM_one_k(
            H, S, qsigL[ik], qsigR[ik], cE_b, cw_b,
            n_lead=n_lead, hermitise=True)
        DM_diff_ik = DM_B[ik] - P_qatk[ik]
        Frob_per_k[ik] = float(np.linalg.norm(DM_diff_ik))
        if (ik + 1) % 4 == 0 or ik == 0:
            DMQ_norm_ik = float(np.linalg.norm(P_qatk[ik]))
            DMB_norm_ik = float(np.linalg.norm(DM_B[ik]))
            print(f"    k {ik+1:2d}/{n_k}: ||DM_B||={DMB_norm_ik:.4e}, "
                  f"||DM_Q||={DMQ_norm_ik:.4e}, ||DM_B-DM_Q||={Frob_per_k[ik]:.4e} "
                  f"(rel = {Frob_per_k[ik]/DMQ_norm_ik:.3%})")

    # ---------------------------------------------------------------
    # Compare Mulliken extracted via 3 different formulas on M_acc:
    #   (i)   from D = (M^H - M)/(2 pi i) + 0.5 S^-1, n_o = (D S)_oo  (my probe; per-spin then *2)
    #   (ii)  from v1's formula: n_o = -Im( (M S + S M) / 2 )_oo / pi + 0.5  (per-spin then *2)
    #   (iii) from D' = -Im(M)/pi + 0.5 S^-1, n_o = (D' S)_oo  (alt convention)
    # ---------------------------------------------------------------
    n_orb_form_i  = np.zeros(N_orb)
    n_orb_form_ii = np.zeros(N_orb)
    n_orb_form_iii = np.zeros(N_orb)
    for ik in range(n_k):
        Sk = S_dev[ik]
        M = Macc_all[ik]
        Iorb = np.eye(N_orb, dtype=np.complex128)
        Sinvk = np.linalg.solve(Sk, Iorb)
        # (i)
        D_i = (M.conj().T - M) / (2.0 * np.pi * 1j) + 0.5 * Sinvk
        n_orb_form_i += float(kw[ik]) * 2.0 * np.real(np.diag(D_i @ Sk))
        # (ii) v1-style: -Im((MS + SM)/2)/pi + 0.5  (per spin), then *2
        MS = M @ Sk
        SM = Sk @ M
        MS_plus_SM_over_2 = 0.5 * (MS + SM)
        n_per_spin_ii = -np.imag(np.diag(MS_plus_SM_over_2)) / np.pi + 0.5
        n_orb_form_ii += float(kw[ik]) * 2.0 * n_per_spin_ii
        # (iii) D' = -Im(M)/pi (element-wise) + 0.5 S^-1 (real-valued non-Hermitian)
        D_iii = (-np.imag(M) / np.pi).astype(np.complex128) + 0.5 * Sinvk
        n_orb_form_iii += float(kw[ik]) * 2.0 * np.real(np.diag(D_iii @ Sk))
    n_atom_i = n_orb_form_i.reshape(n_atoms, opa).sum(axis=1)
    n_atom_ii = n_orb_form_ii.reshape(n_atoms, opa).sum(axis=1)
    n_atom_iii = n_orb_form_iii.reshape(n_atoms, opa).sum(axis=1)
    print(f"\n  Mulliken from 3 formulas applied to SAME M_acc:")
    print(f"  (i)   D=(M^H - M)/(2pi i) + 0.5 S^-1, full Mulliken:")
    print(f"          total = {n_atom_i.sum():.6f}, "
          f"err vs QATK saved = {(n_atom_i - n_qatk_atom).sum()*1e3:+.3f} me, "
          f"max|.| = {np.abs(n_atom_i - n_qatk_atom).max()*1e3:.3f} me")
    print(f"  (ii)  v1-style -Im((MS+SM)/2)/pi + 0.5 (per orb):")
    print(f"          total = {n_atom_ii.sum():.6f}, "
          f"err vs QATK saved = {(n_atom_ii - n_qatk_atom).sum()*1e3:+.3f} me, "
          f"max|.| = {np.abs(n_atom_ii - n_qatk_atom).max()*1e3:.3f} me")
    print(f"  (iii) D=-Im(M)/pi (elem) + 0.5 S^-1, full Mulliken:")
    print(f"          total = {n_atom_iii.sum():.6f}, "
          f"err vs QATK saved = {(n_atom_iii - n_qatk_atom).sum()*1e3:+.3f} me, "
          f"max|.| = {np.abs(n_atom_iii - n_qatk_atom).max()*1e3:.3f} me")

    np.save(CACHE / f"DM_B_{tag}.npy", DM_B)
    print(f"  Saved -> {CACHE / f'DM_B_{tag}.npy'}")

    # k-averaged DM_B and DM_Q
    DM_B_avg = np.average(DM_B, axis=0, weights=kw)
    DM_Q_avg = np.average(P_qatk, axis=0, weights=kw)
    S_avg = np.average(S_dev, axis=0, weights=kw)
    diff_avg = DM_B_avg - DM_Q_avg

    # Mulliken (sanity check both DMs reproduce known Mulliken)
    n_orb_B = np.zeros(N_orb)
    n_orb_Q = np.zeros(N_orb)
    for ik in range(n_k):
        Sk = S_dev[ik]
        n_orb_B += float(kw[ik]) * np.real(np.diag(DM_B[ik] @ Sk))
        n_orb_Q += float(kw[ik]) * np.real(np.diag(P_qatk[ik] @ Sk))

    # Compare to v1-style block-tridiagonal Mulliken extraction.  Only nearest-
    # PL coupling: for atom a in PL p, sum (G S)_oo over orbitals b in PL p-1,
    # p, p+1 only.  This emulates what `upper_arc_equilibrium_population_*`
    # does and we can use it to detect whether S has long-range PL coupling.
    PL = n_lead    # principal-layer block size = 80
    n_orb_B_btd = np.zeros(N_orb)
    n_orb_Q_btd = np.zeros(N_orb)
    n_PL = N_orb // PL
    for ik in range(n_k):
        DMb = DM_B[ik]; DMq = P_qatk[ik]; Sk = S_dev[ik]
        for iPL in range(n_PL):
            s = iPL * PL; e = s + PL
            cols = list(range(s, e))
            if iPL > 0:
                cols = list(range(s - PL, s)) + cols
            if iPL + 1 < n_PL:
                cols = cols + list(range(e, e + PL))
            colsa = np.array(cols)
            DMb_block = DMb[s:e, colsa]
            DMq_block = DMq[s:e, colsa]
            Sk_block = Sk[colsa, s:e]
            n_orb_B_btd[s:e] += float(kw[ik]) * np.real(
                np.diag(DMb_block @ Sk_block))
            n_orb_Q_btd[s:e] += float(kw[ik]) * np.real(
                np.diag(DMq_block @ Sk_block))
    print(f"\n  Compare full-Mulliken vs block-tridiag-Mulliken:")
    print(f"  on DM_QATK:  full sum = {n_orb_Q.sum():.4f},  "
          f"BTD sum = {n_orb_Q_btd.sum():.4f}, diff = "
          f"{(n_orb_Q - n_orb_Q_btd).sum()*1e3:+.4f} me")
    print(f"  on DM_B   :  full sum = {n_orb_B.sum():.4f},  "
          f"BTD sum = {n_orb_B_btd.sum():.4f}, diff = "
          f"{(n_orb_B - n_orb_B_btd).sum()*1e3:+.4f} me")
    print(f"  max per-orb diff (full vs BTD) on DM_B   : "
          f"{np.max(np.abs(n_orb_B - n_orb_B_btd))*1e3:.4f} me")
    print(f"  max per-orb diff (full vs BTD) on DM_QATK: "
          f"{np.max(np.abs(n_orb_Q - n_orb_Q_btd))*1e3:.4f} me")
    n_atom_B = n_orb_B.reshape(n_atoms, opa).sum(axis=1)
    n_atom_Q = n_orb_Q.reshape(n_atoms, opa).sum(axis=1)
    print(f"\n  Sanity Mulliken sums: n_B={n_atom_B.sum():.4f}, "
          f"n_Q={n_atom_Q.sum():.4f}, n_QATK_saved={n_qatk_atom.sum():.4f}")
    err_atom = (n_atom_B - n_atom_Q) * 1000
    print(f"  per-atom err vs DM_Q*S Mulliken: max|.|={np.abs(err_atom).max():.3f} me, "
          f"std={err_atom.std():.3f} me")
    err_atom_saved = (n_atom_B - n_qatk_atom) * 1000
    print(f"  per-atom err vs n_qatk_atom.npy: max|.|={np.abs(err_atom_saved).max():.3f} me, "
          f"std={err_atom_saved.std():.3f} me")

    # ============================================================
    # On-atom block structure: M_a = (DM_B - DM_Q)[a:a+10, a:a+10]
    # ============================================================
    print("\n" + "=" * 80)
    print("On-atom 10x10 block of (DM_B - DM_Q)  [k-averaged]:")
    print("=" * 80)

    M_a = np.zeros((n_atoms, opa, opa), dtype=np.complex128)
    for a in range(n_atoms):
        s = a * opa
        e = s + opa
        M_a[a] = diff_avg[s:e, s:e]

    M_mean = M_a.mean(axis=0)
    print(f"\n  ||M_mean|| (Frob)        = {np.linalg.norm(M_mean):.4e}")
    print(f"  max ||M_a - M_mean||     = "
          f"{max(np.linalg.norm(M_a[a] - M_mean) for a in range(n_atoms)):.4e}")
    print(f"  min ||M_a - M_mean||     = "
          f"{min(np.linalg.norm(M_a[a] - M_mean) for a in range(n_atoms)):.4e}")
    print(f"  ||M_mean|| / ||M_a||_max = ratio of mean to spread")

    # Display M_mean (10x10 average correction)
    print(f"\n  M_mean (real part, 10x10, e):")
    print(f"  rows/cols: {' '.join(f'{l:>9s}' for l in ORB_LABELS)}")
    Mr = np.real(M_mean)
    for i, lab in enumerate(ORB_LABELS):
        row_str = ' '.join(f"{Mr[i,j]:+9.4e}" for j in range(opa))
        print(f"  {lab:>5s} | {row_str}")

    print(f"\n  M_mean (imag part max): "
          f"{np.abs(np.imag(M_mean)).max():.4e}")
    print(f"  M_mean is Hermitian? "
          f"||M_mean - M_mean.H||={np.linalg.norm(M_mean - M_mean.conj().T):.4e}")

    # Diagonalise M_mean to find the rotation it represents
    Mr_sym = 0.5 * (Mr + Mr.T)
    eig, evec = np.linalg.eigh(Mr_sym)
    print(f"\n  M_mean (symmetrised) eigenvalues:")
    for i in range(opa):
        ev_str = ' '.join(f"{evec[j,i]:+6.3f}" for j in range(opa))
        print(f"    eig {i}: lambda={eig[i]:+.4e} | evec=[{ev_str}]")

    # p-orbital rotation hypothesis
    frob_blocks_before = float(np.sqrt(sum(
        float(np.linalg.norm(M_a[a]) ** 2) for a in range(n_atoms))))
    best_kind, frob_blocks_after, best_U = _best_p_rotation_search(
        DM_B_avg, DM_Q_avg, opa=opa)
    print(f"\n  p-orbital rotation search on on-atom blocks:")
    print(f"    before: RMS block Frobenius = {frob_blocks_before:.4e}")
    print(f"    best   = {best_kind!r} -> {frob_blocks_after:.4e}")
    print(f"    improvement factor = {frob_blocks_before / max(frob_blocks_after, 1e-30):.2f}x")

    # arc-term split: compare (P - S^-1) blocks
    Sinv_avg = np.linalg.solve(S_avg, np.eye(N_orb, dtype=np.complex128))
    arc_B = DM_B_avg - Sinv_avg
    arc_Q = DM_Q_avg - Sinv_avg
    arc_diff = arc_B - arc_Q
    print(f"\n  Arc term split (P - S^-1), k-averaged:")
    print(f"    ||arc_B - arc_Q||_F = {np.linalg.norm(arc_diff):.4e}")
    print(f"    ||full ΔP||_F      = {np.linalg.norm(diff_avg):.4e}")
    arc_M_mean = np.zeros((opa, opa))
    for a in range(n_atoms):
        s, e = a * opa, (a + 1) * opa
        arc_M_mean += arc_diff[s:e, s:e].real / n_atoms
    print(f"    arc on-atom mean block (me), p-subspace:")
    p_sl = slice(P_IDX[0], P_IDX[-1] + 1)
    print(np.real(arc_M_mean)[p_sl, p_sl] * 1e3)

    # Per-orbital diag of M_a vs atom (spatial)
    diag_M_a = np.array([np.real(np.diag(M_a[a])) for a in range(n_atoms)])

    # ============================================================
    # Plot
    # ============================================================
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f"DM block structure ({tag})", fontsize=12)

    ax = axes[0, 0]
    im = ax.imshow(np.real(M_mean) * 1e3, cmap='RdBu_r',
                   vmin=-15, vmax=15)
    ax.set_xticks(np.arange(opa))
    ax.set_yticks(np.arange(opa))
    ax.set_xticklabels(ORB_LABELS, rotation=45)
    ax.set_yticklabels(ORB_LABELS)
    ax.set_title("k-mean M_mean = avg_a (DM_B - DM_Q)[a,a] (me)\n"
                 "(per-atom diagonal block, real part)")
    fig.colorbar(im, ax=ax)

    ax = axes[0, 1]
    spread = np.array([float(np.linalg.norm(M_a[a] - M_mean))
                       for a in range(n_atoms)])
    z_atom = np.arange(n_atoms)
    ax.plot(z_atom, spread, 'C2.-', ms=3, lw=0.8,
            label='||M_a - M_mean||_F')
    ax.axhline(np.linalg.norm(M_mean), color='C3', ls='--',
               label=f'||M_mean|| = {np.linalg.norm(M_mean):.2e}')
    ax.set_xlabel("atom index")
    ax.set_ylabel("Frobenius norm")
    ax.set_title("Spatial spread of on-atom block correction")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for j, lab in enumerate(ORB_LABELS):
        ax.plot(z_atom, diag_M_a[:, j] * 1e3, '.-', ms=3, lw=0.7,
                label=lab)
    ax.set_xlabel("atom index")
    ax.set_ylabel("diag(M_a) (me)")
    ax.set_title("Per-orbital diagonal of M_a vs atom\n"
                 "(real part, k-averaged)")
    ax.legend(ncol=2, fontsize=8, loc='upper left')
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    err_orb = (n_orb_B - n_orb_Q).reshape(n_atoms, opa) * 1000
    bar_x = np.arange(opa)
    means = err_orb.mean(axis=0)
    stds = err_orb.std(axis=0)
    bar = ax.bar(bar_x, means, yerr=stds, color='C0', alpha=0.7,
                  capsize=3)
    ax.axhline(0, color='k', lw=0.3)
    ax.set_xticks(bar_x)
    ax.set_xticklabels(ORB_LABELS, rotation=45)
    ax.set_ylabel("Berkeley - QATK Mulliken (me/orb)")
    ax.set_title("Per-orbital Mulliken residual\n"
                 "(mean +/- std across atoms)")
    ax.grid(alpha=0.3, axis='y')
    for j in range(opa):
        ax.text(bar_x[j], means[j], f"{means[j]:+.1f}", ha='center',
                va='bottom' if means[j] > 0 else 'top', fontsize=7)

    fig.tight_layout()
    out_png = OUT_DIR / f"probe_dm_block_structure_{tag}.png"
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print(f"\nSaved plot -> {out_png}")

    out_npz = OUT_DIR / f"probe_dm_block_structure_{tag}.npz"
    np.savez(out_npz,
             M_a=M_a, M_mean=M_mean,
             diff_avg=diff_avg,
             err_atom_me=err_atom_saved,
             err_orb_me=err_orb,
             p_rotation_best=best_kind,
             frob_blocks_before=frob_blocks_before,
             frob_blocks_after=frob_blocks_after)
    print(f"Saved npz   -> {out_npz}")


if __name__ == "__main__":
    main()
