"""Hamiltonian / bandstructure + DM Mulliken audit at QATK converged phi.

Sections
--------
A. H extraction sanity (Hermiticity, lead-block match, optional cross-export diff)
B. Generalized eigenvalues E_n(k) from exported H(k), S(k)  [parallel over k]
C. DM Mulliken implementation  (needs ``density_matrix_kstack.npy``)
D. Neglected terms at converged phi  (spill-in, baseline, Gint vs DM, vs QATK P)

Usage (from ``device_sims/``)::

    python diagnostics/probe_h_bs_dm_mulliken_audit.py
    python diagnostics/probe_h_bs_dm_mulliken_audit.py --data-dir ../DFT_data/TB_pn_junction_2e19
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from dense_negf import mulliken_population_from_density_matrix
from energy_integration import OzakiContour
from negf_functions import KT
from negf_si import (
    _retarded_partial_inverse_blocks,
    assemble_block_tridiagonal,
    integrate_retarded_green_on_contour,
)
from parallel_pool import clamp_workers, default_n_workers
from si_data import device_central_region_partitions, load_pn_junction_data
from spill_in_density import negf_kstack_density_with_spill_in

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

DEFAULT_VBIAS = ROOT / "data" / "TB_pn_junction_2e19_Vbias_p0p0000V"
DEFAULT_EQ = ROOT / "data" / "TB_pn_junction_2e19"
OUT = ROOT / "tests" / "diagnostics"
PLOTS = OUT / "plots"
CACHE = OUT / "cache"

_EIG_STATE: dict = {}


def generalized_evals(H, S):
    from scipy.linalg import eigh
    return np.sort(eigh(H, S, eigvals_only=True).real)


def mulliken_orbital_from_P(P, S):
    return np.real(np.diag(P @ S))


def mulliken_lcr(P, S, parts, *, spill_in: bool) -> np.ndarray:
    """``Re diag(P S)`` with QATK L|C|R spill-in control."""
    P = np.asarray(P, dtype=np.complex128)
    S = np.asarray(S, dtype=np.complex128)
    n_orb = P.shape[0]
    if spill_in:
        return mulliken_orbital_from_P(P, S)
    n_out = np.zeros(n_orb, dtype=np.float64)
    for idx in (
        parts.left_extension_orb,
        parts.scattering_orb,
        parts.right_extension_orb,
    ):
        idx = np.asarray(idx, dtype=int)
        if idx.size:
            n_out[idx] = mulliken_orbital_from_P(P[np.ix_(idx, idx)], S[np.ix_(idx, idx)])
    return n_out


def build_ozaki_dm(H, S, qSL, qSR, cE, cw, n_lead):
    n_orb = H.shape[0]
    I = np.eye(n_orb, dtype=np.complex128)
    M = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for ie, (z, w) in enumerate(zip(cE, cw)):
        gd, gu, gl = _retarded_partial_inverse_blocks(
            z, H, S, qSL[ie], qSR[ie], eta=0.0)
        G = assemble_block_tridiagonal(gd, gu, gl, n_orb=n_orb, block_size=n_lead)
        M += w * G
    Sinv = np.linalg.solve(S, I)
    return (M.conj().T - M) / (2.0 * np.pi * 1j) + 0.5 * Sinv


def _init_eig_worker(Hk, Sk):
    _EIG_STATE.clear()
    _EIG_STATE["Hk"] = np.asarray(Hk, dtype=np.complex128)
    _EIG_STATE["Sk"] = np.asarray(Sk, dtype=np.complex128)


def _eig_worker(ik: int):
    ik = int(ik)
    return ik, generalized_evals(_EIG_STATE["Hk"][ik], _EIG_STATE["Sk"][ik])


def audit_h(data_dir, Hk, Sk, n_lead, ref_dir: Path | None):
    print("\n" + "=" * 72)
    print("A. HAMILTONIAN EXTRACTION")
    print("=" * 72)
    H0, S0 = Hk[0], Sk[0]
    herm_H = np.max(np.abs(H0 - H0.conj().T))
    herm_S = np.max(np.abs(S0 - S0.conj().T))
    print(f"  max|H - H†| @ Gamma     = {herm_H:.3e}")
    print(f"  max|S - S†| @ Gamma     = {herm_S:.3e}")
    print(f"  max|S - I| @ Gamma      = {np.max(np.abs(S0 - np.eye(S0.shape[0]))):.3e}")

    H_left = np.load(data_dir / "H_left_kstack.npy")[0]
    H_dev_L = H0[:n_lead, :n_lead]
    n_ll = min(n_lead, H_left.shape[0])
    rel = np.linalg.norm(H_dev_L[:n_ll, :n_ll] - H_left[:n_ll, :n_ll])
    rel /= np.linalg.norm(H_left[:n_ll, :n_ll]) + 1e-30
    print(f"  ||H_dev L-PL - H_left||/||H_left|| = {rel:.3e}")

    H_gamma_file = data_dir / "H_device.npy"
    if H_gamma_file.is_file():
        Hf = np.load(H_gamma_file)
        d = np.max(np.abs(Hf - H0))
        print(f"  max|H_device.npy - H_kstack[0]| = {d:.3e}")

    if ref_dir is not None and (ref_dir / "H_device_kstack.npy").is_file():
        H_ref = np.load(ref_dir / "H_device_kstack.npy")
        S_ref = np.load(ref_dir / "S_device_kstack.npy")
        nk = min(Hk.shape[0], H_ref.shape[0])
        dH = np.max(np.abs(Hk[:nk] - H_ref[:nk]))
        dS = np.max(np.abs(Sk[:nk] - S_ref[:nk]))
        print(f"  vs ref {ref_dir.name}: max|ΔH|={dH:.3e}  max|ΔS|={dS:.3e}")
        ddiag = np.max(np.abs(np.diag(Hk[0]) - np.diag(H_ref[0])))
        print(f"    max|Δ diag H| @ Gamma = {ddiag:.3e}")


def audit_bandstructure(Hk, Sk, kpts, Ef, n_workers):
    print("\n" + "=" * 72)
    print("B. BANDSTRUCTURE  E_n(k) = eig(H(k), S(k))")
    print("=" * 72)
    n_k, n_orb = Hk.shape[:2]
    nw = clamp_workers(n_workers, n_k)
    t0 = time.time()
    evals_k = np.zeros((n_k, n_orb), dtype=np.float64)

    if nw <= 1:
        _init_eig_worker(Hk, Sk)
        for ik in range(n_k):
            _, ev = _eig_worker(ik)
            evals_k[ik] = ev
    else:
        with ProcessPoolExecutor(
            max_workers=nw, initializer=_init_eig_worker, initargs=(Hk, Sk),
        ) as pool:
            for ik, ev in pool.map(_eig_worker, range(n_k), chunksize=1):
                evals_k[ik] = ev

    print(f"  computed {n_k} k-points × {n_orb} bands in {time.time()-t0:.1f}s  "
          f"(workers={nw})")

    ev_g = evals_k[0]
    below = ev_g[ev_g <= Ef]
    above = ev_g[ev_g > Ef]
    vbm = float(below[-1]) if below.size else np.nan
    cbm = float(above[0]) if above.size else np.nan
    print(f"  @ Gamma:  VBM={vbm:+.4f} eV  CBM={cbm:+.4f} eV  gap={cbm-vbm:.4f} eV  "
          f"(Ef={Ef:+.4f})")
    print(f"  all k:    E_min={evals_k.min():+.4f}  E_max={evals_k.max():+.4f} eV")

    # Cross-check: eigh vs manual for Gamma
    from scipy.linalg import eigh
    w1 = np.sort(eigh(Hk[0], Sk[0], eigvals_only=True).real)
    w2 = generalized_evals(Hk[0], Sk[0])
    print(f"  eigh cross-check max|ΔE| = {np.max(np.abs(w1 - w2)):.3e} eV")
    return evals_k


def audit_dm_mulliken_formula(eq_dir, parts, opa):
    print("\n" + "=" * 72)
    print("C. DM MULLIKEN FORMULA  (QATK exported P)")
    print("=" * 72)
    P_path = eq_dir / "density_matrix_kstack.npy"
    if not P_path.is_file():
        print(f"  SKIP: no {P_path.name} under {eq_dir.name}")
        return None

    P = np.load(P_path)
    S = np.load(eq_dir / "S_device_kstack.npy")
    kw = np.load(eq_dir / "kweights_xy.npy").astype(float)
    n_qatk_atom = np.load(eq_dir / "mulliken_qatk_per_atom.npy")
    n_qatk_orb = np.load(eq_dir / "mulliken_qatk_per_orbital.npy")
    via_dm = eq_dir / "mulliken_qatk_via_DM_per_orbital.npy"
    n_via = np.load(via_dm) if via_dm.is_file() else None

    n_atoms = n_qatk_atom.size
    n_orb = P.shape[1]

    acc_manual = np.zeros(n_orb)
    acc_dense = np.zeros(n_orb)
    acc_lcr_full = np.zeros(n_orb)
    acc_lcr_nosp = np.zeros(n_orb)
    for ik in range(P.shape[0]):
        wf = float(kw[ik])
        acc_manual += wf * mulliken_orbital_from_P(P[ik], S[ik])
        acc_dense += wf * mulliken_population_from_density_matrix(P[ik], S[ik])
        acc_lcr_full += wf * mulliken_lcr(P[ik], S[ik], parts, spill_in=True)
        acc_lcr_nosp += wf * mulliken_lcr(P[ik], S[ik], parts, spill_in=False)

    def atom_sum(n_orb_acc):
        return n_orb_acc.reshape(n_atoms, opa).sum(axis=1)

    n_man = atom_sum(acc_manual)
    n_den = atom_sum(acc_dense)
    n_lcr = atom_sum(acc_lcr_full)
    n_ns = atom_sum(acc_lcr_nosp)

    print(f"  P stack {P.shape}, spin-summed Mulliken (no extra ×2)")
    print(f"  manual Re(diag(P@S)) vs dense_negf max orb diff = "
          f"{np.max(np.abs(acc_manual - acc_dense)):.3e}")
    if n_via is not None:
        d = np.max(np.abs(acc_manual.reshape(n_atoms, opa) - n_via))
        print(f"  vs mulliken_qatk_via_DM_per_orbital max = {d*1e3:.6f} me/orb")
    d_orb = np.max(np.abs(acc_manual.reshape(n_atoms, opa) - n_qatk_orb))
    print(f"  vs mulliken_qatk_per_orbital max       = {d_orb*1e3:.6f} me/orb")
    err = (n_man - n_qatk_atom) * 1e3
    print(f"  vs mulliken_qatk_per_atom: max={np.max(np.abs(err)):.6f} me  "
          f"sum={err.sum():+.6f} me")

    spill = (n_lcr - n_ns) * 1e3
    print(f"  spill-in on QATK P (full - intra-L|C|R): "
          f"Lext max={np.max(np.abs(spill[parts.left_extension_atoms])):.4f} me, "
          f"scatter max={np.max(np.abs(spill[parts.scattering_atoms])):.4f} me, "
          f"Rext max={np.max(np.abs(spill[parts.right_extension_atoms])):.4f} me")
    return P, S, kw


def audit_berkeley_vs_qatk(data_dir, eq_dir, parts, opa, n_lead, n_workers):
    print("\n" + "=" * 72)
    print("D. BERKELEY NEGF vs QATK @ converged phi  (neglected terms)")
    print("=" * 72)

    data = load_pn_junction_data(data_dir)
    Ef = float(data.fermi_level_eV)
    Hk = np.load(data_dir / "H_device_kstack.npy")
    Sk = np.load(data_dir / "S_device_kstack.npy")
    kw = np.load(data_dir / "kweights_xy.npy").astype(float)
    n_qatk = np.load(data_dir / "mulliken_qatk_per_atom.npy")
    qsigL = np.load(data_dir / "qatk_sigma_L.npy")
    qsigR = np.load(data_dir / "qatk_sigma_R.npy")
    n_atoms = Hk.shape[1] // opa

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    base = oc.baseline_per_orbital
    dphi = np.zeros(Hk.shape[1], dtype=np.complex128)

    sigma_fn = lambda *a, **k: (_ for _ in ()).throw(RuntimeError())

    # Gint spill-in path (production)
    n_orb_g = negf_kstack_density_with_spill_in(
        Hk, Sk, dphi, qsigL, qsigR, cE, cw, kw, parts,
        orbs_per_atom=opa, baseline_per_orbital=base, hermitise=True)
    n_gint = 2.0 * n_orb_g.reshape(n_atoms, opa).sum(axis=1)

    # DM path
    n_orb_d = np.zeros(Hk.shape[1])
    n_orb_dns = np.zeros(Hk.shape[1])
    for ik in range(Hk.shape[0]):
        D = build_ozaki_dm(Hk[ik], Sk[ik], qsigL[ik], qsigR[ik], cE, cw, n_lead)
        wf = float(kw[ik])
        n_orb_d += wf * mulliken_lcr(D, Sk[ik], parts, spill_in=True)
        n_orb_dns += wf * mulliken_lcr(D, Sk[ik], parts, spill_in=False)
    n_dm = 2.0 * n_orb_d.reshape(n_atoms, opa).sum(axis=1)
    n_dm_ns = 2.0 * n_orb_dns.reshape(n_atoms, opa).sum(axis=1)

    # baseline off
    n_orb_nob = negf_kstack_density_with_spill_in(
        Hk, Sk, dphi, qsigL, qsigR, cE, cw, kw, parts,
        orbs_per_atom=opa, baseline_per_orbital=0.0, hermitise=True)
    n_nob = 2.0 * n_orb_nob.reshape(n_atoms, opa).sum(axis=1)

    def rep(name, n):
        e = (n - n_qatk) * 1e3
        print(f"  {name:32s} max={np.max(np.abs(e)):6.3f} me  "
              f"L0={e[0]:+6.3f}  bulk={np.max(np.abs(e[parts.scattering_atoms])):6.3f}")

    rep("Gint + baseline 0.5", n_gint)
    rep("Ozaki DM + spill-in", n_dm)
    rep("Ozaki DM intra-L|C|R only", n_dm_ns)
    rep("Gint baseline=0", n_nob)
    print(f"  Gint vs DM (both spill-in)     max atom diff = "
          f"{np.max(np.abs(n_gint - n_dm))*1e3:.4f} me")

    P_path = eq_dir / "density_matrix_kstack.npy"
    if not P_path.is_file():
        print("  SKIP DM(P_QATK) comparison: no density_matrix_kstack")
        return
    P = np.load(P_path)
    S_eq = np.load(eq_dir / "S_device_kstack.npy")
    if P.shape[0] != Hk.shape[0] or P.shape[1] != Hk.shape[1]:
        print(f"  SKIP P compare: P shape {P.shape} vs H {Hk.shape}")
        return
    n_orb_p = np.zeros(Hk.shape[1])
    n_orb_p_ns = np.zeros(Hk.shape[1])
    frob = np.zeros(Hk.shape[0])
    for ik in range(Hk.shape[0]):
        D_b = build_ozaki_dm(Hk[ik], Sk[ik], qsigL[ik], qsigR[ik], cE, cw, n_lead)
        wf = float(kw[ik])
        n_orb_p += wf * mulliken_lcr(P[ik], S_eq[ik], parts, spill_in=True)
        n_orb_p_ns += wf * mulliken_lcr(P[ik], S_eq[ik], parts, spill_in=False)
        frob[ik] = np.linalg.norm(D_b - P[ik]) / (np.linalg.norm(P[ik]) + 1e-30)
    n_p = n_orb_p.reshape(n_atoms, opa).sum(axis=1)
    n_p_ns = n_orb_p_ns.reshape(n_atoms, opa).sum(axis=1)
    rep("Mulliken(QATK P) spill-in", n_p)
    rep("Mulliken(QATK P) no cross", n_p_ns)
    print(f"  ||DM_Berk - P_QATK||/||P|| per k: "
          f"max={frob.max():.4f}  mean={frob.mean():.4f}")


def plot_bandstructure(evals_k, kweights, Ef, dos_dir, out_path):
    n_k, n_bands = evals_k.shape
    k_axis = np.arange(n_k, dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    ax = axes[0]
    for ib in range(0, n_bands, max(1, n_bands // 40)):
        ax.plot(k_axis, evals_k[:, ib], "b-", lw=0.4, alpha=0.6)
    ax.axhline(Ef, color="k", ls="--", lw=0.8, label=f"Ef={Ef:.3f} eV")
    ax.set_xlabel("k index")
    ax.set_ylabel("E (eV)")
    ax.set_title("Generalized eigenvalues E_n(k)")
    ax.legend(fontsize=8)

    ax = axes[1]
    dos_E_path = dos_dir / "DOS_energies_absolute.npy"
    dos_T_path = dos_dir / "DOS_total.npy"
    if dos_E_path.is_file() and dos_T_path.is_file():
        dos_E = np.load(dos_E_path)
        dos_T = np.load(dos_T_path)
        ax.plot(dos_E, dos_T, "k-", lw=1.0, label="QATK DOS export")
        ax.axvline(Ef, color="gray", ls="--", lw=0.8)
        ax.set_xlabel("E (eV)")
        ax.set_ylabel("DOS (arb.)")
        ax.set_title("QATK DOS vs Ef")
        ax.legend(fontsize=8)
    else:
        ax.hist(evals_k.ravel(), bins=80, density=True, alpha=0.7)
        ax.axvline(Ef, color="k", ls="--")
        ax.set_xlabel("E (eV)")
        ax.set_title("Histogram of all E_n(k)")

    fig.tight_layout()
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  bandstructure plot -> {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_VBIAS)
    p.add_argument("--eq-dir", type=Path, default=DEFAULT_EQ,
                   help="Equilibrium export with density_matrix_kstack.npy")
    p.add_argument("--ref-dir", type=Path, default=DEFAULT_EQ,
                   help="Reference H for cross-check")
    p.add_argument("--n-workers", type=int, default=None)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    eq_dir = Path(args.eq_dir)
    n_workers = default_n_workers(args.n_workers)

    data = load_pn_junction_data(data_dir)
    parts = device_central_region_partitions(data, method="electrode_length")
    Ef = float(data.fermi_level_eV)
    opa = int(data.orbs_per_atom or 10)
    n_lead = int(data.metadata["n_lead_orbitals"])

    Hk = np.load(data_dir / "H_device_kstack.npy")
    Sk = np.load(data_dir / "S_device_kstack.npy")
    kpts = np.load(data_dir / "kpoints_xy.npy")
    kw = np.load(data_dir / "kweights_xy.npy")

    print("=" * 72)
    print("H / bandstructure / DM Mulliken audit")
    print(f"  data   = {data_dir.name}")
    print(f"  eq P   = {eq_dir.name}")
    print(f"  Ef     = {Ef:+.6f} eV")
    print(f"  L|C|R atoms = {parts.n_atoms}")

    audit_h(data_dir, Hk, Sk, n_lead, Path(args.ref_dir) if args.ref_dir else None)
    evals_k = audit_bandstructure(Hk, Sk, kpts, Ef, n_workers)
    audit_dm_mulliken_formula(eq_dir, parts, opa)
    audit_berkeley_vs_qatk(data_dir, eq_dir, parts, opa, n_lead, n_workers)

    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(CACHE / "evals_k_bandstructure.npy", evals_k)
    np.save(CACHE / "kpoints_xy_bandstructure.npy", kpts)

    plot_bandstructure(
        evals_k, kw, Ef, data_dir,
        PLOTS / f"bandstructure_{data_dir.name}.png",
    )


if __name__ == "__main__":
    main()
