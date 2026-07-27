"""End-to-end audit: H, Sigma, G^R, DM, spill-in Mulliken vs QATK.

Runs on the Vbias QATK export with ``delta_phi=0`` (H already includes
converged Hartree).  Isolates each link in

    phi -> H_eff, Sigma(z) -> G^R(z) -> D (contour) -> n (Mulliken)

and compares L|C|R partitioned charge (Stradi PRB 93, 155302; QATK manual)
against the production ``spill_in_density`` path.

Usage (from ``device_sims/``)::

    python diagnostics/probe_charge_pipeline_audit.py
"""
from __future__ import annotations

import sys
from pathlib import Path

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
    mulliken_from_green_integral,
)
from si_data import device_central_region_partitions, load_pn_junction_data
from spill_in_density import (
    atk_mulliken_orbital_from_gint,
    negf_kstack_density_with_spill_in,
)


DATA = ROOT / "data" / "TB_pn_junction_2e19_Vbias_p0p0000V"
OUT = ROOT / "tests" / "diagnostics" / "cache"


def mulliken_orbital_lcr(
    D: np.ndarray,
    S: np.ndarray,
    parts,
    *,
    spill_in: bool = True,
) -> np.ndarray:
    """``Re diag(D S)`` with QATK L|C|R spill-in control.

    spill_in=True  — full device ``D @ S`` (all blocks D_LL … D_RR).
    spill_in=False — per-region submatrix only (intra L, intra C, intra R;
    cross L|C|R blocks zeroed in the multiply).
    """
    D = np.asarray(D, dtype=np.complex128)
    S = np.asarray(S, dtype=np.complex128)
    n_orb = D.shape[0]
    if not spill_in:
        n_out = np.zeros(n_orb, dtype=np.float64)
        for idx in (
            parts.left_extension_orb,
            parts.scattering_orb,
            parts.right_extension_orb,
        ):
            idx = np.asarray(idx, dtype=int)
            if idx.size == 0:
                continue
            sub = idx
            n_out[sub] = np.real(np.diag(D[np.ix_(sub, sub)] @ S[np.ix_(sub, sub)]))
        return n_out
    return np.real(np.diag(D @ S))


def build_ozaki_dm_one_k(H, S, qsigL_k, qsigR_k, cE, cw, n_lead):
    """Equilibrium DM per k: ``D = (M†-M)/(2πi) + 0.5 S^{-1}`` (Ozaki, per spin)."""
    n_orb = H.shape[0]
    I = np.eye(n_orb, dtype=np.complex128)
    M = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for ie, (z, w) in enumerate(zip(cE, cw)):
        gd, gu, gl = _retarded_partial_inverse_blocks(
            z, H, S, qsigL_k[ie], qsigR_k[ie], eta=0.0)
        bs = gd[0].shape[0]
        G = assemble_block_tridiagonal(gd, gu, gl, n_orb=n_orb, block_size=bs)
        M += w * G
    Sinv = np.linalg.solve(S, I)
    return (M.conj().T - M) / (2.0 * np.pi * 1j) + 0.5 * Sinv


def audit_h(data_dir: Path, Hk, Sk, phi_atom, n_lead, opa):
    print("\n" + "=" * 72)
    print("1. HAMILTONIAN")
    print("=" * 72)
    H0 = Hk[0]
    S0 = Sk[0]
    phi_orb = np.repeat(phi_atom, opa)
    diag_H = np.real(np.diag(H0))
    corr = np.corrcoef(diag_H, phi_orb)[0, 1]
    print(f"  corr(Re diag H, phi_qatk) @ Gamma = {corr:.6f}")
    # If H is bare TB, adding phi on diagonal should raise correlation.
    corr_bare = np.corrcoef(diag_H + phi_orb, phi_orb)[0, 1]
    print(f"  corr(Re diag(H+phi), phi)           = {corr_bare:.6f}  "
          f"(high => H is bare, phi must be subtracted)")

    H_left = np.load(data_dir / "H_left_kstack.npy")[0]
    H_dev_L = H0[:n_lead, :n_lead]
    n_ll = min(n_lead, H_left.shape[0])
    H_left_pl = H_left[:n_ll, :n_ll]
    print(f"  H_left shape = {H_left.shape}  (device lead block = {n_lead})")
    print(f"  ||H_dev L-PL - H_left[:{n_ll},:{n_ll}]|| / ||H_left|| = "
          f"{np.linalg.norm(H_dev_L[:n_ll, :n_ll] - H_left_pl) / (np.linalg.norm(H_left_pl) + 1e-30):.4e}")

    # Band edges at Gamma (first 8 eigenvalues of Hermitian part)
    try:
        from scipy.linalg import eigh
        evals = np.sort(eigh(H0, S0, eigvals_only=True).real)
    except Exception:
        evals = np.sort(np.real(np.linalg.eigvalsh(
            np.linalg.solve(S0, H0))))
    print(f"  Gamma band window (8 lowest / 8 highest evals eV):")
    print(f"    low  = {evals[:8]}")
    print(f"    high = {evals[-8:]}")
    print(f"    gap  = {evals[evals > 0.1].min() - evals[evals < -0.1].max():.4f} eV"
          if np.any(evals > 0.1) and np.any(evals < -0.1) else "    (metallic / no gap)")


def audit_gr(H, S, sL, sR, z, n_lead):
    gd, gu, gl = _retarded_partial_inverse_blocks(z, H, S, sL, sR, eta=0.0)
    bs = gd[0].shape[0]
    G_rgf = assemble_block_tridiagonal(gd, gu, gl, n_orb=H.shape[0], block_size=bs)
    A = z * S - H
    A[:n_lead, :n_lead] -= sL
    A[-n_lead:, -n_lead:] -= sR
    G_full = np.linalg.inv(A)
    rel = np.linalg.norm(G_rgf - G_full) / np.linalg.norm(G_full)
    return float(rel), float(np.max(np.abs(np.diag(G_rgf - G_full))))


def audit_sigma(data_dir, cE, qsigL, qsigR, ik=0):
    print("\n" + "=" * 72)
    print("2. SIGMA CACHE")
    print("=" * 72)
    cE_file = np.load(data_dir / "qatk_sigma_contour_E.npy")
    print(f"  max|cE_ozaki - cE_sigma_file| = {np.max(np.abs(cE - cE_file)):.4e}")
    print(f"  Sigma L shape = {qsigL.shape}  (n_k, n_E, n_lead, n_lead)")


def main():
    print("=" * 72)
    print("Charge pipeline audit  (Vbias export, delta_phi=0)")
    print("=" * 72)

    data = load_pn_junction_data(DATA)
    parts = device_central_region_partitions(data, method="electrode_length")
    Ef = float(data.fermi_level_eV)
    opa = int(data.orbs_per_atom or 10)
    n_lead = int(data.metadata["n_lead_orbitals"])
    n_atoms = int(data.H_device.shape[0]) // opa

    Hk = np.load(DATA / "H_device_kstack.npy")
    Sk = np.load(DATA / "S_device_kstack.npy")
    kw = np.load(DATA / "kweights_xy.npy").astype(float)
    phi = np.load(DATA / "phi_qatk_atom_V.npy")
    n_qatk = np.load(DATA / "mulliken_qatk_per_atom.npy")
    qsigL = np.load(DATA / "qatk_sigma_L.npy")
    qsigR = np.load(DATA / "qatk_sigma_R.npy")

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    base = oc.baseline_per_orbital

    print(f"  data   = {DATA.name}")
    print(f"  Ef     = {Ef:+.6f} eV   (from metadata)")
    print(f"  L|C|R atoms = {parts.n_atoms}")
    print(f"  L|C|R orbitals = {parts.n_orbitals}")

    audit_h(DATA, Hk, Sk, phi, n_lead, opa)
    audit_sigma(DATA, cE, qsigL, qsigR)

    print("\n" + "=" * 72)
    print("3. G^R INVERSION (RGF vs dense)")
    print("=" * 72)
    H = Hk[0].copy()
    S = Sk[0]
    for ip in [0, 32, 63]:
        rel, abs_d = audit_gr(H, S, qsigL[0, ip], qsigR[0, ip], cE[ip], n_lead)
        print(f"  k=0 ip={ip:2d} z=({cE[ip].real:+.4f},{cE[ip].imag:+.4f})  "
              f"||G_rgf-G||/||G||={rel:.2e}  max|diag diff|={abs_d:.2e}")

    print("\n" + "=" * 72)
    print("4. CHARGE DENSITY / SPILL-IN (k-averaged)")
    print("=" * 72)

    sigma_fn = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("cache"))

  # A) Production Gint spill-in path
    n_orb_gint = negf_kstack_density_with_spill_in(
        Hk, Sk, np.zeros(Hk.shape[1], dtype=np.complex128),
        qsigL, qsigR, cE, cw, kw, parts,
        orbs_per_atom=opa, baseline_per_orbital=base, hermitise=True)
    n_gint = 2.0 * n_orb_gint.reshape(n_atoms, opa).sum(axis=1)

    # B) DM Ozaki path, full L|C|R spill-in via dense D @ S
    n_orb_dm = np.zeros(Hk.shape[1])
    n_orb_dm_nospill = np.zeros(Hk.shape[1])
    for ik in range(Hk.shape[0]):
        D = build_ozaki_dm_one_k(
            Hk[ik], Sk[ik], qsigL[ik], qsigR[ik], cE, cw, n_lead)
        wf = float(kw[ik])
        n_orb_dm += wf * mulliken_orbital_lcr(D, Sk[ik], parts, spill_in=True)
        n_orb_dm_nospill += wf * mulliken_orbital_lcr(
            D, Sk[ik], parts, spill_in=False)
    n_dm = 2.0 * n_orb_dm.reshape(n_atoms, opa).sum(axis=1)
    n_dm_ns = 2.0 * n_orb_dm_nospill.reshape(n_atoms, opa).sum(axis=1)

    # C) Gint assembled dense vs block (same contour)
    n_orb_gint_dense = np.zeros(Hk.shape[1])
    for ik in range(Hk.shape[0]):
        gd, gu, gl, bs = integrate_retarded_green_on_contour(
            Hk[ik], Sk[ik], sigma_fn, cE, cw,
            SL_arc_cache=qsigL[ik], SR_arc_cache=qsigR[ik])
        G = assemble_block_tridiagonal(gd, gu, gl, n_orb=Hk.shape[1], block_size=bs)
        n_k = mulliken_from_green_integral(G, Sk[ik], hermitise=True) + base
        n_orb_gint_dense += float(kw[ik]) * n_k
    n_gint_d = 2.0 * n_orb_gint_dense.reshape(n_atoms, opa).sum(axis=1)

    def report(name, n_atom):
        e = (n_atom - n_qatk) * 1e3
        print(f"  {name:28s} max={np.max(np.abs(e)):6.3f} me  "
              f"L0={e[0]:+6.3f}  R-1={e[-1]:+6.3f}  "
              f"bulk={np.max(np.abs(e[parts.scattering_atoms])):6.3f}  "
              f"Lext={np.max(np.abs(e[parts.left_extension_atoms])):6.3f}")

    report("Gint block (production)", n_gint)
    report("Gint dense assemble", n_gint_d)
    report("DM Re(diag(DS)) spill-in", n_dm)
    report("DM intra-L|C|R only", n_dm_ns)

    spill_me = (n_dm - n_dm_ns) * 1e3
    print(f"\n  Spill-in increment (DM full - intra): "
          f"Lext max={np.max(np.abs(spill_me[parts.left_extension_atoms])):.3f} me, "
          f"scatter max={np.max(np.abs(spill_me[parts.scattering_atoms])):.3f} me, "
          f"Rext max={np.max(np.abs(spill_me[parts.right_extension_atoms])):.3f} me")

    print(f"\n  Gint vs DM (both spill-in): max atom diff = "
          f"{np.max(np.abs(n_gint - n_dm))*1e3:.4f} me")

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT / "charge_pipeline_audit_vbias0.npz",
        n_qatk=n_qatk, n_gint=n_gint, n_dm=n_dm, n_dm_nospill=n_dm_ns,
        err_gint=(n_gint - n_qatk) * 1e3,
        err_dm=(n_dm - n_qatk) * 1e3,
        parts_L=parts.left_extension_atoms,
        parts_C=parts.scattering_atoms,
        parts_R=parts.right_extension_atoms,
    )
    print(f"\n  saved -> {OUT / 'charge_pipeline_audit_vbias0.npz'}")


if __name__ == "__main__":
    main()
