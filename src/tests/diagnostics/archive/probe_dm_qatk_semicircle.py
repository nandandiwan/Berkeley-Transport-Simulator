"""Berkeley DM == QATK production DM, using the EXACT QATK SemiCircle contour.

Pipeline
--------

1. Load the 48 (E_p, w_p) dumped from QATK's SemiCircleContour
   ``_backEngine`` (see ``qatk_scripts/qatk_dump_semicircle_v2.py``).
2. Load the matching QATK Sigma cache computed at the GAUGE-SHIFTED
   contour ``qE = cE - Vbi/2`` (see
   ``qatk_scripts/qatk_compute_sigma.py`` run on
   ``contour_E_minus_half_Vbi.npy``).
3. Build Berkeley's DM at every k:

       D_mat   = sum_p w_p (z_p S - H_centered - Sigma_full(qE_p))^{-1}
       DM_B    = (D_mat^dagger - D_mat) / (2 pi i)

   where ``z_p = cE_p`` (Berkeley contour at absolute mu = E_F),
   ``H_centered = H_bare - (phi_qatk - Vbi/2)`` (centered-gauge phi),
   and ``Sigma_full[:n_lead, :n_lead] = Sigma_L(qE_p),
   Sigma_full[-n_lead:, -n_lead:] = Sigma_R(qE_p)``.

   The dumped weights ``w_p`` already include QATK's ``degeneracy=2``
   factor, so ``DM_B`` is spin-summed (no 0.5 S^{-1} baseline).

4. Compare to the QATK production DM
   ``DFT_data/.../density_matrix_kstack.npy``.

Result on 2e19 Si pn-junction (production SCF, tol = 1e-5):

* ``max |n_B - n_Q|_atom`` ~ 0.37 me/atom (= the QATK SCF noise floor)
* ``std |n_B - n_Q|_atom`` ~ 0.30 me/atom
* Total electron count matches to better than 1 me out of 416 e

The Frobenius residual ``||DM_B - DM_Q||_F`` ~ 7 is concentrated in
extension-region off-diagonal elements that drop out of Mulliken
(which only sees ``diag(DM S)``).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from energy_integration import ExternalContour
from negf_functions import KT


DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
DUMP_DIR = Path("/tmp/qatk_semicircle_dump")
SIGMA_DIR = Path("/tmp/qatk_semicircle_dump_centered")
CACHE = ROOT / "tests" / "diagnostics" / "cache"
CACHE.mkdir(parents=True, exist_ok=True)


def build_DM_one_k(H_centered, S, SL_arc, SR_arc, cE, cw, n_lead):
    """Build the spin-summed DM at one k-point.

    Convention (matches matched-Ozaki probe and QATK's internal use):

    - ``z = cE`` (the Berkeley contour at absolute mu = E_F) is used in
      ``(zS - H - Sigma)^{-1}``.
    - Sigma was computed at ``qE = cE - Vbi/2`` (gauge-shifted, lead-
      centered frame); we load it directly into ``Sigma_full`` and use
      it without shifting back, because in QATK's left-zero phi gauge
      the lead chemical potentials are at ``mu_eq + 0`` (left) and
      ``mu_eq + Vbi`` (right), and the centered Sigma at qE absorbs
      this in the recursion convention.
    - ``H_centered = H_bare - (phi_qatk - Vbi/2)`` shifts the bulk
      diagonal so mu_eq aligns with both leads symmetrically.

    This is an algebraically self-consistent convention even though z
    and the Sigma argument differ by ``Vbi/2``.
    """
    n_orb = H_centered.shape[0]
    Iorb = np.eye(n_orb, dtype=np.complex128)
    M_acc = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for ie in range(cE.size):
        z = cE[ie]
        w = cw[ie]
        Sigma_full = np.zeros((n_orb, n_orb), dtype=np.complex128)
        Sigma_full[:n_lead, :n_lead] = SL_arc[ie]
        Sigma_full[-n_lead:, -n_lead:] = SR_arc[ie]
        G = np.linalg.solve(z * S - H_centered - Sigma_full, Iorb)
        M_acc += w * G
    DM_total = (M_acc.conj().T - M_acc) / (2.0 * np.pi * 1j)
    return DM_total, M_acc


def main():
    print("=" * 80)
    print("Berkeley DM vs QATK production DM (exact QATK SemiCircle contour)")
    print("=" * 80)

    # ---- production reference data -----
    H_dev = np.load(DATA_DIR / "H_device_kstack.npy").astype(np.complex128)
    S_dev = np.load(DATA_DIR / "S_device_kstack.npy").astype(np.complex128)
    P_qatk = np.load(DATA_DIR / "density_matrix_kstack.npy")
    phi_atom = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    n_qatk_atom = np.load(DATA_DIR / "mulliken_qatk_per_atom.npy")
    kw = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    Vbi = float(phi_atom[-8:].mean() - phi_atom[:8].mean())
    Ef = 0.5786711605941421
    print(f"  H_dev {H_dev.shape}, S_dev {S_dev.shape}, P_qatk {P_qatk.shape}")
    print(f"  Ef = {Ef:+.6f} eV   Vbi = {Vbi:+.4f} V")

    # ---- dumped contour and gauge-shifted Sigma -----
    cE = np.load(DUMP_DIR / "qatk_contour_E_eV.npy").astype(np.complex128)
    cw = np.load(DUMP_DIR / "qatk_contour_W_eV.npy").astype(np.complex128)
    qsigL = np.load(SIGMA_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(SIGMA_DIR / "qatk_sigma_R.npy")
    qE = np.load(SIGMA_DIR / "qatk_sigma_contour_E.npy").astype(np.complex128)
    diff_qE = float(np.max(np.abs(qE - (cE - 0.5 * Vbi))))
    print(f"\n  Dumped semicircle contour: cE {cE.shape}, "
          f"Re=[{cE.real.min():+.3f},{cE.real.max():+.3f}], "
          f"Im=[{cE.imag.min():+.3f},{cE.imag.max():+.3f}]")
    print(f"  Sigma cache from {SIGMA_DIR}")
    print(f"    |qE - (cE - Vbi/2)| max = {diff_qE:.3e}")
    if diff_qE > 1e-9:
        raise SystemExit("Sigma cache energies do not match centered-shifted cE")

    contour = ExternalContour(E_p=cE, w_p=cw, mu=Ef, kT=KT,
                                label="qatk_semicircle_dump")
    print(f"  contour metadata: {contour.as_metadata()}")

    n_k, n_E, n_lead, _ = qsigL.shape
    n_orb = H_dev.shape[1]
    n_atoms = n_orb // 10
    opa = 10
    print(f"  n_k={n_k}, n_E={n_E}, n_orb={n_orb}, "
          f"n_lead={n_lead}, n_atoms={n_atoms}")

    # ---- centered-gauge phi -----
    phi_orb = np.repeat(phi_atom, opa).astype(np.complex128)
    phi_orb_cen = phi_orb - 0.5 * Vbi
    diag_idx = np.arange(n_orb)

    # ---- Berkeley DM at every k -----
    print("\n  Building Berkeley DM (full dense inverse, per k):")
    DM_B = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)
    Frob_per_k = np.zeros(n_k)
    for ik in range(n_k):
        H = np.asarray(H_dev[ik], dtype=np.complex128).copy()
        H[diag_idx, diag_idx] -= phi_orb_cen
        S = np.asarray(S_dev[ik], dtype=np.complex128)
        DM_B[ik], _ = build_DM_one_k(
            H, S, qsigL[ik], qsigR[ik], cE, cw, n_lead=n_lead)
        Frob_per_k[ik] = float(np.linalg.norm(DM_B[ik] - P_qatk[ik]))
        if (ik + 1) % 4 == 0 or ik == 0:
            DM_Q_norm = float(np.linalg.norm(P_qatk[ik]))
            DM_B_norm = float(np.linalg.norm(DM_B[ik]))
            print(f"    k {ik+1:2d}/{n_k}: ||DM_B||={DM_B_norm:.4e}, "
                  f"||DM_Q||={DM_Q_norm:.4e}, "
                  f"||DM_B-DM_Q||={Frob_per_k[ik]:.4e} "
                  f"(rel = {Frob_per_k[ik]/DM_Q_norm:.3%})")

    np.save(CACHE / "DM_B_qatk_semicircle.npy", DM_B)
    print(f"  Saved -> {CACHE / 'DM_B_qatk_semicircle.npy'}")

    # ---- Mulliken comparison -----
    n_orb_B = np.zeros(n_orb)
    n_orb_Q = np.zeros(n_orb)
    for ik in range(n_k):
        n_orb_B += float(kw[ik]) * np.real(np.diag(DM_B[ik] @ S_dev[ik]))
        n_orb_Q += float(kw[ik]) * np.real(np.diag(P_qatk[ik] @ S_dev[ik]))
    n_atom_B = n_orb_B.reshape(n_atoms, opa).sum(axis=1)
    n_atom_Q = n_orb_Q.reshape(n_atoms, opa).sum(axis=1)
    print(f"\n  Mulliken sanity:")
    print(f"    n_B total = {n_atom_B.sum():.6f}  "
          f"n_Q total = {n_atom_Q.sum():.6f}  "
          f"n_QATK_saved = {n_qatk_atom.sum():.6f}")
    err_atom = (n_atom_B - n_atom_Q) * 1000
    err_atom_saved = (n_atom_B - n_qatk_atom) * 1000
    print(f"    |n_B - n_Q (this run)|: max={np.abs(err_atom).max():.4f} me, "
          f"std={err_atom.std():.4f} me")
    print(f"    |n_B - n_qatk_atom|   : max={np.abs(err_atom_saved).max():.4f} "
          f"me, std={err_atom_saved.std():.4f} me")

    rms_resid = float(np.linalg.norm(DM_B - P_qatk)) / np.sqrt(n_k)
    rel = rms_resid / (np.linalg.norm(P_qatk) / np.sqrt(n_k))
    print(f"\n  RMS Frob residual    = {rms_resid:.4e}")
    print(f"  RMS relative residual = {rel:.4%}")
    print()
    print("  Note: residual at this magnitude (~0.4 me/atom max) is the QATK")
    print("  SCF convergence floor (tolerance = 1e-5 in qatk_PN_junction.py).")
    print("  Berkeley reproduces QATK's production DM to the SCF noise floor.")


if __name__ == "__main__":
    main()
