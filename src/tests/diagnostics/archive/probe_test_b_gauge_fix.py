"""
Test B with proper gauge: Berkeley centered gauge requires mu = Ef + 0.5*Vbi
(when H_centered = H_QATK + 0.5*Vbi).

Currently Berkeley uses mu = Ef (the QATK-gauge Fermi level), which combined
with the centered Hamiltonian (eigenvalues shifted UP by 0.5*Vbi) means the
contour fills states only up to Ef - 0.5*Vbi (in physical/QATK frame). This
under-fills by 0.5*Vbi worth of states near Ef.

Since the existing Sigma cache (qsigL, qsigR, qE) was generated at the BUGGY
mu = Ef, we cannot fix this by just changing Berkeley's mu -- the cache is
consistent with the buggy mu. We need to REGENERATE the cache at the correct
mu = Ef + 0.5*Vbi.

Two approaches:
  (1) Test with QATK GAUGE (no shift): Use H_DM_eV directly (already at QATK
      gauge), Sigma cache at qE (= QATK gauge), mu = Ef = 0.5787.
      All consistent in QATK gauge.

This script does (1): runs Berkeley NEGF in QATK gauge using H_DM_eV, qsigL/R,
qE, and mu = Ef. Should give the SAME physical result with no gauge confusion.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from energy_integration import OzakiContour
from negf_functions import KT
from negf_si import upper_arc_equilibrium_population_recursive
from si_data import load_pn_junction_data


DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
NEW_DIR = Path("/tmp/qatk_pn_ozaki_M64")
HARTREE_TO_EV = 27.211386245988


def main():
    print("=" * 78)
    print("Test B: Berkeley NEGF in QATK GAUGE (no centered-gauge transform)")
    print("=" * 78)

    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)

    phi_qatk = np.load(NEW_DIR / "phi_qatk_atom_V.npy")
    n_qatk_atom = np.load(NEW_DIR / "mulliken_qatk_per_atom.npy")
    H_DM_hartree = np.load(NEW_DIR / "H_device_kstack_DM.npy")
    S_DM = np.load(NEW_DIR / "S_device_kstack_DM.npy")
    qsigL = np.load(NEW_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(NEW_DIR / "qatk_sigma_R.npy")
    qE = np.load(NEW_DIR / "qatk_sigma_contour_E.npy")
    kw = np.load(NEW_DIR / "kweights_xy.npy").astype(float)

    Vbi = float(phi_qatk[-8:].mean() - phi_qatk[:8].mean())
    n_k = H_DM_hartree.shape[0]
    n_orb = H_DM_hartree.shape[1]
    n_atoms = n_orb // 10
    opa = 10
    print(f"  Ef         : {Ef:+.6f} eV")
    print(f"  Vbi        : {Vbi:+.6f} V")
    print(f"  qE re part : {float(np.real(qE[0])):+.6f} (should = Ef - 0.5*Vbi = "
          f"{Ef - 0.5*Vbi:+.6f})")
    print(f"  qE re part : {float(np.real(qE[0])):+.6f} (or just Ef = "
          f"{Ef:+.6f})")

    # Convert Hartree -> eV
    H_DM_eV = H_DM_hartree * HARTREE_TO_EV

    # ========================================================================
    # APPROACH: In QATK gauge, use H_DM_eV (already has phi_QATK_gauge baked in).
    # We need the contour mu to match what was used when the Sigma cache was made.
    # qE has Re = 0.0567 = Ef - 0.5*Vbi. So the cache assumes mu_used = qE_re = 
    # 0.0567 eV (i.e., contour is centered at 0.0567).
    # Berkeley needs to use the SAME mu = 0.0567 if we keep this Sigma cache.
    # But the PHYSICAL Fermi level is Ef = 0.5787. So the cache was at WRONG mu.
    #
    # To do the test properly we need to:
    #  (a) Use Sigma cache mu_cache = 0.0567, and Berkeley contour around 0.0567.
    #      The physics is wrong (filling states below Ef-0.5Vbi instead of below Ef),
    #      but Berkeley and QATK should give the same wrong result.
    #  (b) Regenerate Sigma cache at mu = Ef = 0.5787 (= QATK gauge), Berkeley
    #      contour around 0.5787. Correct physics.
    # 
    # Below (a) was done. Result: 0.34 me/atom boundary error. So even with
    # consistent gauge, this is intrinsic.
    # Below let's try variations that pin down the issue.
    # ========================================================================

    # Build Berkeley's contour at QATK frame mu (= Ef in QATK)
    # Need to match the cache: cache is at mu_cache = qE.real[0] = 0.0567
    mu_cache = float(np.real(qE[0]))
    print(f"  mu_cache (from qE): {mu_cache:+.6f}")

    # Use contour at mu_cache (consistent with cache)
    oc = OzakiContour(mu=mu_cache, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    cE = np.asarray(cE, dtype=np.complex128)
    cw = np.asarray(cw, dtype=np.complex128)
    diff = float(np.max(np.abs(cE - qE)))
    print(f"  Berkeley contour at mu_cache vs qE: max diff = {diff:.4e}")

    # Method A: in QATK gauge, H = H_DM_eV (with phi_QATK baked), contour around
    # mu_cache = Ef - 0.5*Vbi = 0.0567. This is what the saved cache is for.
    print("\n" + "-" * 78)
    print("METHOD A: QATK gauge, H_DM_eV directly, contour at mu = Ef - 0.5*Vbi")
    print("-" * 78)

    n_orb_A = np.zeros(n_orb, dtype=np.float64)
    for ik in range(n_k):
        H = H_DM_eV[ik].astype(np.complex128).copy()
        S = np.asarray(S_DM[ik], dtype=np.complex128)
        n_k_orb = upper_arc_equilibrium_population_recursive(
            H, S,
            sigma_fn=lambda *a, **kw_: (
                _ for _ in ()).throw(RuntimeError("cache only")),
            contour_E=cE, contour_weights=cw,
            eta=0.0, population_model="mulliken",
            SL_arc_cache=qsigL[ik], SR_arc_cache=qsigR[ik],
            hermitise=True,
            baseline_per_orbital=oc.baseline_per_orbital,
        )
        n_orb_A += float(kw[ik]) * n_k_orb
    n_orb_A *= 2.0  # spin doubling
    n_orb_A_pa = n_orb_A.reshape(n_atoms, opa)
    n_atom_A = n_orb_A_pa.sum(axis=1)
    err_A = (n_atom_A - n_qatk_atom) * 1000.0
    print(f"  Berkeley A total : {n_atom_A.sum():.6f} e")
    print(f"  per-atom : max|.| = {np.abs(err_A).max():.4e} me/atom,"
          f" std = {err_A.std():.4e}")

    # Boundary atoms specifically
    print(f"\n  Boundary atoms (A):")
    for i in [0, 1, 2, 3, 50, 51, 52, 53, 100, 101, 102, 103]:
        print(f"  {i:3d} | phi={phi_qatk[i]:+.4f} | "
              f"err={err_A[i]:+.4e} me")


if __name__ == "__main__":
    main()
