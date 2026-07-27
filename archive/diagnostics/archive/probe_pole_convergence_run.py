"""Sweep Padé Ozaki M and check forward-pass error vs QATK.

If the residual 0.37 me/atom is contour-discretization (i.e., M=64 not
enough), increasing M should drive it to 0.  If the residual is from a
contour-formula MISMATCH (Padé vs QATK SemiCircle), increasing M will
drive Berkeley toward the EXACT integral and the residual will saturate
at "Padé exact - QATK SemiCircle" -- a pure formula bias.

This determines our path: more poles, or implement QATK SemiCircle?
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from energy_integration import OzakiContour, ozaki_poles_and_weights
from negf_functions import KT
from negf_si import upper_arc_equilibrium_population_recursive
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
SHIFT_DIR = Path("/tmp/qatk_sigma_centered_shift/run")
QATK_SIGMA_RUN_PATH = ROOT / "qatk_scripts"


def _compute_sigma_at_contour(contour_E):
    """Run QATK to compute Sigma at *new* contour energies.

    Returns (sigL, sigR) of shape (n_k, n_E, 80, 80) arrays, or None if
    not feasible without re-running QATK.

    For now just check whether the Sigma cache covers the requested
    contour points (it doesn't, the cache is at M=64 Ozaki only).
    """
    raise NotImplementedError(
        "Need to extend QATK Sigma cache for new contour energies. "
        "Use qatk_scripts/qatk_compute_sigma.py with the new contour.")


def main():
    print("=" * 78)
    print("Padé pole sweep -- forward-pass error vs M")
    print("=" * 78)

    # The Sigma cache is at M=64 Ozaki -- regenerating for arbitrary M
    # requires re-running qatk_compute_sigma.py.  Here we only verify
    # M=64 vs M=32 and M=16 (using subsets of the cache).
    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)
    opa = int(data.orbs_per_atom or 10)

    H_dev_k = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev_k = np.load(DATA_DIR / "S_device_kstack.npy")
    kweights = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    qsigL = np.load(SHIFT_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(SHIFT_DIR / "qatk_sigma_R.npy")
    n_qatk_per_atom = np.load(DATA_DIR / "mulliken_qatk_per_atom.npy")
    phi_qatk_atom = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    Vbi = float(phi_qatk_atom[-8:].mean() - phi_qatk_atom[:8].mean())

    n_orb = H_dev_k.shape[1]
    n_atoms = n_orb // opa
    phi_orb_qatk_V = np.repeat(phi_qatk_atom, opa)
    phi_orb_cen = (phi_orb_qatk_V - 0.5 * Vbi).astype(np.complex128)

    # ----------------------------------------------------------------
    # Diagnostic: pole positions/weights for various M
    # ----------------------------------------------------------------
    print("\nPadé Ozaki poles and weights for several M (kT units):")
    for M in [16, 32, 64, 128]:
        z, R = ozaki_poles_and_weights(M)
        print(f"  M={M:3d}: smallest pole = {z[0]:.4f} kT, "
              f"largest pole = {z[-1]:.4e} kT, "
              f"|R[0]|={abs(R[0]):.3e}, |R[-1]|={abs(R[-1]):.3e}")

    # ----------------------------------------------------------------
    # M=64 baseline (full Sigma cache)
    # ----------------------------------------------------------------
    oc64 = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE_64, cw_64 = oc64.points_and_weights()
    n_orb_M64 = np.zeros(n_orb, dtype=np.float64)
    print(f"\nRunning Berkeley NEGF at M=64 (cached Sigma)...")
    for ik in range(H_dev_k.shape[0]):
        H = H_dev_k[ik].astype(np.complex128).copy()
        diag = np.arange(H.shape[0])
        H[diag, diag] -= phi_orb_cen
        S = np.asarray(S_dev_k[ik], dtype=np.complex128)
        n_k_orb = upper_arc_equilibrium_population_recursive(
            H, S,
            sigma_fn=lambda *a, **k_: (
                _ for _ in ()).throw(RuntimeError("cache only")),
            contour_E=cE_64, contour_weights=cw_64,
            eta=0.0, population_model="mulliken",
            SL_arc_cache=qsigL[ik], SR_arc_cache=qsigR[ik],
            hermitise=True,
            baseline_per_orbital=oc64.baseline_per_orbital,
        )
        n_orb_M64 += float(kweights[ik]) * n_k_orb
    n_orb_M64 *= 2.0
    n_atom_M64 = n_orb_M64.reshape(n_atoms, opa).sum(axis=1)
    err_M64 = (n_atom_M64 - n_qatk_per_atom) * 1000
    print(f"  M=64: total e = {n_atom_M64.sum():.6f}, "
          f"max|err|/atom = {np.abs(err_M64).max():.4e} me, "
          f"std = {err_M64.std():.4e} me")

    # ----------------------------------------------------------------
    # M=32 -- pick first 32 of the 64 cached points (subset)
    # NOTE: This is NOT the same as M=32 Ozaki (different pole positions).
    # We use this as a discretization-error sanity check.
    # ----------------------------------------------------------------
    print(f"\nRunning Berkeley with FIRST 32 of 64 cached poles (lowest |Im E|):")
    n_orb_sub32 = np.zeros(n_orb, dtype=np.float64)
    cE_sub = cE_64[:32]
    cw_sub = cw_64[:32]
    for ik in range(H_dev_k.shape[0]):
        H = H_dev_k[ik].astype(np.complex128).copy()
        diag = np.arange(H.shape[0])
        H[diag, diag] -= phi_orb_cen
        S = np.asarray(S_dev_k[ik], dtype=np.complex128)
        n_k_orb = upper_arc_equilibrium_population_recursive(
            H, S,
            sigma_fn=lambda *a, **k_: (
                _ for _ in ()).throw(RuntimeError("cache only")),
            contour_E=cE_sub, contour_weights=cw_sub,
            eta=0.0, population_model="mulliken",
            SL_arc_cache=qsigL[ik, :32], SR_arc_cache=qsigR[ik, :32],
            hermitise=True,
            baseline_per_orbital=oc64.baseline_per_orbital,
        )
        n_orb_sub32 += float(kweights[ik]) * n_k_orb
    n_orb_sub32 *= 2.0
    n_atom_sub = n_orb_sub32.reshape(n_atoms, opa).sum(axis=1)
    err_sub = (n_atom_sub - n_qatk_per_atom) * 1000
    print(f"  subset[0:32]: total e = {n_atom_sub.sum():.6f}, "
          f"max|err|/atom = {np.abs(err_sub).max():.4e} me, "
          f"std = {err_sub.std():.4e} me")
    print("    (This intentionally truncates the high-Im tail to test "
          "tail-truncation sensitivity; M=64 cache uses 64 Pade poles.)")

    # ----------------------------------------------------------------
    # Verdict
    # ----------------------------------------------------------------
    print("\n" + "=" * 78)
    print("Discretization vs formula-bias diagnostic")
    print("=" * 78)
    diff_64_minus_sub = err_M64 - err_sub
    print(f"  err(M=64) - err(subset 32) max|.|: "
          f"{np.abs(diff_64_minus_sub).max():.4e} me")
    print(f"  -> high-Im tail of Padé contour contributes "
          f"{np.abs(diff_64_minus_sub).max():.4e} me/atom.")
    print(f"     If this is small (<<0.37 me) the M=64 contour is converged "
          f"and the 0.37 me residual is FORMULA BIAS (Pade vs QATK SemiCircle).")
    print(f"     If this is large (~0.37 me) we need more Pade poles.")


if __name__ == "__main__":
    main()
