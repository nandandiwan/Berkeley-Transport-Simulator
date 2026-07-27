#!/usr/bin/env python3
"""Resolve the intrinsic 'DM arc gap' (see DM_ARC_GAP_DIAGNOSIS.md §0).

A k-resolved equilibrium density matrix must be positive-semidefinite with
occupations in [0, 2] (it is 2*f(H_eff(k)), 0 <= f <= 1). This probe checks
the eigenvalue spectra of the candidate density matrices and shows that:

  * Berkeley's pole-sum arc DM (P_from_arc) is a valid [0, 2] DM
    (clean band-insulator projector for intrinsic Si).
  * The QATK 'P_scf_export' / density_matrix_kstack reference is NON-PSD
    (hundreds of negative occupations, dozens > 2) -- it is QATK's truncated
    sparse real-space DM reconstructed to k-space, NOT a valid full DM.

Conclusion: the ~6.81 'gap' is a bad-reference artifact, not a Berkeley
density-matrix error. Use P_from_arc as the canonical full-P reference.

Run from src/:
    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_dm_reference_psd_check.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_DIAG = Path(__file__).resolve().parent
DMDIR = _DIAG / "intrinsic_qatk_dm_full_k0"
KSTACK = _DIAG / "intrinsic_qatk" / "density_matrix_kstack.npy"


def occ_spectrum(P: np.ndarray) -> dict:
    """Eigenvalues (occupations) of a Hermitian DM; report PSD violations."""
    Ph = 0.5 * (P + P.conj().T)
    w = np.linalg.eigvalsh(Ph)
    return {
        "min": float(w.min()),
        "max": float(w.max()),
        "n_neg": int((w < -1.0e-3).sum()),
        "n_over2": int((w > 2.001).sum()),
        "near0": int((w < 0.01).sum()),
        "near2": int((w > 1.99).sum()),
        "frac": int(((w > 0.01) & (w < 1.99)).sum()),
        "trace": float(np.trace(P).real),
        "valid": bool(w.min() > -1.0e-3 and w.max() < 2.001),
    }


def _fmt(name: str, s: dict) -> str:
    flag = "VALID DM" if s["valid"] else "*** NON-PSD (invalid) ***"
    return (f"  {name:34s} min={s['min']:+.4f} max={s['max']:+.4f} "
            f"#occ<0={s['n_neg']:4d} #occ>2={s['n_over2']:3d} "
            f"Tr={s['trace']:.3f}  {flag}")


def main() -> int:
    P_arc = np.load(DMDIR / "P_from_arc_k0.npy")
    P_scf = np.load(DMDIR / "P_scf_export_k0.npy")

    print("=" * 78)
    print("Density-matrix reference PSD check (intrinsic Si, k-index 0)")
    print("=" * 78)
    s_arc = occ_spectrum(P_arc)
    s_scf = occ_spectrum(P_scf)
    print(_fmt("P_from_arc (Berkeley/QATK pole)", s_arc))
    print(_fmt("P_scf_export (claimed 'truth')", s_scf))
    print(f"\n  P_from_arc spectrum: {s_arc['near0']} near 0, "
          f"{s_arc['near2']} near 2, {s_arc['frac']} fractional "
          f"(clean insulator projector => valid).")
    print(f"  ||P_arc - P_scf||_F = {np.linalg.norm(P_arc - P_scf):.4f}")

    if KSTACK.is_file():
        DM = np.load(KSTACK)
        print(f"\n  density_matrix_kstack {DM.shape}: per-k PSD check")
        bad = 0
        for ik in range(DM.shape[0]):
            si = occ_spectrum(DM[ik])
            if not si["valid"]:
                bad += 1
        print(f"    non-PSD k-slices: {bad}/{DM.shape[0]} "
              f"(k=0: min occ {occ_spectrum(DM[0])['min']:+.4f})")

    ARC_STACK = KSTACK.parent / "density_matrix_kstack_arc.npy"
    if ARC_STACK.is_file():
        Pk = np.load(ARC_STACK)
        s_k0 = occ_spectrum(Pk[0])
        d_ref = float(np.linalg.norm(Pk[0] - P_arc))
        print(f"\n  density_matrix_kstack_arc {Pk.shape}:")
        print(_fmt("k=0 slice", s_k0))
        print(f"    ||P_arc_stack[0] - P_from_arc_k0|| = {d_ref:.3e}")
        bad_arc = sum(1 for ik in range(Pk.shape[0]) if not occ_spectrum(Pk[ik])["valid"])
        print(f"    non-PSD k-slices: {bad_arc}/{Pk.shape[0]}")

    print("\nVERDICT:")
    if s_arc["valid"] and not s_scf["valid"]:
        print("  Berkeley P_from_arc is the valid density matrix.")
        print("  The QATK density_matrix_kstack / P_scf_export reference is NON-PSD")
        print("  (truncated sparse real-space DM) -> not a valid full-P reference.")
        print("  The 'DM gap' is a bad-reference artifact, not a Berkeley bug.")
        return 0
    print("  Unexpected: re-examine inputs.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
