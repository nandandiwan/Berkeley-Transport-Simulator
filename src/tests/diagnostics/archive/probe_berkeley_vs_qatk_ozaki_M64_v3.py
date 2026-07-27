"""
Bit-exact verification (v3): test the GAUGE FIX for non-orthogonal basis.

The previous probes did
    H[diag, diag] -= phi_orb_cen
which is the orthogonal-basis convention (S=I).  For the Si Bassani basis,
S has non-trivial off-diagonal elements, so the correct on-site shift in
non-orthogonal basis is
    H_eff = H - V0 * 0.5 * (Phi S + S Phi)
which corresponds to V0=1 here (Hartree -> eV) and the symmetric coupling
already implemented as ``effective_hamiltonian_with_potential``.

If this fix collapses the 0.4 me/atom boundary residual to machine
precision, the bug is identified.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from energy_integration import OzakiContour
from negf_functions import KT, V0
from negf_si import (
    upper_arc_equilibrium_population_recursive,
    effective_hamiltonian_with_potential,
)


DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
NEW_DIR = Path("/tmp/qatk_pn_ozaki_M64")


def main():
    print("=" * 78)
    print("v3: Test gauge fix H_eff = H - V0 * 0.5 * (Phi S + S Phi)")
    print("=" * 78)

    Ef = 0.5786711605941421
    phi_qatk = np.load(NEW_DIR / "phi_qatk_atom_V.npy")
    n_qatk_atom = np.load(NEW_DIR / "mulliken_qatk_per_atom.npy")
    n_qatk_orb = np.load(NEW_DIR / "mulliken_qatk_per_orbital.npy")
    qsigL = np.load(NEW_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(NEW_DIR / "qatk_sigma_R.npy")
    H_dev = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev = np.load(DATA_DIR / "S_device_kstack.npy")
    kw = np.load(DATA_DIR / "kweights_xy.npy").astype(float)

    Vbi = float(phi_qatk[-8:].mean() - phi_qatk[:8].mean())
    n_k = H_dev.shape[0]
    n_orb = H_dev.shape[1]
    n_atoms = n_orb // 10
    opa = 10
    print(f"  Ef         : {Ef:+.6f} eV")
    print(f"  Vbi        : {Vbi:+.6f} V")
    print(f"  V0         : {V0:.6f} (Hartree to eV factor)")
    print(f"  H, S       : {H_dev.shape}")

    phi_orb_qatk = np.repeat(phi_qatk, opa)
    phi_orb_cen = (phi_orb_qatk - 0.5 * Vbi).astype(np.complex128)

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    cE = np.asarray(cE, dtype=np.complex128)
    cw = np.asarray(cw, dtype=np.complex128)

    for label, gauge in [("orthogonal (H[diag,diag] -= phi)", "ortho"),
                          ("non-orthogonal (H - V0*0.5*(PhiS + SPhi))",
                           "non_ortho")]:
        print(f"\n  ===  Gauge: {label}  ===")
        n_orb_B = np.zeros(n_orb, dtype=np.float64)
        for ik in range(n_k):
            H = np.asarray(H_dev[ik], dtype=np.complex128).copy()
            S = np.asarray(S_dev[ik], dtype=np.complex128).copy()
            if gauge == "ortho":
                d = np.arange(n_orb)
                H[d, d] -= phi_orb_cen
            else:
                # H_eff = H - V0 * 0.5 * (Phi S + S Phi)
                # V0 = 1 in atomic-Hartree to eV conversion when phi is in V
                # but here phi is already in V and H is in eV.  The factor V0
                # in the existing code is 1.0 by inspection (HARTREE units?)
                # Let's just use V0=1 for V -> eV (V == eV for unit charge).
                D = phi_orb_cen.astype(np.complex128)
                DS = (D[:, None] * S + S * D[None, :]) * 0.5
                H = H - 1.0 * DS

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
            n_orb_B += float(kw[ik]) * n_k_orb
        n_orb_B *= 2.0  # spin doubling

        n_atom_B = n_orb_B.reshape(n_atoms, opa).sum(axis=1)
        err = (n_atom_B - n_qatk_atom) * 1000.0
        print(f"  total: {n_atom_B.sum():.6f} e (QATK: {n_qatk_atom.sum():.6f})")
        print(f"  per-atom: max|.| = {np.abs(err).max():.4e} me/atom, "
              f"std = {err.std():.4e}, total = {err.sum():+.4e} me")
        # Show boundary atoms
        print(f"  atom 0,1,2: err = {err[0]:+.3e}, {err[1]:+.3e}, "
              f"{err[2]:+.3e} me")
        print(f"  atom 101,102,103: err = {err[101]:+.3e}, {err[102]:+.3e}, "
              f"{err[103]:+.3e} me")
        # Bulk
        print(f"  bulk (atoms 40..60): max|.| = "
              f"{np.abs(err[40:60]).max():.4e} me/atom, "
              f"mean|.| = {np.abs(err[40:60]).mean():.4e}")


if __name__ == "__main__":
    main()
