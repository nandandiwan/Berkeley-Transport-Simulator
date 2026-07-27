"""
Test B: compare hermitise=True vs hermitise=False to see if Hermitisation
explains the boundary residual.

Uses the existing QATK Ozaki Sigma cache, H_OLD (V-2023.12 bare), centered gauge.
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


def main():
    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)
    phi_qatk = np.load(NEW_DIR / "phi_qatk_atom_V.npy")
    n_qatk_atom = np.load(NEW_DIR / "mulliken_qatk_per_atom.npy")
    H_dev = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev = np.load(DATA_DIR / "S_device_kstack.npy")
    qsigL = np.load(NEW_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(NEW_DIR / "qatk_sigma_R.npy")
    qE = np.load(NEW_DIR / "qatk_sigma_contour_E.npy")
    kw = np.load(DATA_DIR / "kweights_xy.npy").astype(float)

    Vbi = float(phi_qatk[-8:].mean() - phi_qatk[:8].mean())
    n_k = H_dev.shape[0]
    n_orb = H_dev.shape[1]
    n_atoms = n_orb // 10
    opa = 10
    print(f"Ef={Ef:.4f} Vbi={Vbi:.4f}")

    phi_orb_qatk = np.repeat(phi_qatk, opa)
    phi_orb_cen = (phi_orb_qatk - 0.5 * Vbi).astype(np.complex128)

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw_arr = oc.points_and_weights()
    cE = np.asarray(cE, dtype=np.complex128)
    cw_arr = np.asarray(cw_arr, dtype=np.complex128)

    diag_idx = np.arange(n_orb)

    for use_herm in (True, False):
        n_orb_acc = np.zeros(n_orb, dtype=np.float64)
        for ik in range(n_k):
            H = H_dev[ik].astype(np.complex128).copy()
            H[diag_idx, diag_idx] -= phi_orb_cen
            S = np.asarray(S_dev[ik], dtype=np.complex128)
            n_k_orb = upper_arc_equilibrium_population_recursive(
                H, S,
                sigma_fn=lambda *a, **kw_: (
                    _ for _ in ()).throw(RuntimeError("cache only")),
                contour_E=cE, contour_weights=cw_arr,
                eta=0.0, population_model="mulliken",
                SL_arc_cache=qsigL[ik], SR_arc_cache=qsigR[ik],
                hermitise=use_herm,
                baseline_per_orbital=oc.baseline_per_orbital,
            )
            n_orb_acc += float(kw[ik]) * n_k_orb
        n_orb_acc *= 2.0
        n_atom = n_orb_acc.reshape(n_atoms, opa).sum(axis=1)
        err = (n_atom - n_qatk_atom) * 1000.0
        print(f"\nhermitise={use_herm}: total={n_atom.sum():.6f}, "
              f"max|err|={np.abs(err).max():.4e} me, std={err.std():.4e}")
        for i in [0, 1, 2, 50, 51, 52, 101, 102, 103]:
            print(f"  atom {i:3d}: err={err[i]:+.4e}")


if __name__ == "__main__":
    main()
