"""Test bulk-swap effect using Berkeley's existing NEGF infrastructure.

Mirrors probe_berkeley_vs_qatk_ozaki_M64.py exactly, but adds a 2nd
calculation where H_dev's first 80 and last 80 orbitals are replaced
with the pure-bulk lead H from /tmp/qatk_lead_principal/.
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
PURE = Path("/tmp/qatk_lead_principal")


def main():
    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)

    phi_qatk = np.load(NEW_DIR / "phi_qatk_atom_V.npy")
    n_qatk_atom = np.load(NEW_DIR / "mulliken_qatk_per_atom.npy")
    n_qatk_orb = np.load(NEW_DIR / "mulliken_qatk_per_orbital.npy")
    qsigL = np.load(NEW_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(NEW_DIR / "qatk_sigma_R.npy")
    qE = np.load(NEW_DIR / "qatk_sigma_contour_E.npy")
    H_L_pure = np.load(PURE / "H_lead_L_kstack.npy")
    H_R_pure = np.load(PURE / "H_lead_R_kstack.npy")

    Vbi = float(phi_qatk[-8:].mean() - phi_qatk[:8].mean())
    print(f"Ef={Ef:.6f}  Vbi={Vbi:.4f}")

    H_dev_old = np.load(DATA_DIR / "H_device_kstack.npy")
    H_dev_new = np.load(NEW_DIR / "H_device_kstack_DM.npy")
    print(f"||H_dev_old - H_dev_new||  = {np.linalg.norm(H_dev_old - H_dev_new):.4e}")
    print(f"OLD H atom 0 onsite:  {np.real(H_dev_old[0,0,0]):.6f}")
    print(f"NEW H atom 0 onsite:  {np.real(H_dev_new[0,0,0]):.6f}")
    H_dev = H_dev_new   # use the NEW H matched with the new Sigma cache
    S_dev = np.load(DATA_DIR / "S_device_kstack.npy")
    kw = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    n_k = H_dev.shape[0]
    n_orb = H_dev.shape[1]
    n_atoms = n_orb // 10
    opa = 10
    n_lead = 80

    phi_orb_qatk = np.repeat(phi_qatk, opa)
    phi_orb_cen = (phi_orb_qatk - 0.5 * Vbi).astype(np.complex128)

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    cE = np.asarray(cE, dtype=np.complex128)
    cw = np.asarray(cw, dtype=np.complex128)
    print(f"cE check max diff vs qE: "
          f"{np.max(np.abs((cE - 0.5*Vbi) - qE)):.3e}")

    n_orb_orig = np.zeros(n_orb, dtype=np.float64)
    n_orb_swap = np.zeros(n_orb, dtype=np.float64)
    for ik in range(n_k):
        # ORIGINAL: H_dev as is
        H = H_dev[ik].astype(np.complex128).copy()
        d = np.arange(H.shape[0])
        H[d, d] -= phi_orb_cen
        S = np.asarray(S_dev[ik], dtype=np.complex128)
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
        n_orb_orig += float(kw[ik]) * n_k_orb

        # SWAP: replace H_dev's lead-extension blocks with pure-bulk lead H
        # Note: H_L_pure already has bulk-flat on-site at -2.0196.
        # The pure-bulk lead is in the LEAD's converged gauge (phi_L_bulk = 0).
        # The device's lead-extension H[:80,:80] is also in the LEAD's gauge
        # (atoms 0-7 have phi_qatk[a] ≈ phi_L_bulk ≈ 0).
        # So replacing should be gauge-consistent.
        H_s = H_dev[ik].astype(np.complex128).copy()
        H_s[:n_lead, :n_lead] = H_L_pure[ik]
        H_s[-n_lead:, -n_lead:] = H_R_pure[ik]
        H_s[d, d] -= phi_orb_cen
        n_k_orb_s = upper_arc_equilibrium_population_recursive(
            H_s, S,
            sigma_fn=lambda *a, **kw_: (
                _ for _ in ()).throw(RuntimeError("cache only")),
            contour_E=cE, contour_weights=cw,
            eta=0.0, population_model="mulliken",
            SL_arc_cache=qsigL[ik], SR_arc_cache=qsigR[ik],
            hermitise=True,
            baseline_per_orbital=oc.baseline_per_orbital,
        )
        n_orb_swap += float(kw[ik]) * n_k_orb_s
        print(f"  ik={ik+1}/{n_k} done", flush=True)

    n_orb_orig *= 2.0
    n_orb_swap *= 2.0

    n_atom_orig = n_orb_orig.reshape(n_atoms, opa).sum(axis=1)
    n_atom_swap = n_orb_swap.reshape(n_atoms, opa).sum(axis=1)
    err_orig = (n_atom_orig - n_qatk_atom) * 1000.0
    err_swap = (n_atom_swap - n_qatk_atom) * 1000.0

    print()
    print(f"max |err| Berkeley orig: {np.max(np.abs(err_orig)):.4f} me/atom")
    print(f"max |err| Berkeley swap: {np.max(np.abs(err_swap)):.4f} me/atom")
    print()
    print("atom | err orig (me) | err swap (me)  | improvement")
    for a in [0, 1, 2, 3, 4, 5, 6, 7,
              50, 51, 52,
              95, 96, 97, 98, 99, 100, 101, 102, 103]:
        diff = err_swap[a] - err_orig[a]
        print(f"  {a:3d} |     {err_orig[a]:+8.3f} |     {err_swap[a]:+8.3f}   | {-diff:+.3f}")

    np.savez(ROOT / "tests" / "diagnostics" / "plots" / "bulk_swap_v2.npz",
             err_orig=err_orig, err_swap=err_swap)

    import matplotlib
    matplotlib.use("Agg")
    import os
    os.environ["MPLCONFIGDIR"] = "/tmp"
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5))
    z_atoms = np.arange(n_atoms)
    ax.plot(z_atoms, err_orig, '-o', ms=4,
            label=f'Berkeley orig (max={np.max(np.abs(err_orig)):.3f} me)')
    ax.plot(z_atoms, err_swap, '-s', ms=4,
            label=f'Berkeley bulk-swap (max={np.max(np.abs(err_swap)):.3f} me)')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel("atom index")
    ax.set_ylabel("density residual (me/atom)")
    ax.legend()
    ax.set_title("Berkeley vs QATK Mulliken: lead-extension bulk-swap test")
    out = ROOT / "tests" / "diagnostics" / "plots" / "berkeley_vs_qatk_bulk_swap.png"
    plt.savefig(out, dpi=120, bbox_inches='tight')
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
