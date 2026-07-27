"""Same as probe_qatk_ozaki.py but uses Berkeley Sancho-Rubio Sigma.

Goal: isolate whether the boundary spike is QATK-Sigma related or is
inherent to the Ozaki Mulliken pipeline at the boundary block. We use
identical H_dev_k, phi_centered gauge, and Ozaki M=64 poles -- the only
thing that changes vs probe_qatk_ozaki.py is the source of Sigma_L,R.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from si_data import load_pn_junction_data
from energy_integration import OzakiContour
from negf_si import upper_arc_equilibrium_population_recursive
from negf_functions import KT
from lead_self_energy import sancho_rubio_leads_from_device_blocks


def _atomic_shift_diag(H, phi_orb_eV):
    H = np.asarray(H, dtype=np.complex128).copy()
    diag_idx = np.arange(H.shape[0])
    H[diag_idx, diag_idx] -= phi_orb_eV
    return H


def main():
    DATA = ROOT / "DFT_data/TB_pn_junction_2e19"
    print(f"loading data from {DATA.name}")
    data = load_pn_junction_data(str(DATA))
    Ef = float(data.metadata["fermi_level_eV"])
    Vbi = float(data.metadata.get("Vbi_qatk_V", 1.113))
    opa = int(data.orbs_per_atom or 10)
    n_lead = int(data.metadata["n_lead_orbitals"])
    n_atoms = data.H_device.shape[0] // opa
    print(f"  Ef={Ef:+.4f}, Vbi={Vbi:.3f}, n_atoms={n_atoms}, n_lead={n_lead}")

    phi_qatk_atom_V = np.load(DATA / "phi_qatk_atom_V.npy").astype(float)
    n_qatk_atom = np.load(DATA / "mulliken_qatk_per_atom.npy").astype(float)

    Vbi_eff = float(phi_qatk_atom_V[-8:].mean()
                    - phi_qatk_atom_V[:8].mean())
    print(f"  Vbi_eff (R_avg - L_avg) = {Vbi_eff:.4f}")

    phi_orb_V_abs = np.repeat(phi_qatk_atom_V, opa)
    # Toggle: GAUGE = "centered" (phi - Vbi/2) or "absolute" (phi - 0)
    import os as _os
    GAUGE = _os.environ.get("GAUGE", "centered")
    if GAUGE == "centered":
        phi_orb_centered_eV = (phi_orb_V_abs - 0.5 * Vbi_eff).astype(np.complex128)
    elif GAUGE == "absolute":
        phi_orb_centered_eV = phi_orb_V_abs.astype(np.complex128)
    else:
        raise ValueError(f"GAUGE={GAUGE} not in (centered, absolute)")
    print(f"  GAUGE={GAUGE}: phi_orb range = "
          f"[{np.real(phi_orb_centered_eV).min():+.4f}, "
          f"{np.real(phi_orb_centered_eV).max():+.4f}] eV")

    H_dev_k = np.load(DATA / "H_device_kstack.npy")
    S_dev_k = np.load(DATA / "S_device_kstack.npy")
    kw = np.load(DATA / "kweights_xy.npy").astype(float)
    n_k = H_dev_k.shape[0]

    # Ozaki contour M=64
    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    print(f"  Ozaki M=64: {cE.size} poles, "
          f"Im(E) = [{cE.imag.min():.3f}, {cE.imag.max():.3f}] eV")

    # Build Berkeley Sancho-Rubio leads from H_eff (CENTERED gauge for now;
    # we use side='right' for BOTH L and R lead, since for L the docstring
    # default 'left' was actually backward -- empirical Sigma_L vs QATK
    # comparison showed Berkeley with side='right' gives Gamma_L ~303 vs
    # QATK 293 (within 3%) but side='left' gives Gamma_L ~2.7 (totally
    # wrong).
    from lead_self_energy import SanchoRubioLead
    print(f"\n  Building Berkeley SR leads at each k-point "
          f"(centered gauge; both L,R using side='right')...")
    sigL_brk = np.empty((n_k, cE.size, n_lead, n_lead), dtype=np.complex128)
    sigR_brk = np.empty((n_k, cE.size, n_lead, n_lead), dtype=np.complex128)
    t0 = time.time()
    for ik in range(n_k):
        H_eff_k = _atomic_shift_diag(H_dev_k[ik], phi_orb_centered_eV)
        S_k = np.asarray(S_dev_k[ik], dtype=np.complex128)
        n = n_lead
        sl_left = SanchoRubioLead(
            H00=H_eff_k[:n, :n],
            H01=H_eff_k[n:2*n, :n],
            H10=H_eff_k[:n, n:2*n],
            S00=S_k[:n, :n], S01=S_k[n:2*n, :n], S10=S_k[:n, n:2*n])
        sl_right = SanchoRubioLead(
            H00=H_eff_k[-n:, -n:],
            H01=H_eff_k[-2*n:-n, -n:],
            H10=H_eff_k[-n:, -2*n:-n],
            S00=S_k[-n:, -n:], S01=S_k[-2*n:-n, -n:], S10=S_k[-n:, -2*n:-n])
        for iE, z in enumerate(cE):
            sigL_brk[ik, iE] = sl_left.self_energy(z, side="right")
            sigR_brk[ik, iE] = sl_right.self_energy(z, side="right")
        if (ik + 1) % 4 == 0:
            print(f"    k {ik+1}/{n_k} done, "
                  f"elapsed {time.time()-t0:.1f}s")
    print(f"  Berkeley SR Sigma: {time.time()-t0:.1f}s total")

    # Compute density with Berkeley Sigma
    print(f"\n  Computing density (Berkeley SR Sigma + Ozaki M=64 + centered)...")
    n_orb_acc = np.zeros(H_dev_k.shape[1], dtype=float)
    t0 = time.time()
    for ik in range(n_k):
        H_eff = _atomic_shift_diag(H_dev_k[ik], phi_orb_centered_eV)
        S = np.asarray(S_dev_k[ik], dtype=np.complex128)
        n_orb = upper_arc_equilibrium_population_recursive(
            H_eff, S,
            sigma_fn=lambda *a, **kw_: (_ for _ in ()).throw(
                RuntimeError("fallback should not be called")),
            contour_E=cE, contour_weights=cw,
            eta=0.0,
            population_model="mulliken",
            SL_arc_cache=sigL_brk[ik], SR_arc_cache=sigR_brk[ik],
            hermitise=True,
            baseline_per_orbital=oc.baseline_per_orbital,
        )
        n_orb_acc += float(kw[ik]) * n_orb
    print(f"  density: {time.time()-t0:.1f}s, sum_orb = {n_orb_acc.sum()*2:.4f}")
    n_brk = 2.0 * n_orb_acc.reshape(n_atoms, opa).sum(axis=1)
    print(f"  sum(n_atom) = {n_brk.sum():.4f} (target {n_qatk_atom.sum():.4f})")

    # Save and print per-atom comparison
    np.save(ROOT / "device_sims/diagnostics/probe_qatk_ozaki_brkSig.npy",
            n_brk)

    z_atom = np.asarray(data.coords_all)[:, data.contact_axis]
    err_brk = (n_brk - n_qatk_atom) * 1000  # me/atom
    print(f"\n  Per-atom comparison (Berkeley SR Sigma):")
    print(f"  {'atom':>4s} {'z[A]':>8s} {'phi':>7s} "
          f"{'qatk':>8s} {'us':>8s} {'err[me]':>10s}")
    for i in list(range(8)) + list(range(48,56)) + list(range(96,104)):
        print(f"  {i:>4d} {z_atom[i]:>8.2f} {phi_qatk_atom_V[i]:>7.3f} "
              f"{n_qatk_atom[i]:>8.4f} {n_brk[i]:>8.4f} {err_brk[i]:>10.3f}")
    print(f"\n  MAX |err| = {np.max(np.abs(err_brk)):.2f} me/atom on atom "
          f"{int(np.argmax(np.abs(err_brk)))}")
    print(f"  Top 8 worst atoms:")
    order = np.argsort(np.abs(err_brk))[::-1]
    for i in order[:8]:
        print(f"    atom {i}: z={z_atom[i]:.2f}, "
              f"phi={phi_qatk_atom_V[i]:+.3f}, err={err_brk[i]:+.2f} me")


if __name__ == "__main__":
    main()
