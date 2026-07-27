"""Quick test: SemicircleContour vs DoubleContour at QATK's converged phi.

Setup (matches SCF):
  * CENTERED gauge: energy_shift_L = -V_bi/2, energy_shift_R = +V_bi/2
  * phi_centered = phi_qatk_atom_V - V_bi/2 (translates QATK's L=0 frame)
  * Same H_device_kstack, same Sancho-Rubio Sigma, same eta=1e-3
  * mu_L = mu_R = Ef (equilibrium)

Runs THREE density calculations and compares to QATK Mulliken:

    A. SemicircleContour 128 pts   <- what the SCF currently uses
    B. SemicircleContour 256 pts   <- finer grid sanity
    C. DoubleContour (arc=64 + real=64) with explicit Fermi tail

The hypothesis is:
  * If A matches QATK to ~1e-4 e/atom and the SCF still drifts, the
    contour is fine and the issue is elsewhere (mixing / pin / ...).
  * If A undershoots/overshoots vs QATK by ~1e-3 e/atom and B is
    similar, more contour points alone won't fix it.
  * If C is much closer to QATK than A or B, finite-T treatment is
    the missing piece -> upgrade SCF to DoubleContour.

Runtime: ~3 min/density on negf_env (16 k-points, 128-pt contour).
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
from lead_self_energy import sancho_rubio_leads_from_device_blocks
from energy_integration import SemicircleContour, DoubleContour
from negf_si import (
    upper_arc_equilibrium_population_recursive,
    effective_hamiltonian_with_potential,
)
from negf_functions import V0, KT


def _density_for_contour(
    contour_E, contour_w, name,
    H_dev_k, S_dev_k, kw, n_atoms, opa,
    phi_orb_V0, eta_negf, energy_shift_L, energy_shift_R,
    n_lead,
):
    print(f"\n  Computing density: {name}  (n_E={contour_E.size})")
    t0 = time.time()
    n_orb_acc = np.zeros(H_dev_k.shape[1], dtype=float)
    n_k = H_dev_k.shape[0]
    for ik in range(n_k):
        sancho = sancho_rubio_leads_from_device_blocks(
            contour_E, H_dev_k[ik], S_dev_k[ik], n_lead)
        sigma_fn = sancho.sigma_fn()

        def shifted_sigma(z, lead="L"):
            if lead == "L":
                return sigma_fn(z + energy_shift_L, "L")
            return sigma_fn(z + energy_shift_R, "R")

        H_eff = effective_hamiltonian_with_potential(
            H_dev_k[ik], S_dev_k[ik], phi_orb_V0)
        S = np.asarray(S_dev_k[ik], dtype=np.complex128)
        n_orb_k = upper_arc_equilibrium_population_recursive(
            H_eff, S, shifted_sigma, contour_E, contour_w,
            eta=eta_negf, population_model="mulliken",
        )
        n_orb_acc += float(kw[ik]) * np.asarray(n_orb_k, dtype=float)
        if (ik + 1) % 4 == 0:
            print(f"    k {ik+1:>2}/{n_k}, elapsed {time.time()-t0:.1f}s")
    n_atom_per_spin = n_orb_acc.reshape(n_atoms, opa).sum(axis=1)
    n_atom_total = 2.0 * n_atom_per_spin
    print(f"  done in {time.time()-t0:.1f}s, sum(n)={n_atom_total.sum():.4f}")
    return n_atom_total


def main():
    DATA = ROOT / "DFT_data/TB_pn_junction_2e19"
    print(f"loading QATK reference data from {DATA.name}")
    data = load_pn_junction_data(str(DATA))
    Ef = float(data.metadata["fermi_level_eV"])
    Vbi_qatk = float(data.metadata.get("Vbi_qatk_V", 1.113))
    opa = int(data.orbs_per_atom or 10)
    n_lead = int(data.metadata["n_lead_orbitals"])
    n_atoms = data.H_device.shape[0] // opa
    print(f"  Ef={Ef:+.4f} eV, V_bi_qatk={Vbi_qatk:.3f} V, "
          f"opa={opa}, n_lead={n_lead}, kT={KT*1000:.2f} meV")

    phi_qatk_atom_V = np.load(DATA / "phi_qatk_atom_V.npy").astype(float)
    n_qatk_atom = np.load(DATA / "mulliken_qatk_per_atom.npy").astype(float)

    # CENTERED gauge:
    phi_centered = phi_qatk_atom_V - 0.5 * Vbi_qatk
    energy_shift_L = -0.5 * Vbi_qatk
    energy_shift_R = +0.5 * Vbi_qatk
    phi_orb_V = np.repeat(phi_centered, opa)
    phi_orb_V0 = phi_orb_V / V0

    print(f"\n  CENTERED gauge:")
    print(f"  energy_shift_L = {energy_shift_L:+.4f} V")
    print(f"  energy_shift_R = {energy_shift_R:+.4f} V")
    print(f"  phi_centered range = [{phi_centered.min():+.4f}, "
          f"{phi_centered.max():+.4f}] V")

    H_dev_k = np.load(DATA / "H_device_kstack.npy")
    S_dev_k = np.load(DATA / "S_device_kstack.npy")
    kw = np.load(DATA / "kweights_xy.npy").astype(float)
    n_k = H_dev_k.shape[0]
    print(f"  k-grid: {n_k} pts, sum(kw)={kw.sum():.4f}")

    eta_negf = 1.0e-3
    E_min = Ef - 15.0
    E_max = Ef + 1.0

    # -------- A. SemicircleContour 128 pts --------
    contA = SemicircleContour(E_min, E_max, n_points=128)
    A_E, A_w = contA.points_and_weights()
    nA = _density_for_contour(
        A_E, A_w, "SemicircleContour 128",
        H_dev_k, S_dev_k, kw, n_atoms, opa,
        phi_orb_V0, eta_negf, energy_shift_L, energy_shift_R, n_lead,
    )

    # -------- B. SemicircleContour 256 pts --------
    contB = SemicircleContour(E_min, E_max, n_points=256)
    B_E, B_w = contB.points_and_weights()
    nB = _density_for_contour(
        B_E, B_w, "SemicircleContour 256",
        H_dev_k, S_dev_k, kw, n_atoms, opa,
        phi_orb_V0, eta_negf, energy_shift_L, energy_shift_R, n_lead,
    )

    # -------- C. DoubleContour (arc=64 + real=64) --------
    contC = DoubleContour(
        E_min=E_min, mu=Ef, kT=KT,
        n_pts_arc=64, n_pts_real=64,
        n_kT_below=5.0, n_kT_above=20.0,
        eta_real=1.0e-3, apply_fermi_on_arc=True,
    )
    C_E, C_w = contC.points_and_weights()
    nC = _density_for_contour(
        C_E, C_w, "DoubleContour 64+64",
        H_dev_k, S_dev_k, kw, n_atoms, opa,
        phi_orb_V0, eta_negf, energy_shift_L, energy_shift_R, n_lead,
    )

    # -------- Comparison report --------
    print("\n  ====== SUMMARY ======")
    print(f"  QATK reference: range "
          f"[{n_qatk_atom.min():.6f}, {n_qatk_atom.max():.6f}], "
          f"mean={n_qatk_atom.mean():.6f}")
    for name, nx in [("Semi 128", nA), ("Semi 256", nB), ("DoubleC 64+64", nC)]:
        d = nx - n_qatk_atom
        print(f"  {name:<14s}: range "
              f"[{nx.min():.6f}, {nx.max():.6f}], mean={nx.mean():.6f}; "
              f"max|diff|={np.max(np.abs(d)):.4e}, "
              f"RMS={np.sqrt(np.mean(d**2)):.4e}, "
              f"<diff>={np.mean(d):+.4e}")

    z_atom = np.asarray(data.coords_all)[:, data.contact_axis]
    z_min = z_atom.min()
    regions = [
        ("L extension (z<10)",      list(range(8))),
        ("p-bulk near (z=10-30)",   [i for i in range(n_atoms)
                                     if 10.0 + z_min < z_atom[i] <= 30.0 + z_min]),
        ("p-bulk deep (z=30-50)",   [i for i in range(n_atoms)
                                     if 30.0 + z_min < z_atom[i] <= 50.0 + z_min]),
        ("junction (z=65-75)",      [i for i in range(n_atoms)
                                     if 65.0 + z_min < z_atom[i] <= 75.0 + z_min]),
        ("n-bulk deep (z=85-110)",  [i for i in range(n_atoms)
                                     if 85.0 + z_min < z_atom[i] <= 110.0 + z_min]),
        ("n-bulk near (z=110-130)", [i for i in range(n_atoms)
                                     if 110.0 + z_min < z_atom[i] <= 130.0 + z_min]),
        ("R extension (z>130)",     list(range(96, 104))),
    ]
    print("\n  Per-region (mean per atom; me/atom = milli-electrons):")
    print(f"  {'region':<26s} {'QATK':>10s} {'Semi128':>10s} "
          f"{'Semi256':>10s} {'DC64+64':>10s}  | "
          f"{'(A-Q)me':>9s} {'(B-Q)me':>9s} {'(C-Q)me':>9s}")
    for label, idx in regions:
        idx = np.asarray(idx, dtype=int)
        if idx.size == 0:
            continue
        nq = n_qatk_atom[idx].mean()
        a = nA[idx].mean()
        b = nB[idx].mean()
        c = nC[idx].mean()
        print(f"  {label:<26s} {nq:10.6f} {a:10.6f} {b:10.6f} {c:10.6f}  | "
              f"{(a-nq)*1000:+9.4f} {(b-nq)*1000:+9.4f} {(c-nq)*1000:+9.4f}")

    out = ROOT / "device_sims/diagnostics/probe_double_contour_centered.npz"
    np.savez(
        out,
        z_atom=z_atom,
        n_qatk_atom=n_qatk_atom,
        phi_centered_atom_V=phi_centered,
        Ef_eV=Ef, Vbi_qatk_V=Vbi_qatk,
        n_semi128=nA, n_semi256=nB, n_dc=nC,
    )
    print(f"\n  saved -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
