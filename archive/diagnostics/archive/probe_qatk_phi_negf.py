"""Test: feed QATK's converged phi(z) into our NEGF; check if we recover n(z).

This is the user-suggested closed-loop check: if our device NEGF is
consistent with QATK's, then evaluating it at QATK's converged
electrostatic potential should reproduce QATK's converged Mulliken
density (within numerical precision of the contour integration).

Setup mirrors ``silicon_pn_equilibrium.py``'s SCF iterations exactly:
    * k-resolved NEGF over the 16 transverse k-points
    * Sancho-Rubio Sigma_L, Sigma_R built from H_device_kstack[ik][:n_lead, :n_lead]
      and the inter-PL coupling, matching the SCF
    * mu_L = mu_R = QATK Ef
    * energy_shift_L/R = QATK's bulk-lead phi (0.0 and +V_bi)
    * 128-pt upper-arc contour from Ef-15 to Ef+1
    * eta = 1e-3

We deliberately do NOT apply the extension density pin so the raw
NEGF density is what's reported; the comparison to QATK then tells
us whether NEGF (without any post-processing) reproduces the doped
extension density on its own.

If the answer is "yes": the SCF dynamics are the only convergence
issue and the QATK phi is a fixed point of our NEGF map; we can
iterate from it to verify.

If the answer is "no, NEGF undershoots": the Sigma-shift / contour /
eta convention differs from QATK in some quantitative way, and
that difference is the source of the boundary spike we keep seeing.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from si_data import load_pn_junction_data, extension_atom_indices_from_metadata
from lead_self_energy import sancho_rubio_leads_from_device_blocks
from negf_si import negf_density_si_contour
from energy_integration import SemicircleContour
from negf_functions import V0


def main():
    DATA = ROOT / "DFT_data/TB_pn_junction_2e19"
    print(f"loading QATK reference data from {DATA.name}")
    data = load_pn_junction_data(str(DATA))
    Ef = float(data.metadata["fermi_level_eV"])
    Vbi_qatk = float(data.metadata.get("Vbi_qatk_V", 1.113))
    opa = int(data.orbs_per_atom or 10)
    n_lead = int(data.metadata["n_lead_orbitals"])
    n_atoms = data.H_device.shape[0] // opa
    print(f"  N_orb={data.H_device.shape[0]}, n_atoms={n_atoms}, "
          f"opa={opa}, n_lead={n_lead}")
    print(f"  Ef={Ef:+.4f} eV, V_bi_qatk={Vbi_qatk:.3f} V")

    phi_qatk_atom_V = np.load(DATA / "phi_qatk_atom_V.npy").astype(float)
    n_qatk_atom = np.load(DATA / "mulliken_qatk_per_atom.npy").astype(float)
    coords = np.asarray(data.coords_all, dtype=float)
    z_atom = coords[:, data.contact_axis]

    # In QATK's convention the L bulk is grounded (~0 V) and the R bulk
    # sits at +V_bi. We use that convention here to match QATK exactly:
    # the lead Sigma shifts are 0 V and +V_bi V, and the device phi_orb
    # is the QATK profile broadcast to orbitals.
    energy_shift_L = 0.0
    energy_shift_R = Vbi_qatk
    print(f"\n  Using QATK convention:")
    print(f"  energy_shift_L = {energy_shift_L:+.4f} V (L bulk grounded)")
    print(f"  energy_shift_R = {energy_shift_R:+.4f} V (R bulk at +V_bi)")
    print(f"  phi_qatk range = [{phi_qatk_atom_V.min():+.4f}, "
          f"{phi_qatk_atom_V.max():+.4f}] V")

    phi_orb_V = np.repeat(phi_qatk_atom_V, opa)
    phi_orb_V0 = phi_orb_V / V0   # NEGF wants phi in V0 units

    # k-resolved device blocks (per ``silicon_pn_equilibrium.py``)
    H_dev_k = np.load(DATA / "H_device_kstack.npy")
    S_dev_k = np.load(DATA / "S_device_kstack.npy")
    kw = np.load(DATA / "kweights_xy.npy").astype(float)
    n_k = H_dev_k.shape[0]
    print(f"\n  k-resolved NEGF: {n_k} transverse k-points, "
          f"sum(kweights)={kw.sum():.4f}")

    # Same contour as the SCF: [Ef-15, Ef+1], 128 pts upper-arc, eta=1e-3
    E_min = Ef - 15.0
    E_max = Ef + 1.0
    n_pts = 128
    eta = 1.0e-3
    contour = SemicircleContour(E_min, E_max, n_points=n_pts)
    contour_E, contour_w = contour.points_and_weights()
    print(f"  contour: {n_pts} pts on semicircle [{E_min:.3f}, {E_max:.3f}] eV  "
          f"(eta={eta:.0e})")

    print(f"\n  Looping NEGF over {n_k} k-points at QATK's phi(z)...")
    t0 = time.time()
    n_orb_acc = np.zeros(H_dev_k.shape[1], dtype=float)
    for ik in range(n_k):
        sancho_k = sancho_rubio_leads_from_device_blocks(
            contour_E, H_dev_k[ik], S_dev_k[ik], n_lead)
        sigma_k = sancho_k.sigma_fn()
        n_k_orb, _, _, _ = negf_density_si_contour(
            phi_orb=phi_orb_V0,
            mu_L=Ef, mu_R=Ef,
            sigma_fn=sigma_k,
            H_dev=H_dev_k[ik], S_dev=S_dev_k[ik],
            E_window=(E_min, E_max),
            eta=eta,
            contour_center=0.5 * (E_min + E_max),
            contour_radius=0.5 * (E_max - E_min),
            contour_points=n_pts,
            contour_E=contour_E,
            contour_weights=contour_w,
            mu_ref=Ef,
            energy_shift_L=energy_shift_L,
            energy_shift_R=energy_shift_R,
            equilibrium_method="upper_arc",
            n_workers=1,
            verbose=False,
        )
        n_orb_acc += float(kw[ik]) * n_k_orb
        if (ik + 1) % 4 == 0 or ik == n_k - 1:
            print(f"    k={ik+1:>2}/{n_k}  elapsed={time.time()-t0:.1f}s  "
                  f"sum(n)={n_orb_acc.sum():.4f}")
    n_orb = n_orb_acc

    # Sum to atoms (per spin -> per atom total = 2*per-spin sum-over-orbs)
    n_atom_per_spin = n_orb.reshape(n_atoms, opa).sum(axis=1)
    n_atom_total = 2.0 * n_atom_per_spin

    print(f"\n  ====== RESULTS ======")
    print(f"  QATK n_atom_total range: "
          f"[{n_qatk_atom.min():.6f}, {n_qatk_atom.max():.6f}]  "
          f"mean={n_qatk_atom.mean():.6f}")
    print(f"  ours n_atom_total range: "
          f"[{n_atom_total.min():.6f}, {n_atom_total.max():.6f}]  "
          f"mean={n_atom_total.mean():.6f}")

    diff = n_atom_total - n_qatk_atom
    print(f"\n  ||ours - QATK||_inf = {np.max(np.abs(diff)):.4e} e/atom")
    print(f"  ||ours - QATK||_rms = {np.sqrt(np.mean(diff**2)):.4e} e/atom")
    print(f"  signed mean diff    = {np.mean(diff):+.4e} e/atom")

    print()
    print(f"  Per-region comparison (mean per atom, total electrons):")
    print(f"  {'region':<24s} {'QATK':>10s} {'ours':>10s} {'diff (me)':>12s}")
    ext_pair = extension_atom_indices_from_metadata(data)
    L_ext, R_ext = ext_pair
    L_ext = list(map(int, L_ext))
    R_ext = list(map(int, R_ext))
    z_min = z_atom.min()
    interior_p = [i for i in range(n_atoms)
                  if z_atom[i] >= z_atom[L_ext[-1]] + 1.0
                  and z_atom[i] <= 65.0 + z_min]
    interior_n = [i for i in range(n_atoms)
                  if z_atom[i] >= 75.0 + z_min
                  and z_atom[i] <= z_atom[R_ext[0]] - 1.0]
    regions = [
        ("L extension (z<10)", L_ext),
        ("p-bulk (z=10-50)", [i for i in range(n_atoms)
                              if z_atom[L_ext[-1]] + 1.0 <= z_atom[i] <= 50 + z_min]),
        ("p-bulk deep (z=30-50)", [i for i in range(n_atoms)
                                    if 30 + z_min <= z_atom[i] <= 50 + z_min]),
        ("junction (z=65-75)", [i for i in range(n_atoms)
                                 if 65 + z_min <= z_atom[i] <= 75 + z_min]),
        ("n-bulk deep (z=85-110)", [i for i in range(n_atoms)
                                     if 85 + z_min <= z_atom[i] <= 110 + z_min]),
        ("R extension (z>130)", R_ext),
    ]
    for label, idx in regions:
        idx = np.asarray(idx, dtype=int)
        if idx.size == 0:
            continue
        nq = n_qatk_atom[idx].mean()
        no = n_atom_total[idx].mean()
        print(f"  {label:<24s} {nq:10.6f} {no:10.6f} "
              f"{(no-nq)*1000:+12.4f}")

    out = ROOT / "device_sims/diagnostics/probe_qatk_phi_negf.npz"
    np.savez(
        out,
        z_atom=z_atom,
        phi_qatk_atom_V=phi_qatk_atom_V,
        n_qatk_atom_total=n_qatk_atom,
        n_ours_atom_total=n_atom_total,
        Ef_eV=Ef,
        Vbi_qatk_V=Vbi_qatk,
    )
    print(f"\n  saved -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
