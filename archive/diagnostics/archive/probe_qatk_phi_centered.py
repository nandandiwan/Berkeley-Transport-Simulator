"""Test: feed QATK's converged phi(z) into our NEGF in CENTERED GAUGE.

The earlier ``probe_qatk_phi_negf.py`` ran in QATK's native gauge
(shift_L=0, shift_R=+V_bi). Our SCF runs in the CENTERED gauge
(shift_L=-V_bi/2, shift_R=+V_bi/2). For a fully gauge-invariant NEGF
the two should give identical n(z), but our SCF is converging to a
different fixed point than QATK so a calibration test is in order.

What this script does:

    1. Load QATK's converged phi(z) (data file: phi_qatk_atom_V.npy)
    2. Construct two phi_orb profiles:
       (A) QATK gauge:  phi_qatk_atom (raw)
       (B) Centered:    phi_qatk_atom - V_bi_qatk/2
    3. For each gauge, run NEGF over 16 transverse k-points with
       matching energy_shift_L,R and compare n_atom_total to QATK's
       converged Mulliken n.
    4. Report INTERIOR vs EXTENSION region averages so we can
       pinpoint where the SCF undershoot lives.

Pinning is NOT applied here -- we want raw NEGF density so we can see
exactly what the device NEGF returns on the interior atoms.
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


def run_negf_at_phi(*, phi_orb_V, energy_shift_L, energy_shift_R,
                    H_dev_k, S_dev_k, kw, n_lead, Ef,
                    contour_E, contour_w, E_min, E_max, n_pts, eta,
                    label="run"):
    n_orb_acc = np.zeros(H_dev_k.shape[1], dtype=float)
    n_k = H_dev_k.shape[0]
    phi_orb_V0 = phi_orb_V / V0
    t0 = time.time()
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
            print(f"    [{label}] k={ik+1:>2}/{n_k}  "
                  f"elapsed={time.time()-t0:.1f}s  "
                  f"sum(n)={n_orb_acc.sum():.4f}")
    return n_orb_acc


def main():
    DATA = ROOT / "DFT_data/TB_pn_junction_2e19"
    print(f"loading QATK reference data from {DATA.name}")
    data = load_pn_junction_data(str(DATA))
    Ef = float(data.metadata["fermi_level_eV"])
    Vbi_qatk = float(data.metadata.get("Vbi_qatk_V", 1.113))
    opa = int(data.orbs_per_atom or 10)
    n_lead = int(data.metadata["n_lead_orbitals"])
    n_atoms = data.H_device.shape[0] // opa
    print(f"  N_orb={data.H_device.shape[0]}, n_atoms={n_atoms}, opa={opa}")
    print(f"  Ef={Ef:+.4f} eV, V_bi_qatk={Vbi_qatk:.3f} V")

    phi_qatk_atom = np.load(DATA / "phi_qatk_atom_V.npy").astype(float)
    n_qatk_atom = np.load(DATA / "mulliken_qatk_per_atom.npy").astype(float)
    coords = np.asarray(data.coords_all, dtype=float)
    z_atom = coords[:, data.contact_axis]

    H_dev_k = np.load(DATA / "H_device_kstack.npy")
    S_dev_k = np.load(DATA / "S_device_kstack.npy")
    kw = np.load(DATA / "kweights_xy.npy").astype(float)
    n_k = H_dev_k.shape[0]
    print(f"  k-resolved NEGF: {n_k} k-points")

    # Same contour as the SCF: [Ef-15, Ef+1], 128 pts upper-arc, eta=1e-3
    E_min = Ef - 15.0
    E_max = Ef + 1.0
    n_pts = 128
    eta = 1.0e-3
    contour = SemicircleContour(E_min, E_max, n_points=n_pts)
    contour_E, contour_w = contour.points_and_weights()
    print(f"  contour: {n_pts} pts on semicircle [{E_min:.3f}, {E_max:.3f}] eV "
          f"(eta={eta:.0e})")

    common = dict(
        H_dev_k=H_dev_k, S_dev_k=S_dev_k, kw=kw, n_lead=n_lead, Ef=Ef,
        contour_E=contour_E, contour_w=contour_w,
        E_min=E_min, E_max=E_max, n_pts=n_pts, eta=eta,
    )

    # ---- Run A: QATK gauge ----
    print(f"\n[A] QATK gauge: phi_orb = phi_qatk (L=0, R=+{Vbi_qatk:.3f}), "
          f"shift_L=0, shift_R=+{Vbi_qatk:.3f}")
    phi_orb_A = np.repeat(phi_qatk_atom, opa)
    n_orb_A = run_negf_at_phi(
        phi_orb_V=phi_orb_A,
        energy_shift_L=0.0,
        energy_shift_R=Vbi_qatk,
        label="QATK", **common)

    # ---- Run B: Centered gauge ----
    phi_qatk_centered = phi_qatk_atom - 0.5 * Vbi_qatk
    print(f"\n[B] Centered gauge: phi_orb = phi_qatk - V_bi/2 "
          f"(L={-Vbi_qatk/2:+.3f}, R={+Vbi_qatk/2:+.3f}), "
          f"shift_L={-Vbi_qatk/2:+.3f}, shift_R={+Vbi_qatk/2:+.3f}")
    phi_orb_B = np.repeat(phi_qatk_centered, opa)
    n_orb_B = run_negf_at_phi(
        phi_orb_V=phi_orb_B,
        energy_shift_L=-0.5 * Vbi_qatk,
        energy_shift_R=+0.5 * Vbi_qatk,
        label="centered", **common)

    # Sum to atoms (per spin) and convert to per-atom-total (×2)
    nA_per_spin = n_orb_A.reshape(n_atoms, opa).sum(axis=1)
    nB_per_spin = n_orb_B.reshape(n_atoms, opa).sum(axis=1)
    nA_total = 2.0 * nA_per_spin
    nB_total = 2.0 * nB_per_spin

    print(f"\n====== RESULTS ======")
    print(f"{'method':<14s} {'n_min':>10s} {'n_max':>10s} {'sum(n)':>14s}")
    print(f"{'QATK ref':<14s} {n_qatk_atom.min():10.6f} "
          f"{n_qatk_atom.max():10.6f} {n_qatk_atom.sum():14.4f}")
    print(f"{'(A) QATK gge':<14s} {nA_total.min():10.6f} "
          f"{nA_total.max():10.6f} {nA_total.sum():14.4f}")
    print(f"{'(B) centered':<14s} {nB_total.min():10.6f} "
          f"{nB_total.max():10.6f} {nB_total.sum():14.4f}")
    print(f"{'(A)-(B) diff':<14s} {(nA_total - nB_total).min():10.6f} "
          f"{(nA_total - nB_total).max():10.6f}")

    # Per-region comparison
    z_min = z_atom.min()
    regions = [
        ("L_ext (0-7)",       np.arange(0, 8)),
        ("L_buf (8-15)",      np.arange(8, 16)),
        ("p-bulk-mid (16-39)",np.arange(16, 40)),
        ("p-bulk-deep (40-49)",np.arange(40, 50)),
        ("junction (50-55)",  np.arange(50, 56)),
        ("n-bulk-deep (60-79)",np.arange(60, 80)),
        ("R_buf (88-95)",     np.arange(88, 96)),
        ("R_ext (96-103)",    np.arange(96, 104)),
    ]
    print(f"\n  Per-region per-atom averages (n - 4.0, x 1e5):")
    print(f"  {'region':<22s} {'QATK':>9s} {'(A) QATK gge':>14s} "
          f"{'(B) centered':>14s} {'(A)-QATK':>10s} {'(B)-QATK':>10s}")
    for label, idx in regions:
        nq = (n_qatk_atom[idx] - 4.0).mean() * 1e5
        nA = (nA_total[idx]   - 4.0).mean() * 1e5
        nB = (nB_total[idx]   - 4.0).mean() * 1e5
        dA = (nA_total[idx] - n_qatk_atom[idx]).mean() * 1e5
        dB = (nB_total[idx] - n_qatk_atom[idx]).mean() * 1e5
        print(f"  {label:<22s} {nq:+9.2f} {nA:+14.2f} {nB:+14.2f} "
              f"{dA:+10.2f} {dB:+10.2f}")

    # Save artifact for later plotting
    out = ROOT / "device_sims/diagnostics/probe_qatk_phi_centered.npz"
    np.savez(out,
             z_atom=z_atom,
             phi_qatk_atom_V=phi_qatk_atom,
             n_qatk_atom_total=n_qatk_atom,
             n_atom_total_qatk_gauge=nA_total,
             n_atom_total_centered=nB_total,
             Ef_eV=Ef,
             Vbi_qatk_V=Vbi_qatk)
    print(f"\n  saved -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
