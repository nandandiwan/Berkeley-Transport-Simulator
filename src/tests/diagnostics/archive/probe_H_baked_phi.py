"""
Diagnose whether H_device_kstack.npy has the QATK-converged Hartree
potential baked into its on-site (atomic-block-diagonal) terms.

Strategy:
  - Take H_dev_k[0] (k=0 representative).
  - Compute, for each atom a, the Hermitian on-site block trace / 10
    (= average orbital on-site energy at atom a).
  - Plot vs. z and vs. phi_qatk_atom_V.

If the on-site energies are FLAT (independent of atom z) -> H_device
has NO converged phi baked in. Berkeley's "H[diag] -= phi_orb_cen"
recovery is the right thing to do.

If the on-site energies track phi_qatk(z) (linear with slope ~+1 V/V
in eV / atom) -> H_device has phi BAKED IN. Berkeley would then
DOUBLE-COUNT phi by adding phi_orb_cen on top. The fix is either to
remove phi_qatk from H_device first, or to set phi_orb_cen=0 in NEGF
and let H_device drive the result.

We also report a few sentinel atoms (0, 7, 51, 96, 103) and compare
the on-site difference (atom 0 - atom 51) to phi_qatk(0) - phi_qatk(51)
in eV - this is the smoking-gun ratio:
    if ~ 0    -> H is bare bulk
    if ~ -1   -> H has -e * phi convention baked in (electron energy)
    if ~ +1   -> H has +e * phi convention baked in (potential not energy)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR = ROOT / "tests" / "diagnostics"

OPA = 10
ORBITAL_LABELS = ['s', 'px', 'py', 'pz',
                  'dxy', 'dyz', 'dzx', 'dx2y2', 'dz2', 's*']


def main():
    print("=" * 76)
    print("H_device on-site diagnostic: is the converged Hartree baked in?")
    print("=" * 76)

    Hk = np.load(DATA_DIR / "H_device_kstack.npy")  # (n_k, N, N)
    Sk = np.load(DATA_DIR / "S_device_kstack.npy")
    kweights = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    phi_qatk_atom = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    z_atom = np.load(DATA_DIR / "central_coords_angstrom.npy")[:, 2]

    n_k, n_orb, _ = Hk.shape
    n_atoms = n_orb // OPA
    print(f"  H_dev_k shape : {Hk.shape}")
    print(f"  n_atoms = {n_atoms}, opa = {OPA}, n_k = {n_k}")

    # Average over k weights to get an effective on-site Hamiltonian
    H_avg = np.zeros((n_orb, n_orb), dtype=np.complex128)
    S_avg = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for ik in range(n_k):
        H_avg += float(kweights[ik]) * Hk[ik]
        S_avg += float(kweights[ik]) * Sk[ik]
    print(f"  ||Im(H_avg)||_F = {np.linalg.norm(H_avg.imag):.3e} "
          f"(should be ~0 for a real PN-junction)")
    H_real = H_avg.real
    S_real = S_avg.real

    # Per-atom on-site energy: E_a = (1/Tr S_aa) * Tr(H_aa @ S_aa^-1)?
    # For a non-orthogonal basis, the meaningful "atomic on-site" is
    # the diagonal of H_aa, weighted by S_aa diagonal. Simpler: per-orbital
    # on-site is (H_aa)_mu_mu / (S_aa)_mu_mu in the on-site sense.
    # But since S is identity per-atom (we verified S off-block = 0),
    # actually S_aa is the intra-atomic overlap (≠ identity for sp3d5s*).
    # For a global "atom on-site" use: E_a = trace(H_aa) / 10.
    onsite_per_atom = np.zeros(n_atoms)
    onsite_per_orbital = np.zeros((n_atoms, OPA))
    s_diag_per_orbital = np.zeros((n_atoms, OPA))
    for a in range(n_atoms):
        s = a * OPA
        e = s + OPA
        Haa = H_real[s:e, s:e]
        Saa = S_real[s:e, s:e]
        onsite_per_atom[a] = np.trace(Haa) / OPA
        onsite_per_orbital[a, :] = np.diag(Haa)
        s_diag_per_orbital[a, :] = np.diag(Saa)

    # ---- Smoking-gun stats ------------------------------------------
    a_ref = 51            # near junction center (~mid-device bulk)
    print(f"\n  Reference atom for comparisons: atom {a_ref}, "
          f"z={z_atom[a_ref]:.3f} A, phi_qatk={phi_qatk_atom[a_ref]:+.6f} V")
    print(f"  {'a':>3s} {'z(A)':>8s} {'phi(V)':>10s} "
          f"{'<onsite>(eV)':>14s} {'d_onsite':>12s} "
          f"{'(d_onsite)/(d_phi)':>20s}")
    for a in [0, 1, 2, 5, 7, 25, 51, 75, 96, 100, 103]:
        d_phi = phi_qatk_atom[a] - phi_qatk_atom[a_ref]
        d_E = onsite_per_atom[a] - onsite_per_atom[a_ref]
        ratio = d_E / d_phi if abs(d_phi) > 1e-9 else float('nan')
        print(f"    {a:>3d} {z_atom[a]:>8.3f} {phi_qatk_atom[a]:>+10.6f} "
              f"{onsite_per_atom[a]:>14.6f} {d_E:>+12.6f} "
              f"{ratio:>20.6f}")
    print(f"\n  RATIO INTERPRETATION:")
    print("    0.00   -> H_device is BARE: no phi baked in (Berkeley correct)")
    print("    -1.00  -> H_device has electron energy E_orb -= e*phi baked in")
    print("    +1.00  -> H_device has potential V baked in (E_orb += V)")

    # The ratio across the device should be a single constant if phi
    # is baked in. Compute the linear regression slope:
    mask = np.abs(phi_qatk_atom - phi_qatk_atom[a_ref]) > 0.01
    if mask.sum() > 5:
        x = phi_qatk_atom[mask] - phi_qatk_atom[a_ref]
        y = onsite_per_atom[mask] - onsite_per_atom[a_ref]
        slope = np.dot(x, y) / np.dot(x, x)
        resid = y - slope * x
        print(f"\n  Linear fit  d_onsite = slope * d_phi:")
        print(f"    slope = {slope:+.6f}  (eV per V)")
        print(f"    rms residual = {np.sqrt(np.mean(resid**2)):.4e} eV")

    # ---- Per-orbital decomposition ---------------------------------
    # If H is bare bulk, the on-site of orbital "s" should be the same
    # for every atom (constant 0 - or whatever Si s on-site is in this
    # reference). The d-block on-sites are typically degenerate.
    print(f"\n  Per-orbital on-site at L extension (atoms 0..7):")
    print(f"    {'a':>3s} | " + " ".join(f"{lab:>8s}" for lab in ORBITAL_LABELS))
    for a in range(8):
        print(f"    {a:>3d} | "
              + " ".join(f"{onsite_per_orbital[a, o]:>+8.4f}"
                         for o in range(OPA)))

    print(f"\n  Per-orbital on-site at R extension (atoms -8..-1):")
    print(f"    {'a':>3s} | " + " ".join(f"{lab:>8s}" for lab in ORBITAL_LABELS))
    for a in range(n_atoms - 8, n_atoms):
        print(f"    {a:>3d} | "
              + " ".join(f"{onsite_per_orbital[a, o]:>+8.4f}"
                         for o in range(OPA)))

    # ---- Plot --------------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    ax = axes[0]
    for o in range(OPA):
        ax.plot(z_atom, onsite_per_orbital[:, o], '.-', ms=4,
                label=ORBITAL_LABELS[o])
    ax.set_ylabel(r'$H_{\mu\mu}$ (eV)')
    ax.set_title("H_device on-site (per orbital) vs z")
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=7, ncol=5)

    ax = axes[1]
    ax.plot(z_atom, onsite_per_atom, 'C0.-', ms=4,
            label=r'$\langle H_{\mu\mu}\rangle_{\rm orb}$ (eV)')
    ax.plot(z_atom, phi_qatk_atom, 'C3.-', ms=4,
            label=r'$\phi_{\rm QATK}(z)$ (V)')
    ax.set_xlabel('z (Å)')
    ax.set_ylabel('eV / V')
    ax.set_title("Average per-atom on-site energy and QATK phi")
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=9)

    fig.tight_layout()
    out_png = OUT_DIR / "probe_H_baked_phi.png"
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"\n  Plot   -> {out_png}")


if __name__ == "__main__":
    main()
