"""
Mulliken-convention diagnostic.

Berkeley's NEGF computes per-orbital occupation as
    n_mu = -Im (P S)_{mu mu} / pi    ("Mulliken")
or
    n_mu = -Im P_{mu mu} / pi        ("diagonal")

QATK's MullikenPopulation gives values where px = py = pz to ~5
decimals on every atom, while Berkeley's Mulliken (PS)_diag breaks
this by ~16 me/atom (consistently, on every atom).

Since S is block-diagonal at the atomic level (S_{ij}=0 for i!=j;
verified in probe_block_sparsity.py), the only thing that distinguishes
the two conventions is the on-atom S block (10x10 per atom). This
script computes both conventions and compares with QATK.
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
SHIFT_DIR = Path("/tmp/qatk_sigma_centered_shift/run")

ORBITAL_LABELS = ['s', 'px', 'py', 'pz',
                  'dxy', 'dyz', 'dzx', 'dx2y2', 'dz2', 's*']


def negf_at_qatk_phi(population_model="mulliken"):
    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)
    n_lead = int(data.metadata["n_lead_orbitals"])
    opa = int(data.orbs_per_atom or 10)
    phi_qatk_atom_V = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    Vbi = float(phi_qatk_atom_V[-8:].mean() - phi_qatk_atom_V[:8].mean())

    H_dev_k = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev_k = np.load(DATA_DIR / "S_device_kstack.npy")
    kweights = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    n_k = H_dev_k.shape[0]
    n_atoms = H_dev_k.shape[1] // opa

    qsigL = np.load(SHIFT_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(SHIFT_DIR / "qatk_sigma_R.npy")
    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()

    phi_orb_qatk = np.repeat(phi_qatk_atom_V, opa)
    phi_orb_cen = (phi_orb_qatk - 0.5 * Vbi).astype(np.complex128)

    n_orb_acc = np.zeros(H_dev_k.shape[1], dtype=np.float64)
    for ik in range(n_k):
        H = H_dev_k[ik].astype(np.complex128).copy()
        diag = np.arange(H.shape[0])
        H[diag, diag] -= phi_orb_cen
        S = np.asarray(S_dev_k[ik], dtype=np.complex128)
        n_orb_k = upper_arc_equilibrium_population_recursive(
            H, S,
            sigma_fn=lambda *a, **kw_: (
                _ for _ in ()).throw(RuntimeError("cache only")),
            contour_E=cE, contour_weights=cw,
            eta=0.0,
            population_model=population_model,
            SL_arc_cache=qsigL[ik], SR_arc_cache=qsigR[ik],
            hermitise=True,
            baseline_per_orbital=oc.baseline_per_orbital,
        )
        n_orb_acc += float(kweights[ik]) * n_orb_k

    n_orb_full = 2.0 * n_orb_acc
    return n_orb_full.reshape(n_atoms, opa)


def main():
    print("=" * 76)
    print("Mulliken (PS-diag) vs Diagonal (P-diag) population convention")
    print("=" * 76)

    print("\n  -- Computing population_model='mulliken' (PS-diag)")
    n_orb_mull = negf_at_qatk_phi(population_model="mulliken")
    print(f"    sum(n_atom) = {n_orb_mull.sum():.6f}")

    print("\n  -- Computing population_model='diagonal' (P-diag)")
    n_orb_diag = negf_at_qatk_phi(population_model="diagonal")
    print(f"    sum(n_atom) = {n_orb_diag.sum():.6f}")

    n_orb_Q = np.load(DATA_DIR / "mulliken_qatk_per_orbital.npy")
    print(f"    QATK true   : sum(n_atom) = {n_orb_Q.sum():.6f}")

    # Atom 7 detailed comparison
    print(f"\n  -- atom 7 per-orbital ('Mulliken' vs 'diagonal' vs QATK)")
    print(f"    {'orb':>6s} {'Mull':>10s} {'diag':>10s} {'QATK':>10s} "
          f"{'M-Q(me)':>10s} {'D-Q(me)':>10s}")
    for o in range(10):
        m = n_orb_mull[7, o]
        d = n_orb_diag[7, o]
        q = n_orb_Q[7, o]
        print(f"    {ORBITAL_LABELS[o]:>6s} {m:>10.5f} {d:>10.5f} {q:>10.5f} "
              f"{(m-q)*1000:>+10.3f} {(d-q)*1000:>+10.3f}")

    # px=py symmetry check
    print(f"\n  -- max|px - py| over all 104 atoms")
    print(f"    Mulliken (PS-diag): {np.max(np.abs(n_orb_mull[:,1] - n_orb_mull[:,2])) * 1000:.3f} me")
    print(f"    Diagonal (P-diag) : {np.max(np.abs(n_orb_diag[:,1] - n_orb_diag[:,2])) * 1000:.3f} me")
    print(f"    QATK              : {np.max(np.abs(n_orb_Q[:,1] - n_orb_Q[:,2])) * 1000:.3f} me")

    print(f"\n  -- max|px - pz| over all 104 atoms")
    print(f"    Mulliken (PS-diag): {np.max(np.abs(n_orb_mull[:,1] - n_orb_mull[:,3])) * 1000:.3f} me")
    print(f"    Diagonal (P-diag) : {np.max(np.abs(n_orb_diag[:,1] - n_orb_diag[:,3])) * 1000:.3f} me")
    print(f"    QATK              : {np.max(np.abs(n_orb_Q[:,1] - n_orb_Q[:,3])) * 1000:.3f} me")

    # max|err| per orbital across the device
    print(f"\n  -- max|n_orb - n_orb_QATK| across device (me/orb)")
    print(f"    {'orb':>6s} {'Mull-Q':>10s} {'Diag-Q':>10s}")
    for o in range(10):
        em = np.max(np.abs(n_orb_mull[:, o] - n_orb_Q[:, o])) * 1000
        ed = np.max(np.abs(n_orb_diag[:, o] - n_orb_Q[:, o])) * 1000
        print(f"    {ORBITAL_LABELS[o]:>6s} {em:>10.3f} {ed:>10.3f}")

    # Save for downstream plot
    np.savez(ROOT / "tests" / "diagnostics" / "probe_mulliken_convention.npz",
             n_orb_mull=n_orb_mull, n_orb_diag=n_orb_diag, n_orb_Q=n_orb_Q)
    print(f"\n  Saved -> diagnostics/probe_mulliken_convention.npz")


if __name__ == "__main__":
    main()
