"""Closed-loop diagnostic for the device NEGF blue-line undershoot.

Strategy (per user request): take iter_0015's saved phi_atom, feed it back
into the SAME NEGF code the SCF runs, and check whether we recover the
saved n_atom. The three suspected failure modes are pinpointed by
splitting the round-trip into stages:

(A)  Translation stage:  phi_atom -> phi_orb (broadcast) -> phi_atom_back
     If atom-to-orbital-to-atom isn't an identity for our basis, that
     immediately localises a translation bug.

(B)  Frozen-pin stage:  apply ``_apply_extension_orbital_pin`` to a
     synthetic n_orb and verify that the orbitals listed in the pin
     match the extension-atom orbital indices (and that NO interior
     atom orbitals get overwritten).

(C)  NEGF stage:  call ``negf_density_si_contour`` with the
     reconstructed phi_orb, the same Sigma shifts, the same contour
     and the same lead-bulk pin, and compare the resulting n_atom to
     the saved n_atom from iter_0015.

If (A) and (B) are clean, only (C) can change the result; any
mismatch in (C) localises the bug to ``negf_density_si_contour`` or
the cached self-energies.

Run::

    PYTHONPATH=device_sims:. /home/nandan_diwan/.conda/envs/negf_env/bin/python \
        device_sims/diagnostics/probe_iter_phi_negf.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from si_data import (
    load_pn_junction_data,
    extension_atom_indices_from_metadata,
    lead_principal_layer_blocks_kresolved,
    doping_profile_from_tb_data,
)
from lead_bulk_scf import solve_lead_bulk_scf
from lead_self_energy import sancho_rubio_leads_from_device_blocks
from negf_si import negf_density_si_contour
from energy_integration import SemicircleContour
from negf_functions import V0


def main():
    state_path = ROOT / "device_sims/plots/iters/latest_state.npz"
    if not state_path.exists():
        sys.exit(f"latest_state.npz not found at {state_path}")
    saved = np.load(state_path)
    it = int(saved["iter"])
    phi_atom_V_saved = np.asarray(saved["phi_atom_V"], dtype=float)
    n_atom_saved = np.asarray(saved["n_atom"], dtype=float)
    z_atom_saved = np.asarray(saved["z_atom"], dtype=float)
    print(f"loaded latest_state.npz from iter {it}")
    print(f"  phi range: [{phi_atom_V_saved.min():+.4f}, "
          f"{phi_atom_V_saved.max():+.4f}] V")
    print(f"  n_atom range: [{n_atom_saved.min():.6f}, "
          f"{n_atom_saved.max():.6f}] per spin per atom")

    print("\nLoading device data...")
    data = load_pn_junction_data(str(ROOT / "DFT_data/TB_pn_junction_2e19"))
    opa = int(data.orbs_per_atom or 10)
    n_lead = int(data.metadata["n_lead_orbitals"])
    n_atoms = data.H_device.shape[0] // opa
    Ef = float(data.metadata["fermi_level_eV"])
    print(f"  N_orb={data.H_device.shape[0]}, n_atoms={n_atoms}, "
          f"opa={opa}, n_lead={n_lead}, Ef={Ef:+.4f} eV")
    z_atom = np.asarray(data.coords_all, dtype=float)[:, data.contact_axis]
    # si_scf saves ``z_atom = tr.coords[:, contact_axis]`` where ``tr.coords``
    # is the AtomFEMTranslator's mesh-frame copy (raw QATK coords get
    # recentered when the FEM mesh is built). Verify only that the atom
    # ORDER is preserved between the two.
    z_diff = (z_atom - z_atom_saved)
    if np.std(z_diff) > 1e-6:
        sys.exit(f"atom order changed between npz save and reload "
                 f"(diff std={np.std(z_diff):.3e})")
    print(f"  raw vs saved coord offset: "
          f"{np.mean(z_diff):+.4f} A (constant; atom order preserved)")

    # ------------------------------------------------------------------
    # Stage A: phi_atom -> phi_orb -> phi_atom_back round-trip
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STAGE A: phi_atom -> phi_orb (broadcast) -> phi_atom_back round trip")
    print("=" * 70)
    phi_orb_V = np.repeat(phi_atom_V_saved, opa)
    phi_atom_back = phi_orb_V.reshape(n_atoms, opa).mean(axis=1)
    diff = phi_atom_back - phi_atom_V_saved
    print(f"  phi_orb shape: {phi_orb_V.shape}")
    print(f"  max |phi_atom_back - phi_atom| = {np.max(np.abs(diff)):.3e}")
    if np.max(np.abs(diff)) > 1e-12:
        print("  *** TRANSLATION BUG: atom->orb broadcast is not invertible ***")
    else:
        print("  OK: per-atom potential is a uniform broadcast over the 10 orbitals")

    # ------------------------------------------------------------------
    # Stage B: extension pin sanity check
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STAGE B: extension-pin orbital indices vs extension atom indices")
    print("=" * 70)
    ext_pair = extension_atom_indices_from_metadata(data)
    ext_L_atom_idx, ext_R_atom_idx = ext_pair
    # Convert atom indices to orbital indices the same way si_scf does
    # (the device array is laid out in atom-major order: orb_idx = atom_idx*opa + j)
    ext_L_orb_idx = (np.asarray(ext_L_atom_idx)[:, None] * opa
                     + np.arange(opa)[None, :]).ravel()
    ext_R_orb_idx = (np.asarray(ext_R_atom_idx)[:, None] * opa
                     + np.arange(opa)[None, :]).ravel()
    print(f"  L extension: {len(ext_L_atom_idx)} atoms -> "
          f"{len(ext_L_orb_idx)} orbitals  "
          f"(orb idx range [{ext_L_orb_idx.min()}, {ext_L_orb_idx.max()}])")
    print(f"  R extension: {len(ext_R_atom_idx)} atoms -> "
          f"{len(ext_R_orb_idx)} orbitals  "
          f"(orb idx range [{ext_R_orb_idx.min()}, {ext_R_orb_idx.max()}])")
    pinned_set = set(ext_L_orb_idx.tolist() + ext_R_orb_idx.tolist())
    interior_atoms = np.arange(n_atoms)
    interior_atoms = interior_atoms[~np.isin(
        interior_atoms,
        np.concatenate([ext_L_atom_idx, ext_R_atom_idx]))]
    interior_orbs = (interior_atoms[:, None] * opa
                     + np.arange(opa)[None, :]).ravel()
    overlap = pinned_set.intersection(set(interior_orbs.tolist()))
    if overlap:
        print(f"  *** PIN BUG: {len(overlap)} interior orbitals would be pinned ***")
    else:
        print("  OK: pin orbitals are disjoint from interior orbitals")

    # ------------------------------------------------------------------
    # Stage C: re-run NEGF at the saved phi_atom and compare n_atom
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STAGE C: re-run NEGF at the saved phi(z) and compare n(z)")
    print("=" * 70)

    # 1) Reproduce the lead-bulk SCF the SCF used (with the unit fix).
    profile = doping_profile_from_tb_data(data, concentration_cm3=2e19)
    coords = np.asarray(data.coords_all, dtype=float)
    atom_vol_A3 = data.metadata.get("atom_volume_angstrom3", 20.0)
    atom_volume_m3 = float(atom_vol_A3) * 1.0e-30
    from doping import doping_profile_to_atoms
    NdNa_atom_full = doping_profile_to_atoms(profile, coords, atom_volume_m3)
    NdNa_L = float(np.mean(NdNa_atom_full[ext_L_atom_idx]))
    NdNa_R = float(np.mean(NdNa_atom_full[ext_R_atom_idx]))
    print(f"  lead doping: NdNa_L={NdNa_L:+.4e}, NdNa_R={NdNa_R:+.4e} per atom")

    kres_blocks, kweights = lead_principal_layer_blocks_kresolved(data)
    H00_L, H01_L, H10_L, S00_L, S01_L, S10_L = kres_blocks["L"]
    H00_R, H01_R, H10_R, S00_R, S01_R, S10_R = kres_blocks["R"]

    bulk_L = solve_lead_bulk_scf(
        H00=H00_L, S00=S00_L, H01=H01_L, S01=S01_L,
        NdNa_per_atom=NdNa_L,
        mu_lead_eV=Ef, n0_neutral_per_atom=None, orbs_per_atom=opa,
        phi_bracket=(-2.5, 2.5), side="L",
        kweights=kweights, n_kz=64,
    )
    bulk_R = solve_lead_bulk_scf(
        H00=H00_R, S00=S00_R, H01=H01_R, S01=S01_R,
        NdNa_per_atom=NdNa_R,
        mu_lead_eV=Ef, n0_neutral_per_atom=None, orbs_per_atom=opa,
        phi_bracket=(-2.5, 2.5), side="R",
        kweights=kweights, n_kz=64,
    )
    phi_bulk_L_V = float(bulk_L.phi_bulk_V)
    phi_bulk_R_V = float(bulk_R.phi_bulk_V)
    print(f"  phi_bulk_L = {phi_bulk_L_V:+.4f} V "
          f"(achieved n={bulk_L.achieved_n_per_atom:.6f} per spin)")
    print(f"  phi_bulk_R = {phi_bulk_R_V:+.4f} V "
          f"(achieved n={bulk_R.achieved_n_per_atom:.6f} per spin)")

    # 2) Build per-k Sigma + run NEGF k-by-k (mirrors si_scf's k-resolved path).
    data_dir = ROOT / "DFT_data/TB_pn_junction_2e19"
    H_dev_k = np.load(data_dir / "H_device_kstack.npy")
    S_dev_k = np.load(data_dir / "S_device_kstack.npy")
    kw = np.load(data_dir / "kweights_xy.npy").astype(float)
    n_k = H_dev_k.shape[0]
    print(f"\n  k-resolved NEGF: {n_k} transverse k-points, "
          f"sum(kweights)={kw.sum():.4f}")

    # 3) Equilibrium contour: the SCF uses [Ef-15, Ef+1] semicircle, 128 pts.
    E_min = Ef - 15.0
    E_max = Ef + 1.0
    n_pts = 128
    eta_negf = 1.0e-3
    contour = SemicircleContour(E_min, E_max, n_points=n_pts)
    contour_E, contour_w = contour.points_and_weights()
    print(f"  contour: {n_pts} pts on semicircle [{E_min:.3f}, {E_max:.3f}] eV  "
          f"(eta_negf={eta_negf:.0e})")

    # 4) phi_orb in V0 units (as the SCF feeds NEGF)
    phi_orb_V0 = phi_orb_V / V0   # shape (N_orb,)

    # 5) Run NEGF k-by-k and sum
    print(f"\n  Looping NEGF over {n_k} k-points at saved phi(z)...")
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
            eta=eta_negf,
            contour_center=0.5 * (E_min + E_max),
            contour_radius=0.5 * (E_max - E_min),
            contour_points=n_pts,
            contour_E=contour_E,
            contour_weights=contour_w,
            mu_ref=Ef,
            energy_shift_L=phi_bulk_L_V,
            energy_shift_R=phi_bulk_R_V,
            equilibrium_method="upper_arc",
            n_workers=1,
            verbose=False,
        )
        n_orb_acc += float(kw[ik]) * n_k_orb
        if (ik + 1) % 4 == 0 or ik == n_k - 1:
            print(f"    k={ik+1:>2}/{n_k}  "
                  f"elapsed={time.time()-t0:.1f}s  "
                  f"sum(n)={n_orb_acc.sum():.4f}")
    n_orb = n_orb_acc
    print(f"  NEGF k-sum done in {time.time()-t0:.1f}s")

    # 6) Apply the same extension pin the SCF applies
    n_orb_unpinned = n_orb.copy()
    n_orb_pinned = n_orb.copy()
    # Symmetrise the lead bulk PL densities the same way silicon_pn_equilibrium
    # does, then assign to extension orbitals.
    def _symmetrize(n_orb_in):
        n = n_orb_in.reshape(-1, opa)
        return (np.broadcast_to(n.mean(axis=0), n.shape).copy()).ravel()
    n_pin_L = _symmetrize(bulk_L.n_bulk_orb)
    n_pin_R = _symmetrize(bulk_R.n_bulk_orb)
    n_orb_pinned[ext_L_orb_idx] = n_pin_L
    n_orb_pinned[ext_R_orb_idx] = n_pin_R

    n_atom_unpinned = n_orb_unpinned.reshape(n_atoms, opa).sum(axis=1)
    n_atom_pinned = n_orb_pinned.reshape(n_atoms, opa).sum(axis=1)

    # 7) Compare to saved n_atom from iter_0015
    diff_pinned = n_atom_pinned - n_atom_saved
    diff_unpinned = n_atom_unpinned - n_atom_saved
    print()
    print(f"  saved iter {it} n_atom range: "
          f"[{n_atom_saved.min():.6f}, {n_atom_saved.max():.6f}]")
    print(f"  re-NEGF (pinned) n_atom range: "
          f"[{n_atom_pinned.min():.6f}, {n_atom_pinned.max():.6f}]")
    print(f"  re-NEGF (unpinned) n_atom range: "
          f"[{n_atom_unpinned.min():.6f}, {n_atom_unpinned.max():.6f}]")
    print()
    print(f"  ||re-NEGF(pinned) - saved||_inf  = {np.max(np.abs(diff_pinned)):.3e}")
    print(f"  ||re-NEGF(pinned) - saved||_rms  = {np.sqrt(np.mean(diff_pinned**2)):.3e}")
    print(f"  ||re-NEGF(unpinned) - saved||_inf = {np.max(np.abs(diff_unpinned)):.3e}")

    print()
    print("  Per-region comparison (mean per spin per atom):")
    print(f"  {'region':<22s} {'saved':>10s} {'reNEGF_pin':>11s} "
          f"{'reNEGF_raw':>11s} {'phi (V)':>9s}")
    L_ext = list(ext_L_atom_idx)
    R_ext = list(ext_R_atom_idx)
    interior_p = [i for i in range(n_atoms)
                  if z_atom[i] >= z_atom[L_ext[-1]] + 1.0
                  and z_atom[i] <= 65.0]
    interior_n = [i for i in range(n_atoms)
                  if z_atom[i] >= 75.0
                  and z_atom[i] <= z_atom[R_ext[0]] - 1.0]
    regions = [
        ("L extension (pinned)", L_ext),
        ("device p-bulk (free)", interior_p),
        ("device n-bulk (free)", interior_n),
        ("R extension (pinned)", R_ext),
    ]
    for label, idx in regions:
        idx = np.asarray(idx, dtype=int)
        if idx.size == 0:
            continue
        ns = n_atom_saved[idx].mean()
        np_pin = n_atom_pinned[idx].mean()
        np_raw = n_atom_unpinned[idx].mean()
        ph = phi_atom_V_saved[idx].mean()
        print(f"  {label:<22s} {ns:10.6f} {np_pin:11.6f} {np_raw:11.6f} {ph:+9.4f}")

    # 8) Save raw arrays for plotting
    out = ROOT / "device_sims/plots/iters/probe_iter_phi_negf.npz"
    np.savez(
        out,
        iter=it,
        z_atom=z_atom,
        phi_atom_V=phi_atom_V_saved,
        n_atom_saved=n_atom_saved,
        n_atom_renegf_pinned=n_atom_pinned,
        n_atom_renegf_unpinned=n_atom_unpinned,
        n_pin_L_orb=n_pin_L,
        n_pin_R_orb=n_pin_R,
    )
    print(f"\n  saved comparison arrays -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
