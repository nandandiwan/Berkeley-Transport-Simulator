"""Cross-check: NEGF density at QATK phi using QATK self-energies.

Goals
-----
1. Verify whether our Sancho-Rubio self-energy and QATK's
   ``RecursionSelfEnergy`` give the same density at the same phi.
2. Compare ``SemicircleContour`` (T=0, what the SCF currently uses)
   vs ``DoubleContour`` (T>0 explicit Fermi tail, the proposed fix).
3. Use the *centered gauge* (energy_shift_L=-Vbi/2, energy_shift_R=+Vbi/2)
   that matches our SCF -- not the QATK gauge of probe_qatk_phi_negf.py.

If either combination reproduces QATK's mulliken to ~1e-5 e/atom we have
identified the SCF's drift source. The QATK ``calculateSelfEnergy`` step
runs as a subprocess (``qatk_compute_sigma.py``); this diagnostic
serialises the contour grid + transverse k-points to ``/tmp``, runs the
QATK script, then loads the resulting ``Sigma_L``/``Sigma_R`` arrays
and feeds them through our recursive contour integrator without any
caching tricks.
"""
from __future__ import annotations

import os
import subprocess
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
from negf_si import upper_arc_equilibrium_population_recursive
from negf_functions import V0, KT
from negf_si import effective_hamiltonian_with_potential

ATKPYTHON = "/usr/eesww/synopsys/quantumatk/W-2024.09/atkpython/bin/atkpython"
QATK_HDF5 = ROOT / "qatk_scripts/Device_Silicon_alpha_100_2e19.hdf5"
QATK_SIGMA_SCRIPT = ROOT / "qatk_scripts/qatk_compute_sigma.py"


def _build_kpoints():
    """Return (n_k, 3) float kpoint grid matching qatk_export_device_Hk.py.

    Same Monkhorst-Pack 4x4 grid used to export H_device_kstack.npy.
    """
    n_kx, n_ky = 4, 4
    kx = (np.arange(n_kx) + 0.5) / n_kx - 0.5
    ky = (np.arange(n_ky) + 0.5) / n_ky - 0.5
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    kpoints = np.stack(
        [KX.ravel(), KY.ravel(), np.zeros(KX.size)], axis=1)
    return kpoints


def _negf_density_with_sigma_arrays(
    H_dev, S_dev, phi_orb_V0, eta,
    contour_E, contour_w, sigma_L_arr, sigma_R_arr,
):
    """NEGF density via upper-arc / DoubleContour with pre-evaluated Sigmas.

    sigma_L_arr/sigma_R_arr: shape (n_E, n_lead, n_lead) with Sigmas
    already shifted by the appropriate energy_shift_L/R (they are
    numerical arrays evaluated at z + energy_shift in the lead frame).
    """
    H_eff = effective_hamiltonian_with_potential(H_dev, S_dev, phi_orb_V0)
    S = np.asarray(S_dev, dtype=np.complex128)

    def sigma_fn_fallback(z, lead="L"):
        # Should never be called when the arc cache is provided.
        raise RuntimeError("sigma_fn fallback should not be called")

    n_orb = upper_arc_equilibrium_population_recursive(
        H_eff, S, sigma_fn_fallback,
        contour_E, contour_w,
        eta=eta,
        population_model="mulliken",
        SL_arc_cache=sigma_L_arr,
        SR_arc_cache=sigma_R_arr,
    )
    return np.asarray(n_orb, dtype=float)


def _run_qatk_subprocess(contour_E_eV, kpoints, output_dir, tolerance=1e-10):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    contour_npy = output_dir / "input_contour_E.npy"
    kpoints_npy = output_dir / "input_kpoints.npy"
    np.save(contour_npy, np.asarray(contour_E_eV, dtype=np.complex128))
    np.save(kpoints_npy, np.asarray(kpoints, dtype=float))

    cmd = [
        ATKPYTHON, str(QATK_SIGMA_SCRIPT),
        "--hdf5", str(QATK_HDF5),
        "--contour-npy", str(contour_npy),
        "--kpoints-npy", str(kpoints_npy),
        "--output-dir", str(output_dir),
        "--tolerance", str(tolerance),
        "--max-iter", "200",
    ]
    print(f"\n  Launching QATK Sigma subprocess...\n    {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        print("STDOUT:")
        print(proc.stdout[-4000:])
        print("STDERR:")
        print(proc.stderr[-4000:])
        raise RuntimeError(
            f"QATK Sigma subprocess failed (return code {proc.returncode})")
    print(f"  QATK done in {elapsed:.1f}s")
    if proc.stdout:
        # show last 30 lines
        for line in proc.stdout.splitlines()[-30:]:
            print(f"    [qatk] {line}")
    return output_dir


def _load_qatk_sigmas(output_dir):
    output_dir = Path(output_dir)
    sigma_L = np.load(output_dir / "qatk_sigma_L.npy")
    sigma_R = np.load(output_dir / "qatk_sigma_R.npy")
    return sigma_L, sigma_R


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

    # ABSOLUTE (QATK) GAUGE: phi_L = 0, phi_R = +V_bi.
    # QATK's calculateSelfEnergy returns Sigma in this gauge directly,
    # so we don't have to translate. Our Sancho on H_dev (which is the
    # *bare* lead Hamiltonian -- no Hartree shift baked in: avg(diag H_L)
    # equals avg(diag H_R) to 3 meV) is queried at z + energy_shift_X
    # where energy_shift_X = phi_X_abs. With phi_L_abs = 0 and
    # phi_R_abs = +V_bi, this gives:
    #   our_Sigma_L_used(z) = bare(z + 0)         = bare(z)
    #   our_Sigma_R_used(z) = bare(z + V_bi)
    # And QATK returns:
    #   QATK_Sigma_L(z) = bare(z + 0)             = bare(z)
    #   QATK_Sigma_R(z) = bare(z + V_bi)
    # These match exactly (modulo the algorithmic difference between
    # Sancho-Rubio and RecursionSelfEnergy which is ~1e-3 typical).
    phi_abs = phi_qatk_atom_V.copy()  # phi_L = 0, phi_R = +V_bi
    energy_shift_L = 0.0
    energy_shift_R = float(Vbi_qatk)
    phi_orb_V = np.repeat(phi_abs, opa)
    phi_orb_V0 = phi_orb_V / V0

    print(f"\n  ABSOLUTE (QATK) gauge:")
    print(f"  energy_shift_L = {energy_shift_L:+.4f} V")
    print(f"  energy_shift_R = {energy_shift_R:+.4f} V")
    print(f"  phi_abs range  = [{phi_abs.min():+.4f}, "
          f"{phi_abs.max():+.4f}] V")

    # ---- k-grid + device matrices ----
    H_dev_k = np.load(DATA / "H_device_kstack.npy")
    S_dev_k = np.load(DATA / "S_device_kstack.npy")
    kw = np.load(DATA / "kweights_xy.npy").astype(float)
    n_k = H_dev_k.shape[0]
    kpoints = _build_kpoints()
    if kpoints.shape[0] != n_k:
        raise RuntimeError(
            f"kpoint grid mismatch: built {kpoints.shape[0]}, "
            f"H_device_kstack has {n_k}")

    # ---- 1) Build contour grids ----
    # Diagnostic grids are ~4x smaller than the SCF defaults: the goal is
    # to identify whether contour or Sigma is the bias source, not to
    # match SCF accuracy. With 32-pt semicircle the contour-side bias
    # dominates and is easy to read off the per-region table.
    E_min = Ef - 15.0
    E_max = Ef + 1.0
    n_pts_semi = 64
    semi = SemicircleContour(E_min, E_max, n_points=n_pts_semi)
    semi_E, semi_w = semi.points_and_weights()

    dc = DoubleContour(
        E_min=E_min,
        mu=Ef,
        kT=KT,
        n_pts_arc=32,
        n_pts_real=32,
        n_kT_below=5.0,
        n_kT_above=20.0,
        eta_real=1.0e-3,
        apply_fermi_on_arc=True,
    )
    dc_E, dc_w = dc.points_and_weights()
    print(f"\n  SemicircleContour: {semi_E.size} pts")
    print(f"  DoubleContour    : {dc_E.size} pts "
          f"(arc={dc.n_pts_arc}, real={dc.n_pts_real}, "
          f"E_split={dc.E_split:.3f}, E_real_max={dc.E_real_max:.3f})")

    # ---- 2) Compute QATK Sigmas at the union of both grids ----
    # In ABSOLUTE QATK gauge:
    #   QATK_Sigma_L(z) returns Sigma_L in this gauge directly; no shift.
    #   QATK_Sigma_R(z) returns Sigma_R in this gauge directly; no shift.
    # So the QATK queries are just the raw contour energies (semi_E and
    # dc_E), and SigmaL/SigmaR are taken at the same z.
    out_root = Path("/tmp/qatk_sigma_double_contour")
    out_root.mkdir(parents=True, exist_ok=True)

    # Build a single concatenated query so we only spawn ONE atkpython.
    all_E_query = np.concatenate([semi_E, dc_E]).astype(np.complex128)
    sigma_run_dir = out_root / "qatk_run"
    print(f"\n  QATK Sigma query: {all_E_query.size} unique energies "
          f"x {n_k} k = {all_E_query.size * n_k} calls per side")
    print(f"  Estimated time at 0.013s/call (post-setup): "
          f"{0.013 * all_E_query.size * n_k / 60:.2f} min/side "
          f"+ ~9 min QATK SCF setup")
    _run_qatk_subprocess(all_E_query, kpoints, sigma_run_dir,
                         tolerance=1.0e-8)
    qatk_sigL_all, qatk_sigR_all = _load_qatk_sigmas(sigma_run_dir)
    # qatk_sigL_all has shape (n_k, len(all_E_query), n_lead, n_lead).
    # Slice into semi vs dc segments.
    n_semi = semi_E.size
    n_dc = dc_E.size
    qatk_sigL_semi = qatk_sigL_all[:, :n_semi]
    qatk_sigR_semi = qatk_sigR_all[:, :n_semi]
    qatk_sigL_dc = qatk_sigL_all[:, n_semi:n_semi + n_dc]
    qatk_sigR_dc = qatk_sigR_all[:, n_semi:n_semi + n_dc]
    print(f"\n  QATK Sigma slicing: "
          f"sigL_semi {qatk_sigL_semi.shape}, sigL_dc {qatk_sigL_dc.shape}")

    # ---- 3) Compute OUR Sancho Sigmas at the same energies ----
    print(f"\n  Computing our Sancho-Rubio Sigmas at the same grid (no cache)...")
    nL = int(n_lead)
    our_sigL_semi = np.zeros((n_k, n_semi, nL, nL), dtype=np.complex128)
    our_sigR_semi = np.zeros((n_k, n_semi, nL, nL), dtype=np.complex128)
    our_sigL_dc = np.zeros((n_k, n_dc, nL, nL), dtype=np.complex128)
    our_sigR_dc = np.zeros((n_k, n_dc, nL, nL), dtype=np.complex128)
    t0 = time.time()
    for ik in range(n_k):
        sancho_semi = sancho_rubio_leads_from_device_blocks(
            semi_E, H_dev_k[ik], S_dev_k[ik], n_lead)
        sigfun_semi = sancho_semi.sigma_fn()
        for iE, z in enumerate(semi_E):
            our_sigL_semi[ik, iE] = sigfun_semi(z + energy_shift_L, "L")
            our_sigR_semi[ik, iE] = sigfun_semi(z + energy_shift_R, "R")
        sancho_dc = sancho_rubio_leads_from_device_blocks(
            dc_E, H_dev_k[ik], S_dev_k[ik], n_lead)
        sigfun_dc = sancho_dc.sigma_fn()
        for iE, z in enumerate(dc_E):
            our_sigL_dc[ik, iE] = sigfun_dc(z + energy_shift_L, "L")
            our_sigR_dc[ik, iE] = sigfun_dc(z + energy_shift_R, "R")
        if (ik + 1) % 4 == 0:
            print(f"    k {ik+1:>2}/{n_k} done, elapsed {time.time()-t0:.1f}s")

    # ---- 4) Compare Sigmas: our vs QATK (L lead, semicircle) ----
    diff_semi_L = our_sigL_semi - qatk_sigL_semi
    diff_semi_R = our_sigR_semi - qatk_sigR_semi
    print(f"\n  Sigma comparison (our vs QATK, semicircle):")
    print(f"    SigmaL: max abs diff = {np.max(np.abs(diff_semi_L)):.3e} eV, "
          f"RMS = {np.sqrt(np.mean(np.abs(diff_semi_L)**2)):.3e} eV")
    print(f"    SigmaR: max abs diff = {np.max(np.abs(diff_semi_R)):.3e} eV, "
          f"RMS = {np.sqrt(np.mean(np.abs(diff_semi_R)**2)):.3e} eV")

    diff_dc_L = our_sigL_dc - qatk_sigL_dc
    diff_dc_R = our_sigR_dc - qatk_sigR_dc
    print(f"  Sigma comparison (our vs QATK, double-contour):")
    print(f"    SigmaL: max abs diff = {np.max(np.abs(diff_dc_L)):.3e} eV, "
          f"RMS = {np.sqrt(np.mean(np.abs(diff_dc_L)**2)):.3e} eV")
    print(f"    SigmaR: max abs diff = {np.max(np.abs(diff_dc_R)):.3e} eV, "
          f"RMS = {np.sqrt(np.mean(np.abs(diff_dc_R)**2)):.3e} eV")

    # ---- 5) Compute density via 4 combinations ----
    eta_negf = 1.0e-3
    combos = [
        ("semi_ours",  semi_E, semi_w, our_sigL_semi,  our_sigR_semi),
        ("semi_qatk",  semi_E, semi_w, qatk_sigL_semi, qatk_sigR_semi),
        ("dc_ours",    dc_E,   dc_w,   our_sigL_dc,    our_sigR_dc),
        ("dc_qatk",    dc_E,   dc_w,   qatk_sigL_dc,   qatk_sigR_dc),
    ]
    densities = {}
    for name, cE, cw, sL, sR in combos:
        print(f"\n  Computing NEGF density combo='{name}'...")
        t0 = time.time()
        n_orb_acc = np.zeros(H_dev_k.shape[1], dtype=float)
        for ik in range(n_k):
            n_orb = _negf_density_with_sigma_arrays(
                H_dev_k[ik], S_dev_k[ik], phi_orb_V0, eta_negf,
                cE, cw, sL[ik], sR[ik])
            n_orb_acc += float(kw[ik]) * n_orb
        n_atom_per_spin = n_orb_acc.reshape(n_atoms, opa).sum(axis=1)
        n_atom_total = 2.0 * n_atom_per_spin
        densities[name] = n_atom_total
        diff = n_atom_total - n_qatk_atom
        print(f"    elapsed {time.time()-t0:.1f}s, "
              f"sum(n) = {n_atom_total.sum():.4f}")
        print(f"    vs QATK: max abs diff = {np.max(np.abs(diff)):.3e}, "
              f"RMS = {np.sqrt(np.mean(diff**2)):.3e}")

    # ---- 6) Per-region report ----
    z_atom = np.asarray(data.coords_all)[:, data.contact_axis]
    z_min = z_atom.min()
    regions = [
        ("L extension (z<10)",   list(range(8))),
        ("p-bulk (z=10-50)",     [i for i in range(n_atoms)
                                  if 10.0 + z_min <= z_atom[i] <= 50.0 + z_min]),
        ("p-bulk deep (z=30-50)", [i for i in range(n_atoms)
                                   if 30.0 + z_min <= z_atom[i] <= 50.0 + z_min]),
        ("junction (z=65-75)",   [i for i in range(n_atoms)
                                  if 65.0 + z_min <= z_atom[i] <= 75.0 + z_min]),
        ("n-bulk deep (z=85-110)", [i for i in range(n_atoms)
                                    if 85.0 + z_min <= z_atom[i] <= 110.0 + z_min]),
        ("R extension (z>130)",  list(range(96, 104))),
    ]
    print("\n  Per-region n_atom_total (mean per atom):")
    hdr = f"  {'region':<26s} {'QATK':>10s} "
    for name, *_ in combos:
        hdr += f" {name:>11s}"
    print(hdr)
    for label, idx in regions:
        idx = np.asarray(idx, dtype=int)
        if idx.size == 0:
            continue
        nq = n_qatk_atom[idx].mean()
        row = f"  {label:<26s} {nq:10.6f} "
        for name, *_ in combos:
            v = densities[name][idx].mean()
            row += f" {v:11.6f}"
        print(row)
    print()
    print("  Per-region (n_combo - n_qatk) in milli-electrons/atom:")
    hdr = f"  {'region':<26s} "
    for name, *_ in combos:
        hdr += f" {name:>11s}"
    print(hdr)
    for label, idx in regions:
        idx = np.asarray(idx, dtype=int)
        if idx.size == 0:
            continue
        nq = n_qatk_atom[idx].mean()
        row = f"  {label:<26s} "
        for name, *_ in combos:
            v = densities[name][idx].mean()
            row += f" {(v - nq) * 1000:+11.4f}"
        print(row)

    # ---- 7) Save ----
    out_npz = ROOT / "device_sims/diagnostics/probe_qatk_sigma_double_contour.npz"
    np.savez(
        out_npz,
        z_atom=z_atom,
        n_qatk_atom=n_qatk_atom,
        phi_abs_atom_V=phi_abs,
        Ef_eV=Ef,
        Vbi_qatk_V=Vbi_qatk,
        n_semi_ours=densities["semi_ours"],
        n_semi_qatk=densities["semi_qatk"],
        n_dc_ours=densities["dc_ours"],
        n_dc_qatk=densities["dc_qatk"],
    )
    print(f"\n  saved -> {out_npz.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
