"""Probe Ozaki contour density vs QATK Mulliken at converged phi.

Goal: reproduce QATK's per-atom n(z) to <= 1 me/atom on every region
(L extension, p-bulk, junction, n-bulk deep, R extension), removing
the +33 me/atom n-side residual seen with DoubleContour.

Strategy (option B from chat):
  - Use the freshly-verified ``OzakiContour`` (Ozaki Pade poles
    computed via the standard tridiagonal recipe).
  - Use QATK ``calculateSelfEnergy`` for Sigma at the *complex* Ozaki
    pole positions (a single QATK subprocess covers the union of
    energies across all configs, so Sigma is reused, not recomputed).
  - Hermitise the Ozaki Mulliken combination
    ``-Im((Gint S + S Gint)/2)/pi + 0.5`` -- without this, complex
    Hermitian H (k-point phases) gives a ~3% per-orbital redistribution
    error that does NOT shrink with M.

Pin/gauge convention matches probe_dc_refine.py:
  phi_orb_V = QATK absolute gauge (phi_L=0, phi_R=+Vbi),
  phi_orb_V0 = phi_orb_V / V0 (in kT units).
"""
from __future__ import annotations

import subprocess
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


ATKPYTHON = "/usr/eesww/synopsys/quantumatk/W-2024.09/atkpython/bin/atkpython"
QATK_HDF5 = ROOT / "qatk_scripts/Device_Silicon_alpha_100_2e19.hdf5"
QATK_SIGMA_SCRIPT = ROOT / "qatk_scripts/qatk_compute_sigma.py"


def _build_kpoints():
    n_kx, n_ky = 4, 4
    kx = (np.arange(n_kx) + 0.5) / n_kx - 0.5
    ky = (np.arange(n_ky) + 0.5) / n_ky - 0.5
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    return np.stack([KX.ravel(), KY.ravel(), np.zeros(KX.size)], axis=1)


def _run_qatk_subprocess(contour_E, kpoints, output_dir, tolerance=1e-8):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    contour_npy = output_dir / "input_contour_E.npy"
    kpoints_npy = output_dir / "input_kpoints.npy"
    np.save(contour_npy, np.asarray(contour_E, dtype=np.complex128))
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
    print(f"\n  Launching QATK subprocess  {len(contour_E)} unique E pts "
          f"x {len(kpoints)} k = {len(contour_E)*len(kpoints)} sigma calls/side")
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        print("STDOUT tail:")
        print(proc.stdout[-3000:])
        print("STDERR:")
        print(proc.stderr[-3000:])
        raise RuntimeError(
            f"QATK Sigma subprocess failed (rc={proc.returncode})")
    print(f"  QATK done in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    if proc.stdout:
        for line in proc.stdout.splitlines()[-12:]:
            print(f"    [qatk] {line}")
    return output_dir


def _index_complex_energies(target, source, tol=1e-9):
    target = np.asarray(target, dtype=np.complex128)
    source = np.asarray(source, dtype=np.complex128)
    indices = np.empty(target.size, dtype=int)
    for i, z in enumerate(target):
        diffs = np.abs(source - z)
        j = int(np.argmin(diffs))
        if diffs[j] > tol:
            raise ValueError(
                f"contour point {z} (idx {i}) not found in QATK grid "
                f"(closest diff {diffs[j]:.3e})")
        indices[i] = j
    return indices


def _atomic_shift(H_dev, phi_orb_eV):
    """QATK AtomicShift: shift diag(H) by -phi_orb_eV element-wise.

    Matches QATK's `central_region.setExternalPotential(AtomicShift(...))`
    which only touches on-site elements; bond off-diagonals are NOT
    shifted. This is the right thing for TB-NEGF where the basis is
    atom-centered and ``<chi_a | phi(r) | chi_b>`` for a, b on different
    atoms is essentially zero in the TB approximation.
    """
    H = np.asarray(H_dev, dtype=np.complex128).copy()
    H[np.arange(H.shape[0]), np.arange(H.shape[0])] -= phi_orb_eV
    return H


def density_for_contour(contour, *, H_dev_k, S_dev_k, kw, phi_orb_eV,
                         qatk_sigL_full, qatk_sigR_full, qatk_E_full,
                         n_atoms, opa, eta_negf=0.0, label="",
                         hermitise=True):
    n_k = H_dev_k.shape[0]
    cE, cw = contour.points_and_weights()
    n_E = cE.size
    idx = _index_complex_energies(cE, qatk_E_full)
    sigL = qatk_sigL_full[:, idx]
    sigR = qatk_sigR_full[:, idx]

    n_orb_acc = np.zeros(H_dev_k.shape[1], dtype=float)
    t0 = time.time()
    for ik in range(n_k):
        H_eff = _atomic_shift(H_dev_k[ik], phi_orb_eV)
        S = np.asarray(S_dev_k[ik], dtype=np.complex128)
        n_orb = upper_arc_equilibrium_population_recursive(
            H_eff, S,
            sigma_fn=lambda *a, **kw_: (_ for _ in ()).throw(
                RuntimeError("fallback should not be called")),
            contour_E=cE, contour_weights=cw,
            eta=eta_negf,
            population_model="mulliken",
            SL_arc_cache=sigL[ik], SR_arc_cache=sigR[ik],
            hermitise=hermitise,
            baseline_per_orbital=contour.baseline_per_orbital,
        )
        n_orb_acc += float(kw[ik]) * n_orb
    den_t = time.time() - t0
    n_atom = 2.0 * n_orb_acc.reshape(n_atoms, opa).sum(axis=1)
    print(f"  [{label}] n_pts={n_E:>3d}  density {den_t:5.1f}s, "
          f"sum={n_atom.sum():.4f}, herm={hermitise}")
    return n_atom


def main():
    DATA = ROOT / "DFT_data/TB_pn_junction_2e19"
    print(f"loading data from {DATA.name}")
    data = load_pn_junction_data(str(DATA))
    Ef = float(data.metadata["fermi_level_eV"])
    Vbi = float(data.metadata.get("Vbi_qatk_V", 1.113))
    opa = int(data.orbs_per_atom or 10)
    n_atoms = data.H_device.shape[0] // opa
    print(f"  Ef={Ef:+.4f} eV, V_bi={Vbi:.3f} V, n_atoms={n_atoms}, "
          f"kT={KT:.6f} eV")

    phi_qatk_atom_V = np.load(DATA / "phi_qatk_atom_V.npy").astype(float)
    n_qatk_atom = np.load(DATA / "mulliken_qatk_per_atom.npy").astype(float)

    # H_device_kstack from calculateHamiltonianAndOverlap is the BARE TB
    # Hamiltonian (no phi baked in -- diag(H) varies by ~0.01 eV across
    # the full 1.113 V phi profile). We apply phi via QATK AtomicShift
    # convention: shift only diag(H) by -phi_atom. The gauge choice
    # below is what we're sweeping (absolute vs centered).
    phi_orb_V_absolute = np.repeat(phi_qatk_atom_V, opa)
    Vbi_eff = float(phi_qatk_atom_V[-8:].mean()
                    - phi_qatk_atom_V[:8].mean())
    print(f"  phi range: L_avg={phi_qatk_atom_V[:8].mean():+.4f} V, "
          f"R_avg={phi_qatk_atom_V[-8:].mean():+.4f} V, "
          f"Vbi_eff={Vbi_eff:.4f} V")

    H_dev_k = np.load(DATA / "H_device_kstack.npy")
    S_dev_k = np.load(DATA / "S_device_kstack.npy")
    kw = np.load(DATA / "kweights_xy.npy").astype(float)
    kpoints = _build_kpoints()
    n_k = H_dev_k.shape[0]
    if kpoints.shape[0] != n_k:
        raise RuntimeError("k-grid mismatch")

    # ---- Ozaki configs to sweep ----
    # Pole grids: 32 / 64 / 128 / 256.
    # mu=Ef in absolute gauge so the contour is anchored to the Fermi
    # level; QATK's electrode-equilibrium contour also uses mu = E_F^L
    # for the L+R combined arc (left chemical potential reference).
    # Note: Ozaki poles climb logarithmically into the UHP. M=32 already
    # has Im(E) up to ~68 eV (~2649 kT) and M=64 up to ~270 eV. We start
    # small and add larger M only if convergence isn't reached, since
    # Sancho-Rubio at very large eta wastes precision (Sigma ~ 1/z**2).
    configs = [
        ("ozaki_M16",  OzakiContour(mu=Ef, kT=KT, n_poles=16)),
        ("ozaki_M32",  OzakiContour(mu=Ef, kT=KT, n_poles=32)),
        ("ozaki_M64",  OzakiContour(mu=Ef, kT=KT, n_poles=64)),
    ]

    # ---- collect union of contour energies ----
    seen = []
    for label, c in configs:
        cE, _ = c.points_and_weights()
        for z in cE:
            seen.append(complex(z))
    qatk_E_full = np.array(sorted(set(seen),
                                   key=lambda z: (z.real, z.imag)),
                            dtype=np.complex128)
    print(f"\n  Total unique Ozaki pole energies across "
          f"{len(configs)} configs: {qatk_E_full.size}")
    print(f"  QATK calls per side: {qatk_E_full.size * n_k} "
          f"(at 0.013s/call ~= "
          f"{0.013 * qatk_E_full.size * n_k:.0f}s post-setup)")

    # ---- QATK subprocess (single shot for union) ----
    qatk_run_dir = Path("/tmp/qatk_ozaki_probe")
    qatk_run_dir.mkdir(parents=True, exist_ok=True)
    cached_L = qatk_run_dir / "run" / "qatk_sigma_L.npy"
    cached_R = qatk_run_dir / "run" / "qatk_sigma_R.npy"
    cached_E = qatk_run_dir / "run" / "qatk_sigma_contour_E.npy"
    if cached_L.exists() and cached_R.exists() and cached_E.exists():
        E_cached = np.load(cached_E)
        # Verify cached union covers our needed energies exactly
        if E_cached.size == qatk_E_full.size and np.allclose(
                np.sort(E_cached.view(float)),
                np.sort(qatk_E_full.view(float))):
            print(f"\n  Reusing cached QATK Sigma at "
                  f"{qatk_run_dir / 'run'} ({E_cached.size} pts)")
            qatk_E_full = E_cached
        else:
            print(f"\n  Cache mismatch ({E_cached.size} vs "
                  f"{qatk_E_full.size}); re-running QATK")
            _run_qatk_subprocess(qatk_E_full, kpoints,
                                  qatk_run_dir / "run",
                                  tolerance=1.0e-8)
    else:
        _run_qatk_subprocess(qatk_E_full, kpoints, qatk_run_dir / "run",
                              tolerance=1.0e-8)
    qatk_sigL_full = np.load(qatk_run_dir / "run" / "qatk_sigma_L.npy")
    qatk_sigR_full = np.load(qatk_run_dir / "run" / "qatk_sigma_R.npy")
    print(f"  QATK Sigma shapes: L={qatk_sigL_full.shape}, "
          f"R={qatk_sigR_full.shape}")

    # ---- compute density for each gauge config (M=64, hermitise=True) ----
    densities = {}
    M64_contour = configs[2][1]
    gauges = [
        ("phi_zero",        np.zeros_like(phi_orb_V_absolute)),
        ("phi_absolute",    phi_orb_V_absolute),
        ("phi_centered",    phi_orb_V_absolute - 0.5 * Vbi_eff),
        ("phi_inverted",    -phi_orb_V_absolute),
    ]
    for gauge_label, phi_eV in gauges:
        label = f"M64_{gauge_label}"
        densities[label] = density_for_contour(
            M64_contour,
            H_dev_k=H_dev_k, S_dev_k=S_dev_k, kw=kw,
            phi_orb_eV=phi_eV.astype(np.complex128),
            qatk_sigL_full=qatk_sigL_full,
            qatk_sigR_full=qatk_sigR_full,
            qatk_E_full=qatk_E_full,
            n_atoms=n_atoms, opa=opa,
            label=label, hermitise=True)


    # ---- per-region table ----
    z_atom = np.asarray(data.coords_all)[:, data.contact_axis]
    z_min = z_atom.min()
    regions = [
        ("L extension (z<10)", list(range(8))),
        ("p-bulk (z=10-50)", [i for i in range(n_atoms)
                               if 10.0 + z_min <= z_atom[i] <= 50.0 + z_min]),
        ("p-bulk deep (z=30-50)", [i for i in range(n_atoms)
                                    if 30.0 + z_min <= z_atom[i] <= 50.0 + z_min]),
        ("junction (z=65-75)", [i for i in range(n_atoms)
                                if 65.0 + z_min <= z_atom[i] <= 75.0 + z_min]),
        ("n-bulk deep (z=85-110)", [i for i in range(n_atoms)
                                    if 85.0 + z_min <= z_atom[i] <= 110.0 + z_min]),
        ("R extension (z>130)", list(range(96, 104))),
    ]

    all_labels = list(densities.keys())

    print()
    print(f"  Per-region (n_combo - n_qatk) in milli-electrons/atom:")
    hdr = f"  {'region':<24s}"
    for label in all_labels:
        hdr += f"  {label:>22s}"
    print(hdr)
    for region_label, idx in regions:
        idx = np.asarray(idx, dtype=int)
        if idx.size == 0:
            continue
        nq = n_qatk_atom[idx].mean()
        row = f"  {region_label:<24s}"
        for label in all_labels:
            v = densities[label][idx].mean()
            row += f"  {(v - nq) * 1000:+22.4f}"
        print(row)
    print()
    print(f"  Per-region MAX |n_combo - n_qatk| in milli-electrons/atom:")
    hdr = f"  {'region':<24s}"
    for label in all_labels:
        hdr += f"  {label:>22s}"
    print(hdr)
    for region_label, idx in regions:
        idx = np.asarray(idx, dtype=int)
        if idx.size == 0:
            continue
        row = f"  {region_label:<24s}"
        for label in all_labels:
            v = densities[label][idx]
            err = np.max(np.abs(v - n_qatk_atom[idx]))
            row += f"  {err * 1000:22.4f}"
        print(row)
    print()
    print(f"  sum(n) (target {n_qatk_atom.sum():.4f}):")
    for label in all_labels:
        print(f"    [{label:>22s}] sum={densities[label].sum():.4f}")

    out_npz = ROOT / "device_sims/diagnostics/probe_qatk_ozaki.npz"
    np.savez(out_npz,
             z_atom=z_atom, n_qatk_atom=n_qatk_atom,
             phi_abs_atom_V=phi_qatk_atom_V, Ef_eV=Ef, Vbi_qatk_V=Vbi,
             **{f"n_{label}": densities[label] for label in all_labels})
    print(f"\n  saved -> {out_npz.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
