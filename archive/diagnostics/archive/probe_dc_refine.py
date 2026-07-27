"""Sweep DoubleContour parameters using QATK ``calculateSelfEnergy``.

Earlier ``probe_qatk_sigma_double_contour.py`` showed
``DoubleContour(arc=32, real=32, n_kT_above=20)`` already gives
machine-error agreement on the p-side and junction (<= 1 me/atom)
but leaves a +33 me/atom overshoot on the n-bulk and right
extension. This probe sweeps n_pts_real, n_pts_arc, n_kT_above,
eta_real to find a config that drives the n-side residual to
machine error.

QATK self-energy is used (no in-script caching). All configs are
batched into a single QATK subprocess call: the energies needed by
every config are concatenated and QATK is queried once. This is
correct caching (same physical Sigma reused across configs that
share energies), not the "wrong cache key" problem.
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
from energy_integration import DoubleContour
from negf_si import upper_arc_equilibrium_population_recursive
from negf_si import effective_hamiltonian_with_potential
from negf_functions import V0, KT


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
    """Return indices into ``source`` matching each entry of ``target``."""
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


def density_for_contour(contour, *, H_dev_k, S_dev_k, kw, phi_orb_V0,
                         qatk_sigL_full, qatk_sigR_full, qatk_E_full,
                         n_lead, n_atoms, opa, eta_negf=1.0e-3, label=""):
    n_k = H_dev_k.shape[0]
    cE, cw = contour.points_and_weights()
    n_E = cE.size

    # locate indices of cE inside qatk_E_full
    idx = _index_complex_energies(cE, qatk_E_full)
    sigL = qatk_sigL_full[:, idx]   # (n_k, n_E, n, n)
    sigR = qatk_sigR_full[:, idx]

    n_orb_acc = np.zeros(H_dev_k.shape[1], dtype=float)
    t0 = time.time()
    for ik in range(n_k):
        H_eff = effective_hamiltonian_with_potential(
            H_dev_k[ik], S_dev_k[ik], phi_orb_V0)
        S = np.asarray(S_dev_k[ik], dtype=np.complex128)
        n_orb = upper_arc_equilibrium_population_recursive(
            H_eff, S, sigma_fn=lambda *a, **kw_: (_ for _ in ()).throw(
                RuntimeError("fallback should not be called")),
            contour_E=cE, contour_weights=cw,
            eta=eta_negf,
            population_model="mulliken",
            SL_arc_cache=sigL[ik], SR_arc_cache=sigR[ik])
        n_orb_acc += float(kw[ik]) * n_orb
    den_t = time.time() - t0
    n_atom = 2.0 * n_orb_acc.reshape(n_atoms, opa).sum(axis=1)
    print(f"  [{label}] n_E={n_E:>3d}  density {den_t:5.1f}s, "
          f"sum={n_atom.sum():.4f}")
    return n_atom


def main():
    DATA = ROOT / "DFT_data/TB_pn_junction_2e19"
    print(f"loading data from {DATA.name}")
    data = load_pn_junction_data(str(DATA))
    Ef = float(data.metadata["fermi_level_eV"])
    Vbi = float(data.metadata.get("Vbi_qatk_V", 1.113))
    opa = int(data.orbs_per_atom or 10)
    n_lead = int(data.metadata["n_lead_orbitals"])
    n_atoms = data.H_device.shape[0] // opa
    print(f"  Ef={Ef:+.4f} eV, V_bi={Vbi:.3f} V, n_atoms={n_atoms}")

    phi_qatk_atom_V = np.load(DATA / "phi_qatk_atom_V.npy").astype(float)
    n_qatk_atom = np.load(DATA / "mulliken_qatk_per_atom.npy").astype(float)

    # ABSOLUTE QATK gauge: phi_L=0, phi_R=+V_bi
    phi_orb_V = np.repeat(phi_qatk_atom_V, opa)
    phi_orb_V0 = phi_orb_V / V0

    H_dev_k = np.load(DATA / "H_device_kstack.npy")
    S_dev_k = np.load(DATA / "S_device_kstack.npy")
    kw = np.load(DATA / "kweights_xy.npy").astype(float)
    kpoints = _build_kpoints()
    n_k = H_dev_k.shape[0]
    if kpoints.shape[0] != n_k:
        raise RuntimeError("k-grid mismatch")

    # ---- DC configs to sweep ----
    E_min = Ef - 15.0
    configs = [
        ("arc32_real32_nkT20_eta1e-3", DoubleContour(
            E_min=E_min, mu=Ef, kT=KT,
            n_pts_arc=32, n_pts_real=32,
            n_kT_below=5.0, n_kT_above=20.0,
            eta_real=1.0e-3, apply_fermi_on_arc=True)),
        ("arc32_real128_nkT20_eta1e-3", DoubleContour(
            E_min=E_min, mu=Ef, kT=KT,
            n_pts_arc=32, n_pts_real=128,
            n_kT_below=5.0, n_kT_above=20.0,
            eta_real=1.0e-3, apply_fermi_on_arc=True)),
        ("arc64_real128_nkT20_eta1e-3", DoubleContour(
            E_min=E_min, mu=Ef, kT=KT,
            n_pts_arc=64, n_pts_real=128,
            n_kT_below=5.0, n_kT_above=20.0,
            eta_real=1.0e-3, apply_fermi_on_arc=True)),
        ("arc32_real64_nkT40_eta1e-3", DoubleContour(
            E_min=E_min, mu=Ef, kT=KT,
            n_pts_arc=32, n_pts_real=64,
            n_kT_below=5.0, n_kT_above=40.0,
            eta_real=1.0e-3, apply_fermi_on_arc=True)),
        ("arc32_real128_nkT40_eta1e-3", DoubleContour(
            E_min=E_min, mu=Ef, kT=KT,
            n_pts_arc=32, n_pts_real=128,
            n_kT_below=5.0, n_kT_above=40.0,
            eta_real=1.0e-3, apply_fermi_on_arc=True)),
    ]

    # ---- collect union of contour energies ----
    seen = []
    for label, c in configs:
        cE, _ = c.points_and_weights()
        for z in cE:
            seen.append(complex(z))
    # dedupe by full complex precision (these are floats, exact match works)
    qatk_E_full = np.array(sorted(set(seen),
                                   key=lambda z: (z.real, z.imag)),
                            dtype=np.complex128)
    print(f"\n  Total unique contour energies across {len(configs)} configs: "
          f"{qatk_E_full.size}")
    print(f"  QATK calls per side: {qatk_E_full.size * n_k} "
          f"(at 0.013s/call ~= {0.013 * qatk_E_full.size * n_k:.0f}s post-setup)")

    # ---- QATK subprocess (single shot) ----
    qatk_run_dir = Path("/tmp/qatk_dc_refine")
    qatk_run_dir.mkdir(parents=True, exist_ok=True)
    _run_qatk_subprocess(qatk_E_full, kpoints, qatk_run_dir / "run",
                         tolerance=1.0e-8)
    qatk_sigL_full = np.load(qatk_run_dir / "run" / "qatk_sigma_L.npy")
    qatk_sigR_full = np.load(qatk_run_dir / "run" / "qatk_sigma_R.npy")
    print(f"  QATK Sigma shapes: L={qatk_sigL_full.shape}, "
          f"R={qatk_sigR_full.shape}")

    # ---- compute density for each config ----
    densities = {}
    for label, c in configs:
        densities[label] = density_for_contour(
            c,
            H_dev_k=H_dev_k, S_dev_k=S_dev_k, kw=kw,
            phi_orb_V0=phi_orb_V0,
            qatk_sigL_full=qatk_sigL_full,
            qatk_sigR_full=qatk_sigR_full,
            qatk_E_full=qatk_E_full,
            n_lead=n_lead, n_atoms=n_atoms, opa=opa,
            label=label)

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

    print()
    print(f"  Per-region (n_combo - n_qatk) in milli-electrons/atom:")
    hdr = f"  {'region':<24s}"
    for label, _ in configs:
        hdr += f"  {label:>30s}"
    print(hdr)
    for region_label, idx in regions:
        idx = np.asarray(idx, dtype=int)
        if idx.size == 0:
            continue
        nq = n_qatk_atom[idx].mean()
        row = f"  {region_label:<24s}"
        for label, _ in configs:
            v = densities[label][idx].mean()
            row += f"  {(v - nq) * 1000:+30.4f}"
        print(row)
    print()
    print(f"  sum(n) (target 416.000):")
    for label, _ in configs:
        print(f"    [{label:>32s}] sum={densities[label].sum():.4f}")

    # save
    out_npz = ROOT / "device_sims/diagnostics/probe_dc_refine.npz"
    np.savez(out_npz,
             z_atom=z_atom, n_qatk_atom=n_qatk_atom,
             phi_abs_atom_V=phi_qatk_atom_V, Ef_eV=Ef, Vbi_qatk_V=Vbi,
             **{f"n_{label}": densities[label] for label, _ in configs})
    print(f"\n  saved -> {out_npz.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
