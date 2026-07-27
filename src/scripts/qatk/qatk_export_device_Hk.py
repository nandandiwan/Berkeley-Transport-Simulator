# -*- coding: utf-8 -*-
"""Export the **bare** device H(k_xy), S(k_xy) at each transverse k-point.

Uses QATK ``calculateHamiltonianAndOverlap`` on the equilibrium device.
This returns the semi-empirical lead-bulk TB Hamiltonian only:

    * NO converged SCF Hartree potential (phi)
    * NO applied source-drain bias voltage
    * Fixed doping profile is part of the TB calculator definition
      (p/n regions), not the self-consistent Hartree field

In NEGF, use ``H_eff = H_bare + delta_phi`` (and separate mu_L/mu_R at
finite bias).  Do **not** re-export H from finite-bias HDF5 files into
per-bias data directories; symlink the canonical bare arrays instead.

Outputs (saved to <OUTPUT_DIR>/):
    H_bare_kstack.npy     -- canonical bare TB, shape (n_k, N_orb, N_orb)
    S_bare_kstack.npy     -- overlap (identity for Bassani.Si_Basis here)
    H_device_kstack.npy   -- copy of H_bare_kstack (backward compatibility)
    S_device_kstack.npy   -- copy of S_bare_kstack
    kpoints_xy.npy        -- shape (n_k, 3) fractional coordinates
    kweights_xy.npy       -- shape (n_k,) quadrature weights summing to 1
    bare_hamiltonian_meta.json

Default: Device_Silicon_alpha_100_2e19.hdf5 -> DFT_data/TB_pn_junction_2e19/

Override with environment variables or positional CLI args (HDF5 OUTDIR).
Finite-bias HDF5 export is blocked unless ``QATK_ALLOW_BIAS_HDF5=1`` (not
recommended for H_device_kstack.npy).

Run:
    /usr/eesww/synopsys/quantumatk/V-2023.12/mpi/bin/mpiexec -n 32 \
        /usr/eesww/synopsys/quantumatk/V-2023.12/bin/atkpython \
        qatk_scripts/qatk_export_device_Hk.py \
        [HDF5_PATH] [OUTPUT_DIR]
"""
import json
import os
import sys

import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)

# Defaults: equilibrium 2e19 device (canonical bare TB source).
_DEFAULT_HDF5 = os.path.join(
    _SCRIPT_DIR, "Device_Silicon_alpha_100_2e19.hdf5")
_DEFAULT_OUTDIR = os.path.join(
    _PROJECT_ROOT, "DFT_data", "TB_pn_junction_2e19")
_ALLOW_BIAS_HDF5 = os.environ.get("QATK_ALLOW_BIAS_HDF5", "").strip() in (
    "1", "true", "True", "yes")

HDF5_PATH = os.environ.get("QATK_HDF5", _DEFAULT_HDF5)
OUTPUT_DIR = os.environ.get("QATK_OUTDIR", _DEFAULT_OUTDIR)

# Positional args override env vars (so CLI wins).
_argv = [a for a in sys.argv[1:] if a not in ("--", )]
if len(_argv) >= 1:
    HDF5_PATH = _argv[0]
if len(_argv) >= 2:
    OUTPUT_DIR = _argv[1]

# Transverse Brillouin-zone Monkhorst-Pack grid (kx, ky) at kz=0.
N_KX = 4
N_KY = 4


def _to_numpy_eV(matrix):
    if hasattr(matrix, "inUnitsOf"):
        return np.array(matrix.inUnitsOf(eV))
    return np.array(matrix)


def _monkhorst_pack_grid(n_kx, n_ky):
    kx = (np.arange(n_kx) + 0.5) / n_kx - 0.5
    ky = (np.arange(n_ky) + 0.5) / n_ky - 0.5
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    kpoints = np.stack(
        [KX.ravel(), KY.ravel(), np.zeros(KX.size)], axis=1)
    weights = np.full(KX.size, 1.0 / KX.size)
    return kpoints, weights


def _try_calculate_device_HS_at_k(device_configuration, kpoint):
    """Try a few QATK API spellings to extract device H(k_xy), S(k_xy)."""
    errors = []
    try:
        H, S = calculateHamiltonianAndOverlap(
            device_configuration, kpoint=kpoint)
        return _to_numpy_eV(H), _to_numpy_eV(S)
    except Exception as exc:
        errors.append(f"kpoint={kpoint!r}: {exc}")
    try:
        H, S = calculateHamiltonianAndOverlap(
            device_configuration, kpoint=kpoint[:2])
        return _to_numpy_eV(H), _to_numpy_eV(S)
    except Exception as exc:
        errors.append(f"kpoint={kpoint[:2]!r}: {exc}")
    try:
        kpt_tuple = tuple(float(x) for x in kpoint)
        H, S = calculateHamiltonianAndOverlap(
            device_configuration, kpoint=kpt_tuple)
        return _to_numpy_eV(H), _to_numpy_eV(S)
    except Exception as exc:
        errors.append(f"kpoint=tuple{tuple(kpoint)}: {exc}")
    raise RuntimeError(
        f"calculateHamiltonianAndOverlap failed:\n" +
        "\n".join(f"  attempt {i+1}: {e}" for i, e in enumerate(errors)))


def _master_print(msg):
    if processIsMaster():
        print(msg, flush=True)


def _load_device(hdf5_path):
    """Load DeviceConfiguration with an attached calculator (required for H/S)."""
    objs = nlread(hdf5_path)
    for obj in reversed(objs):
        if isinstance(obj, DeviceConfiguration):
            try:
                if obj.calculator() is not None:
                    return obj
            except Exception:
                continue
    devs = [o for o in objs if isinstance(o, DeviceConfiguration)]
    calcs = [o for o in objs if isinstance(o, DeviceSemiEmpiricalCalculator)]
    if devs and calcs:
        devs[-1].setCalculator(calcs[-1])
        return devs[-1]
    raise RuntimeError("No DeviceConfiguration with calculator in %s" % hdf5_path)


def _is_finite_bias_hdf5(path):
    base = os.path.basename(path).lower()
    if "vbias" not in base:
        return False
    for token in ("p0p0000v", "n0p0000v", "_0v", "p0v", "n0v"):
        if token in base:
            return False
    return True


# ---------------------------------------------------------------------------
_master_print("=" * 72)
_master_print("Export BARE TB H(k), S(k)  (no Hartree phi, no applied V_bias)")
_master_print("  HDF5 : %s" % HDF5_PATH)
_master_print("  OUT  : %s" % OUTPUT_DIR)
if _is_finite_bias_hdf5(HDF5_PATH) and not _ALLOW_BIAS_HDF5:
    _master_print("")
    _master_print("ERROR: refusing to export H from a finite-bias HDF5 file.")
    _master_print("  Finite-bias exports include ~V_bias on the diagonal.")
    _master_print("  Use the equilibrium HDF5 instead, or set")
    _master_print("  QATK_ALLOW_BIAS_HDF5=1 to override (not recommended).")
    sys.exit(1)

device_config = _load_device(HDF5_PATH)
_master_print("  loaded (calculator attached).")

if not os.path.isdir(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

kpoints, kweights = _monkhorst_pack_grid(N_KX, N_KY)
n_k = kpoints.shape[0]
_master_print(f"  k-grid: {N_KX}x{N_KY} = {n_k} points (Monkhorst-Pack, kz=0)")

# Get device size from Gamma-point call (no kpoint arg = Gamma)
_master_print("  probing device size at Gamma (no kpoint arg)...")
try:
    H_probe, S_probe = calculateHamiltonianAndOverlap(device_config)
    H_probe = _to_numpy_eV(H_probe)
    S_probe = _to_numpy_eV(S_probe)
    _master_print(f"  Gamma H/S (no kpoint) OK: shape={H_probe.shape}")
except Exception as exc:
    _master_print(f"  Gamma (no kpoint) failed: {exc}")
    _master_print("  trying with explicit kpoint=[0,0,0]...")
    H_probe, S_probe = _try_calculate_device_HS_at_k(
        device_config, [0.0, 0.0, 0.0])
N_orb = H_probe.shape[0]
_master_print(f"  N_orb = {N_orb}")
_master_print(f"  Output size: {n_k} x {N_orb} x {N_orb} x 16 bytes = "
              f"{n_k * N_orb * N_orb * 16 / 1e6:.1f} MB per array")

# Quick test: verify kpoint= argument works for a non-Gamma point
_k_resolved_ok = False
_master_print("  testing H/S at first off-Gamma k-point...")
try:
    _test_H, _test_S = _try_calculate_device_HS_at_k(
        device_config, list(map(float, kpoints[0])))
    _master_print(f"  OK: shape={_test_H.shape}")
    _k_resolved_ok = True
except Exception as exc:
    _master_print(f"  FAILED: {exc}")

if not _k_resolved_ok:
    _master_print("  Falling back to Gamma-only (replicating for all k)...")
    H_k_stack = np.tile(H_probe[None, :, :], (n_k, 1, 1))
    S_k_stack = np.tile(S_probe[None, :, :], (n_k, 1, 1))
    _master_print(f"  WARNING: using Gamma-only H replicated {n_k} times")
    _master_print("  This means the k-dependence comes only from self-energies")
else:
    # Compute H(k), S(k) at each transverse k-point
    _master_print(f"\nSampling full device H/S at {n_k} transverse k-points...")
    H_k_stack = np.empty((n_k, N_orb, N_orb), dtype=np.complex128)
    S_k_stack = np.empty((n_k, N_orb, N_orb), dtype=np.complex128)

    for ik, kpt in enumerate(kpoints):
        _master_print(f"  k {ik+1}/{n_k}  kpt=({kpt[0]:.4f}, {kpt[1]:.4f})")
        H_k, S_k = _try_calculate_device_HS_at_k(
            device_config, list(map(float, kpt)))
        H_k_stack[ik] = H_k
        S_k_stack[ik] = S_k

# Save (master rank only)
if processIsMaster():
    print(flush=True)
    print(f"Saving to {OUTPUT_DIR}/ ...", flush=True)
    bare_h_path = os.path.join(OUTPUT_DIR, "H_bare_kstack.npy")
    bare_s_path = os.path.join(OUTPUT_DIR, "S_bare_kstack.npy")
    np.save(bare_h_path, H_k_stack)
    np.save(bare_s_path, S_k_stack)
    # Backward-compatible names (same arrays).
    np.save(os.path.join(OUTPUT_DIR, "H_device_kstack.npy"), H_k_stack)
    np.save(os.path.join(OUTPUT_DIR, "S_device_kstack.npy"), S_k_stack)
    np.save(os.path.join(OUTPUT_DIR, "kpoints_xy.npy"), kpoints)
    np.save(os.path.join(OUTPUT_DIR, "kweights_xy.npy"), kweights)

    I_orb = np.eye(N_orb)
    s_dev_i = float(np.max(np.abs(S_k_stack - I_orb[None, :, :])))
    phi_corr = None
    phi_path = os.path.join(OUTPUT_DIR, "phi_qatk_atom_V.npy")
    if os.path.isfile(phi_path):
        phi_orb = np.repeat(np.load(phi_path), 10)
        phi_corr = float(np.corrcoef(
            np.real(np.diag(H_k_stack[0])), phi_orb)[0, 1])

    bare_meta = {
        "hamiltonian_type": "bare_tb_semiempirical",
        "source_api": "calculateHamiltonianAndOverlap",
        "source_hdf5": os.path.abspath(HDF5_PATH),
        "includes_hartree_phi": False,
        "includes_applied_bias_voltage": False,
        "doping_in_tb_calculator": True,
        "note": (
            "Bare lead-bulk TB from the semi-empirical calculator. "
            "SCF Hartree phi and applied V_bias are added separately in "
            "Berkeley NEGF (H_eff = H_bare + delta_phi)."
        ),
        "max_S_minus_I": s_dev_i,
        "phi_diagonal_correlation_at_k0": phi_corr,
        "n_kx": int(N_KX),
        "n_ky": int(N_KY),
        "n_k_total": int(n_k),
        "N_orb": int(N_orb),
        "files": {
            "canonical": ["H_bare_kstack.npy", "S_bare_kstack.npy"],
            "legacy_aliases": ["H_device_kstack.npy", "S_device_kstack.npy"],
            "k_grid": ["kpoints_xy.npy", "kweights_xy.npy"],
        },
    }
    with open(os.path.join(OUTPUT_DIR, "bare_hamiltonian_meta.json"),
              "w", encoding="utf-8") as f:
        json.dump(bare_meta, f, indent=2)

    meta_path = os.path.join(OUTPUT_DIR, "metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            metadata = json.load(f)
    else:
        metadata = {}
    metadata["bare_hamiltonian"] = bare_meta
    metadata["device_Hk"] = {
        "n_kx": int(N_KX),
        "n_ky": int(N_KY),
        "n_k_total": int(n_k),
        "N_orb": int(N_orb),
        "scheme": "Monkhorst-Pack centered on (0, 0, 0)",
        "hamiltonian_type": "bare_tb_semiempirical",
        "files": ["H_bare_kstack.npy", "S_bare_kstack.npy",
                  "H_device_kstack.npy", "S_device_kstack.npy",
                  "kpoints_xy.npy", "kweights_xy.npy"],
    }
    if "data_source" in metadata and "5e20" in str(metadata["data_source"]):
        metadata["data_source"] = (
            "bare H/S from Device_Silicon_alpha_100_2e19.hdf5 via "
            "qatk_export_device_Hk.py; Mulliken/phi from 2e19 QATK run")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("=" * 72, flush=True)
    print("SUCCESS: BARE TB H(k), S(k) exported", flush=True)
    print(f"  H_bare_kstack   : {H_k_stack.shape}", flush=True)
    print(f"  S_bare_kstack   : {S_k_stack.shape}", flush=True)
    print(f"  max|S-I| @ k=0  : {s_dev_i:.3e}", flush=True)
    if phi_corr is not None:
        print(f"  corr(diag H, phi): {phi_corr:+.4f}  (bare => |corr| << 1)",
              flush=True)
    print(f"  kpoints_xy      : {kpoints.shape}", flush=True)
    print(f"  kweights_xy     : {kweights.shape} "
          f"(sum={kweights.sum():.6f})", flush=True)
    print(f"  Storage          : "
          f"{2 * H_k_stack.nbytes / 1e6:.1f} MB total", flush=True)
    print("=" * 72, flush=True)
