# -*- coding: utf-8 -*-
"""Add transverse-BZ k-resolved exports to the existing PN junction TB dump.

Loads the converged DeviceConfiguration from
``Device_Silicon_alpha_100_results.hdf5`` (produced by ``qatk_PN_junction.py``)
and computes:

* ``H_left_kstack.npy``, ``S_left_kstack.npy``,
  ``H_right_kstack.npy``, ``S_right_kstack.npy``
  -- shape ``(n_k, 2*n_lead, 2*n_lead)``: device H(kx, ky) sampled at each
  transverse Monkhorst-Pack point, sliced at the lead endpoints with the
  same convention as ``lead_blocks_from_device_endpoints``.
* ``Sigma_L_kstack.npy``, ``Sigma_R_kstack.npy``
  -- shape ``(n_k, n_E, n_lead_orb, n_lead_orb)``: Sancho-Rubio surface
  self-energy at the k-grid for each lead.
* ``kpoints_xy.npy``, ``kweights_xy.npy`` -- the transverse k-mesh.

The Gamma-only arrays (``H_left.npy``, ``Sigma_L_stack.npy``, etc.) and
``metadata.json`` are NOT regenerated; this script only adds the new
arrays and patches metadata to record the k-grid spec.

Run:
    /usr/eesww/synopsys/quantumatk/V-2023.12/mpi/bin/mpiexec -n 32 \
        /usr/eesww/synopsys/quantumatk/V-2023.12/bin/atkpython \
        qatk_scripts/qatk_PN_junction_kgrid_only.py
"""
import json
import os

import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "DFT_data", "TB_pn_junction")
HDF5_PATH = os.path.join(_SCRIPT_DIR, "Device_Silicon_alpha_100_results.hdf5")

# Self-energy energy axis (matches qatk_PN_junction.py)
NUM_SIGMA_POINTS = 401
SIGMA_WINDOW_EV = 4.0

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
    last_err = None
    try:
        H, S = calculateHamiltonianAndOverlap(
            device_configuration, kpoint=kpoint)
        return _to_numpy_eV(H), _to_numpy_eV(S)
    except Exception as exc:
        last_err = exc
    try:
        H, S = calculateHamiltonianAndOverlap(
            device_configuration, kpoint=kpoint[:2])
        return _to_numpy_eV(H), _to_numpy_eV(S)
    except Exception as exc:
        last_err = exc
    raise RuntimeError(
        f"calculateHamiltonianAndOverlap failed for kpoint {kpoint!r}: "
        f"{last_err}")


def _get_fermi_level_eV(device_configuration):
    calc = device_configuration.calculator()
    if hasattr(calc, "fermiLevel"):
        return float(calc.fermiLevel().inUnitsOf(eV))
    if hasattr(calc, "_electrodeFermiLevels"):
        ef_left, ef_right = calc._electrodeFermiLevels()
        return float(0.5 * (ef_left + ef_right).inUnitsOf(eV))
    cp = ChemicalPotential(device_configuration).evaluate()
    return float(np.mean(np.asarray(cp)) * 27.211386246)


# ---------------------------------------------------------------------------

def _master_print(msg):
    """Single-rank print so MPI runs don't duplicate every line."""
    if processIsMaster():
        print(msg, flush=True)


_master_print(f"Loading cached DeviceConfiguration from {HDF5_PATH}")
device_silicon_alpha_100 = nlread(HDF5_PATH, DeviceConfiguration)[-1]
calculator = device_silicon_alpha_100.calculator()
_master_print("  loaded.")

if not os.path.isdir(OUTPUT_DIR):
    raise RuntimeError(
        f"OUTPUT_DIR {OUTPUT_DIR} does not exist. "
        f"Run qatk_PN_junction.py first to produce the Gamma-only export.")

# All ranks participate in the collective ATK calls below; only rank 0
# accumulates the per-k results and writes them to disk at the end. The
# heavy `calculateHamiltonianAndOverlap` and `calculateSelfEnergy` calls
# are MPI-parallelized internally by ATK across whichever ranks are
# attached, so the loop body does benefit from `mpiexec -n N` even though
# it's a serial Python iteration.

fermi_level = _get_fermi_level_eV(device_silicon_alpha_100)
e_min = fermi_level - SIGMA_WINDOW_EV
e_max = fermi_level + SIGMA_WINDOW_EV
energy_values_absolute = np.linspace(e_min, e_max, NUM_SIGMA_POINTS) * eV

sigma_L_existing = np.load(os.path.join(OUTPUT_DIR, "Sigma_L_stack.npy"))
n_lead_orb = int(sigma_L_existing.shape[1])
_master_print(f"  n_lead_orb (from cached Sigma_L_stack.npy) = {n_lead_orb}")
_master_print(f"  Fermi level                                 = "
              f"{fermi_level:.6f} eV")
_master_print(f"  Energy window                               = "
              f"[{e_min:.3f}, {e_max:.3f}] eV ({NUM_SIGMA_POINTS} pts)")

kpoints, kweights = _monkhorst_pack_grid(N_KX, N_KY)
n_k = kpoints.shape[0]
_master_print(f"  k-grid                                      = "
              f"{N_KX}x{N_KY} = {n_k} points (Monkhorst-Pack, kz=0)")

# ---- 1) device H(kx, ky), S(kx, ky) sampled at each k ---------------
_master_print("")
_master_print(f"Sampling device H/S at {n_k} transverse k-points...")
HL_k_list, SL_k_list = [], []
HR_k_list, SR_k_list = [], []
for ik, kpt in enumerate(kpoints):
    if ik % max(1, n_k // 8) == 0:
        _master_print(f"  H/S(k) progress: {ik}/{n_k}  k={kpt}")
    H_dev_k, S_dev_k = _try_calculate_device_HS_at_k(
        device_silicon_alpha_100, list(map(float, kpt)))
    # Slice the same first/last 2*n_lead_orb endpoints used by the
    # Berkeley solver (see lead_blocks_from_device_endpoints).
    HL_k_list.append(H_dev_k[:2 * n_lead_orb, :2 * n_lead_orb])
    SL_k_list.append(S_dev_k[:2 * n_lead_orb, :2 * n_lead_orb])
    HR_k_list.append(H_dev_k[-2 * n_lead_orb:, -2 * n_lead_orb:])
    SR_k_list.append(S_dev_k[-2 * n_lead_orb:, -2 * n_lead_orb:])
HL_k_stack = np.array(HL_k_list)
SL_k_stack = np.array(SL_k_list)
HR_k_stack = np.array(HR_k_list)
SR_k_stack = np.array(SR_k_list)
_master_print(f"  H_left_kstack shape  = {HL_k_stack.shape}")
_master_print(f"  H_right_kstack shape = {HR_k_stack.shape}")

# ---- 2) Sigma_L(E, k_xy), Sigma_R(E, k_xy) --------------------------
_master_print("")
_master_print(f"Computing self-energies at {n_k} k-points x "
              f"{NUM_SIGMA_POINTS} energies "
              f"({n_k * NUM_SIGMA_POINTS} calls per side)...")
sigma_L_k_stack = np.empty(
    (n_k, NUM_SIGMA_POINTS, n_lead_orb, n_lead_orb), dtype=np.complex128)
sigma_R_k_stack = np.empty(
    (n_k, NUM_SIGMA_POINTS, n_lead_orb, n_lead_orb), dtype=np.complex128)
for ik, kpt in enumerate(kpoints):
    kpt_list = list(map(float, kpt))
    _master_print(f"  k {ik+1}/{n_k}  k={kpt_list}")
    for i, e_quant in enumerate(energy_values_absolute):
        if i % 50 == 0:
            _master_print(f"    energy {i}/{NUM_SIGMA_POINTS}")
        sig_L = calculateSelfEnergy(
            device_configuration=device_silicon_alpha_100,
            energy=e_quant,
            contribution=Left,
            kpoint=kpt_list,
            eta=1e-6 * Hartree,
        )
        sig_R = calculateSelfEnergy(
            device_configuration=device_silicon_alpha_100,
            energy=e_quant,
            contribution=Right,
            kpoint=kpt_list,
            eta=1e-6 * Hartree,
        )
        sigma_L_k_stack[ik, i] = _to_numpy_eV(sig_L)
        sigma_R_k_stack[ik, i] = _to_numpy_eV(sig_R)

# ---- 3) save (master rank only) -------------------------------------
if processIsMaster():
    print(flush=True)
    print(f"Saving k-resolved arrays to {OUTPUT_DIR}/ ...", flush=True)
    np.save(os.path.join(OUTPUT_DIR, "kpoints_xy.npy"), kpoints)
    np.save(os.path.join(OUTPUT_DIR, "kweights_xy.npy"), kweights)
    np.save(os.path.join(OUTPUT_DIR, "H_left_kstack.npy"), HL_k_stack)
    np.save(os.path.join(OUTPUT_DIR, "S_left_kstack.npy"), SL_k_stack)
    np.save(os.path.join(OUTPUT_DIR, "H_right_kstack.npy"), HR_k_stack)
    np.save(os.path.join(OUTPUT_DIR, "S_right_kstack.npy"), SR_k_stack)
    np.save(os.path.join(OUTPUT_DIR, "Sigma_L_kstack.npy"), sigma_L_k_stack)
    np.save(os.path.join(OUTPUT_DIR, "Sigma_R_kstack.npy"), sigma_R_k_stack)

    meta_path = os.path.join(OUTPUT_DIR, "metadata.json")
    with open(meta_path, encoding="utf-8") as f:
        metadata = json.load(f)
    metadata["transverse_kgrid"] = {
        "n_kx": int(N_KX),
        "n_ky": int(N_KY),
        "scheme": "Monkhorst-Pack centered on (0, 0, 0)",
        "fractional_range": "[-0.5, 0.5)",
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"  patched {meta_path} with transverse_kgrid spec", flush=True)

    print("=" * 72, flush=True)
    print("SUCCESS: k-resolved arrays added to", OUTPUT_DIR, flush=True)
    print(f"H_left_kstack       : {HL_k_stack.shape}", flush=True)
    print(f"H_right_kstack      : {HR_k_stack.shape}", flush=True)
    print(f"Sigma_L_kstack      : {sigma_L_k_stack.shape}", flush=True)
    print(f"Sigma_R_kstack      : {sigma_R_k_stack.shape}", flush=True)
    print(f"kpoints_xy          : {kpoints.shape}", flush=True)
    print(
        f"kweights_xy         : {kweights.shape} (sum={kweights.sum():.6f})",
        flush=True)
    print("=" * 72, flush=True)
