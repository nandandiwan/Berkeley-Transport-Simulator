# -*- coding: utf-8 -*-
"""Extract converged ElectrostaticDifferencePotential from QATK HDF5.

Loads the already-converged DeviceConfiguration from
``Device_Silicon_alpha_100_2e19.hdf5`` (no SCF rerun) and computes:

  - phi_qatk_grid_V.npy           : 3D grid in Volts
  - phi_qatk_axis_x_A.npy / y / z : 1D axes in Angstrom
  - phi_qatk_z_avg_V.npy          : in-plane average phi(z)
  - phi_qatk_atom_V.npy           : phi sampled at each central atom

These are saved into DFT_data/TB_pn_junction_2e19/ next to the existing
Mulliken/Hamiltonian dumps so compare_berkeley_vs_qatk.py can plot
phi(z) directly.

Run with:
  /usr/eesww/synopsys/quantumatk/V-2023.12/bin/atkpython \
      qatk_scripts/qatk_extract_potential.py
"""
import json
import os
import sys

import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)

CONCENTRATION_CM3 = 2.0e19
for _arg in sys.argv[1:]:
    try:
        CONCENTRATION_CM3 = float(_arg)
    except ValueError:
        continue

_CONC_STR = "{:g}".format(CONCENTRATION_CM3).replace("+", "")
OUTPUT_DIR = os.path.join(
    _PROJECT_ROOT, "DFT_data", "TB_pn_junction_" + _CONC_STR)
HDF5_PATH = os.path.join(
    _SCRIPT_DIR, "Device_Silicon_alpha_100_" + _CONC_STR + ".hdf5")

if not os.path.exists(HDF5_PATH):
    raise SystemExit("ERROR: HDF5 not found: %s" % HDF5_PATH)
if not os.path.isdir(OUTPUT_DIR):
    raise SystemExit("ERROR: OUTPUT_DIR not found: %s" % OUTPUT_DIR)

print("=" * 60)
print("QATK potential extractor")
print("  HDF5      :", HDF5_PATH)
print("  OUTPUT_DIR:", OUTPUT_DIR)
print("=" * 60)

print("Loading DeviceConfiguration from HDF5...")
_devices = nlread(HDF5_PATH, DeviceConfiguration)
if not _devices:
    raise SystemExit("ERROR: no DeviceConfiguration in HDF5")
device = _devices[-1]

# Make sure a calculator with a populated density matrix is attached.
calc = None
try:
    calc = device.calculator()
except Exception:
    calc = None
if calc is None:
    print("  device has no calculator attached; trying to load one...")
    try:
        _calcs = nlread(HDF5_PATH, DeviceSemiEmpiricalCalculator)
        if _calcs:
            calc = _calcs[-1]
            device.setCalculator(calc)
    except Exception as exc:
        raise SystemExit(
            "ERROR: no calculator could be attached: %s" % exc)
print("  device calculator:", type(calc).__name__)

# ---------------------------------------------------------------------------
# Pull central-region atom positions so we can sample phi(z) at each atom.
# ---------------------------------------------------------------------------
central = device.centralRegion()
central_coords = np.array(
    [[float(c[0]), float(c[1]), float(c[2])]
     for c in central.cartesianCoordinates().inUnitsOf(Angstrom)],
    dtype=float)
n_atoms = central_coords.shape[0]
print("  n_atoms (central):", n_atoms)

extent = np.array(
    [float(v) for v in central.bravaisLattice()
     .primitiveVectors()[0].inUnitsOf(Angstrom)] +
    [float(v) for v in central.bravaisLattice()
     .primitiveVectors()[1].inUnitsOf(Angstrom)] +
    [float(v) for v in central.bravaisLattice()
     .primitiveVectors()[2].inUnitsOf(Angstrom)])
extent = extent.reshape(3, 3)
extent_diag = np.array([np.linalg.norm(extent[i]) for i in range(3)])
print("  central cell (A):", extent_diag.tolist())


# ---------------------------------------------------------------------------
# Helpers (copied verbatim from qatk_PN_junction.py for grid/axis access).
# ---------------------------------------------------------------------------
def _grid_array_volts(grid_obj):
    last_err = None
    for getter in (
        lambda g: np.asarray(g.inUnitsOf(Volt)),
        lambda g: np.asarray(g.toArray().inUnitsOf(Volt)),
        lambda g: np.asarray(g[:, :, :].inUnitsOf(Volt)),
        lambda g: np.asarray(g.inUnitsOf(Hartree)) * 27.21138386,
        lambda g: np.asarray(g.toArray().inUnitsOf(Hartree)) * 27.21138386,
        lambda g: np.asarray(g.inUnitsOf(eV)),
        lambda g: np.asarray(g.toArray().inUnitsOf(eV)),
    ):
        try:
            return getter(grid_obj)
        except Exception as exc:
            last_err = exc
            continue
    raise RuntimeError(
        "Could not extract phi grid in V: %s" % (last_err,))


def _grid_axes_angstrom(grid_obj, fallback_shape=None):
    for accessor in ("axis", "axisProjection", "_axis", "gridAxis"):
        method = getattr(grid_obj, accessor, None)
        if method is None:
            continue
        try:
            axes = []
            for i in range(3):
                a = method(i)
                axes.append(np.asarray(a.inUnitsOf(Angstrom)))
            return axes
        except Exception:
            continue
    for accessor in ("primitiveVectors", "cellBasisVectors", "lattice"):
        method = getattr(grid_obj, accessor, None)
        if method is None:
            continue
        try:
            vecs_obj = method() if callable(method) else method
            vecs = np.asarray(vecs_obj.inUnitsOf(Angstrom))
            if vecs.shape == (3, 3):
                L = np.array([np.linalg.norm(vecs[i]) for i in range(3)])
                if fallback_shape is None:
                    shape = grid_obj.shape() if hasattr(
                        grid_obj, "shape") else None
                else:
                    shape = fallback_shape
                if shape is None:
                    continue
                return [np.linspace(0.0, float(L[i]), int(shape[i]),
                                    endpoint=False) for i in range(3)]
        except Exception:
            continue
    if fallback_shape is None:
        try:
            fallback_shape = grid_obj.shape()
        except Exception:
            fallback_shape = (1, 1, 1)
    return [np.linspace(0.0, float(extent_diag[i]), int(fallback_shape[i]))
            for i in range(3)]


def _sample_at_atom_positions(grid_values_3d, axes_xyz_A, atom_coords_A):
    x_axis, y_axis, z_axis = axes_xyz_A
    nx, ny, nz = grid_values_3d.shape

    def _to_idx(pos, axis, n):
        x0 = float(axis[0])
        x1 = float(axis[-1])
        if n <= 1 or x1 == x0:
            return np.zeros_like(pos)
        return (pos - x0) / (x1 - x0) * (n - 1)
    ix = _to_idx(atom_coords_A[:, 0], x_axis, nx)
    iy = _to_idx(atom_coords_A[:, 1], y_axis, ny)
    iz = _to_idx(atom_coords_A[:, 2], z_axis, nz)
    ix = np.mod(ix, nx)
    iy = np.mod(iy, ny)
    iz = np.clip(iz, 0.0, nz - 1.0)
    ix0 = np.floor(ix).astype(int) % nx
    iy0 = np.floor(iy).astype(int) % ny
    iz0 = np.clip(np.floor(iz).astype(int), 0, nz - 2)
    ix1 = (ix0 + 1) % nx
    iy1 = (iy0 + 1) % ny
    iz1 = iz0 + 1
    fx = ix - np.floor(ix)
    fy = iy - np.floor(iy)
    fz = iz - iz0
    c000 = grid_values_3d[ix0, iy0, iz0]
    c001 = grid_values_3d[ix0, iy0, iz1]
    c010 = grid_values_3d[ix0, iy1, iz0]
    c011 = grid_values_3d[ix0, iy1, iz1]
    c100 = grid_values_3d[ix1, iy0, iz0]
    c101 = grid_values_3d[ix1, iy0, iz1]
    c110 = grid_values_3d[ix1, iy1, iz0]
    c111 = grid_values_3d[ix1, iy1, iz1]
    c00 = c000 * (1 - fx) + c100 * fx
    c01 = c001 * (1 - fx) + c101 * fx
    c10 = c010 * (1 - fx) + c110 * fx
    c11 = c011 * (1 - fx) + c111 * fx
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    return c0 * (1 - fz) + c1 * fz


# ---------------------------------------------------------------------------
print("Calculating ElectrostaticDifferencePotential...")
edp = ElectrostaticDifferencePotential(device)
phi_grid_V = _grid_array_volts(edp)
phi_axes_A = _grid_axes_angstrom(edp, fallback_shape=phi_grid_V.shape)
phi_z_avg_V = phi_grid_V.mean(axis=(0, 1))
phi_atom_V = _sample_at_atom_positions(phi_grid_V, phi_axes_A, central_coords)

print("  phi grid shape:", phi_grid_V.shape)
print("  phi range     : [{:+.4f}, {:+.4f}] V".format(
    phi_grid_V.min(), phi_grid_V.max()))
print("  phi(z_avg) ends: phi[0]={:+.4f} V, phi[-1]={:+.4f} V "
      "  (V_bi ~ {:+.4f})".format(
          phi_z_avg_V[0], phi_z_avg_V[-1],
          phi_z_avg_V[-1] - phi_z_avg_V[0]))
print("  phi_atom range : [{:+.4f}, {:+.4f}] V".format(
    phi_atom_V.min(), phi_atom_V.max()))

np.save(os.path.join(OUTPUT_DIR, "phi_qatk_grid_V.npy"), phi_grid_V)
np.save(os.path.join(OUTPUT_DIR, "phi_qatk_axis_x_A.npy"), phi_axes_A[0])
np.save(os.path.join(OUTPUT_DIR, "phi_qatk_axis_y_A.npy"), phi_axes_A[1])
np.save(os.path.join(OUTPUT_DIR, "phi_qatk_axis_z_A.npy"), phi_axes_A[2])
np.save(os.path.join(OUTPUT_DIR, "phi_qatk_z_avg_V.npy"), phi_z_avg_V)
np.save(os.path.join(OUTPUT_DIR, "phi_qatk_atom_V.npy"), phi_atom_V)

# Update metadata to reflect the new files (preserving prior keys).
meta_path = os.path.join(OUTPUT_DIR, "metadata.json")
metadata = {}
if os.path.exists(meta_path):
    try:
        with open(meta_path, "r") as f:
            metadata = json.load(f)
    except Exception:
        metadata = {}
ref = metadata.get("reference_data", {})
ref.update({
    "phi_qatk_grid_V": "phi_qatk_grid_V.npy (3D, in Volt)",
    "phi_qatk_z_avg_V": "in-plane average phi(z), shape (nz,)",
    "phi_qatk_atom_V": "phi sampled at central-region atoms, shape (n_atoms,)",
})
metadata["reference_data"] = ref
with open(meta_path, "w") as f:
    json.dump(metadata, f, indent=2)

print("=" * 60)
print("DONE: phi(z) saved to %s" % OUTPUT_DIR)
print("=" * 60)
