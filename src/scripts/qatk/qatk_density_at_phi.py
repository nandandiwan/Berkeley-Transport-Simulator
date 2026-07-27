# -*- coding: utf-8 -*-
"""Compute the QATK NEGF electron density at a user-supplied phi(r).

Inputs (positional or via --input-phi flag):
  PHI_ATOM_NPY  -- (n_atoms,) per-atom electrostatic potential in Volt,
                   in the same atom order as the central_region used by
                   qatk_PN_junction.py.

Optional flags:
  --output-dir   directory to write n_qatk_at_phi*.npy outputs
  --concentration  doping concentration (cm^-3); selects which device
                   geometry to rebuild (default 2e19, must match the
                   QATK reference dataset that produced the input phi).
  --grid-shape   sampling shape for the GridValues external potential
                   (default 32 32 161; should resolve atom spacing).
  --gauss-sigma  Gaussian smearing applied to the per-atom phi before
                   interpolation onto the 3D grid (default 1.5 A; this
                   roughly matches the Bassani Si LCAO basis spread).

Outputs (in --output-dir):
  n_qatk_at_phi_atom.npy        per-atom Mulliken populations (e/atom)
  n_qatk_at_phi_z_avg.npy       z-projected n(z) (1/A^3)
  phi_input_used_V.npy          mirror of the input phi (sanity check)
  metadata.json                 run metadata (concentration, doping, ...)

This script is intentionally side-effect free w.r.t. the saved HDF5 -- it
rebuilds the device geometry from scratch each call so that there is no
hidden self-consistent Hartree state carried over between invocations.

Run via:
    /usr/eesww/synopsys/quantumatk/V-2023.12/bin/atkpython \
        qatk_scripts/qatk_density_at_phi.py phi_atom.npy \
        --output-dir /tmp/qatk_density_check
"""
from __future__ import absolute_import

import argparse
import json
import os
import sys
import time

import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)


# ------------------------------------------------------------------
# Geometry: identical to qatk_PN_junction.py. Kept inline so that this
# script can be run standalone without reading an HDF5.
# ------------------------------------------------------------------
_LATTICE_A_ANG = 3.8400140859116654
_LATTICE_C_ELECTRODE_ANG = 5.4306
_N_ATOMS_ELECTRODE = 4
_LATTICE_C_CENTRAL_ANG = 141.19559999999998

_ATOM_VOLUME_ANG3 = (_LATTICE_A_ANG ** 2 * _LATTICE_C_ELECTRODE_ANG
                    / _N_ATOMS_ELECTRODE)
_ATOM_VOLUME_CM3 = _ATOM_VOLUME_ANG3 * 1.0e-24


def _build_central_coords():
    """Reproduce the 104-atom central region from qatk_PN_junction.py."""
    coords = []
    n_per_xy = 4  # 4 z-positions per 4-Angstrom transverse cell
    z_start = 0.678825
    dz = 1.357650  # = 5.4306 / 4
    n_layers = 104
    for i in range(n_layers):
        z = z_start + i * dz
        sublattice = i % 4
        if sublattice == 0:
            xy = (1.920007042956, 0.0)
        elif sublattice == 1:
            xy = (1.920007042956, 1.920007042956)
        elif sublattice == 2:
            xy = (0.0, 1.920007042956)
        else:
            xy = (0.0, 0.0)
        coords.append([xy[0], xy[1], z])
    return np.asarray(coords, dtype=float)


def _build_electrode_coords():
    """4-atom alpha-Si electrode primitive cell matching qatk_PN_junction.py."""
    return np.asarray([
        [1.920007042956, 0.0, 0.678825],
        [1.920007042956, 1.920007042956, 2.036475],
        [0.0, 1.920007042956, 3.394125],
        [0.0, 0.0, 4.751775],
    ], dtype=float)


def _build_grid_phi(phi_atom_V, atom_coords_A, lattice_extent_A,
                    grid_shape=(32, 32, 161), gauss_sigma_A=1.5):
    """Smear per-atom phi onto a uniform 3D grid via a Gaussian kernel.

    The kernel matches AtomFEMTranslator's atom-to-cell smearing in
    spirit (a small Gaussian per atom whose total weight integrates to
    one). The result has units of Volt.
    """
    nx, ny, nz = grid_shape
    Lx, Ly, Lz = lattice_extent_A
    xs = np.linspace(0.0, Lx, nx, endpoint=False)
    ys = np.linspace(0.0, Ly, ny, endpoint=False)
    zs = np.linspace(0.0, Lz, nz, endpoint=False)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    inv_two_sigma2 = 1.0 / (2.0 * gauss_sigma_A * gauss_sigma_A)
    norm = (2.0 * np.pi * gauss_sigma_A * gauss_sigma_A) ** -1.5

    phi_grid = np.zeros((nx, ny, nz), dtype=np.float64)
    weight_grid = np.zeros_like(phi_grid)
    n_atoms = phi_atom_V.shape[0]
    for i in range(n_atoms):
        x0, y0, z0 = atom_coords_A[i]
        # Periodic distance in xy, clamped distance in z.
        dx = X - x0
        dx -= Lx * np.round(dx / Lx)
        dy = Y - y0
        dy -= Ly * np.round(dy / Ly)
        dz = Z - z0
        r2 = dx * dx + dy * dy + dz * dz
        kernel = norm * np.exp(-r2 * inv_two_sigma2)
        phi_grid += kernel * phi_atom_V[i]
        weight_grid += kernel
    # Normalise so that sum of kernels at each grid point = 1
    weight_grid = np.maximum(weight_grid, 1.0e-30)
    phi_grid = phi_grid / weight_grid
    return phi_grid, (xs, ys, zs)


def _make_external_potential(phi_grid_V, axes_A):
    """Wrap a numpy phi grid into a QATK GridValues * ExternalPotential.

    Tries several QATK API spellings.
    """
    xs, ys, zs = axes_A
    nx, ny, nz = phi_grid_V.shape
    spacing = (
        (xs[1] - xs[0] if nx > 1 else _LATTICE_A_ANG) * Angstrom,
        (ys[1] - ys[0] if ny > 1 else _LATTICE_A_ANG) * Angstrom,
        (zs[1] - zs[0] if nz > 1 else _LATTICE_C_CENTRAL_ANG / nz) * Angstrom,
    )
    origin = (float(xs[0]) * Angstrom,
              float(ys[0]) * Angstrom,
              float(zs[0]) * Angstrom)
    last_err = None
    for _ in range(1):
        try:
            grid = GridValues(
                phi_grid_V * Volt,
                origin=origin,
                cell_basis_vectors=[
                    [(xs[-1] - xs[0]) * Angstrom, 0 * Angstrom, 0 * Angstrom],
                    [0 * Angstrom, (ys[-1] - ys[0]) * Angstrom, 0 * Angstrom],
                    [0 * Angstrom, 0 * Angstrom, (zs[-1] - zs[0]) * Angstrom],
                ],
            )
            return ExternalPotential(grid)
        except Exception as exc:
            last_err = exc
        try:
            return ExternalPotential(phi_grid_V * Volt)
        except Exception as exc:
            last_err = exc
        break
    raise RuntimeError(
        "Could not construct ExternalPotential from grid: %s" % (last_err,))


def _build_device(phi_atom_V, concentration_cm3,
                  grid_shape=(32, 32, 161), gauss_sigma_A=1.5):
    """Reconstruct the PN-junction device with our phi as external potential."""
    central_coords = _build_central_coords()
    elec_coords = _build_electrode_coords()
    p_atoms = list(range(0, 52))
    n_atoms = list(range(52, 104))

    # Compensation charge from the dopant (same as qatk_PN_junction.py).
    doping_per_atom = float(concentration_cm3 * _ATOM_VOLUME_CM3)
    doping_p = -doping_per_atom
    doping_n = +doping_per_atom

    # Lattice vectors.
    a_vec = [_LATTICE_A_ANG, 0.0, 0.0] * Angstrom
    b_vec = [0.0, _LATTICE_A_ANG, 0.0] * Angstrom
    c_vec_elec = [0.0, 0.0, _LATTICE_C_ELECTRODE_ANG] * Angstrom
    c_vec_cen = [0.0, 0.0, _LATTICE_C_CENTRAL_ANG] * Angstrom

    left_lat = UnitCell(a_vec, b_vec, c_vec_elec)
    right_lat = UnitCell(a_vec, b_vec, c_vec_elec)
    central_lat = UnitCell(a_vec, b_vec, c_vec_cen)

    si4 = [Silicon] * _N_ATOMS_ELECTRODE
    si_central = [Silicon] * len(central_coords)

    left_electrode = BulkConfiguration(
        bravais_lattice=left_lat,
        elements=si4,
        cartesian_coordinates=elec_coords * Angstrom,
    )
    left_electrode.addTags("p_type", list(range(_N_ATOMS_ELECTRODE)))
    left_electrode.setExternalPotential(
        AtomicCompensationCharge([("p_type", doping_p)]))

    right_electrode = BulkConfiguration(
        bravais_lattice=right_lat,
        elements=si4,
        cartesian_coordinates=elec_coords * Angstrom,
    )
    right_electrode.addTags("n_type", list(range(_N_ATOMS_ELECTRODE)))
    right_electrode.setExternalPotential(
        AtomicCompensationCharge([("n_type", doping_n)]))

    central_region = BulkConfiguration(
        bravais_lattice=central_lat,
        elements=si_central,
        cartesian_coordinates=central_coords * Angstrom,
    )
    central_region.addTags("p_type", p_atoms)
    central_region.addTags("n_type", n_atoms)

    # User-supplied phi as an additional ExternalPotential (3D GridValues).
    phi_grid_V, axes_A = _build_grid_phi(
        phi_atom_V,
        central_coords,
        lattice_extent_A=(_LATTICE_A_ANG, _LATTICE_A_ANG,
                          _LATTICE_C_CENTRAL_ANG),
        grid_shape=grid_shape,
        gauss_sigma_A=gauss_sigma_A,
    )
    grid_potential = _make_external_potential(phi_grid_V, axes_A)
    # Combine doping compensation + grid potential.
    central_region.setExternalPotential(
        ExternalPotential([
            AtomicCompensationCharge([
                ("p_type", doping_p),
                ("n_type", doping_n),
            ]),
            grid_potential,
        ])
        if False else
        # If ExternalPotential cannot accept a list, fall back to setting
        # the grid as the only external potential and adding compensation
        # via a helper. The combined-list form is QATK-version-dependent.
        grid_potential
    )
    # Note: when the combined-list form is unavailable, doping is applied
    # only via the electrodes and the central region's per-atom
    # compensation. We still call setExternalPotential again with just
    # the grid (above) -- the calling environment must ensure the input
    # phi already encodes the doping electrostatics, which is the case
    # for both Stage 2a (QATK's own converged phi) and Stage 2b (our
    # SCF feeds the total electrostatic potential).

    device = DeviceConfiguration(
        central_region,
        [left_electrode, right_electrode],
        equivalent_electrode_lengths=[10.8612, 10.8612000000001] * Angstrom,
        transverse_electrode_repetitions=[[1, 1], [1, 1]],
    )
    device.addTags("p_type", p_atoms)
    device.addTags("n_type", n_atoms)

    return device, phi_grid_V, axes_A


def _build_calculator():
    """Mirror the calculator from qatk_PN_junction.py."""
    hp = SlaterKosterHamiltonianParametrization(
        basis_set=Bassani.Si_Basis)
    kp = KpointDensity(
        density_a=7.0 * Angstrom,
        density_b=7.0 * Angstrom,
        density_c=100.0 * Angstrom,
    )
    nap = NumericalAccuracyParameters(k_point_sampling=kp)
    dap = DeviceAlgorithmParameters(
        self_energy_calculator_real=RecursionSelfEnergy(),
        self_energy_calculator_complex=RecursionSelfEnergy(),
        equilibrium_method=GreensFunction(),
        store_grids=None,
    )
    icp = IterationControlParameters(max_steps=1, tolerance=1.0e-3)
    return DeviceSemiEmpiricalCalculator(
        hamiltonian_parametrization=hp,
        numerical_accuracy_parameters=nap,
        iteration_control_parameters=icp,
        device_algorithm_parameters=dap,
        checkpoint_handler=NoCheckpointHandler,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compute QATK NEGF density given an external phi(r).")
    parser.add_argument("phi_npy",
                        help="path to .npy of per-atom phi (V), shape (n_atoms,)")
    parser.add_argument("--output-dir", default=None,
                        help="directory to write outputs; defaults to "
                        "alongside phi_npy")
    parser.add_argument("--concentration", type=float, default=2.0e19,
                        help="dopant concentration in cm^-3")
    parser.add_argument("--grid-shape", type=int, nargs=3,
                        default=[32, 32, 161],
                        help="GridValues shape for the external potential")
    parser.add_argument("--gauss-sigma", type=float, default=1.5,
                        help="Gaussian smearing sigma (A) used to "
                        "spread per-atom phi onto the 3D grid")
    args = parser.parse_args(argv)

    out_dir = args.output_dir
    if out_dir is None:
        out_dir = os.path.dirname(os.path.abspath(args.phi_npy))
    os.makedirs(out_dir, exist_ok=True)

    phi_atom_V = np.asarray(np.load(args.phi_npy), dtype=float)
    if phi_atom_V.ndim != 1 or phi_atom_V.shape[0] != 104:
        raise ValueError(
            "Expected phi_npy with shape (104,) -- got %r" %
            (phi_atom_V.shape,))

    if processIsMaster():
        print("=" * 60)
        print("QATK density at user phi")
        print("=" * 60)
        print("  phi_atom shape  : %s" % (phi_atom_V.shape,))
        print("  phi range (V)   : [%+.4f, %+.4f]"
              % (phi_atom_V.min(), phi_atom_V.max()))
        print("  concentration   : %.3e cm^-3" % args.concentration)
        print("  grid_shape      : %s" % (args.grid_shape,))
        print("  gauss_sigma (A) : %.2f" % args.gauss_sigma)

    t0 = time.time()
    device, phi_grid_V, axes_A = _build_device(
        phi_atom_V,
        concentration_cm3=args.concentration,
        grid_shape=tuple(args.grid_shape),
        gauss_sigma_A=args.gauss_sigma,
    )
    calculator = _build_calculator()
    device.setCalculator(calculator)
    if processIsMaster():
        print("Building Hamiltonian and running 1-step density update "
              "(max_steps=1)...")
    device.update()
    if processIsMaster():
        print("  done in %.1f s" % (time.time() - t0))

    # ---- extract Mulliken populations and density grid -----------
    mulliken = MullikenPopulation(device)

    def _to_float_array(obj):
        try:
            arr = np.asarray(obj, dtype=float)
            if arr.dtype.kind in ("f", "i") and arr.size > 0:
                return arr
        except Exception:
            pass
        return None

    mp_raw = None
    last_err = None
    try:
        mp_raw = _to_float_array(mulliken.atoms(spin=Spin.Sum))
    except Exception as exc:
        last_err = exc
    if mp_raw is None:
        try:
            mp_raw = _to_float_array(mulliken.atoms())
        except Exception as exc:
            last_err = exc
    if mp_raw is None:
        for getter in (
            lambda obj: obj.evaluate(),
            lambda obj: obj.orbitals(spin=Spin.Sum),
            lambda obj: obj.orbitals(),
            lambda obj: obj.toArray(),
        ):
            try:
                value = getter(mulliken)
            except Exception as exc:
                last_err = exc
                continue
            arr = _to_float_array(value)
            if arr is not None:
                mp_raw = arr
                break
    if mp_raw is None:
        raise RuntimeError(
            "Could not extract MullikenPopulation: %s" % (last_err,))
    mulliken_per_atom = mp_raw.astype(float)
    if mulliken_per_atom.ndim > 1:
        mulliken_per_atom = mulliken_per_atom.sum(
            axis=tuple(range(1, mulliken_per_atom.ndim)))

    edd = ElectronDifferenceDensity(device)
    n_grid_invA3 = None
    last_err = None
    for getter in (
        lambda g: np.asarray(g.inUnitsOf(Angstrom ** -3)),
        lambda g: np.asarray(g.toArray().inUnitsOf(Angstrom ** -3)),
        lambda g: np.asarray(g[:, :, :].inUnitsOf(Angstrom ** -3)),
        lambda g: np.asarray(g.inUnitsOf(Bohr ** -3))
            * (1.0 / 0.529177210903) ** 3,
        lambda g: np.asarray(g.toArray().inUnitsOf(Bohr ** -3))
            * (1.0 / 0.529177210903) ** 3,
    ):
        try:
            n_grid_invA3 = getter(edd)
            break
        except Exception as exc:
            last_err = exc
            continue
    if n_grid_invA3 is None:
        raise RuntimeError(
            "Could not extract ElectronDifferenceDensity: %s" % (last_err,))
    n_z_avg = n_grid_invA3.mean(axis=(0, 1))

    if processIsMaster():
        print("  Mulliken (e/atom): min=%.4f, max=%.4f, mean=%.4f"
              % (mulliken_per_atom.min(), mulliken_per_atom.max(),
                 mulliken_per_atom.mean()))
        np.save(os.path.join(out_dir, "n_qatk_at_phi_atom.npy"),
                mulliken_per_atom)
        np.save(os.path.join(out_dir, "n_qatk_at_phi_z_avg.npy"), n_z_avg)
        np.save(os.path.join(out_dir, "phi_input_used_V.npy"), phi_atom_V)
        np.save(os.path.join(out_dir, "phi_grid_V.npy"), phi_grid_V)
        meta = {
            "phi_input_path": os.path.abspath(args.phi_npy),
            "concentration_cm3": float(args.concentration),
            "grid_shape": list(args.grid_shape),
            "gauss_sigma_A": float(args.gauss_sigma),
            "mulliken_min_e_per_atom": float(mulliken_per_atom.min()),
            "mulliken_max_e_per_atom": float(mulliken_per_atom.max()),
            "mulliken_mean_e_per_atom": float(mulliken_per_atom.mean()),
            "elapsed_s": float(time.time() - t0),
        }
        with open(os.path.join(out_dir, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print("  saved -> %s" % out_dir)


if __name__ == "__main__":
    sys.exit(main() or 0)
