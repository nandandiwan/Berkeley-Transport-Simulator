# -*- coding: utf-8 -*-
"""Compute QATK NEGF density at user phi using OzakiContour.

Same as ``qatk_density_at_phi_v2.py`` but forces QATK to use
``equilibrium_contour = OzakiContour(...)`` instead of its default
``SemiCircleContour``.

Berkeley's NEGF currently uses Padé Ozaki M=64. The HDF5 we have was
converged with QATK's default ``SemiCircleContour`` (30 circle + 8
Matsubara + 10 line points), giving a 0.37 me/atom forward-pass
mismatch versus Berkeley M=64.

Forcing QATK to use the same OzakiContour formula as Berkeley should
make the residual essentially the difference in M (Padé pole count).
At M=64 on both sides, the integrals MUST match to numerical precision
of the contour evaluation, since they are the same mathematical
formula, just evaluated by two independent codes.

Usage
-----
    /usr/eesww/synopsys/quantumatk/W-2024.09/atkpython/bin/atkpython \
        qatk_scripts/qatk_density_at_phi_ozaki.py \
            DFT_data/TB_pn_junction_2e19/phi_qatk_atom_V_qatk_gauge.npy \
            --output-dir /tmp/qatk_dens_ozaki \
            --concentration 2e19 \
            --max-iterations 0 \
            --ozaki-poles 64

(Use the QATK-gauge phi -- phi_qatk_atom_V.npy is already in QATK
gauge with phi_L_bulk = 0.)

Outputs:
    n_qatk_at_phi_atom.npy
    phi_input_used_V.npy
    metadata.json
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

_LATTICE_A_ANG = 3.8400140859116654
_LATTICE_C_ELECTRODE_ANG = 5.4306
_N_ATOMS_ELECTRODE = 4
_LATTICE_C_CENTRAL_ANG = 141.19559999999998

_ATOM_VOLUME_ANG3 = (_LATTICE_A_ANG ** 2 * _LATTICE_C_ELECTRODE_ANG
                    / _N_ATOMS_ELECTRODE)
_ATOM_VOLUME_CM3 = _ATOM_VOLUME_ANG3 * 1.0e-24
_N_CENTRAL_ATOMS = 104


def _build_central_coords():
    coords = []
    z_start = 0.678825
    dz = 1.357650
    for i in range(_N_CENTRAL_ATOMS):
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
    return np.asarray([
        [1.920007042956, 0.0, 0.678825],
        [1.920007042956, 1.920007042956, 2.036475],
        [0.0, 1.920007042956, 3.394125],
        [0.0, 0.0, 4.751775],
    ], dtype=float)


def _build_device(phi_atom_V, concentration_cm3):
    central_coords = _build_central_coords()
    elec_coords = _build_electrode_coords()
    p_atoms = list(range(0, 52))
    n_atoms = list(range(52, 104))

    doping_per_atom = float(concentration_cm3 * _ATOM_VOLUME_CM3)
    doping_p = -doping_per_atom
    doping_n = +doping_per_atom

    a_vec = [_LATTICE_A_ANG, 0.0, 0.0] * Angstrom
    b_vec = [0.0, _LATTICE_A_ANG, 0.0] * Angstrom
    c_vec_elec = [0.0, 0.0, _LATTICE_C_ELECTRODE_ANG] * Angstrom
    c_vec_cen = [0.0, 0.0, _LATTICE_C_CENTRAL_ANG] * Angstrom

    si4 = [Silicon] * _N_ATOMS_ELECTRODE
    si_central = [Silicon] * len(central_coords)

    left_electrode = BulkConfiguration(
        bravais_lattice=UnitCell(a_vec, b_vec, c_vec_elec),
        elements=si4,
        cartesian_coordinates=elec_coords * Angstrom,
    )
    left_electrode.addTags("p_type", list(range(_N_ATOMS_ELECTRODE)))
    left_electrode.setExternalPotential(
        AtomicCompensationCharge([("p_type", doping_p)]))

    right_electrode = BulkConfiguration(
        bravais_lattice=UnitCell(a_vec, b_vec, c_vec_elec),
        elements=si4,
        cartesian_coordinates=elec_coords * Angstrom,
    )
    right_electrode.addTags("n_type", list(range(_N_ATOMS_ELECTRODE)))
    right_electrode.setExternalPotential(
        AtomicCompensationCharge([("n_type", doping_n)]))

    central_region = BulkConfiguration(
        bravais_lattice=UnitCell(a_vec, b_vec, c_vec_cen),
        elements=si_central,
        cartesian_coordinates=central_coords * Angstrom,
    )
    central_region.addTags("p_type", p_atoms)
    central_region.addTags("n_type", n_atoms)

    shifts = [(i, -float(phi_atom_V[i]) * eV)
              for i in range(_N_CENTRAL_ATOMS)]
    central_region.setExternalPotential(AtomicShift(shifts))

    device = DeviceConfiguration(
        central_region,
        [left_electrode, right_electrode],
        equivalent_electrode_lengths=[10.8612, 10.8612000000001] * Angstrom,
        transverse_electrode_repetitions=[[1, 1], [1, 1]],
    )
    device.addTags("p_type", p_atoms)
    device.addTags("n_type", n_atoms)
    return device


def _build_calculator(max_steps=0, ozaki_poles=64):
    """SE TB-NEGF calculator using OzakiContour(N=ozaki_poles)."""
    hp = SlaterKosterHamiltonianParametrization(
        basis_set=Bassani.Si_Basis)
    kp = KpointDensity(
        density_a=7.0 * Angstrom,
        density_b=7.0 * Angstrom,
        density_c=100.0 * Angstrom,
    )
    nap = NumericalAccuracyParameters(k_point_sampling=kp)

    eq_contour = OzakiContour(number_of_poles=int(ozaki_poles))
    contour_params = ContourParameters(
        equilibrium_contour=eq_contour,
        method=SingleContour(),
    )
    dap = DeviceAlgorithmParameters(
        self_energy_calculator_real=RecursionSelfEnergy(),
        self_energy_calculator_complex=RecursionSelfEnergy(),
        equilibrium_method=GreensFunction(),
        store_grids=None,
    )
    icp = IterationControlParameters(max_steps=int(max_steps),
                                     tolerance=1.0e-3,
                                     damping_factor=0.0)
    return DeviceSemiEmpiricalCalculator(
        hamiltonian_parametrization=hp,
        numerical_accuracy_parameters=nap,
        iteration_control_parameters=icp,
        device_algorithm_parameters=dap,
        contour_parameters=contour_params,
        checkpoint_handler=NoCheckpointHandler,
    )


def _extract_mulliken(device):
    mulliken = MullikenPopulation(device)
    last_err = None
    for getter in (
        lambda mp: np.asarray(mp.atoms(spin=Spin.Sum), dtype=float),
        lambda mp: np.asarray(mp.atoms(), dtype=float),
        lambda mp: np.asarray(mp.evaluate(), dtype=float),
    ):
        try:
            arr = getter(mulliken)
            if arr.size > 0:
                if arr.ndim > 1:
                    arr = arr.sum(axis=tuple(range(1, arr.ndim)))
                return arr
        except Exception as exc:
            last_err = exc
            continue
    raise RuntimeError("Could not extract Mulliken: %s" % (last_err,))


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Compute QATK NEGF density at user phi using "
                    "OzakiContour (matches Berkeley's Padé Ozaki).")
    p.add_argument("phi_npy",
                   help="path to .npy of per-atom phi (V) in QATK gauge")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--concentration", type=float, default=2.0e19)
    p.add_argument("--max-iterations", type=int, default=0)
    p.add_argument("--ozaki-poles", type=int, default=64,
                   help="Number of OzakiContour Padé poles")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    out_dir = args.output_dir
    if out_dir is None:
        out_dir = os.path.dirname(os.path.abspath(args.phi_npy))
    os.makedirs(out_dir, exist_ok=True)

    phi_atom_V = np.asarray(np.load(args.phi_npy), dtype=float)
    if phi_atom_V.ndim != 1 or phi_atom_V.shape[0] != _N_CENTRAL_ATOMS:
        raise ValueError(
            "Expected phi_npy with shape (%d,) -- got %r"
            % (_N_CENTRAL_ATOMS, phi_atom_V.shape))

    if processIsMaster() and not args.quiet:
        print("=" * 60)
        print("QATK NEGF density at user phi -- OzakiContour")
        print("=" * 60)
        print("  ozaki_poles    : %d" % args.ozaki_poles)
        print("  phi range (V)  : [%+.4f, %+.4f]"
              % (phi_atom_V.min(), phi_atom_V.max()))
        print("  concentration  : %.3e cm^-3" % args.concentration)
        print("  max_iterations : %d" % args.max_iterations)

    t_setup = time.time()
    device = _build_device(phi_atom_V, args.concentration)
    calculator = _build_calculator(
        max_steps=args.max_iterations,
        ozaki_poles=args.ozaki_poles,
    )
    device.setCalculator(calculator)
    if processIsMaster() and not args.quiet:
        print("  device built in %.1f s" % (time.time() - t_setup))

    t_neg = time.time()
    device.update()
    if processIsMaster() and not args.quiet:
        print("  device.update() done in %.1f s" % (time.time() - t_neg))

    mulliken_per_atom = _extract_mulliken(device)
    if processIsMaster() and not args.quiet:
        print("  Mulliken (e/atom): min=%.6f, max=%.6f, mean=%.6f"
              % (mulliken_per_atom.min(), mulliken_per_atom.max(),
                 mulliken_per_atom.mean()))

    if processIsMaster():
        np.save(os.path.join(out_dir, "n_qatk_at_phi_atom.npy"),
                mulliken_per_atom)
        np.save(os.path.join(out_dir, "phi_input_used_V.npy"), phi_atom_V)
        meta = {
            "phi_input_path": os.path.abspath(args.phi_npy),
            "concentration_cm3": float(args.concentration),
            "max_iterations": int(args.max_iterations),
            "ozaki_poles": int(args.ozaki_poles),
            "phi_min_V": float(phi_atom_V.min()),
            "phi_max_V": float(phi_atom_V.max()),
            "mulliken_min": float(mulliken_per_atom.min()),
            "mulliken_max": float(mulliken_per_atom.max()),
            "mulliken_mean": float(mulliken_per_atom.mean()),
            "elapsed_s": float(time.time() - t_setup),
        }
        with open(os.path.join(out_dir, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)
        if not args.quiet:
            print("  saved -> %s" % out_dir)


if __name__ == "__main__":
    sys.exit(main() or 0)
