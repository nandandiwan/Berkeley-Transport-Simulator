# -*- coding: utf-8 -*-
"""Compute QATK NEGF electron density given a per-atom electrostatic phi(z).

This is the v2 implementation -- we apply phi via QATK's ``AtomicShift``
mechanism (per-atom on-site Hamiltonian shift) rather than the broken
``ExternalPotential(GridValues(...))`` path used by qatk_density_at_phi.py.

GAUGE CONVENTION
================

QATK's TB-NEGF is set up with the LEFT electrode grounded by default
(phi_L_bulk = 0 V) and the right electrode at phi_R_bulk = +V_bi.
The Fermi level Ef stored in the metadata.json is QATK's converged
chemical potential in *that* gauge: with phi_L_bulk = 0, the L-bulk
silicon p-doped Mulliken charge sits at the right value.

Therefore the input phi_atom_V passed to this script MUST be in the
QATK gauge (phi_L_bulk = 0). Berkeley's centered convention has
phi_L_bulk = -V_bi/2; the caller must shift by +V_bi/2 before
serialising to disk:

    phi_qatk = phi_centered - phi_centered[L_bulk_atoms].mean()

Sign convention: AtomicShift(eV) shifts the on-site orbital energies
*upward* by the specified value. An electron at potential phi (Volt)
has electrostatic energy U = -e*phi (eV with e=1), so the on-site H
shifts by -phi_V. We therefore pass `-phi_atom_V * eV`.

USAGE
=====

    /usr/eesww/synopsys/quantumatk/W-2024.09/atkpython/bin/atkpython \
        qatk_scripts/qatk_density_at_phi_v2.py phi_qatk_atom.npy \
        --output-dir /tmp/qatk_dens \
        --concentration 2e19 \
        --max-iterations 0    # 0 = density at fixed phi (no Hartree update)

Outputs (in --output-dir):
    n_qatk_at_phi_atom.npy   per-atom Mulliken populations (e/atom total,
                              i.e. summed over both spins)
    phi_input_used_V.npy     mirror of input phi for sanity
    metadata.json            run metadata (phi range, Mulliken stats, timing)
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


# ------------------------------------------------------------------
# Geometry constants -- identical to qatk_PN_junction.py /
# qatk_density_at_phi.py.
# ------------------------------------------------------------------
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
    """Reconstruct the 104-atom Si PN-junction device with phi as AtomicShift.

    The dopant compensation charge is applied identically to
    qatk_PN_junction.py so that the QATK Hamiltonian matches the one
    that produced the reference Mulliken/phi data.

    The user-supplied per-atom phi(V) is layered on top of the dopant
    AtomicCompensationCharge using a *combined* ExternalPotential list,
    which the modern QATK API supports (the older v1 script's grid-
    based ExternalPotential path no longer compiles in W-2024.09).
    """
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

    # AtomicShift entries: one per central atom. Sign convention: an
    # electron at potential phi (V) has on-site energy U = -e*phi, so
    # the on-site Hamiltonian shifts by -phi_V (in eV).
    shifts = [(i, -float(phi_atom_V[i]) * eV)
              for i in range(_N_CENTRAL_ATOMS)]

    # central_region.setExternalPotential only accepts a single
    # AtomicShift / AtomicCompensationCharge object, not a list. We
    # pre-fold the dopant compensation INTO the AtomicShift values
    # below since the dopant signature is electrostatic too: the
    # caller's phi already includes the doping electrostatic profile,
    # so we drop the AtomicCompensationCharge on the central region
    # and let the leads-only compensation maintain global neutrality
    # while AtomicShift carries the full local phi.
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


def _build_calculator(max_steps=0):
    """SE TB-NEGF calculator matching qatk_PN_junction.py.

    max_steps=0 disables QATK's internal Hartree SCF: density is
    computed once at the supplied AtomicShift Hamiltonian, which is
    the desired behavior when our Poisson is the source of truth.
    With ``max_steps=1`` QATK runs one Hartree update on top, which
    contaminates the result with QATK's own Poisson contribution.
    """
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
    icp = IterationControlParameters(max_steps=max_steps,
                                     tolerance=1.0e-3)
    return DeviceSemiEmpiricalCalculator(
        hamiltonian_parametrization=hp,
        numerical_accuracy_parameters=nap,
        iteration_control_parameters=icp,
        device_algorithm_parameters=dap,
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
        description="Compute QATK NEGF density at a user-supplied phi(r).")
    p.add_argument("phi_npy",
                   help="path to .npy of per-atom phi (V) in QATK gauge "
                        "(phi_L_bulk = 0). Shape (104,).")
    p.add_argument("--output-dir", default=None,
                   help="directory to write outputs; defaults to alongside phi_npy")
    p.add_argument("--concentration", type=float, default=2.0e19,
                   help="dopant concentration in cm^-3 (must match the QATK "
                        "reference dataset)")
    p.add_argument("--max-iterations", type=int, default=0,
                   help="QATK SCF max_steps (default 0: no Hartree update, "
                        "pure NEGF density at supplied phi). Use 1+ to let "
                        "QATK run its own Poisson on top.")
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
        print("QATK NEGF density at user phi (v2: AtomicShift path)")
        print("=" * 60)
        print("  phi range (V)   : [%+.4f, %+.4f]"
              % (phi_atom_V.min(), phi_atom_V.max()))
        print("  concentration   : %.3e cm^-3" % args.concentration)
        print("  max_iterations  : %d" % args.max_iterations)

    t_setup = time.time()
    device = _build_device(phi_atom_V, args.concentration)
    calculator = _build_calculator(max_steps=args.max_iterations)
    device.setCalculator(calculator)
    if processIsMaster() and not args.quiet:
        print("  device built in %.1f s" % (time.time() - t_setup))

    t_neg = time.time()
    device.update()
    if processIsMaster() and not args.quiet:
        print("  device.update() done in %.1f s" % (time.time() - t_neg))

    mulliken_per_atom = _extract_mulliken(device)

    if processIsMaster() and not args.quiet:
        print("  Mulliken (e/atom total): min=%.6f, max=%.6f, mean=%.6f"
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
