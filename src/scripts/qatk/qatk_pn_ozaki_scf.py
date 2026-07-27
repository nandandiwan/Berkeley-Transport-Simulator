# -*- coding: utf-8 -*-
"""Re-converge the Si pn-junction with QATK using OzakiContour.

QATK's stored HDF5 was generated with the default SemiCircleContour,
which means Berkeley's Padé Ozaki M=64 NEGF differs from QATK's stored
Mulliken by ~0.37 me/atom (a contour-formula bias, not a Berkeley bug).

This script re-runs QATK SCF from scratch using the SAME OzakiContour
that Berkeley uses (M=64 Padé), saving a fresh reference state:
    /tmp/qatk_pn_ozaki_M64/
        phi_qatk_atom_V.npy        per-atom converged phi (QATK gauge)
        mulliken_qatk_per_atom.npy converged Mulliken (e/atom, total)
        mulliken_qatk_per_orbital.npy
        density_matrix_kstack.npy  P(k), n_k x n_orb x n_orb

Berkeley NEGF + Sigma cache regenerated at this new contour should
then bit-match the saved Mulliken to machine precision.

This is a one-off computation (~20-40 min) but produces a clean
bit-exact reference.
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
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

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


def _build_device(concentration_cm3):
    """Reconstruct the original Si pn-junction device with full doping
    compensation (no AtomicShift -- we want the SCF to find phi)."""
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
    central_region.setExternalPotential(AtomicCompensationCharge([
        ("p_type", doping_p),
        ("n_type", doping_n),
    ]))

    device = DeviceConfiguration(
        central_region,
        [left_electrode, right_electrode],
        equivalent_electrode_lengths=[10.8612, 10.8612000000001] * Angstrom,
        transverse_electrode_repetitions=[[1, 1], [1, 1]],
    )
    device.addTags("p_type", p_atoms)
    device.addTags("n_type", n_atoms)
    return device


def _build_calculator(ozaki_poles=64, max_steps=200, tol=1e-5):
    hp = SlaterKosterHamiltonianParametrization(
        basis_set=Bassani.Si_Basis)
    kp = MonkhorstPackGrid(4, 4, 1)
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
    icp = IterationControlParameters(
        max_steps=int(max_steps),
        tolerance=float(tol),
    )
    return DeviceSemiEmpiricalCalculator(
        hamiltonian_parametrization=hp,
        numerical_accuracy_parameters=nap,
        iteration_control_parameters=icp,
        device_algorithm_parameters=dap,
        contour_parameters=contour_params,
        checkpoint_handler=NoCheckpointHandler,
    )


def _grid_array_volts(grid_obj):
    for getter in (
        lambda g: np.asarray(g[:, :, :].inUnitsOf(Volt)),
        lambda g: np.asarray(g.inUnitsOf(Volt)),
        lambda g: np.asarray(g.toArray().inUnitsOf(Volt)),
    ):
        try:
            return getter(grid_obj)
        except Exception:
            continue
    raise RuntimeError("Could not extract phi grid in V")


def _extract_phi_per_atom(device, central_coords):
    """device is the DeviceConfiguration; the calculator must be set
    and update() must have been called."""
    edp = ElectrostaticDifferencePotential(device)
    phi_grid = _grid_array_volts(edp)
    nz = phi_grid.shape[2]
    Lz = float(_LATTICE_C_CENTRAL_ANG)
    z_axis = np.linspace(0.0, Lz, nz, endpoint=False)
    phi_z_avg = phi_grid.mean(axis=(0, 1))
    z_atoms = central_coords[:, 2]
    return np.interp(z_atoms, z_axis, phi_z_avg), phi_grid


from qatk_numpy_export import (  # noqa: E402
    density_matrix_to_numpy,
    extract_density_matrix_kstack,
    hamiltonian_to_numpy_eV,
    overlap_to_numpy,
    spin_summed_2d,
)


def _to_numpy(x):
    """Backward-compatible alias (density matrix — no eV conversion)."""
    return density_matrix_to_numpy(x)


def _extract_density_matrix_kstack(device, kpts, kw):
    return extract_density_matrix_kstack(device, kpts, kw)


def _to_numpy_eV(arr):
    if hasattr(arr, "inUnitsOf"):
        return np.array(arr.inUnitsOf(eV))
    return np.array(arr)


def _compute_sigma_cache(device, contour_E, kpts, out_dir,
                          tolerance=1e-13, max_iter=400):
    """Compute Sigma_L, Sigma_R at the supplied (k, complex E) grid using
    QATK's RecursionSelfEnergy on the freshly converged device."""
    se_calc = RecursionSelfEnergy(tolerance=float(tolerance),
                                   maximum_iteration=int(max_iter))
    test_E_re = float(np.real(contour_E[0])) * eV
    test_E_im = max(float(np.imag(contour_E[0])), 1e-12) * eV
    test_kpt = tuple(float(x) for x in kpts[0])
    sL_test = calculateSelfEnergy(device, energy=test_E_re,
                                   kpoint=test_kpt, contribution=Left,
                                   eta=test_E_im,
                                   self_energy_calculator=se_calc)
    n_lead = _to_numpy_eV(sL_test).shape[0]
    n_E = contour_E.size
    n_k = kpts.shape[0]
    sigma_L = np.zeros((n_k, n_E, n_lead, n_lead), dtype=np.complex128)
    sigma_R = np.zeros((n_k, n_E, n_lead, n_lead), dtype=np.complex128)
    if processIsMaster():
        print(f"  Sigma grid: n_k={n_k}, n_E={n_E}, n_lead={n_lead}")
    t0 = time.time()
    for ik in range(n_k):
        kpt = tuple(float(x) for x in kpts[ik])
        for iE in range(n_E):
            E_re = float(np.real(contour_E[iE])) * eV
            E_im = max(float(np.imag(contour_E[iE])), 1e-12) * eV
            sL = calculateSelfEnergy(device, energy=E_re, kpoint=kpt,
                                      contribution=Left, eta=E_im,
                                      self_energy_calculator=se_calc)
            sR = calculateSelfEnergy(device, energy=E_re, kpoint=kpt,
                                      contribution=Right, eta=E_im,
                                      self_energy_calculator=se_calc)
            sigma_L[ik, iE] = _to_numpy_eV(sL)
            sigma_R[ik, iE] = _to_numpy_eV(sR)
        if processIsMaster() and (ik + 1) % max(1, n_k // 4) == 0:
            elapsed = time.time() - t0
            print(f"    Sigma k {ik+1}/{n_k}, elapsed {elapsed:.1f}s")
    if processIsMaster():
        np.save(os.path.join(out_dir, "qatk_sigma_L.npy"), sigma_L)
        np.save(os.path.join(out_dir, "qatk_sigma_R.npy"), sigma_R)
        np.save(os.path.join(out_dir, "qatk_sigma_contour_E.npy"),
                contour_E)
        np.save(os.path.join(out_dir, "qatk_sigma_kpoints.npy"), kpts)
        print(f"  Sigma cache saved to {out_dir} "
              f"(elapsed {time.time()-t0:.1f}s)")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="/tmp/qatk_pn_ozaki_M64")
    p.add_argument("--concentration", type=float, default=2.0e19)
    p.add_argument("--ozaki-poles", type=int, default=64)
    p.add_argument("--max-iterations", type=int, default=200)
    p.add_argument("--tolerance", type=float, default=1.0e-5)
    p.add_argument("--compute-sigma", action="store_true",
                   help="Also compute Sigma at Pade Ozaki M=64 points for "
                        "Berkeley NEGF cross-validation")
    p.add_argument("--sigma-contour-npy", default=None,
                   help="path to .npy with complex contour energies for "
                        "Sigma evaluation (gauge-shifted, in eV)")
    args = p.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    if processIsMaster():
        print("=" * 60)
        print("QATK PN-junction SCF using OzakiContour M=%d" % args.ozaki_poles)
        print("=" * 60)

    t0 = time.time()
    device = _build_device(args.concentration)
    calculator = _build_calculator(
        ozaki_poles=args.ozaki_poles,
        max_steps=args.max_iterations,
        tol=args.tolerance,
    )
    device.setCalculator(calculator)
    if processIsMaster():
        print("  device + calc built in %.1f s" % (time.time() - t0))

    t1 = time.time()
    device.update()
    if processIsMaster():
        print("  SCF in %.1f s" % (time.time() - t1))

    central_coords = _build_central_coords()
    phi_atom, phi_grid = _extract_phi_per_atom(device, central_coords)
    if processIsMaster():
        print("  phi range      : %.4f .. %.4f V" %
              (phi_atom.min(), phi_atom.max()))
        print("  Vbi            : %+.4f V" %
              (phi_atom[-8:].mean() - phi_atom[:8].mean()))

    kpts = np.asarray(np.load(os.path.join(_SCRIPT_DIR, "..", "..", "data",
                                            "TB_pn_junction_2e19",
                                            "kpoints_xy.npy")))
    kw = np.asarray(np.load(os.path.join(_SCRIPT_DIR, "..", "..", "data",
                                          "TB_pn_junction_2e19",
                                          "kweights_xy.npy"))).astype(float)
    if processIsMaster():
        print("  k-grid: %s, sum(weights)=%.6f" % (kpts.shape, kw.sum()))
    P_stack, S_stack, H_stack, Mull_per_orb, Mull_per_atom = \
        _extract_density_matrix_kstack(device, kpts, kw)
    if processIsMaster():
        print("  Mulliken total : %.6f e (target 416.0)" % Mull_per_atom.sum())
        print("  Mulliken range : %.6f .. %.6f" %
              (Mull_per_atom.min(), Mull_per_atom.max()))

        np.save(os.path.join(args.output_dir, "phi_qatk_atom_V.npy"),
                phi_atom)
        np.save(os.path.join(args.output_dir, "phi_qatk_grid_V.npy"),
                phi_grid)
        np.save(os.path.join(args.output_dir, "mulliken_qatk_per_atom.npy"),
                Mull_per_atom)
        np.save(os.path.join(args.output_dir,
                             "mulliken_qatk_per_orbital.npy"),
                Mull_per_orb)
        np.save(os.path.join(args.output_dir, "density_matrix_kstack.npy"),
                P_stack)
        np.save(os.path.join(args.output_dir, "S_device_kstack_DM.npy"),
                S_stack)
        np.save(os.path.join(args.output_dir, "H_device_kstack_DM.npy"),
                H_stack)
        np.save(os.path.join(args.output_dir, "kpoints_xy.npy"), kpts)
        np.save(os.path.join(args.output_dir, "kweights_xy.npy"),
                np.asarray(kw, dtype=float))
        meta = {
            "ozaki_poles": int(args.ozaki_poles),
            "max_iterations": int(args.max_iterations),
            "tolerance": float(args.tolerance),
            "concentration_cm3": float(args.concentration),
            "phi_min_V": float(phi_atom.min()),
            "phi_max_V": float(phi_atom.max()),
            "Vbi_V": float(phi_atom[-8:].mean() - phi_atom[:8].mean()),
            "mulliken_total_e": float(Mull_per_atom.sum()),
            "mulliken_min": float(Mull_per_atom.min()),
            "mulliken_max": float(Mull_per_atom.max()),
            "elapsed_s": float(time.time() - t0),
        }
        with open(os.path.join(args.output_dir, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print("  saved -> %s" % args.output_dir)

    if args.compute_sigma and args.sigma_contour_npy is not None:
        contour_E = np.asarray(np.load(args.sigma_contour_npy),
                                dtype=np.complex128)
        if processIsMaster():
            print(f"\n  Computing Sigma cache at {contour_E.size} contour "
                  f"points (gauge-shifted)...")
        _compute_sigma_cache(device, contour_E, kpts,
                              out_dir=args.output_dir,
                              tolerance=1e-13, max_iter=400)


if __name__ == "__main__":
    sys.exit(main() or 0)
