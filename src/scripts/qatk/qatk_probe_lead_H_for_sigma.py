"""Probe what Hamiltonian QATK uses inside calculateSelfEnergy.

For one specific (k, E):
  1. Call calculateSelfEnergy -> reference Sigma.
  2. Call calculateElectrodeHamiltonianAndOverlap -> H_L (160 orb, 2 cells).
  3. Try several Sancho-Rubio variants on H_L and see which one matches the
     QATK Sigma to machine precision.

Variants to try:
   A. alpha = H_L[0:80,0:80] (cell 0), beta = H_L[0:80,80:160]
   B. alpha = H_L[80:160,80:160] (cell 1), beta = H_L[0:80,80:160]
   C. alpha = avg cell, beta = avg
   D. Use the FULL 160x160 as a 'principal cell' with appropriate beta from
      a bigger lead Hamiltonian (need to extract from 4-cell lead)

We rebuild the same Si pn-junction device and run the test.
"""
from __future__ import absolute_import

import os
import sys
import numpy as np
from NanoLanguage import *


_LATTICE_A_ANG = 3.8400140859116654
_LATTICE_C_ELECTRODE_ANG = 5.4306
_N_ATOMS_ELECTRODE = 4
_LATTICE_C_CENTRAL_ANG = 141.19559999999998
_N_CENTRAL_ATOMS = 104


def _build_central_coords():
    coords = []
    z_start = 0.678825
    dz = 1.357650
    for i in range(_N_CENTRAL_ATOMS):
        z = z_start + i * dz
        sub = i % 4
        if sub == 0:
            xy = (1.920007042956, 0.0)
        elif sub == 1:
            xy = (1.920007042956, 1.920007042956)
        elif sub == 2:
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


def _to_numpy_eV(arr):
    return np.array(arr.inUnitsOf(eV))


def main():
    cm3 = 1.0e-24
    atom_volume_cm3 = (_LATTICE_A_ANG**2 * _LATTICE_C_ELECTRODE_ANG /
                       _N_ATOMS_ELECTRODE) * cm3
    doping_per_atom = float(2.0e19 * atom_volume_cm3)

    a_vec = [_LATTICE_A_ANG, 0.0, 0.0] * Angstrom
    b_vec = [0.0, _LATTICE_A_ANG, 0.0] * Angstrom
    c_elec = [0.0, 0.0, _LATTICE_C_ELECTRODE_ANG] * Angstrom
    c_cen = [0.0, 0.0, _LATTICE_C_CENTRAL_ANG] * Angstrom

    central_coords = _build_central_coords()
    elec_coords = _build_electrode_coords()
    p_atoms = list(range(0, 52))
    n_atoms = list(range(52, 104))
    si4 = [Silicon] * _N_ATOMS_ELECTRODE
    si_central = [Silicon] * len(central_coords)

    L = BulkConfiguration(
        bravais_lattice=UnitCell(a_vec, b_vec, c_elec),
        elements=si4,
        cartesian_coordinates=elec_coords * Angstrom,
    )
    L.addTags("p_type", list(range(_N_ATOMS_ELECTRODE)))
    L.setExternalPotential(
        AtomicCompensationCharge([("p_type", -doping_per_atom)]))

    R = BulkConfiguration(
        bravais_lattice=UnitCell(a_vec, b_vec, c_elec),
        elements=si4,
        cartesian_coordinates=elec_coords * Angstrom,
    )
    R.addTags("n_type", list(range(_N_ATOMS_ELECTRODE)))
    R.setExternalPotential(
        AtomicCompensationCharge([("n_type", +doping_per_atom)]))

    central = BulkConfiguration(
        bravais_lattice=UnitCell(a_vec, b_vec, c_cen),
        elements=si_central,
        cartesian_coordinates=central_coords * Angstrom,
    )
    central.addTags("p_type", p_atoms)
    central.addTags("n_type", n_atoms)
    central.setExternalPotential(AtomicCompensationCharge([
        ("p_type", -doping_per_atom),
        ("n_type", +doping_per_atom),
    ]))

    device = DeviceConfiguration(
        central, [L, R],
        equivalent_electrode_lengths=[10.8612, 10.8612000000001] * Angstrom,
        transverse_electrode_repetitions=[[1, 1], [1, 1]],
    )
    device.addTags("p_type", p_atoms)
    device.addTags("n_type", n_atoms)

    hp = SlaterKosterHamiltonianParametrization(basis_set=Bassani.Si_Basis)
    nap = NumericalAccuracyParameters(k_point_sampling=MonkhorstPackGrid(4, 4, 1))
    icp = IterationControlParameters(max_steps=200, tolerance=1e-5)
    eq_contour = OzakiContour(number_of_poles=64)
    cpars = ContourParameters(equilibrium_contour=eq_contour,
                               method=SingleContour())
    dap = DeviceAlgorithmParameters(
        self_energy_calculator_real=RecursionSelfEnergy(),
        self_energy_calculator_complex=RecursionSelfEnergy(),
        equilibrium_method=GreensFunction(),
        store_grids=None,
    )
    calc = DeviceSemiEmpiricalCalculator(
        hamiltonian_parametrization=hp,
        numerical_accuracy_parameters=nap,
        iteration_control_parameters=icp,
        device_algorithm_parameters=dap,
        contour_parameters=cpars,
        checkpoint_handler=NoCheckpointHandler,
    )
    device.setCalculator(calc)

    print("Running SCF...")
    device.update()
    print("  SCF done.")

    # Test point: k = (-3/8, -3/8, 0), E = first contour point
    kpts = np.load("/home/nandan_diwan/Desktop/NEGF_project/"
                   "Berkeley-Transport-Simulator/src/DFT_data/"
                   "TB_pn_junction_2e19/kpoints_xy.npy")
    cE = np.load("/tmp/qatk_pn_ozaki_M64/qatk_sigma_contour_E.npy")
    test_kpt = tuple(float(x) for x in kpts[0])
    test_E = cE[0]
    print(f"\nTest point: kpt = {test_kpt}, E = {test_E}")

    se_calc = RecursionSelfEnergy(tolerance=1e-13, maximum_iteration=400)
    sL_qatk = calculateSelfEnergy(
        device, energy=float(test_E.real)*eV, kpoint=test_kpt,
        contribution=Left,
        eta=max(float(test_E.imag), 1e-12)*eV,
        self_energy_calculator=se_calc,
    )
    sL_qatk_arr = _to_numpy_eV(sL_qatk)
    print(f"  Sigma_L (QATK direct) shape: {sL_qatk_arr.shape}, "
          f"max|.| = {np.max(np.abs(sL_qatk_arr)):.4e}")

    # Now extract H_L
    HL_obj, SL_obj = calculateElectrodeHamiltonianAndOverlap(
        device, contribution=Left, kpoint=test_kpt)
    H_L = _to_numpy_eV(HL_obj)
    if H_L.ndim == 3:
        H_L = H_L[0] if H_L.shape[0] in (1, 2) else H_L[..., 0]
    print(f"  H_L shape: {H_L.shape}")

    # Save these for offline analysis in conda env
    out_dir = "/tmp/qatk_lead_h_probe"
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "sigma_L_qatk.npy"), sL_qatk_arr)
    np.save(os.path.join(out_dir, "H_L.npy"), H_L)
    np.save(os.path.join(out_dir, "test_E.npy"), np.asarray(test_E))
    np.save(os.path.join(out_dir, "test_kpt.npy"), np.asarray(test_kpt))
    print(f"\nSaved -> {out_dir}")


if __name__ == "__main__":
    sys.exit(main() or 0)
