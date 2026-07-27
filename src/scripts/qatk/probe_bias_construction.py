# -*- coding: utf-8 -*-
"""Verify that ``electrode_voltages=...`` is the correct kwarg name for
DeviceSemiEmpiricalCalculator in this QATK build, by loading the
existing equilibrium device and constructing a calculator with a
non-zero bias, then reading the bias back.

Run with:
    atkpython qatk_scripts/probe_bias_construction.py
"""
import os
from NanoLanguage import *

V_PROBE = 0.1
HDF5 = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "Device_Silicon_alpha_100_2e19.hdf5")


def main():
    devices = nlread(HDF5, DeviceConfiguration)
    device = devices[-1]

    parametrization = SlaterKosterHamiltonianParametrization(
        basis_set=Bassani.Si_Basis)

    print("Trying calculator construction with electrode_voltages=...")
    try:
        calc = DeviceSemiEmpiricalCalculator(
            hamiltonian_parametrization=parametrization,
            iteration_control_parameters=IterationControlParameters(),
            electrode_voltages=[0.0 * Volt, V_PROBE * Volt],
        )
        device.setCalculator(calc)
        v_pair = calc.electrodeVoltages()
        v_L = float(v_pair[0].inUnitsOf(Volt))
        v_R = float(v_pair[1].inUnitsOf(Volt))
        print("  calc.electrodeVoltages()  -> [%+.6f, %+.6f] V"
              % (v_L, v_R))
        print("  device.bias()             -> %+.6f V"
              % float(device.bias().inUnitsOf(Volt)))
        if abs((v_R - v_L) - V_PROBE) <= 1.0e-9:
            print("\nSUCCESS: electrode_voltages=[0, V]*Volt is the "
                  "correct construction-time bias kwarg in this build.")
        else:
            print("\nMISMATCH: read-back does not equal +%.4f V."
                  % V_PROBE)
    except TypeError as exc:
        print("  TypeError: %s" % exc)
        print("  -> 'electrode_voltages' is NOT the correct kwarg.")


main()
