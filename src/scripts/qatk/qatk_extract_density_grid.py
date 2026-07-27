# -*- coding: utf-8 -*-
"""Extract converged ElectronDifferenceDensity from QATK HDF5 onto its
internal 3D Poisson grid.

Outputs (saved to DFT_data/TB_pn_junction_2e19/):
  rho_qatk_grid_eA3.npy       : 3D electron-difference density (e/A^3)
  rho_qatk_z_avg_eA3.npy      : in-plane average rho(z), e/A^3
  rho_qatk_z_integrated_e.npy : per-z-slice integrated charge (e/A) -- this is
                                 the 1D linear charge density that drives
                                 d^2 phi / dz^2

These give us QATK's actual Poisson source for the converged state, which
we can compare against Berkeley's per-atom Mulliken-Gaussian source.
"""
import os
import sys

import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)

CONCENTRATION_CM3 = 2.0e19
_CONC_STR = "{:g}".format(CONCENTRATION_CM3).replace("+", "")
OUTPUT_DIR = os.path.join(
    _PROJECT_ROOT, "DFT_data", "TB_pn_junction_" + _CONC_STR)
HDF5_PATH = os.path.join(
    _SCRIPT_DIR, "Device_Silicon_alpha_100_results.hdf5")


def _master_print(msg):
    if processIsMaster():
        print(msg, flush=True)


def _grid_array_eA3(grid_obj):
    last_err = None
    for getter in (
        lambda g: np.asarray(g.inUnitsOf(Ang**(-3))),
        lambda g: np.asarray(g.toArray().inUnitsOf(Ang**(-3))),
        lambda g: np.asarray(g[:, :, :].inUnitsOf(Ang**(-3))),
        lambda g: np.asarray(g.inUnitsOf(Bohr**(-3))) * (0.529177249**(-3)),
    ):
        try:
            return getter(grid_obj)
        except Exception as exc:
            last_err = exc
    raise RuntimeError("could not extract density grid: %s" % last_err)


def main():
    _master_print("=" * 68)
    _master_print("Loading device + ElectronDifferenceDensity from QATK HDF5")
    _master_print("  HDF5: " + HDF5_PATH)
    _master_print("=" * 68)

    devices = nlread(HDF5_PATH, DeviceConfiguration)
    if not devices:
        raise SystemExit("No DeviceConfiguration in HDF5")
    device = devices[-1]
    calc = device.calculator()
    if calc is None:
        calcs = nlread(HDF5_PATH, DeviceSemiEmpiricalCalculator)
        if not calcs:
            raise SystemExit("No DeviceSemiEmpiricalCalculator in HDF5")
        calc = calcs[-1]
        device.setCalculator(calc, initial_state=device)
    _master_print("  calculator: %s" % type(calc).__name__)

    # Try ElectronDifferenceDensity (the diff vs sum of neutral atom densities;
    # this is exactly the source for ElectrostaticDifferencePotential).
    edd = ElectronDifferenceDensity(device)
    rho_grid = _grid_array_eA3(edd)
    _master_print("  rho grid shape: %s" % (rho_grid.shape,))
    _master_print("  rho min/max  e/A^3: %+.3e / %+.3e" %
                  (rho_grid.min(), rho_grid.max()))
    rho_z_avg = rho_grid.mean(axis=(0, 1))
    # transverse area per cell (already in extent of grid -- get from edp axes)
    edp = ElectrostaticDifferencePotential(device)
    try:
        nx, ny, nz = rho_grid.shape
        # transverse cell area
        # Use bravaisLattice
        bl = device.centralRegion().bravaisLattice()
        a_x = float(np.linalg.norm(np.asarray(
            bl.primitiveVectors()[0].inUnitsOf(Angstrom))))
        a_y = float(np.linalg.norm(np.asarray(
            bl.primitiveVectors()[1].inUnitsOf(Angstrom))))
        Lz = float(np.linalg.norm(np.asarray(
            bl.primitiveVectors()[2].inUnitsOf(Angstrom))))
    except Exception:
        a_x = a_y = 3.84
        Lz = 141.2
    A_cell_xy = a_x * a_y / (rho_grid.shape[0] * rho_grid.shape[1])
    A_xy_total = a_x * a_y
    dz = Lz / rho_grid.shape[2]
    # 1D linear charge density  rho_1D(z) = ∫dxdy rho(x,y,z) =
    #   sum over xy cells of rho * A_cell_xy
    rho_z_integrated = rho_grid.sum(axis=(0, 1)) * A_cell_xy   # e/A
    _master_print("  Lx=%.3f, Ly=%.3f, Lz=%.3f A,  dz=%.4f" %
                  (a_x, a_y, Lz, dz))
    _master_print("  rho_z_integrated min/max  e/A: %+.4e / %+.4e" %
                  (rho_z_integrated.min(), rho_z_integrated.max()))
    _master_print("  total integrated  e: %+.6f" %
                  (rho_z_integrated.sum() * dz))

    if processIsMaster():
        np.save(os.path.join(OUTPUT_DIR, "rho_qatk_grid_eA3.npy"), rho_grid)
        np.save(os.path.join(OUTPUT_DIR, "rho_qatk_z_avg_eA3.npy"), rho_z_avg)
        np.save(os.path.join(OUTPUT_DIR, "rho_qatk_z_integrated_e.npy"),
                rho_z_integrated)
        _master_print("  Wrote rho_qatk_grid_eA3.npy and z_avg/z_integrated.")


if __name__ == "__main__":
    main()
