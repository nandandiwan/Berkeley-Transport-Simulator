# -*- coding: utf-8 -*-
"""Dump QATK's 3D ElectrostaticDifferencePotential + ElectronDifferenceDensity
grids for the GNR device, to validate the Poisson kernel offline (no re-SCF)."""
import os, numpy as np
from QuantumATK import *

_SD = os.path.dirname(os.path.abspath(__file__))
HDF5 = os.path.join(_SD, "Device_GNR_Na7_0.004.hdf5")
OUT = os.path.join(os.path.dirname(os.path.dirname(_SD)), "data", "TB_gnr_pn_0.004")

dev = nlread(HDF5, DeviceConfiguration)[-1]
try:
    dev.calculator()
except Exception:
    dev.setCalculator(nlread(HDF5, DeviceSemiEmpiricalCalculator)[-1], initial_state=dev)

def grid3d(obj, unit):
    try:
        a = np.asarray(obj.inUnitsOf(unit))
    except Exception:
        a = np.asarray(obj[:, :, :].inUnitsOf(unit))
    return a

def spacing_A(obj, shape):
    """Grid spacing (dx,dy,dz in Angstrom) + cell lengths from primitive vectors."""
    vecs = obj.primitiveVectors()          # tuple of 3 PhysicalQuantity vectors
    L = [float(np.linalg.norm(np.asarray(v.inUnitsOf(Angstrom)))) for v in vecs]
    d = [L[i] / shape[i] for i in range(3)]
    return d, L

edp = ElectrostaticDifferencePotential(dev)
phi = grid3d(edp, Volt)
d, L = spacing_A(edp, phi.shape)
edd = ElectronDifferenceDensity(dev)
rho_e = grid3d(edd, Angstrom**-3)          # electron difference density (1/A^3)

if processIsMaster():
    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(OUT, "phi_qatk_grid_V.npy"), phi)
    np.save(os.path.join(OUT, "edd_qatk_grid_invA3.npy"), rho_e)
    np.save(os.path.join(OUT, "grid_spacing_A.npy"), np.array(d))
    np.save(os.path.join(OUT, "grid_lengths_A.npy"), np.array(L))
    print("phi grid", phi.shape, "range [%.3f,%.3f] V" % (phi.min(), phi.max()))
    print("edd grid", rho_e.shape, "range [%.4f,%.4f] 1/A^3" % (rho_e.min(), rho_e.max()))
    print("spacing dx,dy,dz (A):", *[round(x, 4) for x in d], " cell L:", *[round(x, 3) for x in L])
    print("saved -> %s" % OUT)
