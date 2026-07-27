# -*- coding: utf-8 -*-
"""QATK reference data for the C-H GNR simulation figures.

(A) DOPED device (load HDF5, no re-SCF): 3D ElectrostaticDifferencePotential and
    ElectronDensity / ElectronDifferenceDensity grids + spacing/axes  -> for the
    V(x,z), n(x,z) heat maps and the QATK-frame Poisson reference.
(B) UNDOPED bulk ribbon (fresh, Hoffmann Extended Huckel): band structure along
    the transport direction (Gamma->Z) and DOS -> the "no doping" panels.

Run:  atkpython scripts/qatk/qatk_ch_gnr_sim_refs.py [dop_per_atom]   (default 0.004)
Writes -> data/TB_ch_gnr_pn_<dop>/
"""
import os
import sys
import numpy as np
from QuantumATK import *

NA = 7
A_CC = 1.42
VAC = 15.0
_A = np.sqrt(3.0) * A_CC
_T = 3.0 * A_CC
_SD = os.path.dirname(os.path.abspath(__file__))

_TAG = "0.004"
for _a in sys.argv[1:]:
    try:
        _v = float(_a); _TAG = ("%g" % _v)
    except ValueError:
        pass
HDF5 = os.path.join(_SD, "Device_CH_GNR_Na%d_%s.hdf5" % (NA, _TAG))
OUT = os.path.join(os.path.dirname(os.path.dirname(_SD)), "data", "TB_ch_gnr_pn_%s" % _TAG)


def _grid3d(obj, unit):
    try:
        return np.asarray(obj.inUnitsOf(unit))
    except Exception:
        return np.asarray(obj[:, :, :].inUnitsOf(unit))


# ================================================================= (A) grids
dev = nlread(HDF5, DeviceConfiguration)[-1]
try:
    dev.calculator()
except Exception:
    dev.setCalculator(nlread(HDF5, DeviceHuckelCalculator)[-1], initial_state=dev)

edp = ElectrostaticDifferencePotential(dev)
phi = _grid3d(edp, Volt)
vecs = edp.primitiveVectors()
L = [float(np.linalg.norm(np.asarray(v.inUnitsOf(Angstrom)))) for v in vecs]
d = [L[i] / phi.shape[i] for i in range(3)]
edd = _grid3d(ElectronDifferenceDensity(dev), Angstrom ** -3)
try:
    ne = _grid3d(ElectronDensity(dev), Angstrom ** -3)
except Exception:
    ne = None

if processIsMaster():
    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(OUT, "phi_qatk_grid_V.npy"), phi)
    np.save(os.path.join(OUT, "edd_qatk_grid_invA3.npy"), edd)
    if ne is not None:
        np.save(os.path.join(OUT, "ne_qatk_grid_invA3.npy"), ne)
    np.save(os.path.join(OUT, "grid_spacing_A.npy"), np.array(d))
    np.save(os.path.join(OUT, "grid_lengths_A.npy"), np.array(L))
    print("phi grid", phi.shape, "range [%.3f,%.3f] V" % (phi.min(), phi.max()))
    print("edd grid", edd.shape, " spacing (A):", [round(x, 3) for x in d])


# ============================================== (B) undoped bulk: bands + DOS
def _period_atoms():
    basis = [(0.0, 0.0), (0.0, A_CC), (_A / 2, 1.5 * A_CC), (_A / 2, 2.5 * A_CC)]
    pts = []
    for iy in range(int(np.ceil(NA / 2.0))):
        for (y, z) in basis:
            pts.append((y + iy * _A, z))
    pts = np.array(pts)
    ys = np.unique(np.round(pts[:, 0], 4))
    keep = set(ys[:NA].tolist())
    return np.array([p for p in pts if round(p[0], 4) in keep])


yz = _period_atoms()
y0 = yz[:, 0].min()
width = yz[:, 0].max() - y0
coords = np.array([[VAC / 2, y - y0 + VAC / 2, z] for (y, z) in yz])
lat = UnitCell([VAC, 0, 0] * Angstrom, [0, width + VAC, 0] * Angstrom,
               [0, 0, _T] * Angstrom)
cr = BulkConfiguration(bravais_lattice=lat, elements=[Carbon] * len(coords),
                       cartesian_coordinates=coords * Angstrom)
ribbon = passivate(cr, [True] * len(coords))
calc = HuckelCalculator(
    basis_set=[HoffmannHuckelParameters.Carbon_Basis,
               HoffmannHuckelParameters.Hydrogen_Basis],
    numerical_accuracy_parameters=NumericalAccuracyParameters(
        k_point_sampling=MonkhorstPackGrid(1, 1, 101)))
ribbon.setCalculator(calc)
ribbon.update()
try:
    ef = float(calc.fermiLevel().inUnitsOf(eV))
except Exception:
    # neutral filling: E between occupied and empty band at Gamma
    ef = 0.0

bs = Bandstructure(configuration=ribbon, route=['G', 'Z'], points_per_segment=201)
bands = np.array(bs.evaluate().inUnitsOf(eV))           # (n_k, n_bands)
kfrac = np.linspace(0.0, 0.5, bands.shape[0])           # G(0)->Z(0.5) in 1/c

dos = DensityOfStates(ribbon, kpoints=MonkhorstPackGrid(1, 1, 400))
dos_E = np.array(dos.energies().inUnitsOf(eV))
dos_val = np.abs(np.array(dos.evaluate().inUnitsOf(eV ** -1)).real).reshape(-1)

if processIsMaster():
    # neutral Fermi from band filling: 60 valence e/period -> 30 occupied bands
    n_occ = (int((np.array([e == Carbon for e in ribbon.elements()])).sum()) * 4
             + int((np.array([e == Hydrogen for e in ribbon.elements()])).sum())) // 2
    homo = bands[:, :n_occ].max()
    lumo = bands[:, n_occ:].min()
    ef_gap = 0.5 * (homo + lumo)
    np.save(os.path.join(OUT, "bands_undoped_eV.npy"), bands)
    np.save(os.path.join(OUT, "bands_kfrac.npy"), kfrac)
    np.save(os.path.join(OUT, "dos_energies_eV.npy"), dos_E)
    np.save(os.path.join(OUT, "dos_undoped.npy"), dos_val)
    np.save(os.path.join(OUT, "fermi_undoped_eV.npy"), np.array([ef_gap]))
    print("bands", bands.shape, " gap=%.3f eV  Ef(mid-gap)=%.4f eV"
          % (lumo - homo, ef_gap))
    print("DOS", dos_E.shape, "  saved -> %s" % OUT)
