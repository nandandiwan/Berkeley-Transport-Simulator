# -*- coding: utf-8 -*-
"""QATK reference TRANSMISSION T(E) for the C-H armchair-GNR PN junction at finite
bias -- the missing piece of the transport ladder.

qatk_ch_gnr_iv.py only kept the integrated current from TransmissionSpectrum;
this script keeps the spectrum itself, so Berkeley's RGF Caroli T(E) can be
compared point-by-point instead of only through the current integral.

Device / calculator / bias convention are byte-identical to qatk_ch_gnr_iv.py
(electrode_voltages=[0, V_BIAS], Hoffmann Huckel, DeviceHuckelCalculator).

Energy frame: TransmissionSpectrum energies are relative to the average electrode
Fermi level, so we also record that Fermi level; Berkeley works in the absolute
device frame with mu_L = Ef, mu_R = Ef - V.

Run (a full finite-bias SCF per point -- minutes each):
    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \
        scripts/qatk/qatk_ch_gnr_transmission.py [dop] [V1,V2,...]
Writes data/TB_ch_gnr_pn_<dop>/T_qatk_Vbias_<tag>.npz
"""
import os
import sys

import numpy as np
from QuantumATK import *

NA = 7
N_ELEC_PERIODS = 2
N_CENTRAL_PERIODS = 20
N_JUNCTION_PERIOD = 10
A_CC = 1.42
VAC = 15.0

DOP_PER_ATOM = 0.004
BIAS_LIST = [0.45, -0.45]
_args = [a for a in sys.argv[1:]]
if len(_args) >= 1:
    try:
        DOP_PER_ATOM = float(_args[0])
    except ValueError:
        pass
if len(_args) >= 2:
    BIAS_LIST = [round(float(x), 4) for x in _args[1].split(",") if x.strip()]
DOP_P, DOP_N = -abs(DOP_PER_ATOM), +abs(DOP_PER_ATOM)

N_ENERGY = 601
E_HALF = 2.0                      # eV, relative to avg electrode Fermi level

_A = np.sqrt(3.0) * A_CC
_T = 3.0 * A_CC

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
_TAG = "{:g}".format(DOP_PER_ATOM)
OUTPUT_DIR = os.path.join(_SRC_ROOT, "data", "TB_ch_gnr_pn_%s" % _TAG)


def _bias_tag(v):
    """Match scripts/qatk/qatk_ch_gnr_bias_density.py exactly."""
    return "{:+.4f}".format(v).replace(".", "p").replace("+", "p").replace("-", "m")


# ------------------------------------------------------------------ geometry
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


_YZ = _period_atoms()
_Y0 = _YZ[:, 0].min()
_WIDTH = _YZ[:, 0].max() - _Y0
_LX, _LY = VAC, _WIDTH + VAC
_Y_OFF = VAC / 2.0 - _Y0
_X_OFF = VAC / 2.0

_period_coords = np.array([[_X_OFF, y + _Y0 + _Y_OFF, z] for (y, z) in _YZ])
_period_lat = UnitCell([_LX, 0, 0] * Angstrom, [0, _LY, 0] * Angstrom,
                       [0, 0, _T] * Angstrom)
_period_carbon = BulkConfiguration(
    bravais_lattice=_period_lat, elements=[Carbon] * len(_period_coords),
    cartesian_coordinates=_period_coords * Angstrom)
_period_ch = passivate(_period_carbon, [True] * len(_period_coords))
_PC = np.asarray(_period_ch.cartesianCoordinates().inUnitsOf(Angstrom))
_PE = list(_period_ch.elements())
_N_PER = len(_PE)
_is_carbon_period = np.array([e == Carbon for e in _PE])


def _stack(n_periods):
    coords, elems, is_c = [], [], []
    for p in range(n_periods):
        for i in range(_N_PER):
            c = _PC[i].copy()
            c[2] += p * _T
            coords.append(c)
            elems.append(_PE[i])
            is_c.append(bool(_is_carbon_period[i]))
    return np.array(coords), elems, np.array(is_c)


elec_xyz, elec_el, _ = _stack(N_ELEC_PERIODS)
central_xyz, central_el, central_is_c = _stack(N_CENTRAL_PERIODS)
n_central = len(central_el)

z_junction = N_JUNCTION_PERIOD * _T
carbon_idx = [i for i in range(n_central) if central_is_c[i]]
p_atoms = [i for i in carbon_idx if central_xyz[i, 2] < z_junction - 1e-6]
n_atoms_idx = [i for i in carbon_idx if i not in p_atoms]

L_elec_lat = UnitCell([_LX, 0, 0] * Angstrom, [0, _LY, 0] * Angstrom,
                      [0, 0, N_ELEC_PERIODS * _T] * Angstrom)
central_lat = UnitCell([_LX, 0, 0] * Angstrom, [0, _LY, 0] * Angstrom,
                       [0, 0, N_CENTRAL_PERIODS * _T] * Angstrom)


def _elec(tag, comp):
    conf = BulkConfiguration(bravais_lattice=L_elec_lat, elements=elec_el,
                             cartesian_coordinates=elec_xyz * Angstrom)
    c_idx = [i for i in range(len(elec_el)) if elec_el[i] == Carbon]
    conf.addTags(tag, c_idx)
    conf.setExternalPotential(AtomicCompensationCharge([(tag, comp)]))
    return conf


def build_device():
    left_electrode = _elec('p_type', DOP_P)
    right_electrode = _elec('n_type', DOP_N)
    central_region = BulkConfiguration(
        bravais_lattice=central_lat, elements=central_el,
        cartesian_coordinates=central_xyz * Angstrom)
    central_region.addTags('p_type', p_atoms)
    central_region.addTags('n_type', n_atoms_idx)
    central_region.setExternalPotential(AtomicCompensationCharge([
        ('p_type', DOP_P), ('n_type', DOP_N)]))
    device = DeviceConfiguration(
        central_region, [left_electrode, right_electrode],
        equivalent_electrode_lengths=[N_ELEC_PERIODS * _T,
                                      N_ELEC_PERIODS * _T] * Angstrom)
    device.addTags('p_type', p_atoms)
    device.addTags('n_type', n_atoms_idx)
    return device


def make_calculator(v_bias):
    return DeviceHuckelCalculator(
        basis_set=[HoffmannHuckelParameters.Carbon_Basis,
                   HoffmannHuckelParameters.Hydrogen_Basis],
        numerical_accuracy_parameters=NumericalAccuracyParameters(
            k_point_sampling=KpointDensity(density_c=150.0 * Angstrom)),
        iteration_control_parameters=IterationControlParameters(damping_factor=0.1),
        electrode_voltages=[0.0 * Volt, float(v_bias) * Volt],
        checkpoint_handler=NoCheckpointHandler)


def main():
    if processIsMaster():
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        print("=== QATK CH-GNR T(E) at finite bias ===")
        print("  dop=+/-%.4f   biases:" % DOP_PER_ATOM, BIAS_LIST)
        sys.stdout.flush()

    for v in BIAS_LIST:
        device = build_device()
        device.setCalculator(make_calculator(v))
        if processIsMaster():
            print("\n--- V_BIAS = %+.4f V : SCF ---" % v); sys.stdout.flush()
        device.update()

        ts = TransmissionSpectrum(
            configuration=device,
            energies=np.linspace(-E_HALF, E_HALF, N_ENERGY) * eV,
            kpoints=MonkhorstPackGrid(1, 1, 1),
        )
        E = np.asarray(ts.energies().inUnitsOf(eV)).ravel()
        Traw = np.asarray(ts.evaluate())
        # evaluate() -> (n_energy, n_kpoint, n_spin); average k, sum spin
        T = Traw.reshape(len(E), -1) if Traw.ndim > 1 else Traw.reshape(len(E), 1)
        T = T.mean(axis=1) if T.shape[1] > 1 else T[:, 0]
        I = float(ts.current().inUnitsOf(Ampere))
        try:
            Ef = float(device.calculator().fermiLevel().inUnitsOf(eV))
        except Exception:
            Ef = float("nan")

        tag = _bias_tag(round(v, 4))
        out = os.path.join(OUTPUT_DIR, "T_qatk_Vbias_%s.npz" % tag)
        if processIsMaster():
            np.savez(out, E=E, T=T, T_raw=Traw, I=I, V=v, fermi_eV=Ef)
            print("  raw T shape %s -> T(E) %s   max T=%.4e   I=%.6e A   Ef=%s"
                  % (Traw.shape, T.shape, T.max(), I, Ef))
            print("  wrote %s" % out); sys.stdout.flush()


if __name__ == "__main__":
    main()
