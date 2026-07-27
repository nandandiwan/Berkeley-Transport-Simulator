# -*- coding: utf-8 -*-
"""QATK reference I(V) for the REAL C-H armchair-GNR PN junction (Hoffmann Extended
Huckel, Carbon 2s2p = 4 orb + Hydrogen 1s = 1 orb, NON-orthogonal S != I).

Same device as qatk_ch_gnr_pn_junction.py (Na=7, +/-0.004 e/C-atom, junction after
10 armchair periods, DeviceHuckelCalculator). For each source-drain bias it runs a
full finite-bias SCF (electrode_voltages=[0, V_BIAS]) and integrates the Landauer
current over the bias window via TransmissionSpectrum.current().

This is the QATK reference for the Berkeley CH-GNR finite-bias I(V)
(simulations/ch_gnr/*, RGF transmission engine). No CH-GNR QATK I(V) existed before.

Bias convention (QATK): electrode_voltages = [V_source, V_drain] = [0, V_BIAS]*Volt,
so V_BIAS = V_drain - V_source raises the RIGHT (n-type) electrode -- may be the
OPPOSITE sign of Berkeley's V (mu_L = Ef + V/2, mu_R = Ef - V/2). Overlay |I| vs |V|
and/or flip the sign of V when comparing. Sweep matches Berkeley: +/-{0,0.225,0.45,
0.675,0.9} V.

Run (each bias is a full SCF on 1200 orbitals -- MINUTES each, hours total):
    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \
        scripts/qatk/qatk_ch_gnr_iv.py [dop_per_atom]
Results stream to data/TB_ch_gnr_pn_<dop>/qatk_iv.txt and .../qatk_iv.npz.
"""
import json
import os
import sys

import numpy as np
from QuantumATK import *

# ------------------------------------------------------------------ parameters
NA = 7
N_ELEC_PERIODS = 2
N_CENTRAL_PERIODS = 20
N_JUNCTION_PERIOD = 10
A_CC = 1.42
VAC = 15.0

DOP_PER_ATOM = 0.004
for _a in sys.argv[1:]:
    try:
        DOP_PER_ATOM = float(_a)
    except ValueError:
        pass
DOP_P, DOP_N = -abs(DOP_PER_ATOM), +abs(DOP_PER_ATOM)

# Same bias points as Berkeley's sweep.
BIAS_LIST = [round(v, 4) for v in np.linspace(-0.9, 0.9, 9)]

_A = np.sqrt(3.0) * A_CC          # zigzag period (width y)
_T = 3.0 * A_CC                   # armchair period (transport z)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
_TAG = "{:g}".format(DOP_PER_ATOM)
OUTPUT_DIR = os.path.join(_SRC_ROOT, "data", "TB_ch_gnr_pn_%s" % _TAG)
TXT = os.path.join(OUTPUT_DIR, "qatk_iv.txt")
NPZ = os.path.join(OUTPUT_DIR, "qatk_iv.npz")


# ------------------------------------------------------------------ geometry (== qatk_ch_gnr_pn_junction.py)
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

# passivate ONE armchair period, reuse its C+H atoms everywhere (same as pn_junction)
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
    carbon_basis = HoffmannHuckelParameters.Carbon_Basis
    hydrogen_basis = HoffmannHuckelParameters.Hydrogen_Basis
    return DeviceHuckelCalculator(
        basis_set=[carbon_basis, hydrogen_basis],
        numerical_accuracy_parameters=NumericalAccuracyParameters(
            k_point_sampling=KpointDensity(density_c=150.0 * Angstrom)),
        iteration_control_parameters=IterationControlParameters(damping_factor=0.1),
        electrode_voltages=[0.0 * Volt, float(v_bias) * Volt],
        checkpoint_handler=NoCheckpointHandler)


def current_amps(device):
    """Self-consistent two-terminal current from the finite-bias transmission
    spectrum. With no electrode_voltages arg, TransmissionSpectrum reuses the
    self-consistent bias from device.update() and current() integrates the
    Landauer formula over the bias window. Energies relative to avg electrode
    Fermi level; +/-2.0 eV covers the <=0.9 V window plus the ~1.1 eV gap."""
    ts = TransmissionSpectrum(
        configuration=device,
        energies=np.linspace(-2.0, 2.0, 401) * eV,
        kpoints=MonkhorstPackGrid(1, 1, 1),      # planar ribbon: transverse Gamma
    )
    return float(ts.current().inUnitsOf(Ampere))


# ------------------------------------------------------------------ IV sweep
def main():
    if processIsMaster():
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        print("=== QATK CH-GNR PN-junction I(V) (Hoffmann Huckel, non-orthogonal) ===")
        print("  dop=+/-%.4f e/C-atom   biases (V):" % DOP_PER_ATOM, BIAS_LIST)
        with open(TXT, "w") as fh:
            fh.write("# V_BIAS(V)   I(A)   [QATK electrode_voltages=[0,V_BIAS]]\n")
        sys.stdout.flush()

    Vs, Is = [], []
    for v in BIAS_LIST:
        device = build_device()
        device.setCalculator(make_calculator(v))
        if processIsMaster():
            print("\n--- V_BIAS = %+.4f V : running SCF ---" % v); sys.stdout.flush()
        device.update()
        try:
            I = current_amps(device)
        except Exception as exc:
            if processIsMaster():
                print("  current failed at V=%+.4f: %s" % (v, exc))
            I = float("nan")
        Vs.append(v); Is.append(I)
        if processIsMaster():
            print("  ==> V=%+.4f V   I=%+.6e A" % (v, I))
            with open(TXT, "a") as fh:
                fh.write("%+.4f  %+.8e\n" % (v, I))
            np.savez(NPZ, V=np.array(Vs), I=np.array(Is))
            sys.stdout.flush()

    if processIsMaster():
        print("\n=== QATK CH-GNR I(V) summary ===")
        for v, I in zip(Vs, Is):
            print("  V=%+.4f V   I=%+.6e A" % (v, I))
        print("saved -> %s , %s" % (TXT, NPZ))


if __name__ == "__main__":
    main()
