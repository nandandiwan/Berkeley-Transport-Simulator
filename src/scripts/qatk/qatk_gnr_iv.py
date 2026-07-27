# -*- coding: utf-8 -*-
"""QATK reference I(V) for the armchair-GNR PN junction (single-pi-orbital TB).

Same device as qatk_gnr_pn_junction.py (Na=7, +/-0.004 e/atom, hop 2.7 eV,
junction after 10 armchair periods). For each applied source-drain bias it runs
a full finite-bias DeviceSemiEmpiricalCalculator SCF and evaluates the QATK
Current object, giving the reference I(V) to compare against Berkeley's
simulations/gnr_equilibrium/gnr_bias.py.

Bias convention (QATK): electrode_voltages = [V_source, V_drain] = [0, V_BIAS]*Volt,
so V_BIAS = V_drain - V_source raises the RIGHT (n-type) electrode. This may be
the OPPOSITE sign of Berkeley's V (Berkeley: mu_L = Ef + V/2, mu_R = Ef - V/2);
overlay |I| vs |V| and/or flip the sign of V when comparing. The sweep covers the
same magnitudes Berkeley used: +/-{0, 0.225, 0.45, 0.675, 0.9} V.

Run (tmux-friendly; each bias is a full SCF, ~minutes):
    atkpython scripts/qatk/qatk_gnr_iv.py
Results stream to data/TB_gnr_pn_0.004/qatk_iv.txt and .../qatk_iv.npz.
"""
import os
import sys

import numpy as np
from QuantumATK import *

# ------------------------------------------------------------------ parameters
NA = 7
N_ELEC_PERIODS = 2
N_CENTRAL_PERIODS = 20
N_JUNCTION_PERIOD = 10
HOP_EV = 2.7
A_CC = 1.42
VAC = 15.0
DOP_PER_ATOM = 0.004
DOP_P, DOP_N = -DOP_PER_ATOM, +DOP_PER_ATOM

# Same bias points as Berkeley's gnr_bias.py sweep (--vmax 0.9 --nv 9).
BIAS_LIST = [round(v, 4) for v in np.linspace(-0.9, 0.9, 9)]

_A = np.sqrt(3.0) * A_CC
_T = 3.0 * A_CC
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
OUTPUT_DIR = os.path.join(_SRC_ROOT, "data", "TB_gnr_pn_0.004")
TXT = os.path.join(OUTPUT_DIR, "qatk_iv.txt")
NPZ = os.path.join(OUTPUT_DIR, "qatk_iv.npz")


# ------------------------------------------------------------------ geometry (== qatk_gnr_pn_junction.py)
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


_PERIOD_YZ = _period_atoms()
_WIDTH = _PERIOD_YZ[:, 0].max() - _PERIOD_YZ[:, 0].min()
_LY = _WIDTH + VAC
_LX = VAC
_Y_OFF = VAC / 2.0
_X_OFF = VAC / 2.0


def _stack(n_periods, y_off, x_off):
    out = []
    for p in range(n_periods):
        for (y, z) in _PERIOD_YZ:
            out.append([x_off, y + y_off, z + p * _T])
    return np.array(out)


elec_xyz = _stack(N_ELEC_PERIODS, _Y_OFF, _X_OFF)
central_xyz = _stack(N_CENTRAL_PERIODS, _Y_OFF, _X_OFF)
n_central = len(central_xyz)
z_junction = N_JUNCTION_PERIOD * _T
p_atoms = [i for i in range(n_central) if central_xyz[i, 2] < z_junction - 1e-6]
n_atoms_idx = [i for i in range(n_central) if i not in p_atoms]

L_elec_lat = UnitCell([_LX, 0, 0] * Angstrom, [0, _LY, 0] * Angstrom,
                      [0, 0, N_ELEC_PERIODS * _T] * Angstrom)
central_lat = UnitCell([_LX, 0, 0] * Angstrom, [0, _LY, 0] * Angstrom,
                       [0, 0, N_CENTRAL_PERIODS * _T] * Angstrom)


def _bulk(coords, lattice, tag, comp):
    conf = BulkConfiguration(bravais_lattice=lattice,
                             elements=[Carbon] * len(coords),
                             cartesian_coordinates=coords * Angstrom)
    conf.addTags(tag, list(range(len(coords))))
    conf.setExternalPotential(AtomicCompensationCharge([(tag, comp)]))
    return conf


def build_device():
    left_electrode = _bulk(elec_xyz, L_elec_lat, 'p_type', DOP_P)
    right_electrode = _bulk(elec_xyz, L_elec_lat, 'n_type', DOP_N)
    central_region = BulkConfiguration(
        bravais_lattice=central_lat, elements=[Carbon] * n_central,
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
    c_onsite = SlaterKosterOnsiteParameters(
        element=Carbon, angular_momenta=[0], occupations=[1],
        ionization_potential=[0.0 * eV], onsite_hartree_shift=ATK_U(Carbon, ['2p']))
    carbon_basis = SlaterKosterTable(
        carbon_carbon_sss=[(1.35 * Ang, HOP_EV * eV),
                           (A_CC * Ang, HOP_EV * eV),
                           (1.50 * Ang, HOP_EV * eV)],
        carbon=c_onsite)
    return DeviceSemiEmpiricalCalculator(
        hamiltonian_parametrization=SlaterKosterHamiltonianParametrization(
            basis_set=carbon_basis),
        numerical_accuracy_parameters=NumericalAccuracyParameters(
            k_point_sampling=KpointDensity(density_c=150.0 * Angstrom),
            density_mesh_cutoff=10.0 * Hartree),
        iteration_control_parameters=IterationControlParameters(damping_factor=0.1),
        electrode_voltages=[0.0 * Volt, float(v_bias) * Volt],
        checkpoint_handler=NoCheckpointHandler)


def current_amps(device):
    """Two-terminal current via the finite-bias transmission spectrum.

    QATK's global ``Current`` here is a bare quantity marker (``Current()``
    takes no args -- passing the device routes to ``NLFlag.__init__`` and
    raises), NOT the analysis object.  The device current is obtained from
    ``TransmissionSpectrum.current()``, which integrates the Landauer formula
    over the bias window.  With no ``electrode_voltages`` argument it reuses the
    self-consistent bias applied in ``device.update()`` (electrode_voltages=
    [0, V_BIAS]), so this is the self-consistent current.  Energies are relative
    to the average electrode Fermi level; +/-1.5 eV covers the <=0.9 V window.
    """
    ts = TransmissionSpectrum(
        configuration=device,
        energies=np.linspace(-1.5, 1.5, 301) * eV,
        kpoints=MonkhorstPackGrid(1, 1, 1),      # 1D ribbon: transverse Gamma
    )
    return float(ts.current().inUnitsOf(Ampere))


# ------------------------------------------------------------------ IV sweep
def main():
    if processIsMaster():
        print("=== QATK GNR PN-junction I(V) ===")
        print("  biases (V):", BIAS_LIST)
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
        print("\n=== QATK I(V) summary ===")
        for v, I in zip(Vs, Is):
            print("  V=%+.4f V   I=%+.6e A" % (v, I))
        print("saved -> %s , %s" % (TXT, NPZ))


if __name__ == "__main__":
    main()
