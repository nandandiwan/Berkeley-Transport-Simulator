# -*- coding: utf-8 -*-
"""QATK per-atom Mulliken n(z) (and Hartree potential) UNDER FINITE BIAS for the REAL
C-H armchair-GNR PN junction (Hoffmann Extended Huckel, Carbon 2s2p=4 orb + Hydrogen
1s=1 orb, NON-orthogonal S != I).

This is the reference for DEBUGGING the Berkeley non-equilibrium window density n_neq
(simulations/ch_gnr/ch_gnr_bias.py). The finite-bias I(V) script qatk_ch_gnr_iv.py
exports only the current; here we run the same finite-bias SCF and export the per-atom
Mulliken population and the electrostatic-difference potential so the Berkeley bias n(z)
can be compared atom-by-atom (exactly the equilibrium validation, now at bias).

Device + doping + calculator are byte-for-byte identical to qatk_ch_gnr_iv.py; the only
addition is the MullikenPopulation / ElectrostaticDifferencePotential export block from
qatk_ch_gnr_pn_junction.py, run after each finite-bias device.update().

Bias convention (QATK): electrode_voltages = [V_source, V_drain] = [0, V_BIAS]*Volt, so
V_BIAS = V_drain - V_source raises the RIGHT (n-type) electrode -- may be the OPPOSITE
sign of Berkeley's V (mu_L = Ef + V/2, mu_R = Ef - V/2). The Berkeley diagnostic loads
these by the same bias tag and flips the sign as needed.

Outputs (per bias, tag = "{:+.4f}" with '.'->'p', '+'->'p', '-'->'m'):
    data/TB_ch_gnr_pn_<dop>/mulliken_qatk_Vbias_<tag>.npy   (per-atom electrons, spin sum)
    data/TB_ch_gnr_pn_<dop>/phi_qatk_atom_Vbias_<tag>.npy   (per-atom Hartree potential, V)
    data/TB_ch_gnr_pn_<dop>/qatk_bias_density.txt           (log of sums / Vbi per bias)

Run (each bias is a full finite-bias SCF on 1200 orbitals -- ~15 min each):
    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \
        scripts/qatk/qatk_ch_gnr_bias_density.py [dop] [V1 V2 ...]
    e.g.  ... qatk_ch_gnr_bias_density.py 0.004 0.45 -0.45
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

# argv: [dop] then any number of bias values (V). Defaults: dop=0.004, biases +/-0.45.
_args = sys.argv[1:]
DOP_PER_ATOM = 0.004
BIAS_LIST = []
if _args:
    try:
        DOP_PER_ATOM = float(_args[0])
        _rest = _args[1:]
    except ValueError:
        _rest = _args
    for a in _rest:
        try:
            BIAS_LIST.append(round(float(a), 4))
        except ValueError:
            pass
if not BIAS_LIST:
    BIAS_LIST = [0.45, -0.45]
DOP_P, DOP_N = -abs(DOP_PER_ATOM), +abs(DOP_PER_ATOM)

_A = np.sqrt(3.0) * A_CC          # zigzag period (width y)
_T = 3.0 * A_CC                   # armchair period (transport z)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
_TAG = "{:g}".format(DOP_PER_ATOM)
OUTPUT_DIR = os.path.join(_SRC_ROOT, "data", "TB_ch_gnr_pn_%s" % _TAG)
TXT = os.path.join(OUTPUT_DIR, "qatk_bias_density.txt")


def _bias_tag(v):
    return "{:+.4f}".format(v).replace(".", "p").replace("+", "p").replace("-", "m")


# ------------------------------------------------------------------ geometry (== qatk_ch_gnr_iv.py)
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
    carbon_basis = HoffmannHuckelParameters.Carbon_Basis
    hydrogen_basis = HoffmannHuckelParameters.Hydrogen_Basis
    return DeviceHuckelCalculator(
        basis_set=[carbon_basis, hydrogen_basis],
        numerical_accuracy_parameters=NumericalAccuracyParameters(
            k_point_sampling=KpointDensity(density_c=150.0 * Angstrom)),
        iteration_control_parameters=IterationControlParameters(damping_factor=0.1),
        electrode_voltages=[0.0 * Volt, float(v_bias) * Volt],
        checkpoint_handler=NoCheckpointHandler)


# ------------------------------------------------------------------ per-atom density export
def mulliken_per_atom(device):
    """Per-atom, spin-summed Mulliken electrons for the central region."""
    mp = MullikenPopulation(device)
    for getter in (lambda o: o.atoms(spin=Spin.Sum), lambda o: o.atoms(),
                   lambda o: o.evaluate(), lambda o: o.toArray()):
        try:
            arr = np.asarray(getter(mp), dtype=float).reshape(-1)
            if arr.size >= n_central:
                return arr[:n_central]
        except Exception:
            pass
    raise RuntimeError("could not extract MullikenPopulation under bias")


def _npeV(m):
    return np.array(m.inUnitsOf(eV)) if hasattr(m, "inUnitsOf") else np.array(m)


def scf_H_and_S(device):
    """Converged (Hartree + applied-bias) device H(k=Gamma), S from the updated
    device -- identical extraction to the equilibrium H_device.npy in
    qatk_ch_gnr_pn_junction.py, but now after a finite-bias device.update().
    calculateHamiltonianAndOverlap on a CONVERGED device returns the effective
    Hartree-inclusive H (the bias ramp is baked into the diagonal)."""
    HC, SC = calculateHamiltonianAndOverlap(device)
    return _npeV(HC), _npeV(SC)


def phi_per_atom(device):
    """Per-atom Hartree (electrostatic-difference) potential in Volt, sampled at the
    central-region atom coordinates (same sampler as qatk_ch_gnr_pn_junction.py)."""
    edp = ElectrostaticDifferencePotential(device)
    try:
        phi_grid = np.asarray(edp.inUnitsOf(Volt))
    except Exception:
        phi_grid = np.asarray(edp[:, :, :].inUnitsOf(Volt))
    axes = [np.linspace(central_xyz[:, i].min(), central_xyz[:, i].max(),
                        phi_grid.shape[i]) for i in range(3)]
    out = []
    for p in central_xyz:
        ix = [int(round(np.interp(p[i], [axes[i][0], axes[i][-1]],
                                  [0, phi_grid.shape[i] - 1]))) for i in range(3)]
        out.append(phi_grid[ix[0], ix[1], ix[2]])
    return np.array(out), phi_grid.mean(axis=(0, 1))


# ------------------------------------------------------------------ bias loop
def main():
    if processIsMaster():
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        print("=== QATK CH-GNR bias Mulliken n(z) (Hoffmann Huckel, non-orthogonal) ===")
        print("  dop=+/-%.4f e/C-atom   biases (V):" % DOP_PER_ATOM, BIAS_LIST)
        print("  central atoms=%d (C=%d, H=%d)"
              % (n_central, int(central_is_c.sum()), int((~central_is_c).sum())))
        with open(TXT, "w") as fh:
            fh.write("# V_BIAS(V)  sum_Mulliken  Vbi(phi_z end-end, V)  tag  "
                     "[electrode_voltages=[0,V_BIAS]]\n")
        sys.stdout.flush()

    for v in BIAS_LIST:
        tag = _bias_tag(v)
        device = build_device()
        device.setCalculator(make_calculator(v))
        if processIsMaster():
            print("\n--- V_BIAS = %+.4f V (tag %s) : running SCF ---" % (v, tag))
            sys.stdout.flush()
        device.update()

        try:
            H_scf, S_scf = scf_H_and_S(device)
        except Exception as exc:
            if processIsMaster():
                print("  SCF H/S export failed: %s" % exc)
            H_scf = S_scf = None
        mulliken = mulliken_per_atom(device)
        try:
            phi_atom, phi_z_avg = phi_per_atom(device)
            vbi = float(phi_z_avg[-1] - phi_z_avg[0])
        except Exception as exc:
            if processIsMaster():
                print("  phi export failed: %s" % exc)
            phi_atom, vbi = np.full(n_central, np.nan), float("nan")

        if processIsMaster():
            np.save(os.path.join(OUTPUT_DIR, "mulliken_qatk_Vbias_%s.npy" % tag),
                    mulliken)
            np.save(os.path.join(OUTPUT_DIR, "phi_qatk_atom_Vbias_%s.npy" % tag),
                    phi_atom)
            if H_scf is not None:
                np.save(os.path.join(OUTPUT_DIR, "H_qatk_Vbias_%s.npy" % tag),
                        H_scf.astype(np.complex128))
                np.save(os.path.join(OUTPUT_DIR, "S_qatk_Vbias_%s.npy" % tag),
                        S_scf.astype(np.complex128))
                d0 = np.real(np.diag(H_scf))
                nl = min(80, d0.size // 2)
                ramp = float(d0[-nl:].mean() - d0[:nl].mean())
                print("      SCF H exported: shape=%s  onsite ramp(end-start)=%+.4f eV"
                      % (H_scf.shape, ramp))
            print("  ==> V=%+.4f  sum(Mulliken)=%.4f  Vbi=%.4f V  -> tag %s"
                  % (v, mulliken.sum(), vbi, tag))
            with open(TXT, "a") as fh:
                fh.write("%+.4f  %.6f  %+.6f  %s\n"
                         % (v, mulliken.sum(), vbi, tag))
            sys.stdout.flush()

    if processIsMaster():
        print("\nsaved -> %s (mulliken_qatk_Vbias_*.npy, phi_qatk_atom_Vbias_*.npy)"
              % OUTPUT_DIR)


if __name__ == "__main__":
    main()
