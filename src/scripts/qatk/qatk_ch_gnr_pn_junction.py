# -*- coding: utf-8 -*-
"""Real carbon-hydrogen armchair-GNR PN junction: QATK device SCF + TB export.

Genuine tight-binding graphene: QATK Extended Huckel (HoffmannHuckelParameters,
Carbon 2s2p = 4 orb + Hydrogen 1s = 1 orb), NON-orthogonal (S != I). H-passivated
armchair ribbon (Na=7, semiconducting gap ~1.1 eV at Gamma -- edge confinement,
no Dirac cones). PN junction via AtomicCompensationCharge on the carbons (p left,
n right). Transport along z; planar in y-z, vacuum in x and across the width y ->
transverse BZ = Gamma (single k).

Consistency: one armchair period is passivated ONCE and stacked for both the
electrode and the central region, so the electrode<->central interface is
identical (required for DeviceConfiguration).

Run:  atkpython scripts/qatk/qatk_ch_gnr_pn_junction.py [dop_per_atom]
Exports -> src/data/TB_ch_gnr_pn_<dop>/  (H/S device, per-atom Mulliken, phi,
orbital map, metadata) for the Berkeley non-orthogonal NEGF pipeline.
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

_A = np.sqrt(3.0) * A_CC          # zigzag period (width y)
_T = 3.0 * A_CC                   # armchair period (transport z)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
_TAG = "{:g}".format(DOP_PER_ATOM)
OUTPUT_DIR = os.path.join(_SRC_ROOT, "data", "TB_ch_gnr_pn_%s" % _TAG)
HDF5_PATH = os.path.join(_SCRIPT_DIR, "Device_CH_GNR_Na%d_%s.hdf5" % (NA, _TAG))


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

# --- passivate ONE armchair period, then reuse its C+H atoms everywhere ---
_period_coords = np.array([[_X_OFF, y + _Y0 + _Y_OFF, z] for (y, z) in _YZ])
_period_lat = UnitCell([_LX, 0, 0] * Angstrom, [0, _LY, 0] * Angstrom,
                       [0, 0, _T] * Angstrom)
_period_carbon = BulkConfiguration(
    bravais_lattice=_period_lat, elements=[Carbon] * len(_period_coords),
    cartesian_coordinates=_period_coords * Angstrom)
_period_ch = passivate(_period_carbon, [True] * len(_period_coords))
_PC = np.asarray(_period_ch.cartesianCoordinates().inUnitsOf(Angstrom))
_PE = list(_period_ch.elements())
_N_PER = len(_PE)                                   # atoms per period (C + H)
_is_carbon_period = np.array([e == Carbon for e in _PE])


def _stack(n_periods):
    """Stack the passivated period n_periods times along z; keep element order."""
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
# doping tags only on carbons; p on the left half, n on the right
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

# ------------------------------------------------------------------ calculator
carbon_basis = HoffmannHuckelParameters.Carbon_Basis
hydrogen_basis = HoffmannHuckelParameters.Hydrogen_Basis
calculator = DeviceHuckelCalculator(
    basis_set=[carbon_basis, hydrogen_basis],
    numerical_accuracy_parameters=NumericalAccuracyParameters(
        k_point_sampling=KpointDensity(density_c=150.0 * Angstrom)),
    iteration_control_parameters=IterationControlParameters(damping_factor=0.1),
    checkpoint_handler=NoCheckpointHandler)
device.setCalculator(calculator)

if processIsMaster():
    nC = sum(1 for e in central_el if e == Carbon)
    nH = n_central - nC
    print("=== real C-H armchair GNR PN junction (Hoffmann Extended Huckel) ===")
    print("  Na=%d  atoms/period=%d  central=%d (C=%d, H=%d)  electrode=%d"
          % (NA, _N_PER, n_central, nC, nH, len(elec_el)))
    print("  z_junction=%.3f A  length=%.2f A  dop=+/-%.4f e/C-atom"
          % (z_junction, N_CENTRAL_PERIODS * _T, DOP_PER_ATOM))
    sys.stdout.flush()

device.update()
nlsave(HDF5_PATH, device)
nlsave(HDF5_PATH, calculator)


# ------------------------------------------------------------------ exports
def _npeV(m):
    return np.array(m.inUnitsOf(eV)) if hasattr(m, "inUnitsOf") else np.array(m)


def _fermi_eV(dev):
    calc = dev.calculator()
    for attr in ("fermiLevel", "fermi_level"):
        m = getattr(calc, attr, None)
        if m is not None:
            try:
                return float((m() if callable(m) else m).inUnitsOf(eV))
            except Exception:
                pass
    if hasattr(calc, "_electrodeFermiLevels"):
        eL, eR = calc._electrodeFermiLevels()
        return float(0.5 * (eL + eR).inUnitsOf(eV))
    return float("nan")


if processIsMaster():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    HC, SC = calculateHamiltonianAndOverlap(device)
    HC, SC = _npeV(HC), _npeV(SC)
    n_orb = HC.shape[0]
    fermi = _fermi_eV(device)
    print("  n_orb=%d  S!=I max|S-I|=%.3e  Fermi=%.4f eV"
          % (n_orb, np.abs(SC - np.eye(n_orb)).max(), fermi))

    # per-atom orbital counts (non-uniform: C=4, H=1) and offsets
    orbs_per_atom = np.array(
        [4 if e == Carbon else 1 for e in central_el], dtype=int)
    assert int(orbs_per_atom.sum()) == n_orb, (orbs_per_atom.sum(), n_orb)
    atom_z = np.array([1 if e == Hydrogen else 6 for e in central_el])
    n_lead_orb = int(sum(4 if e == Carbon else 1 for e in elec_el))

    kpoints = np.array([[0.0, 0.0, 0.0]])
    np.save(os.path.join(OUTPUT_DIR, "H_bare_kstack.npy"), HC[None].astype(np.complex128))
    np.save(os.path.join(OUTPUT_DIR, "S_bare_kstack.npy"), SC[None].astype(np.complex128))
    np.save(os.path.join(OUTPUT_DIR, "kpoints_xy.npy"), kpoints)
    np.save(os.path.join(OUTPUT_DIR, "kweights_xy.npy"), np.array([1.0]))
    np.save(os.path.join(OUTPUT_DIR, "H_device.npy"), HC)
    np.save(os.path.join(OUTPUT_DIR, "S_device.npy"), SC)
    np.save(os.path.join(OUTPUT_DIR, "orbs_per_atom.npy"), orbs_per_atom)
    np.save(os.path.join(OUTPUT_DIR, "atomic_numbers.npy"), atom_z)
    np.save(os.path.join(OUTPUT_DIR, "central_coords_angstrom.npy"), central_xyz)

    # Mulliken per atom + reference Hartree potential per atom
    mp = MullikenPopulation(device)
    mulliken = None
    for getter in (lambda o: o.atoms(spin=Spin.Sum), lambda o: o.atoms(),
                   lambda o: o.evaluate(), lambda o: o.toArray()):
        try:
            arr = np.asarray(getter(mp), dtype=float).reshape(-1)
            if arr.size >= n_central:
                mulliken = arr[:n_central]
                break
        except Exception:
            pass
    if mulliken is None:
        raise RuntimeError("could not extract MullikenPopulation")

    edp = ElectrostaticDifferencePotential(device)
    try:
        phi_grid = np.asarray(edp.inUnitsOf(Volt))
    except Exception:
        phi_grid = np.asarray(edp[:, :, :].inUnitsOf(Volt))
    ext = central_xyz.max(0) - central_xyz.min(0)
    axes = [np.linspace(central_xyz[:, i].min(), central_xyz[:, i].max(),
                        phi_grid.shape[i]) for i in range(3)]

    def _samp(pts):
        out = []
        for p in pts:
            ix = [int(round(np.interp(p[i], [axes[i][0], axes[i][-1]],
                                      [0, phi_grid.shape[i] - 1]))) for i in range(3)]
            out.append(phi_grid[ix[0], ix[1], ix[2]])
        return np.array(out)

    phi_atom = _samp(central_xyz)
    phi_z_avg = phi_grid.mean(axis=(0, 1))

    print("  Mulliken e/atom: C mean=%.4f  min=%.4f max=%.4f"
          % (mulliken[central_is_c].mean(), mulliken.min(), mulliken.max()))
    print("  phi(z) ends: %+.4f / %+.4f V  (Vbi est %.4f)"
          % (phi_z_avg[0], phi_z_avg[-1], phi_z_avg[-1] - phi_z_avg[0]))

    np.save(os.path.join(OUTPUT_DIR, "mulliken_qatk_per_atom.npy"), mulliken)
    np.save(os.path.join(OUTPUT_DIR, "phi_qatk_atom_V.npy"), phi_atom)
    np.save(os.path.join(OUTPUT_DIR, "phi_qatk_z_avg_V.npy"), phi_z_avg)

    meta = {
        "material": "graphene_armchair_nanoribbon_CH_hoffmann_huckel",
        "Na_dimer_lines": NA, "n_atoms": n_central, "n_orbitals": int(n_orb),
        "orbs_per_atom": "non-uniform (see orbs_per_atom.npy: C=4, H=1)",
        "orthogonal": False, "n_lead_orbitals": n_lead_orb, "contact_axis": 2,
        "fermi_level_eV": fermi, "junction_z_angstrom": float(z_junction),
        "armchair_period_angstrom": float(_T),
        "equivalent_electrode_lengths_angstrom":
            [N_ELEC_PERIODS * _T, N_ELEC_PERIODS * _T],
        "doping_per_atom": DOP_PER_ATOM,
        "doping_compensation_per_atom": {"p_type": DOP_P, "n_type": DOP_N},
        "parametrization": "HoffmannHuckelParameters Carbon_Basis + Hydrogen_Basis",
    }
    with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("  exported -> %s" % OUTPUT_DIR)
