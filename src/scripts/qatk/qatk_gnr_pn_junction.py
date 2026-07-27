# -*- coding: utf-8 -*-
"""Armchair-GNR doped PN junction: run QATK device SCF and export TB data.

Clean orthogonal single-orbital pi tight-binding for carbon (QATK's own
"pi-like" model from the CNT p-i-n example: angular_momenta=[0] s-proxy for the
pz orbital, occupation 1 -> half-filled pi band, ATK_U onsite Hartree shift,
orthogonal Slater-Koster => S = I). Semiconducting armchair ribbon (Na=7,
gap ~1.27 eV). PN junction via AtomicCompensationCharge (p left, n right).

Transport is along z; the ribbon is planar in y-z with vacuum in x and across
the width y, so the transverse BZ collapses to Gamma (single k-point).

Run:  atkpython scripts/qatk/qatk_gnr_pn_junction.py [dop_per_atom]
Produces the HDF5 + reference exports; then reuse qatk_export_device_Hk.py and
qatk_compute_sigma.py on the HDF5 for H(k)/S(k) and the Ozaki-contour Sigma.
"""
import json
import os
import sys

import numpy as np
from QuantumATK import *

# ------------------------------------------------------------------ parameters
NA = 7                       # armchair dimer lines (semiconducting: Na=3m,3m+1)
N_ELEC_PERIODS = 2           # electrode length in armchair periods
N_CENTRAL_PERIODS = 20       # central region length in armchair periods
N_JUNCTION_PERIOD = 10       # metallurgical junction after this many periods
HOP_EV = 2.7                 # nearest-neighbour pi hopping magnitude
A_CC = 1.42                  # C-C bond length (Angstrom)
VAC = 15.0                   # vacuum padding in x and across width y

DOP_PER_ATOM = 0.004
for _a in sys.argv[1:]:
    try:
        DOP_PER_ATOM = float(_a)
    except ValueError:
        pass
DOP_P = -abs(DOP_PER_ATOM)
DOP_N = +abs(DOP_PER_ATOM)

_A = np.sqrt(3.0) * A_CC     # zigzag period (width, y)
_T = 3.0 * A_CC              # armchair period (transport, z)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))   # scripts/qatk -> src
_TAG = "{:g}".format(DOP_PER_ATOM)
OUTPUT_DIR = os.path.join(_SRC_ROOT, "data", "TB_gnr_pn_%s" % _TAG)
HDF5_PATH = os.path.join(_SCRIPT_DIR, "Device_GNR_Na%d_%s.hdf5" % (NA, _TAG))


# ------------------------------------------------------------------ geometry
def _period_atoms():
    """(y, z) of the NA-dimer armchair period (planar, one armchair period T).

    Verified against a QATK band-structure check: Na=7 -> 14 atoms, gap 1.27 eV.
    Column 0 is the width coordinate y; keep the NA lowest dimer lines (filter y).
    """
    basis = [(0.0, 0.0), (0.0, A_CC), (_A / 2, 1.5 * A_CC), (_A / 2, 2.5 * A_CC)]
    pts = []
    for iy in range(int(np.ceil(NA / 2.0))):
        for (y, z) in basis:
            pts.append((y + iy * _A, z))
    pts = np.array(pts)
    ys = np.unique(np.round(pts[:, 0], 4))          # unique width (y) lines
    keep = set(ys[:NA].tolist())
    return np.array([p for p in pts if round(p[0], 4) in keep])


_PERIOD_YZ = _period_atoms()
_N_PER_PERIOD = len(_PERIOD_YZ)           # atoms per armchair period
_WIDTH = _PERIOD_YZ[:, 0].max() - _PERIOD_YZ[:, 0].min()
_LY = _WIDTH + VAC
_LX = VAC


def _stack(n_periods, y_off, x_off):
    """Cartesian coords (x, y, z) for n_periods stacked along z."""
    out = []
    for p in range(n_periods):
        for (y, z) in _PERIOD_YZ:
            out.append([x_off, y + y_off, z + p * _T])
    return np.array(out)


_Y_OFF = VAC / 2.0
_X_OFF = VAC / 2.0

elec_xyz = _stack(N_ELEC_PERIODS, _Y_OFF, _X_OFF)
central_xyz = _stack(N_CENTRAL_PERIODS, _Y_OFF, _X_OFF)
n_central = len(central_xyz)
n_elec = len(elec_xyz)

# p on the left half (z < junction), n on the right half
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

# ------------------------------------------------------------------ calculator
c_onsite = SlaterKosterOnsiteParameters(
    element=Carbon, angular_momenta=[0], occupations=[1],
    ionization_potential=[0.0 * eV], onsite_hartree_shift=ATK_U(Carbon, ['2p']))
carbon_basis = SlaterKosterTable(
    carbon_carbon_sss=[(1.35 * Ang, HOP_EV * eV),
                       (A_CC * Ang, HOP_EV * eV),
                       (1.50 * Ang, HOP_EV * eV)],
    carbon=c_onsite)
calculator = DeviceSemiEmpiricalCalculator(
    hamiltonian_parametrization=SlaterKosterHamiltonianParametrization(
        basis_set=carbon_basis),
    numerical_accuracy_parameters=NumericalAccuracyParameters(
        # transverse (a,b) are vacuum -> Gamma automatically; sample transport (c)
        k_point_sampling=KpointDensity(density_c=150.0 * Angstrom),
        density_mesh_cutoff=10.0 * Hartree),
    iteration_control_parameters=IterationControlParameters(damping_factor=0.1),
    checkpoint_handler=NoCheckpointHandler)
device.setCalculator(calculator)

if processIsMaster():
    print("=== GNR PN junction ===")
    print("  Na=%d  atoms/period=%d  electrode=%d atoms  central=%d atoms"
          % (NA, _N_PER_PERIOD, n_elec, n_central))
    print("  z_junction=%.3f A  device length=%.2f A  dop=+/-%.4f e/atom"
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
    raise RuntimeError("no Fermi level")


def _grid_V(g):
    try:
        return np.asarray(g.inUnitsOf(Volt))
    except Exception:
        return np.asarray(g[:, :, :].inUnitsOf(Volt))


def _grid_axes(g, shape):
    for acc in ("axis", "_axis"):
        m = getattr(g, acc, None)
        if m is None:
            continue
        try:
            return [np.asarray(m(i).inUnitsOf(Angstrom)) for i in range(3)]
        except Exception:
            pass
    ext = central_xyz.max(axis=0) - central_xyz.min(axis=0)
    return [np.linspace(0, float(ext[i]), int(shape[i])) for i in range(3)]


def _sample(vals, axes, pts):
    nx, ny, nz = vals.shape

    def idx(pos, ax, n):
        x0, x1 = float(ax[0]), float(ax[-1])
        return np.zeros_like(pos) if (n <= 1 or x1 == x0) \
            else (pos - x0) / (x1 - x0) * (n - 1)
    ix = np.clip(idx(pts[:, 0], axes[0], nx), 0, nx - 1.0)
    iy = np.clip(idx(pts[:, 1], axes[1], ny), 0, ny - 1.0)
    iz = np.clip(idx(pts[:, 2], axes[2], nz), 0, nz - 1.0)
    return vals[np.round(ix).astype(int), np.round(iy).astype(int),
                np.round(iz).astype(int)]


if processIsMaster():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    HC, SC = calculateHamiltonianAndOverlap(device)
    HC, SC = _npeV(HC), _npeV(SC)
    n_orb = HC.shape[0]
    orbs_per_atom = n_orb // n_central
    fermi = _fermi_eV(device)
    print("  n_orb=%d  orbs/atom=%d  Fermi=%.4f eV" % (n_orb, orbs_per_atom, fermi))

    # single-k (Gamma) stacks so the Berkeley loaders see the usual shapes
    kpoints = np.array([[0.0, 0.0, 0.0]])
    kweights = np.array([1.0])
    np.save(os.path.join(OUTPUT_DIR, "H_bare_kstack.npy"), HC[None].astype(np.complex128))
    np.save(os.path.join(OUTPUT_DIR, "S_bare_kstack.npy"), SC[None].astype(np.complex128))
    np.save(os.path.join(OUTPUT_DIR, "kpoints_xy.npy"), kpoints)
    np.save(os.path.join(OUTPUT_DIR, "kweights_xy.npy"), kweights)
    np.save(os.path.join(OUTPUT_DIR, "H_device.npy"), HC)
    np.save(os.path.join(OUTPUT_DIR, "S_device.npy"), SC)

    n_lead_orb = N_ELEC_PERIODS * _N_PER_PERIOD * orbs_per_atom

    # reference Hartree potential + Mulliken at atoms
    edp = ElectrostaticDifferencePotential(device)
    phi_grid = _grid_V(edp)
    phi_axes = _grid_axes(edp, phi_grid.shape)
    phi_atom = _sample(phi_grid, phi_axes, central_xyz)
    phi_z_avg = phi_grid.mean(axis=(0, 1))
    z_axis = phi_axes[2]

    mp = MullikenPopulation(device)

    def _to_float_array(obj):
        try:
            arr = np.asarray(obj, dtype=float)
            if arr.dtype.kind in ("f", "i") and arr.size > 0:
                return arr
        except Exception:
            pass
        return None

    mulliken = None
    for getter in (lambda o: o.atoms(spin=Spin.Sum), lambda o: o.atoms(),
                   lambda o: o.evaluate(), lambda o: o.toArray()):
        try:
            arr = _to_float_array(getter(mp))
        except Exception:
            arr = None
        if arr is not None:
            mulliken = arr
            break
    if mulliken is None:
        raise RuntimeError("could not extract MullikenPopulation")
    mulliken = mulliken.astype(float).reshape(-1)
    if mulliken.shape[0] != n_central:
        mulliken = mulliken[:n_central]
    print("  Mulliken e/atom: min=%.4f max=%.4f mean=%.4f"
          % (mulliken.min(), mulliken.max(), mulliken.mean()))
    print("  phi(z) ends: %+.4f / %+.4f V (Vbi est %.4f)"
          % (phi_z_avg[0], phi_z_avg[-1], phi_z_avg[-1] - phi_z_avg[0]))

    np.save(os.path.join(OUTPUT_DIR, "central_coords_angstrom.npy"), central_xyz)
    np.save(os.path.join(OUTPUT_DIR, "mulliken_qatk_per_atom.npy"), mulliken)
    np.save(os.path.join(OUTPUT_DIR, "phi_qatk_atom_V.npy"), phi_atom)
    np.save(os.path.join(OUTPUT_DIR, "phi_qatk_z_avg_V.npy"), phi_z_avg)
    np.save(os.path.join(OUTPUT_DIR, "phi_qatk_axis_z_A.npy"), z_axis)

    NdNa = np.where(np.arange(n_central) < len(p_atoms), DOP_P, DOP_N)
    meta = {
        "material": "graphene_armchair_nanoribbon",
        "Na_dimer_lines": NA,
        "orbs_per_atom": orbs_per_atom,
        "n_atoms": n_central,
        "n_lead_orbitals": int(n_lead_orb),
        "contact_axis": 2,
        "fermi_level_eV": fermi,
        "junction_z_angstrom": float(z_junction),
        "armchair_period_angstrom": float(_T),
        "equivalent_electrode_lengths_angstrom":
            [N_ELEC_PERIODS * _T, N_ELEC_PERIODS * _T],
        "atom_volume_angstrom3": float(_A * _T * 3.35 / _N_PER_PERIOD),
        "doping_per_atom": DOP_PER_ATOM,
        "doping_compensation_per_atom": {"p_type": DOP_P, "n_type": DOP_N},
        "hopping_eV": HOP_EV,
    }
    with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("  exported -> %s" % OUTPUT_DIR)
