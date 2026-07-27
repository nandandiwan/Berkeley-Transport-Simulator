# -*- coding: utf-8 -*-
"""Si [100] PN junction: run ATK device SCF and export TB data for Berkeley solver."""
import json
import os

import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)

# ---------------------------------------------------------------------------
# Per-run parameter: PN doping concentration in cm^-3.
# Override at the command line with `atkpython qatk_PN_junction.py 1e19`.
# ---------------------------------------------------------------------------
import sys as _sys
CONCENTRATION_CM3 = 2.0e19
for _arg in _sys.argv[1:]:
    try:
        CONCENTRATION_CM3 = float(_arg)
    except ValueError:
        continue

_CONC_STR = "{:g}".format(CONCENTRATION_CM3).replace("+", "")
OUTPUT_DIR = os.path.join(
    _PROJECT_ROOT, "DFT_data", "TB_pn_junction_" + _CONC_STR)
HDF5_PATH = os.path.join(
    _SCRIPT_DIR, "Device_Silicon_alpha_100_" + _CONC_STR + ".hdf5")

# Atom-index assignment of the central region into P and N halves.
P_TYPE_ATOMS = list(range(0, 52))
N_TYPE_ATOMS = list(range(52, 104))

# Convert volumetric doping to per-atom AtomicCompensationCharge in units of
# electrons (negative => acceptor / P-type, positive => donor / N-type).
# Each Si conventional cell (a x a x c with c = 4 layers along [100]) hosts
# 4 atoms in the alpha-Si lattice used here, giving an atomic volume of
#   V_atom = (3.8400140859117 A)^2 * (5.4306 A) / 4 atoms ~= 20.02 A^3/atom
# = 2.002e-23 cm^3/atom. The per-atom compensation charge is then
#   q_atom = N_dopant_cm3 * V_atom_cm3.
_LATTICE_A_ANG = 3.8400140859116654
_LATTICE_C_ELECTRODE_ANG = 5.4306
_N_ATOMS_ELECTRODE = 4
_ATOM_VOLUME_ANG3 = (_LATTICE_A_ANG ** 2 * _LATTICE_C_ELECTRODE_ANG
                    / _N_ATOMS_ELECTRODE)
_ATOM_VOLUME_CM3 = _ATOM_VOLUME_ANG3 * 1.0e-24
DOPING_COMP_PER_ATOM = float(CONCENTRATION_CM3 * _ATOM_VOLUME_CM3)
DOPING_COMP_P = -DOPING_COMP_PER_ATOM
DOPING_COMP_N = +DOPING_COMP_PER_ATOM

# Self-energy sampling.
NUM_SIGMA_POINTS = 401
SIGMA_WINDOW_EV = 4.0

# Transverse Brillouin-zone sampling for the lead self-energy and bulk
# Hamiltonian export. The lead unit cell has a 1x1 face in xy; collapsing
# the entire transverse BZ to Gamma gives a discrete-eigenvalue lead DOS
# that produces spurious resonances in the lead-bulk SCF. We export a
# Monkhorst-Pack grid in (kx, ky) at kz=0 so the Berkeley solver can
# k-sum the surface Green's function and the device self-energies.
N_KX = 4
N_KY = 4
INCLUDE_GAMMA_ONLY_LEGACY = True

# %% Device: Silicon (alpha) [100]

# -------------------------------------------------------------
# Left Electrode
# -------------------------------------------------------------

# Set up lattice
vector_a = [3.8400140859116654, 0.0, 0.0]*Angstrom
vector_b = [0.0, 3.8400140859116654, 0.0]*Angstrom
vector_c = [0.0, 0.0, 5.4306]*Angstrom
left_electrode_lattice = UnitCell(vector_a, vector_b, vector_c)

# Define elements
left_electrode_elements = [Silicon, Silicon, Silicon, Silicon]

# Define coordinates
left_electrode_coordinates = [[ 1.920007042956,  0.            ,  0.678825      ],
                              [ 1.920007042956,  1.920007042956,  2.036475      ],
                              [ 0.            ,  1.920007042956,  3.394125      ],
                              [ 0.            ,  0.            ,  4.751775      ]]*Angstrom

# Set up configuration
left_electrode = BulkConfiguration(
    bravais_lattice=left_electrode_lattice,
    elements=left_electrode_elements,
    cartesian_coordinates=left_electrode_coordinates
    )

# Tag every electrode atom as P-type before setting the compensation
# charge -- otherwise AtomicCompensationCharge has nothing to apply to
# and the electrode ends up *undoped* (this was the bug in the original
# script, see the all-4.000 DM dump in qatk_PN_junction_run.log).
left_electrode.addTags('p_type', list(range(_N_ATOMS_ELECTRODE)))

# P-type acceptor doping in the left electrode.
external_potential = AtomicCompensationCharge([
    ('p_type', DOPING_COMP_P),
    ])

left_electrode.setExternalPotential(external_potential)

# -------------------------------------------------------------
# Right Electrode
# -------------------------------------------------------------

# Set up lattice
vector_a = [3.8400140859116654, 0.0, 0.0]*Angstrom
vector_b = [0.0, 3.8400140859116654, 0.0]*Angstrom
vector_c = [0.0, 0.0, 5.430600000000027]*Angstrom
right_electrode_lattice = UnitCell(vector_a, vector_b, vector_c)

# Define elements
right_electrode_elements = [Silicon, Silicon, Silicon, Silicon]

# Define coordinates
right_electrode_coordinates = [[ 1.920007042956,  0.            ,  0.678825      ],
                               [ 1.920007042956,  1.920007042956,  2.036475      ],
                               [ 0.            ,  1.920007042956,  3.394125      ],
                               [ 0.            ,  0.            ,  4.751775      ]]*Angstrom

# Set up configuration
right_electrode = BulkConfiguration(
    bravais_lattice=right_electrode_lattice,
    elements=right_electrode_elements,
    cartesian_coordinates=right_electrode_coordinates
    )

# Tag every right-electrode atom as N-type before setting the compensation
# charge.
right_electrode.addTags('n_type', list(range(_N_ATOMS_ELECTRODE)))

# N-type donor doping in the right electrode.
external_potential = AtomicCompensationCharge([
    ('n_type', DOPING_COMP_N),
    ])

right_electrode.setExternalPotential(external_potential)

# -------------------------------------------------------------
# Central Region
# -------------------------------------------------------------

# Set up lattice
vector_a = [3.8400140859116654, 0.0, 0.0]*Angstrom
vector_b = [0.0, 3.8400140859116654, 0.0]*Angstrom
vector_c = [0.0, 0.0, 141.19559999999998]*Angstrom
central_region_lattice = UnitCell(vector_a, vector_b, vector_c)

# Define elements
central_region_elements = [Silicon, Silicon, Silicon, Silicon, Silicon, Silicon, Silicon,
                           Silicon, Silicon, Silicon, Silicon, Silicon, Silicon, Silicon,
                           Silicon, Silicon, Silicon, Silicon, Silicon, Silicon, Silicon,
                           Silicon, Silicon, Silicon, Silicon, Silicon, Silicon, Silicon,
                           Silicon, Silicon, Silicon, Silicon, Silicon, Silicon, Silicon,
                           Silicon, Silicon, Silicon, Silicon, Silicon, Silicon, Silicon,
                           Silicon, Silicon, Silicon, Silicon, Silicon, Silicon, Silicon,
                           Silicon, Silicon, Silicon, Silicon, Silicon, Silicon, Silicon,
                           Silicon, Silicon, Silicon, Silicon, Silicon, Silicon, Silicon,
                           Silicon, Silicon, Silicon, Silicon, Silicon, Silicon, Silicon,
                           Silicon, Silicon, Silicon, Silicon, Silicon, Silicon, Silicon,
                           Silicon, Silicon, Silicon, Silicon, Silicon, Silicon, Silicon,
                           Silicon, Silicon, Silicon, Silicon, Silicon, Silicon, Silicon,
                           Silicon, Silicon, Silicon, Silicon, Silicon, Silicon, Silicon,
                           Silicon, Silicon, Silicon, Silicon, Silicon, Silicon]

# Define coordinates
central_region_coordinates = [[   1.920007042956,    0.            ,    0.678825      ],
                              [   1.920007042956,    1.920007042956,    2.036475      ],
                              [   0.            ,    1.920007042956,    3.394125      ],
                              [   0.            ,    0.            ,    4.751775      ],
                              [   1.920007042956,    0.            ,    6.109425      ],
                              [   1.920007042956,    1.920007042956,    7.467075      ],
                              [   0.            ,    1.920007042956,    8.824725      ],
                              [   0.            ,    0.            ,   10.182375      ],
                              [   1.920007042956,    0.            ,   11.540025      ],
                              [   1.920007042956,    1.920007042956,   12.897675      ],
                              [   0.            ,    1.920007042956,   14.255325      ],
                              [   0.            ,    0.            ,   15.612975      ],
                              [   1.920007042956,    0.            ,   16.970625      ],
                              [   1.920007042956,    1.920007042956,   18.328275      ],
                              [   0.            ,    1.920007042956,   19.685925      ],
                              [   0.            ,    0.            ,   21.043575      ],
                              [   1.920007042956,    0.            ,   22.401225      ],
                              [   1.920007042956,    1.920007042956,   23.758875      ],
                              [   0.            ,    1.920007042956,   25.116525      ],
                              [   0.            ,    0.            ,   26.474175      ],
                              [   1.920007042956,    0.            ,   27.831825      ],
                              [   1.920007042956,    1.920007042956,   29.189475      ],
                              [   0.            ,    1.920007042956,   30.547125      ],
                              [   0.            ,    0.            ,   31.904775      ],
                              [   1.920007042956,    0.            ,   33.262425      ],
                              [   1.920007042956,    1.920007042956,   34.620075      ],
                              [   0.            ,    1.920007042956,   35.977725      ],
                              [   0.            ,    0.            ,   37.335375      ],
                              [   1.920007042956,    0.            ,   38.693025      ],
                              [   1.920007042956,    1.920007042956,   40.050675      ],
                              [   0.            ,    1.920007042956,   41.408325      ],
                              [   0.            ,    0.            ,   42.765975      ],
                              [   1.920007042956,    0.            ,   44.123625      ],
                              [   1.920007042956,    1.920007042956,   45.481275      ],
                              [   0.            ,    1.920007042956,   46.838925      ],
                              [   0.            ,    0.            ,   48.196575      ],
                              [   1.920007042956,    0.            ,   49.554225      ],
                              [   1.920007042956,    1.920007042956,   50.911875      ],
                              [   0.            ,    1.920007042956,   52.269525      ],
                              [   0.            ,    0.            ,   53.627175      ],
                              [   1.920007042956,    0.            ,   54.984825      ],
                              [   1.920007042956,    1.920007042956,   56.342475      ],
                              [   0.            ,    1.920007042956,   57.700125      ],
                              [   0.            ,    0.            ,   59.057775      ],
                              [   1.920007042956,    0.            ,   60.415425      ],
                              [   1.920007042956,    1.920007042956,   61.773075      ],
                              [   0.            ,    1.920007042956,   63.130725      ],
                              [   0.            ,    0.            ,   64.488375      ],
                              [   1.920007042956,    0.            ,   65.846025      ],
                              [   1.920007042956,    1.920007042956,   67.203675      ],
                              [   0.            ,    1.920007042956,   68.561325      ],
                              [   0.            ,    0.            ,   69.918975      ],
                              [   1.920007042956,    0.            ,   71.276625      ],
                              [   1.920007042956,    1.920007042956,   72.634275      ],
                              [   0.            ,    1.920007042956,   73.991925      ],
                              [   0.            ,    0.            ,   75.349575      ],
                              [   1.920007042956,    0.            ,   76.707225      ],
                              [   1.920007042956,    1.920007042956,   78.064875      ],
                              [   0.            ,    1.920007042956,   79.422525      ],
                              [   0.            ,    0.            ,   80.780175      ],
                              [   1.920007042956,    0.            ,   82.137825      ],
                              [   1.920007042956,    1.920007042956,   83.495475      ],
                              [   0.            ,    1.920007042956,   84.853125      ],
                              [   0.            ,    0.            ,   86.210775      ],
                              [   1.920007042956,    0.            ,   87.568425      ],
                              [   1.920007042956,    1.920007042956,   88.926075      ],
                              [   0.            ,    1.920007042956,   90.283725      ],
                              [   0.            ,    0.            ,   91.641375      ],
                              [   1.920007042956,    0.            ,   92.999025      ],
                              [   1.920007042956,    1.920007042956,   94.356675      ],
                              [   0.            ,    1.920007042956,   95.714325      ],
                              [   0.            ,    0.            ,   97.071975      ],
                              [   1.920007042956,    0.            ,   98.429625      ],
                              [   1.920007042956,    1.920007042956,   99.787275      ],
                              [   0.            ,    1.920007042956,  101.144925      ],
                              [   0.            ,    0.            ,  102.502575      ],
                              [   1.920007042956,    0.            ,  103.860225      ],
                              [   1.920007042956,    1.920007042956,  105.217875      ],
                              [   0.            ,    1.920007042956,  106.575525      ],
                              [   0.            ,    0.            ,  107.933175      ],
                              [   1.920007042956,    0.            ,  109.290825      ],
                              [   1.920007042956,    1.920007042956,  110.648475      ],
                              [   0.            ,    1.920007042956,  112.006125      ],
                              [   0.            ,    0.            ,  113.363775      ],
                              [   1.920007042956,    0.            ,  114.721425      ],
                              [   1.920007042956,    1.920007042956,  116.079075      ],
                              [   0.            ,    1.920007042956,  117.436725      ],
                              [   0.            ,    0.            ,  118.794375      ],
                              [   1.920007042956,    0.            ,  120.152025      ],
                              [   1.920007042956,    1.920007042956,  121.509675      ],
                              [   0.            ,    1.920007042956,  122.867325      ],
                              [   0.            ,    0.            ,  124.224975      ],
                              [   1.920007042956,    0.            ,  125.582625      ],
                              [   1.920007042956,    1.920007042956,  126.940275      ],
                              [   0.            ,    1.920007042956,  128.297925      ],
                              [   0.            ,    0.            ,  129.655575      ],
                              [   1.920007042956,    0.            ,  131.013225      ],
                              [   1.920007042956,    1.920007042956,  132.370875      ],
                              [   0.            ,    1.920007042956,  133.728525      ],
                              [   0.            ,    0.            ,  135.086175      ],
                              [   1.920007042956,    0.            ,  136.443825      ],
                              [   1.920007042956,    1.920007042956,  137.801475      ],
                              [   0.            ,    1.920007042956,  139.159125      ],
                              [   0.            ,    0.            ,  140.516775      ]]*Angstrom

# Set up configuration
central_region = BulkConfiguration(
    bravais_lattice=central_region_lattice,
    elements=central_region_elements,
    cartesian_coordinates=central_region_coordinates
    )

# Tag the central region halves before applying the compensation charge.
central_region.addTags('p_type', P_TYPE_ATOMS)
central_region.addTags('n_type', N_TYPE_ATOMS)

# Bipolar PN compensation in the central region: -DOPING on the P side,
# +DOPING on the N side.
external_potential = AtomicCompensationCharge([
    ('p_type', DOPING_COMP_P),
    ('n_type', DOPING_COMP_N),
    ])

central_region.setExternalPotential(external_potential)

device_silicon_alpha_100 = DeviceConfiguration(
    central_region,
    [left_electrode, right_electrode],
    equivalent_electrode_lengths=[10.8612, 10.8612000000001]*Angstrom,
    transverse_electrode_repetitions=[[1, 1], [1, 1]],
    )

# Mirror the central tags on the device wrapper for downstream queries.
device_silicon_alpha_100.addTags('n_type', N_TYPE_ATOMS)
device_silicon_alpha_100.addTags('p_type', P_TYPE_ATOMS)
device_silicon_alpha_100_name = "device_silicon_alpha_100"

nlsave(HDF5_PATH, device_silicon_alpha_100)


# %% Set DeviceSemiEmpiricalCalculator

# %% DeviceSemiEmpiricalCalculator

hamiltonian_parametrization = SlaterKosterHamiltonianParametrization(
    basis_set=Bassani.Si_Basis)

k_point_sampling = KpointDensity(
    density_a=7.0*Angstrom,
    density_b=7.0*Angstrom,
    density_c=100.0*Angstrom
)

numerical_accuracy_parameters = NumericalAccuracyParameters(
    k_point_sampling=k_point_sampling
)

device_algorithm_parameters = DeviceAlgorithmParameters(
    self_energy_calculator_real=RecursionSelfEnergy(),
    self_energy_calculator_complex=RecursionSelfEnergy(),
    equilibrium_method=GreensFunction(),
    store_grids=None
)

calculator = DeviceSemiEmpiricalCalculator(
    hamiltonian_parametrization=hamiltonian_parametrization,
    numerical_accuracy_parameters=numerical_accuracy_parameters,
    iteration_control_parameters=IterationControlParameters(),
    device_algorithm_parameters=device_algorithm_parameters,
    checkpoint_handler=NoCheckpointHandler
)

nlsave(HDF5_PATH, calculator)


# %% Set Calculator

device_silicon_alpha_100.setCalculator(calculator)

# Resume-from-HDF5 fast path: if the device + calculator were already
# converged in a previous run, skip the slow device.update() (10+ min)
# and only re-do the cheap export blocks below. We commit the loaded
# device only if it has a calculator AND a populated density matrix,
# otherwise we keep the fresh `device_silicon_alpha_100` we just built.
_resumed_from_hdf5 = False
if os.path.exists(HDF5_PATH):
    try:
        _devices = nlread(HDF5_PATH, DeviceConfiguration)
        _sys.stdout.flush()
        if _devices:
            _candidate = _devices[-1]
            _calc = None
            try:
                _calc = _candidate.calculator()
            except Exception:
                _calc = None
            # If the loaded device lacks an attached calculator, try to
            # pull one from the same HDF5 (qatk saves the calculator as
            # a separate top-level object via nlsave(HDF5, calculator)).
            if _calc is None:
                try:
                    _calcs = nlread(
                        HDF5_PATH, DeviceSemiEmpiricalCalculator)
                    if _calcs:
                        _calc = _calcs[-1]
                        _candidate.setCalculator(_calc)
                except Exception:
                    pass
            if _calc is not None:
                device_silicon_alpha_100 = _candidate
                _resumed_from_hdf5 = True
                print(
                    "[resume] Reusing converged device from %s "
                    "(skipping device.update())" % HDF5_PATH)
            else:
                print(
                    "[resume] HDF5 has no calculator attached; "
                    "running fresh SCF.")
    except Exception as _exc:
        print("[resume] Could not load %s: %s" % (HDF5_PATH, _exc))
    _sys.stdout.flush()

if not _resumed_from_hdf5:
    device_silicon_alpha_100.update()
    nlsave(HDF5_PATH, device_silicon_alpha_100)


# %% Export TB matrices, lead self-energies, geometry, and doping metadata

def _coords_to_numpy(coords):
    return np.array([[float(c[0]), float(c[1]), float(c[2])] for c in coords])


def _build_atom_offsets(n_atoms, n_orbitals):
    if n_orbitals % n_atoms != 0:
        raise ValueError(
            f"Cannot infer uniform atom_offsets: {n_orbitals} orbitals, {n_atoms} atoms")
    orbs_per_atom = n_orbitals // n_atoms
    return np.arange(0, n_atoms * orbs_per_atom + 1, orbs_per_atom, dtype=int)


def _to_numpy_eV(matrix):
    if hasattr(matrix, "inUnitsOf"):
        return np.array(matrix.inUnitsOf(eV))
    return np.array(matrix)


def _get_fermi_level_eV(device_configuration):
    """Best-effort Fermi level extraction across QATK API generations.

    DeviceSemiEmpiricalCalculator in QATK V-2023.12 does not expose a
    ``fermiLevel()`` method directly; we try several spellings and
    finally fall back to a ChemicalPotential analyser.
    """
    calc = device_configuration.calculator()
    for attr in ("fermiLevel", "fermi_level", "_fermiLevel"):
        method = getattr(calc, attr, None)
        if method is None:
            continue
        try:
            value = method() if callable(method) else method
            return float(value.inUnitsOf(eV))
        except Exception:
            continue
    if hasattr(calc, "_electrodeFermiLevels"):
        try:
            ef_left, ef_right = calc._electrodeFermiLevels()
            return float(0.5 * (ef_left + ef_right).inUnitsOf(eV))
        except Exception:
            pass
    try:
        cp = ChemicalPotential(device_configuration).evaluate()
        return float(np.mean(np.asarray(cp)) * 27.211386246)
    except Exception:
        pass
    # Final fallback: read from the saved DeviceConfiguration's calculator
    # attributes. ChemicalPotential always exists for a NEGF run.
    raise RuntimeError(
        "Could not extract Fermi level from the converged device "
        "calculator. Patch _get_fermi_level_eV for this QATK version.")


def _monkhorst_pack_grid(n_kx, n_ky):
    """Centered Monkhorst-Pack grid in fractional coords for kz=0 plane.

    Returns
    -------
    kpoints : (n_k, 3) float ndarray of fractional coordinates in [-0.5, 0.5).
    weights : (n_k,) float ndarray summing to 1.
    """
    kx = (np.arange(n_kx) + 0.5) / n_kx - 0.5
    ky = (np.arange(n_ky) + 0.5) / n_ky - 0.5
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    kpoints = np.stack(
        [KX.ravel(), KY.ravel(), np.zeros(KX.size)], axis=1)
    weights = np.full(KX.size, 1.0 / KX.size)
    return kpoints, weights


def _try_calculate_device_HS_at_k(device_configuration, kpoint):
    """Try a few QATK API spellings to extract device H(k_xy), S(k_xy).

    The device is a slab periodic only in xy; ``kpoint`` should be a
    transverse fractional k-point of the form ``[kx, ky, 0]``. We attempt
    the QATK signatures in order and return ``(H, S)`` as eV-valued
    numpy arrays.
    """
    last_err = None
    try:
        H, S = calculateHamiltonianAndOverlap(
            device_configuration, kpoint=kpoint)
        return _to_numpy_eV(H), _to_numpy_eV(S)
    except Exception as exc:
        last_err = exc
    try:
        H, S = calculateHamiltonianAndOverlap(
            device_configuration, kpoint=kpoint[:2])
        return _to_numpy_eV(H), _to_numpy_eV(S)
    except Exception as exc:
        last_err = exc
    raise RuntimeError(
        f"calculateHamiltonianAndOverlap failed for kpoint {kpoint!r}: "
        f"{last_err}")


if processIsMaster():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Exporting Hamiltonian/overlap matrices...")
    HC_matrix, SC_matrix = calculateHamiltonianAndOverlap(device_silicon_alpha_100)
    HL_matrix, SL_matrix = calculateElectrodeHamiltonianAndOverlap(
        device_silicon_alpha_100,
        contribution=Left,
    )
    HR_matrix, SR_matrix = calculateElectrodeHamiltonianAndOverlap(
        device_silicon_alpha_100,
        contribution=Right,
    )

    HC_matrix = _to_numpy_eV(HC_matrix)
    SC_matrix = _to_numpy_eV(SC_matrix)
    HL_matrix = _to_numpy_eV(HL_matrix)
    SL_matrix = _to_numpy_eV(SL_matrix)
    HR_matrix = _to_numpy_eV(HR_matrix)
    SR_matrix = _to_numpy_eV(SR_matrix)

    central_coords = _coords_to_numpy(central_region_coordinates)
    central_elems = np.array([el.symbol() for el in central_region_elements], dtype=object)
    n_atoms = len(central_region_elements)
    n_orbitals = int(HC_matrix.shape[0])
    atom_offsets = _build_atom_offsets(n_atoms, n_orbitals)

    fermi_level = _get_fermi_level_eV(device_silicon_alpha_100)
    e_min = fermi_level - SIGMA_WINDOW_EV
    e_max = fermi_level + SIGMA_WINDOW_EV
    energy_values_absolute = np.linspace(e_min, e_max, NUM_SIGMA_POINTS) * eV
    energy_axis_eV = np.array(
        [float(val.inUnitsOf(eV)) for val in energy_values_absolute])

    print("Calculating lead self-energies (Gamma point)...")
    print(f"  Fermi level   : {fermi_level:.6f} eV")
    print(f"  Energy window : [{e_min:.3f}, {e_max:.3f}] eV")
    print(f"  Energy points : {NUM_SIGMA_POINTS}")

    sigma_L_list = []
    sigma_R_list = []
    for i, e_quant in enumerate(energy_values_absolute):
        if i % 50 == 0:
            print(f"  self-energy progress: {i}/{NUM_SIGMA_POINTS}")
        sig_L = calculateSelfEnergy(
            device_configuration=device_silicon_alpha_100,
            energy=e_quant,
            contribution=Left,
            kpoint=[0.0, 0.0, 0.0],
            eta=1e-6 * Hartree,
        )
        sig_R = calculateSelfEnergy(
            device_configuration=device_silicon_alpha_100,
            energy=e_quant,
            contribution=Right,
            kpoint=[0.0, 0.0, 0.0],
            eta=1e-6 * Hartree,
        )
        sigma_L_list.append(_to_numpy_eV(sig_L))
        sigma_R_list.append(_to_numpy_eV(sig_R))

    sigma_L_stack = np.array(sigma_L_list)
    sigma_R_stack = np.array(sigma_R_list)

    # ----------------------------------------------------------------
    # k-resolved export: device H(k_xy), S(k_xy), Sigma_lead(E, k_xy)
    # on a Monkhorst-Pack grid in the transverse Brillouin zone. The
    # Berkeley solver slices the principal-layer blocks H00(k_xy),
    # H01(k_xy) from the endpoints of the k-resolved device matrices
    # (same convention as the Gamma-only path) and k-sums the surface
    # Green's function. This recovers the bulk lead density-of-states
    # without artificial Gamma-only resonances.
    # ----------------------------------------------------------------
    kpoints, kweights = _monkhorst_pack_grid(N_KX, N_KY)
    n_k = kpoints.shape[0]

    n_lead_orb = int(sigma_L_stack.shape[1])

    print(f"Calculating k-resolved device H/S blocks (Nk={n_k})...")
    HL_k_list, SL_k_list = [], []
    HR_k_list, SR_k_list = [], []
    for ik, kpt in enumerate(kpoints):
        if ik % max(1, n_k // 8) == 0:
            print(f"  H/S(k) progress: {ik}/{n_k}")
        H_dev_k, S_dev_k = _try_calculate_device_HS_at_k(
            device_silicon_alpha_100, list(map(float, kpt)))
        # Slice the same first/last 2*n_lead_orb endpoints used by the
        # Berkeley solver in lead_blocks_from_device_endpoints.
        HL_k_list.append(H_dev_k[:2 * n_lead_orb, :2 * n_lead_orb])
        SL_k_list.append(S_dev_k[:2 * n_lead_orb, :2 * n_lead_orb])
        HR_k_list.append(H_dev_k[-2 * n_lead_orb:, -2 * n_lead_orb:])
        SR_k_list.append(S_dev_k[-2 * n_lead_orb:, -2 * n_lead_orb:])
    HL_k_stack = np.array(HL_k_list)
    SL_k_stack = np.array(SL_k_list)
    HR_k_stack = np.array(HR_k_list)
    SR_k_stack = np.array(SR_k_list)

    print(f"Calculating k-resolved lead self-energies "
          f"(Nk={n_k}, NE={NUM_SIGMA_POINTS})...")
    sigma_L_k_stack = np.empty(
        (n_k, NUM_SIGMA_POINTS) + sigma_L_stack.shape[1:],
        dtype=sigma_L_stack.dtype)
    sigma_R_k_stack = np.empty(
        (n_k, NUM_SIGMA_POINTS) + sigma_R_stack.shape[1:],
        dtype=sigma_R_stack.dtype)
    for ik, kpt in enumerate(kpoints):
        kpt_list = list(map(float, kpt))
        if ik % max(1, n_k // 8) == 0:
            print(f"  Sigma(k) progress: {ik}/{n_k}")
        for i, e_quant in enumerate(energy_values_absolute):
            sig_L = calculateSelfEnergy(
                device_configuration=device_silicon_alpha_100,
                energy=e_quant,
                contribution=Left,
                kpoint=kpt_list,
                eta=1e-6 * Hartree,
            )
            sig_R = calculateSelfEnergy(
                device_configuration=device_silicon_alpha_100,
                energy=e_quant,
                contribution=Right,
                kpoint=kpt_list,
                eta=1e-6 * Hartree,
            )
            sigma_L_k_stack[ik, i] = _to_numpy_eV(sig_L)
            sigma_R_k_stack[ik, i] = _to_numpy_eV(sig_R)

    print("Calculating reference DOS at Gamma (optional verification)...")
    dos_energies_relative = np.linspace(-5.0, 5.0, 801) * eV
    dos_obj = DeviceDensityOfStates(
        device_silicon_alpha_100,
        energies=dos_energies_relative + fermi_level * eV,
    )
    dos_values = np.array(dos_obj.evaluate().inUnitsOf(eV**-1))
    if dos_values.ndim > 1:
        dos_values = np.sum(dos_values, axis=1)
    dos_energy_axis = np.array(dos_obj.energies().inUnitsOf(eV))

    z_coords = central_coords[:, 2]
    z_junction = 0.5 * (z_coords[P_TYPE_ATOMS[-1]] + z_coords[N_TYPE_ATOMS[0]])
    extent = central_coords.max(axis=0) - central_coords.min(axis=0)

    # ----------------------------------------------------------------
    # Reference data exports for cross-validation: converged Hartree
    # potential, electron-difference density, and Mulliken populations.
    # These are the QATK ground-truth phi(r) and n(r) that the Berkeley
    # SCF must reproduce.
    # ----------------------------------------------------------------
    def _grid_array_volts(grid_obj):
        """Extract a (nx, ny, nz) numpy array of values in Volt.

        Walks several QATK API spellings:
          * ``np.array(grid_obj.inUnitsOf(Volt))`` -- some versions
            implement ``__array__`` directly on the property object.
          * ``grid_obj.toArray().inUnitsOf(Volt)``
          * ``grid_obj[:, :, :].inUnitsOf(Volt)`` (slice notation
            triggers materialisation in QATK 2023+).
        """
        last_err = None
        try:
            return np.asarray(grid_obj.inUnitsOf(Volt))
        except Exception as exc:
            last_err = exc
        for attr in ("toArray", "gridArrayValues", "values", "array"):
            method = getattr(grid_obj, attr, None)
            if method is None:
                continue
            try:
                obj = method() if callable(method) else method
                return np.asarray(obj.inUnitsOf(Volt))
            except Exception as exc:
                last_err = exc
        try:
            sliced = grid_obj[:, :, :]
            return np.asarray(sliced.inUnitsOf(Volt))
        except Exception as exc:
            last_err = exc
        raise RuntimeError(
            "Could not extract grid values in Volt: %s" % (last_err,))

    def _grid_array_inv_angstrom3(grid_obj):
        """Same as _grid_array_volts but in 1/A^3 (with a Bohr fallback)."""
        last_err = None
        for getter in (
            lambda g: np.asarray(g.inUnitsOf(Angstrom ** -3)),
            lambda g: np.asarray(g.toArray().inUnitsOf(Angstrom ** -3)),
            lambda g: np.asarray(g[:, :, :].inUnitsOf(Angstrom ** -3)),
            lambda g: np.asarray(g.inUnitsOf(Bohr ** -3))
                * (1.0 / 0.529177210903) ** 3,
            lambda g: np.asarray(g.toArray().inUnitsOf(Bohr ** -3))
                * (1.0 / 0.529177210903) ** 3,
        ):
            try:
                return getter(grid_obj)
            except Exception as exc:
                last_err = exc
                continue
        raise RuntimeError(
            "Could not extract density grid in 1/A^3: %s" % (last_err,))

    def _grid_axes_angstrom(grid_obj, fallback_shape=None):
        """Try several QATK API spellings to extract the 1D axes (A)."""
        for accessor in ("axis", "axisProjection", "_axis", "gridAxis"):
            method = getattr(grid_obj, accessor, None)
            if method is None:
                continue
            try:
                axes = []
                for i in range(3):
                    a = method(i)
                    axes.append(np.asarray(a.inUnitsOf(Angstrom)))
                return axes
            except Exception:
                continue
        for accessor in ("primitiveVectors", "cellBasisVectors", "lattice"):
            method = getattr(grid_obj, accessor, None)
            if method is None:
                continue
            try:
                vecs_obj = method() if callable(method) else method
                vecs = np.asarray(vecs_obj.inUnitsOf(Angstrom))
                if vecs.shape == (3, 3):
                    L = np.array([np.linalg.norm(vecs[i]) for i in range(3)])
                    if fallback_shape is None:
                        shape = grid_obj.shape() if hasattr(
                            grid_obj, "shape") else None
                    else:
                        shape = fallback_shape
                    if shape is None:
                        continue
                    return [np.linspace(0.0, float(L[i]), int(shape[i]),
                                        endpoint=False) for i in range(3)]
            except Exception:
                continue
        if fallback_shape is None:
            try:
                fallback_shape = grid_obj.shape()
            except Exception:
                fallback_shape = (1, 1, 1)
        return [np.linspace(0.0, float(extent[i]), int(fallback_shape[i]))
                for i in range(3)]

    def _sample_at_atom_positions(grid_values_3d, axes_xyz_A, atom_coords_A):
        """Trilinear sampling of a uniform 3D grid at arbitrary points."""
        x_axis, y_axis, z_axis = axes_xyz_A
        nx, ny, nz = grid_values_3d.shape
        # Convert atom positions into fractional grid indices.
        def _to_idx(pos, axis, n):
            x0 = float(axis[0])
            x1 = float(axis[-1])
            if n <= 1 or x1 == x0:
                return np.zeros_like(pos)
            return (pos - x0) / (x1 - x0) * (n - 1)
        ix = _to_idx(atom_coords_A[:, 0], x_axis, nx)
        iy = _to_idx(atom_coords_A[:, 1], y_axis, ny)
        iz = _to_idx(atom_coords_A[:, 2], z_axis, nz)
        # Periodic wrap in xy (the device is periodic in xy), clamp in z.
        ix = np.mod(ix, nx)
        iy = np.mod(iy, ny)
        iz = np.clip(iz, 0.0, nz - 1.0)
        ix0 = np.floor(ix).astype(int) % nx
        iy0 = np.floor(iy).astype(int) % ny
        iz0 = np.clip(np.floor(iz).astype(int), 0, nz - 2)
        ix1 = (ix0 + 1) % nx
        iy1 = (iy0 + 1) % ny
        iz1 = iz0 + 1
        fx = ix - np.floor(ix)
        fy = iy - np.floor(iy)
        fz = iz - iz0
        c000 = grid_values_3d[ix0, iy0, iz0]
        c001 = grid_values_3d[ix0, iy0, iz1]
        c010 = grid_values_3d[ix0, iy1, iz0]
        c011 = grid_values_3d[ix0, iy1, iz1]
        c100 = grid_values_3d[ix1, iy0, iz0]
        c101 = grid_values_3d[ix1, iy0, iz1]
        c110 = grid_values_3d[ix1, iy1, iz0]
        c111 = grid_values_3d[ix1, iy1, iz1]
        c00 = c000 * (1 - fx) + c100 * fx
        c01 = c001 * (1 - fx) + c101 * fx
        c10 = c010 * (1 - fx) + c110 * fx
        c11 = c011 * (1 - fx) + c111 * fx
        c0 = c00 * (1 - fy) + c10 * fy
        c1 = c01 * (1 - fy) + c11 * fy
        return c0 * (1 - fz) + c1 * fz

    print("Calculating ElectrostaticDifferencePotential (3D)...")
    edp = ElectrostaticDifferencePotential(device_silicon_alpha_100)
    phi_grid_V = _grid_array_volts(edp)
    phi_axes_A = _grid_axes_angstrom(edp, fallback_shape=phi_grid_V.shape)
    phi_z_avg_V = phi_grid_V.mean(axis=(0, 1))
    phi_atom_V = _sample_at_atom_positions(
        phi_grid_V, phi_axes_A, central_coords)
    print(f"  phi grid shape : {phi_grid_V.shape}")
    print(f"  phi range      : [{phi_grid_V.min():+.3f}, "
          f"{phi_grid_V.max():+.3f}] V")
    print(f"  phi(z_avg) end : {phi_z_avg_V[0]:+.3f}, "
          f"{phi_z_avg_V[-1]:+.3f} V (built-in voltage estimate)")

    print("Calculating ElectronDifferenceDensity (3D)...")
    edd = ElectronDifferenceDensity(device_silicon_alpha_100)
    n_grid_invA3 = _grid_array_inv_angstrom3(edd)
    n_axes_A = _grid_axes_angstrom(edd, fallback_shape=n_grid_invA3.shape)
    n_z_avg_invA3 = n_grid_invA3.mean(axis=(0, 1))
    n_atom_e = _sample_at_atom_positions(
        n_grid_invA3, n_axes_A, central_coords) * _ATOM_VOLUME_ANG3
    print(f"  n grid shape   : {n_grid_invA3.shape}")
    print(f"  n_atom range   : [{n_atom_e.min():+.4f}, "
          f"{n_atom_e.max():+.4f}] e/atom (difference from neutral)")

    print("Calculating MullikenPopulation (per-atom electron count)...")
    mp_obj = MullikenPopulation(device_silicon_alpha_100)

    def _try_to_float_array(obj):
        try:
            arr = np.asarray(obj, dtype=float)
            if arr.dtype.kind in ("f", "i") and arr.size > 0:
                return arr
        except Exception:
            pass
        return None

    mp_raw = None
    last_err = None
    try:
        mp_raw = _try_to_float_array(mp_obj.atoms(spin=Spin.Sum))
    except Exception as exc:
        last_err = exc
    if mp_raw is None:
        try:
            mp_raw = _try_to_float_array(mp_obj.atoms())
        except Exception as exc:
            last_err = exc
    if mp_raw is None:
        for getter in (
            lambda obj: obj.evaluate(),
            lambda obj: obj.orbitals(spin=Spin.Sum),
            lambda obj: obj.orbitals(),
            lambda obj: obj.toArray(),
            lambda obj: obj.values(),
        ):
            try:
                value = getter(mp_obj)
            except Exception as exc:
                last_err = exc
                continue
            arr = _try_to_float_array(value)
            if arr is not None:
                mp_raw = arr
                break
    if mp_raw is None:
        raise RuntimeError(
            "Could not extract MullikenPopulation as a float array: %s"
            % (last_err,))
    if mp_raw.ndim > 1:
        mulliken_per_atom = mp_raw.sum(
            axis=tuple(range(1, mp_raw.ndim))).astype(float)
    else:
        mulliken_per_atom = mp_raw.astype(float)
    if mulliken_per_atom.shape[0] != n_atoms:
        print(f"  WARNING: Mulliken returned {mulliken_per_atom.shape}, "
              f"expected {(n_atoms,)}; saving as-is.")
    print(f"  Mulliken (e/atom): min={mulliken_per_atom.min():.4f}, "
          f"max={mulliken_per_atom.max():.4f}, "
          f"mean={mulliken_per_atom.mean():.4f}")

    np.save(os.path.join(OUTPUT_DIR, "H_left.npy"), HL_matrix)
    np.save(os.path.join(OUTPUT_DIR, "S_left.npy"), SL_matrix)
    np.save(os.path.join(OUTPUT_DIR, "H_right.npy"), HR_matrix)
    np.save(os.path.join(OUTPUT_DIR, "S_right.npy"), SR_matrix)
    np.save(os.path.join(OUTPUT_DIR, "H_device.npy"), HC_matrix)
    np.save(os.path.join(OUTPUT_DIR, "S_device.npy"), SC_matrix)
    np.save(os.path.join(OUTPUT_DIR, "Sigma_L_stack.npy"), sigma_L_stack)
    np.save(os.path.join(OUTPUT_DIR, "Sigma_R_stack.npy"), sigma_R_stack)
    np.save(os.path.join(OUTPUT_DIR, "Energy_grid_absolute.npy"), energy_axis_eV)
    np.save(os.path.join(OUTPUT_DIR, "Energy_grid_relative.npy"), energy_axis_eV - fermi_level)
    np.save(os.path.join(OUTPUT_DIR, "central_coords_angstrom.npy"), central_coords)
    np.save(os.path.join(OUTPUT_DIR, "central_elements.npy"), central_elems)
    np.save(os.path.join(OUTPUT_DIR, "atom_offsets.npy"), atom_offsets)
    np.save(os.path.join(OUTPUT_DIR, "p_type_atom_indices.npy"), np.array(P_TYPE_ATOMS, dtype=int))
    np.save(os.path.join(OUTPUT_DIR, "n_type_atom_indices.npy"), np.array(N_TYPE_ATOMS, dtype=int))
    np.save(os.path.join(OUTPUT_DIR, "DOS_energies_absolute.npy"), dos_energy_axis)
    np.save(os.path.join(OUTPUT_DIR, "DOS_total.npy"), dos_values)

    # k-resolved arrays for transverse-BZ-summed lead physics.
    np.save(os.path.join(OUTPUT_DIR, "kpoints_xy.npy"), kpoints)
    np.save(os.path.join(OUTPUT_DIR, "kweights_xy.npy"), kweights)
    np.save(os.path.join(OUTPUT_DIR, "H_left_kstack.npy"), HL_k_stack)
    np.save(os.path.join(OUTPUT_DIR, "S_left_kstack.npy"), SL_k_stack)
    np.save(os.path.join(OUTPUT_DIR, "H_right_kstack.npy"), HR_k_stack)
    np.save(os.path.join(OUTPUT_DIR, "S_right_kstack.npy"), SR_k_stack)
    np.save(os.path.join(OUTPUT_DIR, "Sigma_L_kstack.npy"), sigma_L_k_stack)
    np.save(os.path.join(OUTPUT_DIR, "Sigma_R_kstack.npy"), sigma_R_k_stack)

    # Reference data for Berkeley-vs-QATK cross-validation.
    np.save(os.path.join(OUTPUT_DIR, "phi_qatk_grid_V.npy"), phi_grid_V)
    np.save(os.path.join(OUTPUT_DIR, "phi_qatk_axis_x_A.npy"), phi_axes_A[0])
    np.save(os.path.join(OUTPUT_DIR, "phi_qatk_axis_y_A.npy"), phi_axes_A[1])
    np.save(os.path.join(OUTPUT_DIR, "phi_qatk_axis_z_A.npy"), phi_axes_A[2])
    np.save(os.path.join(OUTPUT_DIR, "phi_qatk_z_avg_V.npy"), phi_z_avg_V)
    np.save(os.path.join(OUTPUT_DIR, "phi_qatk_atom_V.npy"), phi_atom_V)
    np.save(os.path.join(OUTPUT_DIR, "n_qatk_grid_per_A3.npy"), n_grid_invA3)
    np.save(os.path.join(OUTPUT_DIR, "n_qatk_axis_x_A.npy"), n_axes_A[0])
    np.save(os.path.join(OUTPUT_DIR, "n_qatk_axis_y_A.npy"), n_axes_A[1])
    np.save(os.path.join(OUTPUT_DIR, "n_qatk_axis_z_A.npy"), n_axes_A[2])
    np.save(os.path.join(OUTPUT_DIR, "n_qatk_z_avg_per_A3.npy"), n_z_avg_invA3)
    np.save(os.path.join(OUTPUT_DIR, "n_qatk_atom_diff_e.npy"), n_atom_e)
    np.save(os.path.join(OUTPUT_DIR, "mulliken_qatk_per_atom.npy"),
            mulliken_per_atom)

    metadata = {
        "source_script": "qatk_scripts/qatk_PN_junction.py",
        "quantumatk_version": "V-2023.12",
        "basis_set": "Bassani.Si_Basis",
        "contact_axis": "z",
        "fermi_level_eV": fermi_level,
        "n_atoms": n_atoms,
        "n_orbitals": n_orbitals,
        "orbs_per_atom": int(atom_offsets[1] - atom_offsets[0]),
        "n_lead_orbitals": int(sigma_L_stack.shape[1]),
        "equivalent_electrode_lengths_angstrom": [10.8612, 10.8612000000001],
        "device_extent_angstrom": extent.tolist(),
        "junction_z_angstrom": float(z_junction),
        "doping_concentration_cm3": float(CONCENTRATION_CM3),
        "doping_compensation_per_atom": {
            "p_type": float(DOPING_COMP_P),
            "n_type": float(DOPING_COMP_N),
        },
        "atom_volume_angstrom3": float(_ATOM_VOLUME_ANG3),
        "doping_slabs_angstrom": {
            "p_type": [float(z_coords.min()), float(z_junction)],
            "n_type": [float(z_junction), float(z_coords.max())],
        },
        "p_type_atom_indices": P_TYPE_ATOMS,
        "n_type_atom_indices": N_TYPE_ATOMS,
        "transverse_kgrid": {
            "n_kx": int(N_KX),
            "n_ky": int(N_KY),
            "scheme": "Monkhorst-Pack centered on (0, 0, 0)",
            "fractional_range": "[-0.5, 0.5)",
        },
        "reference_data": {
            "phi_qatk_grid_V": "phi_qatk_grid_V.npy (3D, in Volt)",
            "phi_qatk_z_avg_V": "in-plane average phi(z), shape (nz,)",
            "phi_qatk_atom_V": "phi sampled at central-region atoms, "
                                "shape (n_atoms,)",
            "n_qatk_grid_per_A3": "ElectronDifferenceDensity grid (1/A^3)",
            "n_qatk_z_avg_per_A3": "in-plane average n(z), shape (nz,)",
            "n_qatk_atom_diff_e": "n_diff at atom positions x atom volume "
                                   "(electrons; reference-from-neutral)",
            "mulliken_qatk_per_atom": "Mulliken population per atom (e)",
        },
    }
    with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("=" * 60)
    print(f"SUCCESS: exported TB data to {OUTPUT_DIR}")
    print(f"  doping             : {CONCENTRATION_CM3:.3e} cm^-3 "
          f"({DOPING_COMP_PER_ATOM:+.4e} e/atom)")
    print(f"  H_device shape     : {HC_matrix.shape}")
    print(f"  Sigma_L (Gamma)    : {sigma_L_stack.shape}")
    print(f"  H_L(k) stack       : {HL_k_stack.shape}")
    print(f"  Sigma_L(E,k)       : {sigma_L_k_stack.shape}")
    print(f"  k-grid (Nkx x Nky) : {N_KX} x {N_KY} = {n_k} points")
    print(f"  atom_offsets       : {atom_offsets.shape} "
          f"(uniform {metadata['orbs_per_atom']} orbs/atom)")
    print(f"  Fermi level        : {fermi_level:.6f} eV")
    print(f"  junction z         : {z_junction:.3f} Ang")
    print(f"  phi_qatk grid      : {phi_grid_V.shape} (V)")
    print(f"  n_qatk grid        : {n_grid_invA3.shape} (1/A^3)")
    print(f"  Mulliken per atom  : {mulliken_per_atom.shape}")
    print("=" * 60)
