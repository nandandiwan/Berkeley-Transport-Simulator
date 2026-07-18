# -*- coding: utf-8 -*-
"""Si [100] PN junction at finite source-drain bias.

Variant of ``qatk_PN_junction.py`` with three behavioural changes:

  1. Applies a non-zero source-drain voltage ``V_BIAS`` (V) on the
     :class:`DeviceConfiguration` via ``setSourceDrainVoltage`` BEFORE
     the SCF runs, so the converged density / potential / Mulliken
     populations carry the bias.
  2. Writes outputs to a bias-tagged directory and HDF5 path so an
     equilibrium run is never silently overwritten.
  3. Computes :class:`TransmissionSpectrum` T(E) and the integrated
     :class:`Current` I across the device at the bias point, and saves
     both alongside the static reference data. The transverse k-grid
     used here matches the (NK_X, NK_Y) sampling already used for the
     self-energy export so Berkeley can reuse the cached k-resolved
     :math:`\\Sigma_\\alpha(E, \\mathbf{k}_\\perp)` for transmission
     cross-checks.

CLI usage (positional, in order):

    atkpython qatk_PN_junction_bias.py [CONCENTRATION_CM3] [V_BIAS_VOLTS]

both default to 2e19 cm^-3 / 0.1 V. Either can also be passed by name:

    atkpython qatk_PN_junction_bias.py --conc=1e19 --bias=0.05
"""
import json
import os

import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)

# ---------------------------------------------------------------------------
# Per-run parameters: PN doping concentration (cm^-3) and source-drain
# voltage (V). The bias is applied with the QATK convention
#   V_drain - V_source = V_BIAS,
# i.e. positive V_BIAS raises the right (drain / N-type) electrode's
# electrostatic potential above the left (source / P-type) electrode,
# corresponding to *reverse* bias for a conventional N-on-the-right PN
# diode. Use V_BIAS<0 for forward bias.
# ---------------------------------------------------------------------------
import sys as _sys
CONCENTRATION_CM3 = 2.0e19
V_BIAS = 0.1

_positional = []
for _arg in _sys.argv[1:]:
    if _arg.startswith("--conc="):
        try:
            CONCENTRATION_CM3 = float(_arg.split("=", 1)[1])
        except ValueError:
            pass
        continue
    if _arg.startswith("--bias="):
        try:
            V_BIAS = float(_arg.split("=", 1)[1])
        except ValueError:
            pass
        continue
    try:
        _positional.append(float(_arg))
    except ValueError:
        continue
if len(_positional) >= 1:
    CONCENTRATION_CM3 = _positional[0]
if len(_positional) >= 2:
    V_BIAS = _positional[1]

_CONC_STR = "{:g}".format(CONCENTRATION_CM3).replace("+", "")
# Filename-safe bias tag, signed: V_BIAS=+0.1 -> "Vbias_p0p100V",
# V_BIAS=-0.1 -> "Vbias_n0p100V". Avoids dashes/dots that confuse shells.
_BIAS_SIGN = "p" if V_BIAS >= 0.0 else "n"
_BIAS_STR = "Vbias_{}{}V".format(
    _BIAS_SIGN, "{:.4f}".format(abs(V_BIAS)).replace(".", "p"))
_RUN_TAG = "_{}_{}".format(_CONC_STR, _BIAS_STR)
OUTPUT_DIR = os.path.join(
    _PROJECT_ROOT, "DFT_data", "TB_pn_junction" + _RUN_TAG)
HDF5_PATH = os.path.join(
    _SCRIPT_DIR, "Device_Silicon_alpha_100" + _RUN_TAG + ".hdf5")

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

# Apply source-drain voltage. QATK's convention is to *only* set this
# when the bias is non-zero -- setting V=0 explicitly works but logs
# differently across QATK versions. Try the canonical setter first and
# fall back to attaching the voltage on the calculator (older API).
def _read_back_source_drain_voltage_V(device_config):
    """Read back the applied source-drain voltage in our convention
    ``V_drain - V_source`` (volts). Returns ``None`` if no accessor
    works.

    QATK V-2023.12 sign conventions (verified empirically with
    ``probe_bias_construction.py``):

      * ``calc.electrodeVoltages()`` -> ``[V_L, V_R]``
            i.e. the electrostatic potentials applied to the left
            (source) and right (drain) electrodes. Therefore
            ``V_drain - V_source = V_R - V_L``.
      * ``device.bias()`` -> ``V_source - V_drain = V_L - V_R = -(V_R - V_L)``
            (QATK's `bias` is the *applied bias on the source*; we
            negate to convert to our V_drain-V_source convention.)

    Spellings (in order, most direct first):
      1. ``calc.electrodeVoltages()``  -> V_R - V_L
      2. ``calc.__electrode_voltages`` (private, defensive fallback)
      3. ``device.bias()``             -> -(value)
    """
    calc = None
    try:
        calc = device_config.calculator()
    except Exception:
        calc = None
    if calc is not None:
        getter = getattr(calc, "electrodeVoltages", None)
        if callable(getter):
            try:
                v_pair = getter()
                v_L = float(v_pair[0].inUnitsOf(Volt))
                v_R = float(v_pair[1].inUnitsOf(Volt))
                return v_R - v_L
            except Exception:
                pass
        priv = getattr(
            calc,
            "_DeviceSemiEmpiricalCalculator__electrode_voltages",
            None)
        if priv is not None:
            try:
                v_L = float(priv[0].inUnitsOf(Volt))
                v_R = float(priv[1].inUnitsOf(Volt))
                return v_R - v_L
            except Exception:
                pass
    getter = getattr(device_config, "bias", None)
    if callable(getter):
        try:
            v = getter()
            return -float(v.inUnitsOf(Volt))
        except Exception:
            pass
    return None


def _verify_bias_applied(device_config, voltage_V):
    """Verify by read-back that the device carries ``V_drain - V_source =
    voltage_V`` to within 1 uV. Prints diagnostics either way and
    returns ``True`` on success.

    NOTE: in QATK V-2023.12 the bias has *no* setter on the device or
    calculator -- it must be passed as the ``electrode_voltages``
    keyword to ``DeviceSemiEmpiricalCalculator(...)`` at construction
    time. This helper is therefore a verifier, not a setter.
    """
    v_back = _read_back_source_drain_voltage_V(device_config)
    if v_back is None:
        print("[bias] verify FAILED: no read-back accessor worked.")
        return False
    if abs(v_back - float(voltage_V)) <= 1.0e-6:
        print("[bias] verify OK: read-back %+.6f V matches requested "
              "%+.4f V (delta %.1e V)."
              % (v_back, float(voltage_V),
                 abs(v_back - float(voltage_V))))
        return True
    print("[bias] verify FAILED: read-back %+.6f V vs requested "
          "%+.4f V (delta %.3e V > 1 uV)."
          % (v_back, float(voltage_V),
             abs(v_back - float(voltage_V))))
    return False


# NOTE: bias application is deferred until after `setCalculator`, since
# several QATK API spellings only expose the voltage setter through
# the calculator. See the block after `setCalculator` below.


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

# In QATK V-2023.12 the source-drain voltage has NO setter on the
# DeviceConfiguration or the calculator -- it must be passed as the
# ``electrode_voltages`` kwarg at calculator construction time, in the
# convention V_source = electrode_voltages[0] (left lead),
# V_drain  = electrode_voltages[1] (right lead). We pin the source to
# 0 V and put the drain at V_BIAS so the read-back V_drain - V_source
# matches the requested V_BIAS exactly.
_electrode_voltages = [0.0 * Volt, float(V_BIAS) * Volt]

calculator = DeviceSemiEmpiricalCalculator(
    hamiltonian_parametrization=hamiltonian_parametrization,
    numerical_accuracy_parameters=numerical_accuracy_parameters,
    iteration_control_parameters=IterationControlParameters(),
    device_algorithm_parameters=device_algorithm_parameters,
    checkpoint_handler=NoCheckpointHandler,
    electrode_voltages=_electrode_voltages,
)

nlsave(HDF5_PATH, calculator)


# %% Set Calculator

device_silicon_alpha_100.setCalculator(calculator)

# Resume-from-HDF5 fast path: if the device + calculator were already
# converged in a previous run AND carry the requested V_BIAS, skip the
# slow device.update() (10+ min) and only re-do the cheap export blocks
# below. CRITICAL: we refuse to resume if the saved voltage cannot be
# read back and verified -- otherwise an old V=0 HDF5 would silently
# masquerade as a bias run (this exact bug ate ~30 min of wall time).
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
                _v_loaded_V = _read_back_source_drain_voltage_V(_candidate)
                _ok = (_v_loaded_V is not None and
                       abs(_v_loaded_V - float(V_BIAS)) <= 1.0e-6)
                if _ok:
                    device_silicon_alpha_100 = _candidate
                    _resumed_from_hdf5 = True
                    print(
                        "[resume] Reusing converged device from %s "
                        "(V_bias read-back %+.5f V matches requested "
                        "%+.5f V; skipping device.update())"
                        % (HDF5_PATH, _v_loaded_V, float(V_BIAS)))
                else:
                    if _v_loaded_V is None:
                        print(
                            "[resume] HDF5 device voltage cannot be "
                            "read back; refusing to resume and "
                            "rebuilding from scratch (saved file may "
                            "be from a buggy bias-application path).")
                    else:
                        print(
                            "[resume] HDF5 carries V_bias=%+.5f V but "
                            "this run requests %+.5f V; rebuilding "
                            "from scratch."
                            % (_v_loaded_V, float(V_BIAS)))
            else:
                print(
                    "[resume] HDF5 has no calculator attached; "
                    "running fresh SCF.")
    except Exception as _exc:
        print("[resume] Could not load %s: %s" % (HDF5_PATH, _exc))
    _sys.stdout.flush()

if not _resumed_from_hdf5:
    # The bias was already attached at calculator construction time
    # (electrode_voltages kwarg). Verify by read-back BEFORE the
    # 10+ minute device.update() so a misconfiguration aborts in
    # seconds rather than after a full SCF.
    if not _verify_bias_applied(device_silicon_alpha_100, V_BIAS):
        raise SystemExit(
            "[bias] requested V_BIAS = %+.4f V but the device read-back "
            "does not match (or no read-back accessor works in this "
            "QATK build). Refusing to run a possibly-equilibrium "
            "calculation. Inspect _read_back_source_drain_voltage_V "
            "and the calculator's electrode_voltages= kwarg."
            % float(V_BIAS))
    if abs(V_BIAS) >= 1.0e-12:
        print("[bias] V_BIAS = %+.4f V locked in via "
              "electrode_voltages=[0,V]*Volt." % float(V_BIAS))
    nlsave(HDF5_PATH, device_silicon_alpha_100)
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


def _get_electrode_fermi_levels_eV(device_configuration, voltage_V):
    """Return (mu_L_eV, mu_R_eV). At zero bias both equal the device Ef."""
    calc = device_configuration.calculator()
    getter = getattr(calc, "_electrodeFermiLevels", None)
    if getter is not None:
        try:
            ef_L, ef_R = getter()
            return (float(ef_L.inUnitsOf(eV)),
                    float(ef_R.inUnitsOf(eV)))
        except Exception:
            pass
    # Fallback to QATK's standard convention:
    #   V_drain - V_source = V_BIAS
    #   mu_L (source) = Ef + V_BIAS/2
    #   mu_R (drain)  = Ef - V_BIAS/2
    # (positive V_BIAS lowers electron mu at the drain, biasing current
    # to flow from drain to source for electrons, i.e. source-to-drain
    # for conventional current.)
    ef = _get_fermi_level_eV(device_configuration)
    return ef + 0.5 * float(voltage_V), ef - 0.5 * float(voltage_V)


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
    mu_L_eV, mu_R_eV = _get_electrode_fermi_levels_eV(
        device_silicon_alpha_100, V_BIAS)
    # Energy window for sigma sampling: pad both lead Fermi levels with
    # SIGMA_WINDOW_EV so the bias-window real-axis correction integrand
    # has support on the saved grid even at the largest reasonable
    # |V_BIAS|. At zero bias mu_L=mu_R=Ef and the window collapses to
    # the equilibrium [Ef - W, Ef + W].
    e_min = min(mu_L_eV, mu_R_eV) - SIGMA_WINDOW_EV
    e_max = max(mu_L_eV, mu_R_eV) + SIGMA_WINDOW_EV
    energy_values_absolute = np.linspace(e_min, e_max, NUM_SIGMA_POINTS) * eV
    energy_axis_eV = np.array(
        [float(val.inUnitsOf(eV)) for val in energy_values_absolute])

    print("Calculating lead self-energies (Gamma point)...")
    print(f"  V_bias        : {V_BIAS:+.5f} V")
    print(f"  Fermi level   : {fermi_level:.6f} eV (device chemical potential)")
    print(f"  mu_L / mu_R   : {mu_L_eV:+.6f} / {mu_R_eV:+.6f} eV "
          f"(split = {mu_L_eV - mu_R_eV:+.6f} eV)")
    print(f"  Energy window : [{e_min:.3f}, {e_max:.3f}] eV "
          f"(spans both leads + {SIGMA_WINDOW_EV} eV margin)")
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
    Hdev_k_list, Sdev_k_list = [], []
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
        # IMPORTANT: keep the FULL k-resolved device matrix. The
        # equilibrium driver / bias driver need this for the per-k
        # density evaluation (Sigma is k-resolved AND H_dev must match
        # the same k_perp). Earlier versions of this script discarded
        # H_dev_k after slicing, which left the bias dataset missing
        # H_device_kstack.npy and forced the bias driver to fall back
        # on a Gamma-only tile + Hartree reconstruction (3% accuracy
        # at the junction). Save the full matrix instead.
        Hdev_k_list.append(np.asarray(H_dev_k))
        Sdev_k_list.append(np.asarray(S_dev_k))
    HL_k_stack = np.array(HL_k_list)
    SL_k_stack = np.array(SL_k_list)
    HR_k_stack = np.array(HR_k_list)
    SR_k_stack = np.array(SR_k_list)
    Hdev_k_stack = np.array(Hdev_k_list)
    Sdev_k_stack = np.array(Sdev_k_list)

    # The k-resolved lead self-energy export is by far the most expensive
    # block (n_k * NUM_SIGMA_POINTS * 2 calculateSelfEnergy calls). The Berkeley
    # NEGF-Poisson SCF builds its OWN Sigma from the exported lead H/S blocks,
    # so this export is optional; set QATK_SKIP_KSIGMA=1 to skip it when only
    # H/S/phi/n/T/I ground truth is needed (fast re-export from a converged HDF5).
    _SKIP_KSIGMA = os.environ.get("QATK_SKIP_KSIGMA", "").strip() in (
        "1", "true", "True", "yes")
    if _SKIP_KSIGMA:
        print("Skipping k-resolved lead self-energy export "
              "(QATK_SKIP_KSIGMA set).")
        sigma_L_k_stack = None
        sigma_R_k_stack = None
    else:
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

    # DOS + transmission + current are the slow real-axis blocks. When only
    # the H/S/phi/n ground truth is needed (e.g. bootstrapping the Berkeley
    # NEGF-Poisson SCF, which computes its own transmission), set
    # QATK_SKIP_TRANSMISSION=1 to skip them for a fast export.
    _SKIP_TRANS = os.environ.get("QATK_SKIP_TRANSMISSION", "").strip() in (
        "1", "true", "True", "yes")
    if _SKIP_TRANS:
        print("Skipping DOS/transmission/current (QATK_SKIP_TRANSMISSION set).")
        dos_values = np.zeros(0)
        dos_energy_axis = np.zeros(0)
    else:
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

    # ----------------------------------------------------------------
    # Transmission spectrum T(E) and integrated current I(V_BIAS).
    # The transmission grid uses the same transverse k-grid as the
    # self-energy export, so Berkeley can build a matching transmission
    # from the cached k-resolved Sigma without extra sampling.
    # ----------------------------------------------------------------
    transmission_T_summed = None
    transmission_T_per_k = None
    transmission_energy_axis_eV = energy_axis_eV.copy()
    try:
        if _SKIP_TRANS:
            raise RuntimeError("QATK_SKIP_TRANSMISSION set")
        print("Calculating TransmissionSpectrum (k-summed, "
              f"NK_xy={N_KX}x{N_KY})...")
        transmission_obj = TransmissionSpectrum(
            configuration=device_silicon_alpha_100,
            energies=energy_values_absolute,
            kpoints=MonkhorstPackGrid(N_KX, N_KY, 1),
            self_energy_calculator=RecursionSelfEnergy(),
        )
        T_raw = np.asarray(transmission_obj.evaluate())
        # Reduce to (n_E,) by summing over any leading kpoint / spin axes.
        if T_raw.ndim == 1:
            transmission_T_summed = T_raw.astype(float)
        else:
            # Last axis is energy by QATK convention.
            transmission_T_summed = T_raw.sum(
                axis=tuple(range(T_raw.ndim - 1))).astype(float)
            if T_raw.ndim >= 2:
                transmission_T_per_k = T_raw.astype(float)
        print(f"  T(E) shape (raw) : {T_raw.shape}, "
              f"sum-over-kspin: {transmission_T_summed.shape}")
        _i_mid = int(NUM_SIGMA_POINTS // 2)
        print(f"  T(E_F)         : {transmission_T_summed[_i_mid]:.6e}")
    except Exception as exc:
        print(f"  TransmissionSpectrum skipped: {exc}")

    current_value_A = None
    # QATK's Current(...) constructor signature varies across versions; in
    # V-2023.12 the bare Current(device) raised
    # "NLFlag.__init__() takes 1 positional argument but 2 were given".
    # Try a few spellings, then fall back to integrating the transmission
    # we already evaluated over the bias window (Landauer), so we ALWAYS
    # get a QATK-consistent I(V) ground truth.
    print("Calculating Current (integrated over the bias window)...")
    for _make in (
        lambda: Current(device_silicon_alpha_100),
        lambda: Current(configuration=device_silicon_alpha_100),
        lambda: Current(device_silicon_alpha_100,
                        energies=energy_values_absolute,
                        kpoints=MonkhorstPackGrid(N_KX, N_KY, 1)),
    ):
        try:
            current_value_A = float(_make().evaluate().inUnitsOf(Ampere))
            print(f"  I(V={V_BIAS:+.4f} V) = {current_value_A:+.6e} A "
                  "(QATK Current object)")
            break
        except Exception as exc:
            print(f"  Current object attempt failed: {exc}")
    if current_value_A is None and transmission_T_summed is not None:
        try:
            # Landauer fallback: I = (e^2/h) INT T(E)[f(E,muL)-f(E,muR)] dE.
            # transmission_T_summed is spin-summed; use e^2/h (single-spin
            # quantum) to avoid double counting.
            import scipy.constants as _spc
            _kT = _spc.Boltzmann * 300.0 / _spc.elementary_charge   # eV
            _E = np.asarray(transmission_energy_axis_eV, dtype=float)
            _fL = 1.0 / (1.0 + np.exp(np.clip((_E - mu_L_eV) / _kT, -200, 200)))
            _fR = 1.0 / (1.0 + np.exp(np.clip((_E - mu_R_eV) / _kT, -200, 200)))
            _G = _spc.elementary_charge ** 2 / _spc.Planck           # A/(eV*T)
            _trap = getattr(np, "trapezoid", np.trapz)
            current_value_A = float(
                _G * _trap(np.asarray(transmission_T_summed) * (_fL - _fR), _E))
            print(f"  I(V={V_BIAS:+.4f} V) = {current_value_A:+.6e} A "
                  "(Landauer fallback from transmission_T_total)")
        except Exception as exc:
            print(f"  Current Landauer fallback skipped: {exc}")
    if current_value_A is None:
        print("  Current calculation skipped (no method succeeded).")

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
    if sigma_L_k_stack is not None and sigma_R_k_stack is not None:
        np.save(os.path.join(OUTPUT_DIR, "Sigma_L_kstack.npy"), sigma_L_k_stack)
        np.save(os.path.join(OUTPUT_DIR, "Sigma_R_kstack.npy"), sigma_R_k_stack)
    np.save(os.path.join(OUTPUT_DIR, "H_device_kstack.npy"), Hdev_k_stack)
    np.save(os.path.join(OUTPUT_DIR, "S_device_kstack.npy"), Sdev_k_stack)

    # ----------------------------------------------------------------
    # SELF-CONSISTENT (Hartree-inclusive) device H, saved under a
    # "_DM" name so the canonical bare-array symlink policy in
    # qatk_export_device_Hk.py (which overwrites H_device_kstack.npy
    # with the *bare* TB H) does NOT clobber it. Hdev_k_stack comes from
    # calculateHamiltonianAndOverlap on the CONVERGED, bias-applied
    # device, so it carries the SCF Hartree potential AND the applied
    # source-drain bias -- unlike H_bare_kstack. Berkeley uses this as
    # the true finite-bias effective H (no phi-injection needed).
    # Verified mechanism: on a converged device this call differs from
    # bare by ~19 eV (equilibrium ozaki dataset).
    # ----------------------------------------------------------------
    np.save(os.path.join(OUTPUT_DIR, "H_device_kstack_DM.npy"), Hdev_k_stack)
    np.save(os.path.join(OUTPUT_DIR, "S_device_kstack_DM.npy"), Sdev_k_stack)

    # GUARD: print the onsite-diagonal ramp of the SCF H at k=0. The bare
    # H has a FIXED ~-1.11 eV ramp (doping level shift) for every bias; a
    # genuinely bias-converged SCF H must show a ramp that CHANGES with
    # V_BIAS. If this value does not move across the sweep, the bias did
    # not enter the SCF and the runs must be re-converged (not just
    # re-exported).
    try:
        _d0 = np.real(np.diag(np.asarray(Hdev_k_stack[0])))
        _nl = int(HL_k_stack.shape[1]) // 2 if HL_k_stack.ndim >= 2 else 80
        _ramp = float(_d0[-_nl:].mean() - _d0[:_nl].mean())
        print(f"[scf-H guard] V_BIAS={V_BIAS:+.4f} V  onsite ramp "
              f"(last-first, k0) = {_ramp:+.4f} eV  "
              f"(bare is ~-1.11 eV fixed; this MUST vary with V_BIAS)")
    except Exception as _exc:
        print(f"[scf-H guard] ramp diagnostic skipped: {_exc}")

    # Converged k-resolved density matrix (spin-summed if 2-component),
    # so Berkeley can reference-subtract n_neq without re-solving.
    try:
        def _dm_to_numpy(dm):
            for _sp in (lambda x: np.asarray(x.inUnitsOf()),
                        lambda x: np.asarray(x.toArray()),
                        lambda x: np.asarray(x[:, :]),
                        lambda x: np.asarray(x)):
                try:
                    return _sp(dm)
                except Exception:
                    continue
            raise RuntimeError("no DM->numpy spelling worked")
        _P_list = []
        for _kpt in kpoints:
            _Pk = _dm_to_numpy(calculateDensityMatrix(
                device_silicon_alpha_100, kpoint=list(map(float, _kpt))))
            if _Pk.ndim == 3 and _Pk.shape[0] in (2, 4):
                _Pk = _Pk.sum(axis=0)          # spin-sum
            _P_list.append(_Pk)
        np.save(os.path.join(OUTPUT_DIR, "density_matrix_kstack.npy"),
                np.asarray(_P_list))
        print(f"[scf-DM] saved density_matrix_kstack.npy "
              f"shape={np.asarray(_P_list).shape}")
    except Exception as _exc:
        print(f"[scf-DM] density-matrix export skipped: {_exc}")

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

    # Bias-specific transport observables (only present for V_BIAS != 0
    # in a meaningful way, but always saved if available so that the
    # zero-bias run is self-consistent and Berkeley can do regression
    # tests against T(E_F) = 0 on the gapped reference structure).
    if transmission_T_summed is not None:
        np.save(os.path.join(OUTPUT_DIR, "transmission_E_eV.npy"),
                transmission_energy_axis_eV)
        np.save(os.path.join(OUTPUT_DIR, "transmission_T_total.npy"),
                transmission_T_summed)
        if transmission_T_per_k is not None:
            np.save(
                os.path.join(OUTPUT_DIR, "transmission_T_per_k.npy"),
                transmission_T_per_k)

    metadata = {
        "source_script": "qatk_scripts/qatk_PN_junction_bias.py",
        "quantumatk_version": "V-2023.12",
        "basis_set": "Bassani.Si_Basis",
        "contact_axis": "z",
        "fermi_level_eV": fermi_level,
        "fermi_level_left_eV": float(mu_L_eV),
        "fermi_level_right_eV": float(mu_R_eV),
        "source_drain_voltage_V": float(V_BIAS),
        "current_A": (None if current_value_A is None
                      else float(current_value_A)),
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
        "transport": {
            "energy_grid_npts": int(NUM_SIGMA_POINTS),
            "energy_window_eV": [float(e_min), float(e_max)],
            "has_transmission": bool(transmission_T_summed is not None),
            "has_current": bool(current_value_A is not None),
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
            "transmission_E_eV": "energy grid for T(E), shape (NE,)",
            "transmission_T_total": "k-summed transmission, shape (NE,)",
            "transmission_T_per_k": "k-resolved transmission "
                                     "(present only when QATK returned "
                                     "kpoint-resolved spectrum)",
        },
    }
    with open(os.path.join(OUTPUT_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("=" * 60)
    print(f"SUCCESS: exported TB data to {OUTPUT_DIR}")
    print(f"  doping             : {CONCENTRATION_CM3:.3e} cm^-3 "
          f"({DOPING_COMP_PER_ATOM:+.4e} e/atom)")
    _v_back_final = _read_back_source_drain_voltage_V(device_silicon_alpha_100)
    print(f"  V_bias             : {V_BIAS:+.5f} V "
          f"(read-back: {('%+.6f V' % _v_back_final) if _v_back_final is not None else 'N/A'})")
    print(f"  mu_L / mu_R        : {mu_L_eV:+.6f} / {mu_R_eV:+.6f} eV")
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
    if transmission_T_summed is not None:
        print(f"  T(E) shape         : {transmission_T_summed.shape}")
    if current_value_A is not None:
        print(f"  Current at V_bias  : {current_value_A:+.6e} A")
    print("=" * 60)
