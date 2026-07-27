"""Physical constants and the Fermi occupation.  The only reason this file exists
separately: importing `KT` from the legacy `negf/negf_functions.py` dragged in
`negf/gf/*`, two compiled `.so` extensions and `negf/utils/*` for one float."""
import numpy as np
import scipy.constants as spc

E_CHARGE = 1.602176634e-19          # C
QE = E_CHARGE                       # alias used by the Poisson source term
KB = spc.Boltzmann                  # J/K
T_KELVIN = 300.0
KT = KB * T_KELVIN / E_CHARGE       # eV  (0.025852...)

EPS0 = 8.8541878128e-12             # F/m
ANG = 1e-10                         # m
BOHR_A = 0.52917721092              # Angstrom
HARTREE_eV = 27.211386245988        # eV
G0_SIEMENS = 7.748091729e-5         # 2e^2/h, spin included


def fermi(E, mu, kT):
    """Fermi-Dirac occupation, clipped to avoid overflow in the tails."""
    return 1.0 / (1.0 + np.exp(np.clip((E - mu) / kT, -500, 500)))
