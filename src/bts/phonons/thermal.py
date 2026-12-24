"""Bose statistics and Landauer heat transport.  Energies in meV, temperatures in kelvin."""
import numpy as np
from scipy.constants import Boltzmann, elementary_charge, h
from scipy.integrate import trapezoid

KB = Boltzmann/elementary_charge*1e3                      # meV / K
PW_PER_MEV2 = (elementary_charge*1e-3)**2/h*1e12          # (1 / 2 pi hbar) meV^2 in pW
QUANTUM = np.pi**2*Boltzmann**2/(3*h)*1e12                # pW / K^2 per branch


def bose(energies, temperature):
    energies = np.asarray(energies, float)
    out = np.zeros_like(energies)
    if temperature <= 0:
        return out
    x = energies/(KB*float(temperature))
    occupied = x > 1e-12
    out[occupied] = 1/np.expm1(x[occupied])
    return out


def heat_current(energies, transmission, hot, cold):
    """Ballistic heat current in pW: (1/h) int E T(E) [n(hot) - n(cold)] dE."""
    energies = np.asarray(energies, float)
    difference = bose(energies, hot)-bose(energies, cold)
    return PW_PER_MEV2*trapezoid(energies*np.asarray(transmission, float)*difference, energies)


def thermal_conductance(energies, transmission, temperature):
    """Linear-response thermal conductance in pW/K."""
    energies = np.asarray(energies, float)
    x = energies/(KB*float(temperature))
    derivative = np.zeros_like(energies)
    occupied = x > 1e-10
    with np.errstate(over="ignore"):
        ex = np.exp(x[occupied])
        derivative[occupied] = np.where(np.isfinite(ex), (x[occupied]/float(temperature))*ex/(ex-1)**2, 0.)
    return PW_PER_MEV2*trapezoid(energies*np.asarray(transmission, float)*derivative, energies)


def quantum_conductance(temperature, branches=1):
    """Universal thermal conductance quantum pi^2 kB^2 T / 3h times ``branches``, in pW/K."""
    return float(branches)*QUANTUM*float(temperature)
