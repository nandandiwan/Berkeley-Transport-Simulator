"""Ballistic phonon transport on the shared Green-function kernel."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .._runtime import single_threaded_blas
from ..greens import lead_self_energies, transmission
from .thermal import heat_current, thermal_conductance


class PhononDevice:
    """``structure`` holds the mass-scaled dynamical matrix in meV^2 as cells along
    transport (:class:`bts.Structure`); the leads continue its end cells."""

    def __init__(self, structure, *, workers=1):
        self.structure, self.workers = structure, int(workers)

    @single_threaded_blas
    def transmission(self, energies, *, broadening=1e-8):
        """Transmission at phonon energies hbar omega (meV); ``z = (E + i broadening)^2``."""
        energies = np.asarray(energies, float)
        z = (energies+1j*float(broadening))**2
        structure = self.structure
        chunk = int(np.clip(4e6//structure.block_size**2, 1, 48))
        pieces = [slice(a, min(a+chunk, len(z))) for a in range(0, len(z), chunk)]
        total = np.zeros(len(z))
        for onsite, coupling, weight in zip(structure.onsite, structure.coupling, structure.channels.weights):
            onsite, coupling = np.asarray(onsite, complex), np.asarray(coupling, complex)

            def part(sl):
                left, right = lead_self_energies(z[sl], onsite[0], onsite[-1], coupling[0], coupling[-1])
                return transmission(z[sl], onsite, coupling, left, right)
            if self.workers > 1:
                with ThreadPoolExecutor(self.workers) as pool:
                    parts = list(pool.map(part, pieces))
            else:
                parts = [part(p) for p in pieces]
            total += weight*np.concatenate(parts)
        return total

    def heat_current(self, energies, hot, cold, **options):
        """Heat current in pW between reservoirs at ``hot`` and ``cold`` kelvin."""
        return heat_current(energies, self.transmission(energies, **options), hot, cold)

    def thermal_conductance(self, energies, temperature, **options):
        """Thermal conductance in pW/K."""
        return thermal_conductance(energies, self.transmission(energies, **options), temperature)
