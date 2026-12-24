"""Ballistic phonon transport through a chain with one heavy atom.

  python -m examples.phonon_chain

The dynamical matrix goes through the same Green-function kernel as the electrons,
with the squared frequency in place of the energy.  Figure in outputs/examples/phonon_chain.
"""
from pathlib import Path

import numpy as np

import bts
from bts import phonons
from bts.plotting.style import SERIES, axes, legend, save

OUT = Path("outputs/examples/phonon_chain")


def chain(cells=40, spring=4., mass=28.0855, defect=None):
    """``spring`` in eV/angstrom^2, masses in amu; bulk on-site value at the ends."""
    force = (np.diag(np.full(cells, 2*spring))+np.diag(np.full(cells-1, -spring), 1)
             + np.diag(np.full(cells-1, -spring), -1))
    masses = np.full(cells, mass)
    if defect:
        masses[cells//2] = defect
    matrix = phonons.to_meV2(phonons.dynamical_matrix(force, masses, asr=False, dof=1))
    return bts.Structure.from_matrix(matrix, block_size=1), phonons.frequencies(4*phonons.to_meV2(spring/mass))


def main():
    ax = axes()
    for number, (label, defect) in enumerate((("uniform", None), ("one atom three times heavier", 3*28.0855))):
        structure, edge = chain(defect=defect)
        energies = np.linspace(.002, 1.05, 300)*edge
        device = bts.PhononDevice(structure, workers=2)
        ax.plot(energies, device.transmission(energies, broadening=1e-6), color=SERIES[number],
                linewidth=2, label=label)
        conductance = device.thermal_conductance(energies, 300., broadening=1e-6)
        print(f"{label}: thermal conductance at 300 K = {conductance:.3f} pW/K "
              f"(quantum at 300 K: {phonons.quantum_conductance(300.):.1f} pW/K)")
    ax.set_xlabel("phonon energy (meV)")
    ax.set_ylabel("transmission")
    legend(ax)
    print(f"figure: {save(ax, OUT/'transmission.png')}")


if __name__ == "__main__":
    main()
