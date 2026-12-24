"""A small two-band wire shared by the examples: one site of two orbitals per cell."""
import numpy as np

import bts

SCF = bts.SCFOptions(mixing=bts.MixingOptions(fraction=.1),
                     convergence=bts.ConvergenceOptions(potential_tolerance=1e-5, poisson_tolerance=1e-5,
                                                        max_iterations=100))


def two_band_wire(cells=12):
    """Bands at 0 and 2 eV (width 0.8 eV each); the lower one is filled when neutral."""
    positions = np.c_[np.full(cells, 2.), np.full(cells, 2.), np.arange(cells)+.5]      # angstrom
    return bts.Structure.from_cell(np.diag([0., 2.]), -.2*np.eye(2), cells, rows_per_site=[2],
                                   positions=positions, cell_length=1., neutral_population=[2.])


def n_i_n(wire, donors=.05, doped_cells=4):
    """Donors (electrons per site) in the first and last ``doped_cells`` cells."""
    return (wire.sites(donors, range(doped_cells))
            + wire.sites(donors, range(wire.cells-doped_cells, wire.cells)))
