"""The quantum problem: a chain of cells along transport, for any Hamiltonian family.

A *row* is one basis function (an orbital, a k.p envelope component, a chain site);
a *site* is the group of rows that shares a position, a charge and a potential.
Units: eV and angstrom.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.constants import physical_constants



@dataclass(frozen=True)
class Channels:
    """Transverse channels (k-points): ``points`` (n, 3) and their ``weights``, normalized."""

    points: np.ndarray
    weights: np.ndarray

    def __post_init__(self):
        weights = np.asarray(self.weights, float).ravel()
        points = np.asarray(self.points, float).reshape(len(weights), -1)
        if not len(weights) or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("channel weights must be nonnegative with a positive sum")
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "weights", weights/weights.sum())


@dataclass(frozen=True)
class Structure:
    """Block-tridiagonal Hamiltonian ``onsite[k, i]``, ``coupling[k, i]`` (cell ``i`` to
    ``i+1``) for transverse channel ``k``, with the row-to-site map of one cell.

    The leads are the periodic continuation of the first and last cell.
    """

    onsite: np.ndarray = field(repr=False)
    coupling: np.ndarray = field(repr=False)
    rows_per_site: np.ndarray = field(repr=False)
    positions: np.ndarray | None = field(default=None, repr=False)
    cell_length: float | None = None
    channels: Channels | None = None
    neutral_population: np.ndarray | None = field(default=None, repr=False)
    neutral_mu: float | None = None
    degeneracy: int = 2

    def __post_init__(self):
        onsite, coupling = self.onsite, self.coupling
        if onsite.ndim == 3:
            onsite, coupling = onsite[None], coupling[None]
        if (onsite.ndim != 4 or onsite.shape[2] != onsite.shape[3] or onsite.shape[1] < 2
                or coupling.shape != (onsite.shape[0], onsite.shape[1]-1, *onsite.shape[2:])):
            raise ValueError("need onsite (channels, cells, n, n) and coupling (channels, cells-1, n, n)")
        rows = np.asarray(self.rows_per_site, int)
        if rows.ndim != 1 or np.any(rows < 1) or rows.sum() != onsite.shape[2]:
            raise ValueError("rows_per_site must list the rows of each site of one cell")
        set_ = lambda name, value: object.__setattr__(self, name, value)
        set_("onsite", onsite), set_("coupling", coupling), set_("rows_per_site", rows)
        channels = self.channels
        if channels is None:
            if onsite.shape[0] != 1:
                raise ValueError("several channels need their points and weights")
            channels = Channels(np.zeros((1, 3)), np.ones(1))
            set_("channels", channels)
        if len(channels.weights) != onsite.shape[0]:
            raise ValueError("one channel weight per Hamiltonian is required")
        if self.positions is not None:
            positions = np.asarray(self.positions, float)
            if positions.shape != (self.cells*len(rows), 3):
                raise ValueError("positions must have shape (cells * sites per cell, 3)")
            set_("positions", positions)
        if self.neutral_population is not None:
            neutral = np.asarray(self.neutral_population, float)
            if neutral.shape != rows.shape:
                raise ValueError("neutral_population needs one value per site of a cell")
            set_("neutral_population", neutral)

    # -- constructors -----------------------------------------------------------------
    @classmethod
    def from_blocks(cls, onsite, coupling, rows_per_site=None, **metadata):
        """Explicit blocks, ``(cells, n, n)`` or ``(channels, cells, n, n)``.

        ``rows_per_site`` defaults to one site per row.
        """
        onsite, coupling = np.asarray(onsite), np.asarray(coupling)
        if rows_per_site is None:
            rows_per_site = np.ones(onsite.shape[-1], int)
        return cls(onsite, coupling, rows_per_site, **metadata)

    @classmethod
    def from_cell(cls, onsite, coupling, cells, rows_per_site=None, **metadata):
        """A uniform wire: one cell ``onsite`` and its ``coupling`` to the next, repeated.

        This is also the entry for a discretized k.p model: ``onsite`` and ``coupling``
        are the node block and node-to-node block, ``rows_per_site`` the number of
        envelope components per node.
        """
        onsite, coupling = np.atleast_2d(onsite), np.atleast_2d(coupling)
        if onsite.ndim == 2:
            onsite, coupling = onsite[None], coupling[None]
        repeat = lambda a, count: np.broadcast_to(a[:, None], (len(a), count, *a.shape[1:]))
        return cls.from_blocks(repeat(onsite, int(cells)), repeat(coupling, int(cells)-1),
                               rows_per_site, **metadata)

    @classmethod
    def from_matrix(cls, matrix, block_size, rows_per_site=None, **metadata):
        """Split a dense block-tridiagonal matrix (for example a dynamical matrix) into
        cells of ``block_size`` rows."""
        matrix = np.asarray(matrix)
        cells = len(matrix)//int(block_size)
        if matrix.ndim != 2 or cells*block_size != len(matrix) or cells < 2:
            raise ValueError("matrix size must be a multiple (at least two) of block_size")
        blocks = matrix.reshape(cells, block_size, cells, block_size).swapaxes(1, 2)
        outside = matrix.copy()
        for i in range(cells):
            for j in range(max(i-1, 0), min(i+2, cells)):
                outside[i*block_size:(i+1)*block_size, j*block_size:(j+1)*block_size] = 0
        if np.abs(outside).max() > 1e-12*max(np.abs(matrix).max(), 1e-300):
            raise ValueError("matrix couples cells that are not neighbours; use a larger block_size")
        index = np.arange(cells)
        return cls.from_blocks(blocks[index, index], blocks[index[:-1], index[1:]], rows_per_site,
                               **metadata)

    @classmethod
    def chain(cls, length, hopping=-1., onsite=0., **metadata):
        """One-orbital nearest-neighbour chain."""
        return cls.from_cell([[float(onsite)]], [[hopping]], length, **metadata)

    # -- views ------------------------------------------------------------------------
    @property
    def cells(self):
        return self.onsite.shape[1]

    @property
    def block_size(self):
        return self.onsite.shape[2]

    @property
    def sites_per_cell(self):
        return len(self.rows_per_site)

    @property
    def n_sites(self):
        return self.cells*self.sites_per_cell

    def is_uniform(self, tolerance=1e-12):
        """True if every cell and every coupling equals the first."""
        return all(np.abs(blocks-blocks[:, :1]).max() <= tolerance
                   for blocks in (self.onsite, self.coupling))

    def cell(self, channel=0):
        """``(onsite, coupling)`` of the first cell."""
        return np.array(self.onsite[channel, 0]), np.array(self.coupling[channel, 0])

    def sites(self, cell_values, cells=None):
        """Per-site array for the whole device with ``cell_values`` (a number or one value
        per site of a cell) in the listed ``cells`` and zero elsewhere."""
        values = np.zeros((self.cells, self.sites_per_cell))
        values[slice(None) if cells is None else list(cells)] = cell_values
        return values.ravel()

    def bands(self, points=65, channel=0):
        """Bloch bands of the first cell: ``(k * cell_length in [0, pi], energies)``."""
        h, w = self.cell(channel)
        momenta = np.linspace(0, np.pi, points)
        return momenta, np.array([np.linalg.eigvalsh(h+w*np.exp(1j*k)+w.conj().T*np.exp(-1j*k))
                                  for k in momenta])

    def band_edges(self):
        """``(valence maximum, conduction minimum)`` from the neutral filling."""
        if self.neutral_population is None:
            raise ValueError("band edges need the neutral population")
        filled = int(round(self.neutral_population.sum()/self.degeneracy))
        bands = self.bands(33)[1]
        return float(bands[:, filled-1].max()), float(bands[:, filled].min())


@dataclass(frozen=True)
class Gaussian:
    """Site charge as a normalized Gaussian cloud ``exp(-r^2 / (2 width^2))``.

    ``widths`` (angstrom) is a number, one value per site of a cell, or one per site.
    """

    widths: np.ndarray | float

    @classmethod
    def from_hubbard(cls, hubbard_eV):
        """Width whose on-site Hartree energy is the Hubbard ``U`` (the convention of
        QuantumATK's semi-empirical models): ``width = sqrt(2/pi) / U`` in atomic units."""
        bohr = physical_constants["Bohr radius"][0]*1e10
        hartree = physical_constants["Hartree energy in eV"][0]
        return cls(np.sqrt(2/np.pi)*bohr*hartree/np.asarray(hubbard_eV, float))

    def site_widths(self, structure):
        widths = np.asarray(self.widths, float)
        if widths.ndim == 0 or widths.shape == (structure.sites_per_cell,):
            return np.broadcast_to(widths, (structure.cells, structure.sites_per_cell)).ravel().copy()
        if widths.shape != (structure.n_sites,):
            raise ValueError("widths must be a number, one per cell site, or one per site")
        return widths.copy()
