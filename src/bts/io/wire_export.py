"""Reader for the block-Hamiltonian folders written by the QuantumATK export scripts."""
import json
from pathlib import Path

import numpy as np

from ..structure import Channels, Structure


def load_wire_export(path):
    """Neutral block Hamiltonian, site map, positions and neutral charges of a device.

    Returns ``(structure, extras)``; ``extras`` holds the per-site ``atomic_numbers`` and
    ``doping`` of the export and its ``metadata``.
    """
    path = Path(path)
    load = lambda name, **options: np.load(path/f"{name}.npy", **options)
    metadata = json.loads((path/"metadata.json").read_text())
    onsite = load("H_neutral_blocks_diag", mmap_mode="r")
    coupling = load("H_neutral_blocks_offdiag", mmap_mode="r")
    cells = onsite.shape[1]
    rows = load("orbs_per_atom")
    count = len(rows)//cells
    if len(rows) != count*cells or np.any(rows.reshape(cells, count) != rows[:count]):
        raise ValueError("the export does not consist of identical cells")
    if not np.array_equal(load("layer_index"), np.repeat(np.arange(cells), count)):
        raise ValueError("sites are not ordered cell by cell")
    structure = Structure(
        onsite, coupling, rows[:count], positions=load("central_coords_angstrom"),
        cell_length=float(metadata["equivalent_electrode_lengths_angstrom"][0]),
        channels=Channels(load("kpoints_xy"), load("kweights_xy")),
        neutral_population=load("mulliken_neutral_bulk_per_atom"),
        neutral_mu=float(metadata["fermi_level_neutral_bulk_eV"]), degeneracy=2)
    extras = dict(atomic_numbers=load("atomic_numbers"), doping=load("doping_per_atom_e"),
                  metadata=metadata)
    return structure, extras
