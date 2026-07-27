"""Reader for a QuantumATK tight-binding export directory.

One function, one dict.  The geometry / S / bare H / scalar Ef in here are genuine
INPUTS to the from-scratch loop; `n_ref`, `phi_qatk_at` and `phi_grid` are loaded
alongside them but are yardsticks only -- nothing in `core/` ever sees them, and
`systems/ch_gnr.py` uses `phi_grid` only for its SHAPE and spacing (the Poisson box).
"""
import json
from pathlib import Path

import numpy as np


def load_device(data_dir):
    """Load one exported device.  Keys:

    meta, Ef, block, zj, comp        scalars / metadata
    H, S, opa, off, Z, coords        the operator and the geometry (inputs)
    n_ref, phi_qatk_at, phi_grid     QATK's converged answer (comparison only)
    dsp, dir                         grid spacing (A) and the source directory
    """
    D = Path(data_dir)
    meta = json.loads((D / "metadata.json").read_text())
    dev = dict(
        meta=meta,
        Ef=float(meta["fermi_level_eV"]),
        block=int(meta["n_lead_orbitals"]),
        zj=float(meta["junction_z_angstrom"]),
        comp=meta["doping_compensation_per_atom"],
        H=np.load(D / "H_device.npy").astype(np.complex128),
        S=np.load(D / "S_device.npy").astype(np.complex128),
        opa=np.load(D / "orbs_per_atom.npy").astype(int),
        Z=np.load(D / "atomic_numbers.npy"),
        coords=np.load(D / "central_coords_angstrom.npy"),
        n_ref=np.load(D / "mulliken_qatk_per_atom.npy").astype(float),
        phi_qatk_at=np.load(D / "phi_qatk_atom_V.npy").astype(float),
        phi_grid=np.load(D / "phi_qatk_grid_V.npy"),
        dsp=np.load(D / "grid_spacing_A.npy"),
        dir=D,
    )
    dev["off"] = np.concatenate([[0], np.cumsum(dev["opa"])])
    return dev
