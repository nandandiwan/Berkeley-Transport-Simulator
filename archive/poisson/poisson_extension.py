"""Extension-region Poisson helpers (flat bulk φ in electrode extensions)."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def extension_dirichlet_bcs(
    translator,
    contact_axis: int,
    *,
    width_atoms: int,
    bc_left_V0: float,
    bc_right_V0: float | None,
) -> tuple[tuple, ...]:
    """Interior Dirichlet planes that flatten φ in contact extensions.

    Matches ``PHI_EXTENSION_BC`` in ``silicon_pn_equilibrium.py``: clamp
    ``phi = bc_left`` for ``z <= z_clamp_L`` and ``phi = bc_right`` for
    ``z >= z_clamp_R``, where the clamp planes sit between atoms
    ``width-1`` and ``width`` from each face.

    Empirically (Case B frozen n test) this removes the spurious ~1 mV/Å
    slope in extensions and cuts |φ − φ_QATK| there from ~16 mV to ~2–4 mV.
    """
    w = max(1, int(width_atoms))
    if w >= translator.n_atoms // 2:
        raise ValueError(f"extension width {w} too large for {translator.n_atoms} atoms")
    zs = np.sort(translator.coords[:, int(contact_axis)])
    z_clamp_L = 0.5 * (float(zs[w - 1]) + float(zs[w]))
    z_clamp_R = 0.5 * (float(zs[-w]) + float(zs[-w - 1]))
    ax = int(contact_axis)
    bcs = (
        (lambda x, _ax=ax, _zL=z_clamp_L: x[_ax] <= _zL, float(bc_left_V0)),
    )
    if bc_right_V0 is not None:
        bcs = bcs + (
            (lambda x, _ax=ax, _zR=z_clamp_R: x[_ax] >= _zR,
             float(bc_right_V0)),
        )
    return bcs


def clamp_z_planes(translator, contact_axis: int, width_atoms: int) -> tuple[float, float]:
    """Return ``(z_clamp_L, z_clamp_R)`` in mesh coordinates."""
    w = max(1, int(width_atoms))
    zs = np.sort(translator.coords[:, int(contact_axis)])
    zL = 0.5 * (float(zs[w - 1]) + float(zs[w]))
    zR = 0.5 * (float(zs[-w]) + float(zs[-w - 1]))
    return zL, zR
