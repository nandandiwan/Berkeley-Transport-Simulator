"""The Poisson geometry: dielectrics, gates, mesh lines and sites in a planar cut."""
import numpy as np

from .lines import AXES
from .style import GRID, INK, MUTED, SEQUENTIAL, SERIES, axes


def geometry(device, normal="z", position=None, ax=None, mesh=True):
    """Relative permittivity (shading), gate nodes and sites in the plane perpendicular to
    ``normal`` at ``position`` (default: the middle of the structure)."""
    structure, statics = device.structure, device.electrostatics
    nodes, spacing, nz = statics.grid(structure)
    counts = np.array([nodes[0], nodes[1], structure.cells*nz+1])
    index = AXES[normal]
    positions = structure.positions
    where = float(positions[:, index].mean() if position is None else position)
    first, second = [a for a in range(3) if a != index]
    horizontal, vertical = (second, first) if second == 2 else (first, second)
    h = np.arange(counts[horizontal])*spacing[horizontal]
    v = np.arange(counts[vertical])*spacing[vertical]
    H, V = np.meshgrid(h, v)
    x = np.zeros((3, H.size))
    x[horizontal], x[vertical], x[index] = H.ravel(), V.ravel(), where
    permittivity = statics.permittivity()
    eps = np.ones(H.size) if not callable(permittivity) else permittivity(x)
    ax = axes(ax, figsize=(7.2, 3.6) if horizontal == 2 else (4.8, 4.4))
    ax.grid(False)
    if eps.max() > 1:
        shown = ax.pcolormesh(H, V, eps.reshape(H.shape), cmap=SEQUENTIAL, shading="nearest", alpha=.55,
                              vmin=1, vmax=eps.max())
        bar = ax.figure.colorbar(shown, ax=ax, shrink=.85, pad=.02)
        bar.set_label("relative permittivity", color=MUTED)
        bar.ax.tick_params(colors=MUTED, labelsize=8)
    if mesh and max(len(h), len(v)) <= 160:
        ax.vlines(h, v[0], v[-1], color=GRID, linewidth=.3)
        ax.hlines(v, h[0], h[-1], color=GRID, linewidth=.3)
    for number, gate in enumerate(statics.gates):
        inside = np.asarray(gate.region(x), bool)
        ax.scatter(x[horizontal][inside], x[vertical][inside], s=7, marker="s", linewidths=0,
                   color=SERIES[(number+1) % len(SERIES)], label=f"gate: {gate.name}")
    near = np.abs(positions[:, index]-where) <= max(spacing[index], 1.)
    ax.scatter(positions[near, horizontal], positions[near, vertical], s=9, color=INK, linewidths=0,
               label="sites")
    ax.set_aspect("equal")
    ax.set_xlabel(f"{'xyz'[horizontal]} (Å)")
    ax.set_ylabel(f"{'xyz'[vertical]} (Å)")
    ax.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK)
    return ax
