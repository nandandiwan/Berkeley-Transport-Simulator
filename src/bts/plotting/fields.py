"""Three-dimensional fields on the Poisson mesh, shown as planar cuts, and site maps."""
import numpy as np

from .lines import AXES
from .style import DIVERGING, INK, MUTED, SEQUENTIAL, axes


def _grid(device, field):
    """``(values on the regular node grid, spacing)`` of ``"potential"`` or ``"charge"``."""
    solved = getattr(device, "last_poisson", None)
    if solved is None:
        raise ValueError("solve the device with electrostatics before plotting a field")
    values = {"potential": solved.phi_grid, "charge": solved.rho}[field]
    return np.asarray(values), device.poisson_backend.dsp


def cut(device, field="potential", normal="y", position=None, ax=None):
    """Planar cut of the potential phi(x, y, z) in volts, or of the smeared net electron
    density n(x, y, z) in 1/Å^3, perpendicular to ``normal`` at ``position`` (default: the
    middle of the structure).  Sites within one spacing of the plane are marked."""
    values, spacing = _grid(device, field)
    index = AXES[normal]
    positions = device.structure.positions
    where = float(positions[:, index].mean() if position is None else position)
    plane = int(np.clip(round(where/spacing[index]), 0, values.shape[index]-1))
    image = np.take(values, plane, axis=index)
    first, second = [a for a in range(3) if a != index]
    if second == 2:                      # transport axis horizontal
        image, horizontal, vertical = image, second, first
    else:
        image, horizontal, vertical = image.T, first, second
    extent = [0, (values.shape[horizontal]-1)*spacing[horizontal], 0, (values.shape[vertical]-1)*spacing[vertical]]
    ax = axes(ax, figsize=(7.2, 3.6) if horizontal == 2 else (4.8, 4.2))
    ax.grid(False)
    signed = field == "charge" or (image.min() < 0 < image.max())
    limit = float(np.abs(image).max()) or 1.
    options = dict(cmap=DIVERGING, vmin=-limit, vmax=limit) if signed else dict(cmap=SEQUENTIAL)
    shown = ax.imshow(image, origin="lower", extent=extent, aspect="equal", interpolation="bilinear", **options)
    near = np.abs(positions[:, index]-plane*spacing[index]) <= spacing[index]
    ax.scatter(positions[near, horizontal], positions[near, vertical], s=5, facecolors="none",
               edgecolors=INK, linewidths=.5)
    names = "xyz"
    ax.set_xlabel(f"{names[horizontal]} (Å)")
    ax.set_ylabel(f"{names[vertical]} (Å)")
    bar = ax.figure.colorbar(shown, ax=ax, shrink=.85, pad=.02)
    bar.set_label("potential (V)" if field == "potential" else "net electron density (Å⁻³)", color=MUTED)
    bar.ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_title(f"{field} at {names[index]} = {plane*spacing[index]:.1f} Å", fontsize=10)
    return ax


def sites(device, values, normal="y", ax=None, label=None):
    """Per-site quantity projected along ``normal`` (averaged over sites that coincide in
    the projection), coloured by value."""
    index = AXES[normal]
    first, second = [a for a in range(3) if a != index]
    horizontal, vertical = (second, first) if second == 2 else (first, second)
    positions = device.structure.positions
    values = np.asarray(values, float).ravel()
    ax = axes(ax, figsize=(7.2, 3.2) if horizontal == 2 else (4.8, 4.2))
    signed = values.min() < 0 < values.max()
    limit = float(np.abs(values).max()) or 1.
    options = dict(cmap=DIVERGING, vmin=-limit, vmax=limit) if signed else dict(cmap=SEQUENTIAL)
    shown = ax.scatter(positions[:, horizontal], positions[:, vertical], c=values, s=14, linewidths=0, **options)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{'xyz'[horizontal]} (Å)")
    ax.set_ylabel(f"{'xyz'[vertical]} (Å)")
    bar = ax.figure.colorbar(shown, ax=ax, shrink=.85, pad=.02)
    if label:
        bar.set_label(label, color=MUTED)
    bar.ax.tick_params(colors=MUTED, labelsize=8)
    return ax
