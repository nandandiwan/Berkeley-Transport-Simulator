"""One-dimensional views along an axis: site quantities, band diagram."""
import numpy as np

from .style import INK, MUTED, SERIES, axes, legend

AXES = {"x": 0, "y": 1, "z": 2}


def profile(device, values, axis="z", *, bins=None):
    """Average of a per-site quantity in slices along ``axis``: ``(coordinate, mean)``.

    Along the transport axis the slices are the cells; otherwise ``bins`` equal slices
    (default 24).
    """
    structure = device.structure
    values = np.asarray(values, float).ravel()
    index = AXES[axis] if isinstance(axis, str) else int(axis)
    coordinate = structure.positions[:, index]
    if index == 2 and bins is None:
        shape = (structure.cells, structure.sites_per_cell)
        return coordinate.reshape(shape).mean(1), values.reshape(shape).mean(1)
    edges = np.linspace(coordinate.min(), coordinate.max(), (bins or 24)+1)
    which = np.clip(np.digitize(coordinate, edges)-1, 0, len(edges)-2)
    counts = np.bincount(which, minlength=len(edges)-1)
    keep = counts > 0
    return (.5*(edges[1:]+edges[:-1]))[keep], (np.bincount(which, values, len(edges)-1)[keep]/counts[keep])


def line(device, values, axis="z", *, label=None, ylabel=None, ax=None, bins=None, color=None):
    """Plot the slice average of a per-site quantity along ``axis``; call again with the
    same ``ax`` to compare several quantities of the same unit."""
    ax = axes(ax)
    x, y = profile(device, values, axis, bins=bins)
    color = color or SERIES[len(ax.lines) % len(SERIES)]
    ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=3.5, label=label)
    ax.set_xlabel(f"{axis} (Å)" if isinstance(axis, str) else "position (Å)")
    if ylabel:
        ax.set_ylabel(ylabel)
    legend(ax)
    return ax


def potential(device, result, axis="z", ax=None):
    """Electrostatic potential (V) averaged in slices along ``axis``."""
    return line(device, result.potential, axis, ylabel="potential (V)", ax=ax)


def carriers(device, result, axis="z", ax=None):
    """Electrons per site relative to the neutral structure, and the doping, along ``axis``."""
    structure = device.structure
    excess = result.population-np.tile(structure.neutral_population, structure.cells)
    ax = line(device, excess, axis, label="electrons − neutral", ylabel="electrons per site", ax=ax)
    return line(device, device.doping, axis, label="doping", ax=ax)


def band_diagram(device, result, ax=None):
    """Band edges along transport: the lead band edges shifted by the cell-averaged
    potential energy, with the two chemical potentials."""
    ax = axes(ax)
    valence, conduction = device.structure.band_edges()
    z, phi = profile(device, result.potential, "z")
    ax.plot(z, conduction-phi, color=SERIES[0], linewidth=2, label="conduction edge")
    ax.plot(z, valence-phi, color=SERIES[1], linewidth=2, label="valence edge")
    for mu, name, where in ((result.mu_left, "μ left", z[0]), (result.mu_right, "μ right", z[-1])):
        ax.axhline(mu, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate(name, (where, mu), textcoords="offset points", xytext=(0, -11), fontsize=8,
                    color=INK, ha="left" if where == z[0] else "right")
    ax.set_xlabel("z (Å)")
    ax.set_ylabel("energy (eV)")
    legend(ax)
    return ax
