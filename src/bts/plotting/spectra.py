"""Energy-resolved and sweep views: transmission, bands, current-voltage."""
import numpy as np

from .style import MUTED, SERIES, axes, legend


def transmission(result, ax=None, label=None):
    """Ballistic transmission against energy, with the two chemical potentials marked."""
    ax = axes(ax)
    ax.plot(result.energies, result.transmission, color=SERIES[len(ax.lines) % len(SERIES)],
            linewidth=2, label=label)
    for mu in (result.mu_left, result.mu_right):
        ax.axvline(mu, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_xlabel("energy (eV)")
    ax.set_ylabel("transmission")
    legend(ax)
    return ax


def bands(device, ax=None, window=None):
    """Bands of the lead cell; ``window = (low, high)`` restricts the energy range."""
    ax = axes(ax, figsize=(4.4, 4.2))
    momenta, energies = device.bands(129)
    ax.plot(momenta/np.pi, energies, color=SERIES[0], linewidth=1)
    if window:
        ax.set_ylim(*window)
    ax.set_xlabel("k (π / cell length)")
    ax.set_ylabel("energy (eV)")
    return ax


def current_voltage(results, ax=None, label=None, against="bias", log=False):
    """Current against the bias (or ``against="gate"`` voltage) of a list of results."""
    ax = axes(ax)
    x = [getattr(r, against) for r in results]
    ax.plot(x, [abs(r.current) if log else r.current for r in results],
            color=SERIES[len(ax.lines) % len(SERIES)], linewidth=2, marker="o", markersize=5, label=label)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel(f"{against} (V)")
    ax.set_ylabel("current (A)")
    legend(ax)
    return ax
