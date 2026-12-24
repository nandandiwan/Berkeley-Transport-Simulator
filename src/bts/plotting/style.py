"""Shared figure helpers: standard matplotlib look, one sequential and one diverging map."""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SERIES = tuple(f"C{i}" for i in range(10))          # the matplotlib default cycle
INK, MUTED, SURFACE, GRID = "black", "black", "white", "0.8"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "bts_sequential", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list(
    "bts_diverging", ["#104281", "#3987e5", "#9ec5f4", "#f0efec", "#f3b08f", "#eb6834", "#a8401a"])


def axes(ax=None, *, figsize=(6.4, 4.2)):
    """A plain matplotlib axes (no grid); a new figure unless ``ax`` is given."""
    if ax is None:
        _, ax = plt.subplots(figsize=figsize, layout="constrained")
    return ax


def legend(ax):
    handles, labels = ax.get_legend_handles_labels()
    if len(labels) >= 2:
        ax.legend()


def save(ax, path):
    """Write the figure of ``ax`` to ``path`` (folders are created) and return the path."""
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(path, dpi=160, facecolor=ax.figure.get_facecolor())
    return path
