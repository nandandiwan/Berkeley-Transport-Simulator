"""Piecewise material-property assignment helpers for device meshes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BoxRegion:
    """Axis-aligned material region in mesh coordinates."""

    name: str
    bounds: tuple[tuple[float, float], ...]
    value: float

    def contains(self, points, *, atol=0.0):
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2:
            raise ValueError("points must have shape (N, dim)")
        if pts.shape[1] < len(self.bounds):
            raise ValueError(
                f"points have dim={pts.shape[1]} but region {self.name!r} "
                f"needs dim={len(self.bounds)}")

        mask = np.ones(pts.shape[0], dtype=bool)
        for axis, (lo, hi) in enumerate(self.bounds):
            if lo > hi:
                raise ValueError(
                    f"region {self.name!r} has invalid bounds ({lo}, {hi})")
            mask &= (pts[:, axis] >= lo - atol) & (pts[:, axis] <= hi + atol)
        return mask


def assign_piecewise_constant(points, default_value, regions, *, atol=0.0):
    """Assign piecewise constant values at points.

    Later regions override earlier regions, which makes it easy to define a
    broad background and then overlay channel/oxide/gate boxes.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2:
        raise ValueError("points must have shape (N, dim)")

    values = np.full(pts.shape[0], float(default_value), dtype=np.float64)
    labels = np.full(pts.shape[0], "default", dtype=object)
    for region in regions:
        mask = region.contains(pts, atol=atol)
        values[mask] = float(region.value)
        labels[mask] = region.name
    return values, labels


def permittivity_from_regions(cell_points, default_eps_r, regions, *, atol=0.0):
    """Return a DG0-ready relative-permittivity array from material regions."""
    eps_r, _ = assign_piecewise_constant(
        cell_points, default_eps_r, regions, atol=atol)
    return eps_r
