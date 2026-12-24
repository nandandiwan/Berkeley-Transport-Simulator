"""Geometry for the Poisson problem: regions, dielectrics and gates.

A region is a function of coordinates ``x`` with shape (3, n) in angstrom returning a
boolean mask.  The classes below build common ones and combine with ``|``, ``&``, ``-``
and ``~``; any callable of the same form is accepted wherever a region is expected.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np


class Region:
    def __init__(self, contains):
        self._contains = contains

    def __call__(self, x):
        return np.asarray(self._contains(np.asarray(x, float)), bool)

    def __or__(self, other):
        return Region(lambda x: self(x) | other(x))

    def __and__(self, other):
        return Region(lambda x: self(x) & other(x))

    def __sub__(self, other):
        return Region(lambda x: self(x) & ~np.asarray(other(x), bool))

    def __invert__(self):
        return Region(lambda x: ~self(x))


def Box(lower, upper):
    """Axis-aligned box; use ``-inf``/``inf`` for an unbounded side."""
    lower, upper = np.asarray(lower, float)[:, None], np.asarray(upper, float)[:, None]
    return Region(lambda x: np.all((x[:3] >= lower-1e-9) & (x[:3] <= upper+1e-9), axis=0))


def Cylinder(center, radius, axis=2, span=(-np.inf, np.inf)):
    """Cylinder along ``axis`` through ``center`` (the two transverse coordinates)."""
    others = [a for a in range(3) if a != axis]
    center = np.asarray(center, float)

    def contains(x):
        distance = np.hypot(x[others[0]]-center[0], x[others[1]]-center[1])
        return (distance <= radius+1e-9) & (x[axis] >= span[0]-1e-9) & (x[axis] <= span[1]+1e-9)
    return Region(contains)


def Slab(axis, lower, upper):
    """All points with ``lower <= x[axis] <= upper``."""
    return Region(lambda x: (x[axis] >= lower-1e-9) & (x[axis] <= upper+1e-9))


@dataclass(frozen=True)
class Dielectric:
    """Relative ``permittivity`` inside ``region`` (vacuum elsewhere; later entries win)."""

    region: Callable
    permittivity: float


@dataclass(frozen=True)
class Gate:
    """Metal held at the gate voltage: every mesh node inside ``region`` is fixed.

    ``work_function`` (eV) shifts the gate potential by the difference to the
    ``lead_work_function`` of :class:`bts.Electrostatics`.
    """

    region: Callable
    work_function: float | None = None
    name: str = "gate"
