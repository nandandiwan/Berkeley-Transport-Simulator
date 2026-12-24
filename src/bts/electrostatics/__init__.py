"""Poisson equation: finite elements, charge clouds, regions, dielectrics and gates."""
from .regions import Box, Cylinder, Dielectric, Gate, Region, Slab

__all__ = ["Region", "Box", "Cylinder", "Slab", "Dielectric", "Gate", "FEMPoisson",
           "DirichletBoundary"]


def __getattr__(name):
    # dolfinx is imported only when a Poisson problem is built
    if name in ("FEMPoisson", "DirichletBoundary", "PoissonResult"):
        from . import poisson
        return getattr(poisson, name)
    raise AttributeError(name)
