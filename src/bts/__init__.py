"""Berkeley Transport Simulator: atomistic NEGF with mode space and electron-phonon scattering.

    structure = bts.Structure.from_cell(...)            # the Hamiltonian
    device = bts.Device(structure, doping=..., electrostatics=bts.Electrostatics(...))
    result = device.solve(bias=0.1, solver=bts.Solver(basis="mode_space"))
"""
from . import electrons, electrostatics, greens, io, modespace, phonons
from .device import Device, Electrostatics, Result
from .electrons import ConvergenceOptions, Lead, MixingOptions, NonlinearPredictor, SCFOptions
from .electrostatics import Box, Cylinder, Dielectric, Gate, Region, Slab
from .phonons import PhononDevice
from .solver import DeformationPotential, LeadOptions, ModeSpace, Solver, SurfaceRoughness
from .structure import Channels, Gaussian, Structure

__all__ = ["Structure", "Channels", "Gaussian", "Device", "Electrostatics", "Result", "Lead",
           "Solver", "ModeSpace", "DeformationPotential", "SurfaceRoughness", "LeadOptions", "SCFOptions",
           "MixingOptions", "ConvergenceOptions", "NonlinearPredictor", "Region", "Box", "Cylinder", "Slab", "Dielectric",
           "Gate", "PhononDevice", "electrons", "electrostatics", "greens", "io", "modespace",
           "phonons", "plotting"]


def __getattr__(name):
    if name == "plotting":                 # matplotlib is imported only when plotting is used
        import importlib
        return importlib.import_module(".plotting", __name__)
    raise AttributeError(name)
