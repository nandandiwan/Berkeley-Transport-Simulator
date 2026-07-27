"""Non-equilibrium Green's function (NEGF) utilities."""

from __future__ import annotations

__all__ = [
    "surface_greens_function_nn",
    "sancho_rubio_iterative_greens_function",
]


def __getattr__(name: str):
    if name == "surface_greens_function_nn":
        from .self_energy.greens_functions import surface_greens_function_nn
        return surface_greens_function_nn
    if name == "sancho_rubio_iterative_greens_function":
        from .self_energy.greens_functions import (
            sancho_rubio_iterative_greens_function,
        )
        return sancho_rubio_iterative_greens_function
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
