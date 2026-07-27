"""QATK-compatible lead self-energy via the López–Sancho–Rubio recursion.

QuantumATK's ``RecursionSelfEnergy`` is the same iterative decimation scheme
(López, López & Rubio, J. Phys. F 15, 851 (1985)) that Berkeley already
implements as ``SanchoRubioLead`` / ``surface_greens_function_sancho_rubio``.

This module exposes QATK-default tolerances and a drop-in lead class so
production drivers can say "recursion" instead of "sancho" and match ATK's
``tolerance=1e-13``, ``maximum_iteration=400`` settings.

For *bit-exact* agreement with a given QATK build, still use precomputed
``qatk_sigma_{L,R}.npy`` from ``qatk_scripts/qatk_compute_sigma.py``
(``calculateSelfEnergy`` + ``RecursionSelfEnergy`` inside ATK).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lead_self_energy import SanchoRubioLead, surface_greens_function_sancho_rubio

# QATK RecursionSelfEnergy defaults (qatk_compute_sigma.py / DeviceAlgorithmParameters)
QATK_RECURSION_TOLERANCE = 1.0e-13
QATK_RECURSION_MAX_ITER = 400


@dataclass
class RecursionSelfEnergyLead(SanchoRubioLead):
    """Semi-infinite lead self-energy via López–Sancho–Rubio (QATK RecursionSelfEnergy).

    Alias of ``SanchoRubioLead`` with ATK production defaults. The recursion
    loop is ``surface_greens_function_sancho_rubio``; ``self_energy`` returns
    ``tau g tau^dagger`` as in QATK's ``calculateSelfEnergy``.
    """

    def __init__(
        self,
        H00,
        H01,
        H10=None,
        S00=None,
        S01=None,
        S10=None,
        *,
        eta: float = 0.0,
        max_iter: int = QATK_RECURSION_MAX_ITER,
        tol: float = QATK_RECURSION_TOLERANCE,
    ):
        super().__init__(
            H00=H00, H01=H01, H10=H10,
            S00=S00, S01=S01, S10=S10,
            eta=eta, max_iter=max_iter, tol=tol,
        )

    @classmethod
    def from_sancho(cls, lead: SanchoRubioLead) -> "RecursionSelfEnergyLead":
        return cls(
            lead.H00, lead.H01, lead.H10,
            lead.S00, lead.S01, lead.S10,
            eta=lead.eta, max_iter=lead.max_iter, tol=lead.tol,
        )


def recursion_self_energy(
    E,
    H00,
    H01,
    H10=None,
    S00=None,
    S01=None,
    S10=None,
    *,
    side: str = "right",
    eta: float = 0.0,
    max_iter: int = QATK_RECURSION_MAX_ITER,
    tol: float = QATK_RECURSION_TOLERANCE,
) -> np.ndarray:
    """Return Σ(E) for one principal layer using QATK recursion defaults."""
    lead = RecursionSelfEnergyLead(
        H00, H01, H10, S00, S01, S10,
        eta=eta, max_iter=max_iter, tol=tol,
    )
    return lead.self_energy(E, side=side)


def recursion_surface_greens(
    E,
    H00,
    H01,
    H10=None,
    S00=None,
    S01=None,
    S10=None,
    *,
    max_iter: int = QATK_RECURSION_MAX_ITER,
    tol: float = QATK_RECURSION_TOLERANCE,
) -> np.ndarray:
    """Surface Green's function g_s(E) via López–Sancho–Rubio."""
    return surface_greens_function_sancho_rubio(
        E, H00, H01, H10, S00, S01, S10,
        max_iter=max_iter, tol=tol,
    )
