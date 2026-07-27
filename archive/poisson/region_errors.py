"""Region masks and error reporting for extension vs scattering zones."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from si_data import DeviceCentralRegionPartitions, QuantumATKTBData, device_central_region_partitions


@dataclass(frozen=True)
class RegionPhiErrors:
    """Per-region φ residual stats vs QATK (millivolts)."""

    L_ext_max_mV: float
    L_ext_rms_mV: float
    L_ext_mean_mV: float
    scatter_max_mV: float
    scatter_rms_mV: float
    scatter_mean_mV: float
    R_ext_max_mV: float
    R_ext_rms_mV: float
    R_ext_mean_mV: float
    global_max_mV: float

    def as_dict(self) -> dict[str, float]:
        return {k: float(getattr(self, k)) for k in self.__dataclass_fields__}


def device_partitions(data: QuantumATKTBData) -> DeviceCentralRegionPartitions:
    return device_central_region_partitions(data, method="electrode_length")


def _region_stats(err_mV: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    e = np.asarray(err_mV, dtype=float)[np.asarray(idx, dtype=int)]
    if e.size == 0:
        return 0.0, 0.0, 0.0
    return (
        float(np.max(np.abs(e))),
        float(np.sqrt(np.mean(e ** 2))),
        float(np.mean(e)),
    )


def phi_errors_by_region(
    phi_atom_V: np.ndarray,
    phi_qatk_atom_V: np.ndarray,
    parts: DeviceCentralRegionPartitions,
) -> RegionPhiErrors:
    """Split ``phi - phi_QATK`` into L-extension, scattering, R-extension."""
    err_mV = (np.asarray(phi_atom_V, dtype=float)
              - np.asarray(phi_qatk_atom_V, dtype=float)) * 1e3
    lmax, lrms, lmean = _region_stats(err_mV, parts.left_extension_atoms)
    smax, srms, smean = _region_stats(err_mV, parts.scattering_atoms)
    rmax, rrms, rmean = _region_stats(err_mV, parts.right_extension_atoms)
    return RegionPhiErrors(
        L_ext_max_mV=lmax, L_ext_rms_mV=lrms, L_ext_mean_mV=lmean,
        scatter_max_mV=smax, scatter_rms_mV=srms, scatter_mean_mV=smean,
        R_ext_max_mV=rmax, R_ext_rms_mV=rrms, R_ext_mean_mV=rmean,
        global_max_mV=float(np.max(np.abs(err_mV))),
    )


def phi_slope_mV_per_angstrom(
    phi_atom_V: np.ndarray,
    atom_z: np.ndarray,
    atom_indices: np.ndarray,
) -> float:
    """Linear slope of φ(z) over a subset of atoms (mV/Å)."""
    idx = np.asarray(atom_indices, dtype=int)
    z = np.asarray(atom_z, dtype=float)[idx]
    p = np.asarray(phi_atom_V, dtype=float)[idx]
    if z.size < 2:
        return 0.0
    A = np.vstack([z, np.ones_like(z)]).T
    slope_V_per_A, _ = np.linalg.lstsq(A, p, rcond=None)[0]
    return float(slope_V_per_A * 1e3)
