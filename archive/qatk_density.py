"""Mulliken charge from QATK-exported equilibrium density matrices."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from dense_negf import mulliken_population_from_density_matrix
from si_data import DeviceCentralRegionPartitions


def mulliken_orbital_from_P(P: np.ndarray, S: np.ndarray) -> np.ndarray:
    """``Re diag(P @ S)`` for one k-point.

    QATK ``density_matrix_kstack.npy`` is spin-summed (total electrons), so
    do **not** multiply by 2 at the atom-summation stage.
    """
    return np.real(np.diag(P @ S))


def mulliken_atom_from_qatk_dm_stack(
    P_kstack: np.ndarray,
    S_kstack: np.ndarray,
    kweights: np.ndarray,
    *,
    orbs_per_atom: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """k-weighted per-atom Mulliken from QATK ``P(k)`` export.

    Returns
    -------
    n_atom : (n_atoms,) total electrons per atom
    n_orb  : (n_orb,) spin-summed orbital occupation
    """
    P_kstack = np.asarray(P_kstack, dtype=np.complex128)
    S_kstack = np.asarray(S_kstack, dtype=np.complex128)
    kweights = np.asarray(kweights, dtype=np.float64)
    n_k, n_orb, _ = P_kstack.shape
    opa = int(orbs_per_atom)
    n_atoms = n_orb // opa

    n_orb = np.zeros(n_orb, dtype=np.float64)
    for ik in range(n_k):
        n_orb += float(kweights[ik]) * mulliken_orbital_from_P(
            P_kstack[ik], S_kstack[ik])
    n_atom = n_orb.reshape(n_atoms, opa).sum(axis=1)
    return n_atom, n_orb


def load_qatk_mulliken_from_dm(
    data_dir: Path | str,
    *,
    orbs_per_atom: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ``density_matrix_kstack.npy`` and return ``(n_atom, n_orb)``."""
    data_dir = Path(data_dir)
    P = np.load(data_dir / "density_matrix_kstack.npy")
    S_path = data_dir / "S_device_kstack_DM.npy"
    if S_path.is_file():
        S = np.load(S_path)
    else:
        S = np.load(data_dir / "S_device_kstack.npy")
    kw = np.load(data_dir / "kweights_xy.npy").astype(float)
    return mulliken_atom_from_qatk_dm_stack(
        P, S, kw, orbs_per_atom=orbs_per_atom)


def load_kweighted_density_matrix(
    data_dir: Path | str,
    *,
    orbs_per_atom: int = 10,
) -> np.ndarray:
    """Return k-weighted spin-summed density matrix ``P`` (real symmetric)."""
    data_dir = Path(data_dir)
    P_k = np.load(data_dir / "density_matrix_kstack.npy")
    kw = np.load(data_dir / "kweights_xy.npy").astype(np.float64)
    P_k = np.asarray(P_k, dtype=np.complex128)
    kw = kw / np.sum(kw)
    P = np.zeros(P_k.shape[1:], dtype=np.float64)
    for ik in range(P_k.shape[0]):
        P += float(kw[ik]) * np.real(P_k[ik])
    opa = int(orbs_per_atom)
    n_orb = P.shape[0]
    if n_orb % opa != 0:
        raise ValueError(f"n_orb={n_orb} not divisible by opa={opa}")
    return P


def compare_dm_to_api_mulliken(data_dir: Path | str) -> dict[str, float]:
    """Return max |n_DM - n_API| in milli-electrons per atom."""
    data_dir = Path(data_dir)
    n_dm, _ = load_qatk_mulliken_from_dm(data_dir)
    n_api = np.load(data_dir / "mulliken_qatk_per_atom.npy")
    err_me = (n_dm - n_api) * 1e3
    return {
        "max_me": float(np.max(np.abs(err_me))),
        "rms_me": float(np.sqrt(np.mean(err_me ** 2))),
        "sum_me": float(err_me.sum()),
    }
