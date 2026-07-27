# -*- coding: utf-8 -*-
"""Canonical QATK → numpy conversion for Hamiltonian / overlap / density matrix.

Density matrices are **dimensionless** (occupation weights).  Never call
``.inUnitsOf(eV)`` on ``calculateDensityMatrix`` output.

Overlap matrices are dimensionless; prefer ``.toArray()`` when available.

Hamiltonians carry energy units; use ``.inUnitsOf(eV)``.
"""
from __future__ import absolute_import

import numpy as np
from NanoLanguage import calculateDensityMatrix, calculateHamiltonianAndOverlap, eV


def spin_summed_2d(arr):
    """Collapse leading spin index (1 or 2 components) to a single 2-D matrix."""
    a = np.asarray(arr, dtype=np.complex128)
    if a.ndim == 3:
        if a.shape[0] in (1, 2):
            return a.sum(axis=0)
        return a[..., 0]
    return a


def density_matrix_to_numpy(P):
    """``calculateDensityMatrix`` → complex128 2-D (spin components still present)."""
    if hasattr(P, "toArray"):
        return np.asarray(P.toArray(), dtype=np.complex128)
    return np.asarray(P, dtype=np.complex128)


def overlap_to_numpy(S):
    """``calculateHamiltonianAndOverlap`` overlap → complex128."""
    if hasattr(S, "toArray"):
        return np.asarray(S.toArray(), dtype=np.complex128)
    return np.asarray(S, dtype=np.complex128)


def hamiltonian_to_numpy_eV(H):
    if hasattr(H, "inUnitsOf"):
        return np.asarray(H.inUnitsOf(eV), dtype=np.complex128)
    return np.asarray(H, dtype=np.complex128)


def density_matrix_variants(P):
    """All k=0 extraction recipes to audit (label → 2-D spin-summed P)."""
    raw = density_matrix_to_numpy(P)
    out = {"raw_ndim": int(raw.ndim), "raw_shape": list(raw.shape)}

    def _add(label, arr):
        a = np.asarray(arr, dtype=np.complex128)
        if a.ndim == 3:
            if a.shape[0] in (1, 2):
                out[label] = a.sum(axis=0)
            else:
                out[label] = a[..., 0]
        elif a.ndim == 2:
            out[label] = a
        else:
            out[label] = a.reshape(-1)

    _add("asarray", raw)
    _add("spin_sum_axis0", raw.sum(axis=0) if raw.ndim == 3 else raw)
    if raw.ndim == 3:
        _add("spin_index0", raw[0])
        if raw.shape[0] > 1:
            _add("spin_index1", raw[1])
        _add("spin_mean", raw.mean(axis=0))

    if hasattr(P, "inUnitsOf"):
        try:
            ev = np.asarray(P.inUnitsOf(eV), dtype=np.complex128)
            _add("inUnitsOf_eV", ev)
        except Exception:
            out["inUnitsOf_eV_error"] = True

    if hasattr(P, "toArray"):
        ta = np.asarray(P.toArray(), dtype=np.complex128)
        _add("toArray", ta)
        if ta.ndim == 3 and ta.shape[0] in (1, 2):
            _add("toArray_spin_sum", ta.sum(axis=0))

    return out


def overlap_variants(S):
    raw = overlap_to_numpy(S)
    out = {"raw_ndim": int(raw.ndim), "raw_shape": list(raw.shape)}

    def _add(label, arr):
        a = np.asarray(arr, dtype=np.complex128)
        if a.ndim == 3:
            out[label] = a[0] if a.shape[0] in (1, 2) else a[..., 0]
        else:
            out[label] = a

    _add("asarray", raw)
    _add("toArray", raw)
    if hasattr(S, "inUnitsOf"):
        try:
            _add("inUnitsOf_eV", np.asarray(S.inUnitsOf(eV), dtype=np.complex128))
        except Exception:
            out["inUnitsOf_eV_error"] = True
    if raw.ndim == 3 and raw.shape[0] in (1, 2):
        _add("spin_sum", raw.sum(axis=0))
        _add("spin_index0", raw[0])
    return out


def occ_stats(P):
    w = np.linalg.eigvalsh(0.5 * (P + P.conj().T))
    return {
        "min": float(w.min()),
        "max": float(w.max()),
        "n_neg": int((w < -1e-3).sum()),
        "n_over2": int((w > 2.001).sum()),
        "valid": bool(w.min() > -1e-3 and w.max() < 2.001),
        "trace": float(np.trace(P).real),
    }


def mulliken_orbital(P, S):
    return np.real(np.diag(P @ S))


def extract_density_matrix_kstack(device, kpts, kw):
    """Canonical k-resolved DM export (PSD-safe conversion)."""
    H_probe, _ = calculateHamiltonianAndOverlap(device)
    H_probe = hamiltonian_to_numpy_eV(H_probe)
    n_orb = H_probe.shape[0] if H_probe.ndim == 2 else H_probe.shape[-1]
    if H_probe.ndim == 3:
        n_orb = H_probe.shape[1]
    n_k = kpts.shape[0]
    P_stack = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)
    S_stack = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)
    H_stack = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)
    for ik in range(n_k):
        kpt = kpts[ik].tolist()
        Pk = calculateDensityMatrix(device, kpoint=kpt)
        Hk, Sk = calculateHamiltonianAndOverlap(device, kpoint=kpt)
        P_stack[ik] = spin_summed_2d(density_matrix_to_numpy(Pk))
        S_stack[ik] = spin_summed_2d(overlap_to_numpy(Sk))
        H_stack[ik] = spin_summed_2d(hamiltonian_to_numpy_eV(Hk))
    n_atoms = n_orb // 10
    Mull = np.zeros(n_orb, dtype=float)
    for ik in range(n_k):
        Mull += float(kw[ik]) * mulliken_orbital(P_stack[ik], S_stack[ik])
    Mull_per_orb = Mull.reshape(n_atoms, 10)
    Mull_per_atom = Mull_per_orb.sum(axis=1)
    return P_stack, S_stack, H_stack, Mull_per_orb, Mull_per_atom
