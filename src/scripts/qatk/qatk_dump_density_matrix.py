# -*- coding: utf-8 -*-
"""Dump QATK's converged equilibrium density matrix from
Device_Silicon_alpha_100_results.hdf5.

This is the smoking-gun diagnostic for separating Berkeley's
NEGF contour-integration error from a basis-convention mismatch:

  P_QATK(k) = converged density matrix at each transverse k_xy
            (from calculateDensityMatrix)
  S_QATK(k) = overlap matrix at each transverse k_xy
            (from calculateHamiltonianAndOverlap)

Then for each k:
  M_orb(k) = diag( P_QATK(k) * S_QATK(k) ).real        # Mulliken
  M_diag(k)= diag( P_QATK(k) ).real                    # diagonal occupation

Sum over k with kweights gives the orbital occupation in the SAME
basis as Berkeley's H_dev_k. We compare:

  1. M_orb_BERKELEY (= what Berkeley NEGF spits out at QATK phi)
  2. M_orb_QATK_via_DM (= QATK's DM x S, summed over k)
  3. M_orb_QATK_API   (= MullikenPopulation.orbitals()) [already saved]

If (2) == (3)  -> QATK basis matches; Berkeley's bug is in the
                  contour-integrated P.
If (2) != (3)  -> QATK reports MullikenPopulation in a basis rotated
                  away from H_dev_k - the apparent "Berkeley vs QATK"
                  per-orbital discrepancy is partially a basis artifact.
If (1) ~= (2)  -> Berkeley's contour integration is fine; the discrepancy
                  is upstream in QATK's reported basis.

Output (saved to DFT_data/TB_pn_junction_2e19/):
  density_matrix_kstack.npy           shape (n_k, N_orb, N_orb), complex128
  mulliken_qatk_via_DM_per_orbital.npy shape (n_atoms, opa)
  diagonal_qatk_via_DM_per_orbital.npy shape (n_atoms, opa)
"""
from __future__ import absolute_import

import os
import sys

import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HDF5_PATH = os.path.join(_SCRIPT_DIR, "Device_Silicon_alpha_100_results.hdf5")
OUTPUT_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR),
                          "DFT_data", "TB_pn_junction_2e19")


def _master_print(msg):
    if processIsMaster():
        print(msg, flush=True)


def _to_numpy_dm(matrix):
    """Density matrix: dimensionless — never ``inUnitsOf(eV)``."""
    if hasattr(matrix, "toArray"):
        return np.array(matrix.toArray(), dtype=np.complex128)
    return np.array(matrix, dtype=np.complex128)


def _to_numpy_overlap(matrix):
    if hasattr(matrix, "toArray"):
        return np.array(matrix.toArray(), dtype=np.complex128)
    return np.array(matrix, dtype=np.complex128)


def main():
    _master_print("Loading converged DeviceConfiguration from %s" % HDF5_PATH)
    device = nlread(HDF5_PATH, DeviceConfiguration)[-1]
    _master_print("  loaded")

    if not os.path.isdir(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    # k-grid (must match qatk_export_device_Hk.py for a fair comparison)
    kpts = np.load(os.path.join(OUTPUT_DIR, "kpoints_xy.npy"))
    kw = np.load(os.path.join(OUTPUT_DIR, "kweights_xy.npy")).astype(float)
    n_k = kpts.shape[0]
    _master_print("  k-grid shape: %s, sum(weights) = %.6f" % (kpts.shape, kw.sum()))

    # Probe size at Gamma
    H_probe, S_probe = calculateHamiltonianAndOverlap(device)
    H_probe = np.asarray(H_probe.inUnitsOf(eV)) if hasattr(H_probe, "inUnitsOf") else _to_numpy_dm(H_probe)
    S_probe = _to_numpy_overlap(S_probe)
    n_orb = H_probe.shape[0]
    _master_print("  N_orb = %d" % n_orb)

    P_stack = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)
    S_stack = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)

    for ik in range(n_k):
        kpt = kpts[ik].tolist()
        try:
            P = calculateDensityMatrix(device, kpoint=kpt)
        except Exception as exc:
            _master_print("  k=%d: calculateDensityMatrix failed: %s" %
                          (ik, exc))
            try:
                P = calculateDensityMatrix(device, kpoint=kpt[:2])
            except Exception as exc2:
                _master_print("  k=%d: also failed: %s" % (ik, exc2))
                raise
        H_k, S_k = calculateHamiltonianAndOverlap(device, kpoint=kpt)
        P_arr = _to_numpy_dm(P)
        S_arr = _to_numpy_overlap(S_k)
        if processIsMaster() and ik == 0:
            _master_print("  P_arr shape : %s, dtype %s" %
                          (P_arr.shape, P_arr.dtype))
            _master_print("  S_arr shape : %s, dtype %s" %
                          (S_arr.shape, S_arr.dtype))
        if P_arr.ndim == 3:
            P_arr = P_arr.sum(axis=0) if P_arr.shape[0] in (1, 2) else P_arr[..., 0]
        if S_arr.ndim == 3:
            S_arr = S_arr[0] if S_arr.shape[0] in (1, 2) else S_arr[..., 0]
        P_stack[ik] = P_arr
        S_stack[ik] = S_arr
        try:
            tr_PS = float(np.real(np.trace(P_arr @ S_arr)))
        except Exception:
            tr_PS = float('nan')
        _master_print("  k=%d ok, ||P||=%.4e, ||S||=%.4e, "
                      "Tr(P S) = %s" % (ik,
                          float(np.linalg.norm(P_arr)),
                          float(np.linalg.norm(S_arr)),
                          ("%.4f" % tr_PS)))

    # Save raw stacks
    if processIsMaster():
        np.save(os.path.join(OUTPUT_DIR, "density_matrix_kstack.npy"),
                P_stack)
        # save QATK's S too in case it differs from S_dev_k.npy
        np.save(os.path.join(OUTPUT_DIR, "S_device_kstack_DM.npy"), S_stack)

    # Compute per-orbital Mulliken: sum_k w_k Re(diag(P(k) @ S(k)))
    n_orb_total = n_orb
    n_atoms = n_orb // 10
    Mull = np.zeros(n_orb_total, dtype=float)
    Diag = np.zeros(n_orb_total, dtype=float)
    for ik in range(n_k):
        PS = P_stack[ik] @ S_stack[ik]
        Mull += float(kw[ik]) * np.real(np.diag(PS))
        Diag += float(kw[ik]) * np.real(np.diag(P_stack[ik]))

    Mull = Mull.reshape(n_atoms, 10)
    Diag = Diag.reshape(n_atoms, 10)

    if processIsMaster():
        np.save(os.path.join(OUTPUT_DIR,
                             "mulliken_qatk_via_DM_per_orbital.npy"),
                Mull)
        np.save(os.path.join(OUTPUT_DIR,
                             "diagonal_qatk_via_DM_per_orbital.npy"),
                Diag)

        labels = ['s', 'px', 'py', 'pz',
                  'dxy', 'dyz', 'dzx', 'dx2y2', 'dz2', 's*']

        ref_orb = os.path.join(OUTPUT_DIR, "mulliken_qatk_per_orbital.npy")
        if os.path.isfile(ref_orb):
            api = np.load(ref_orb)
            _master_print("\n=== Compare DM-derived vs API-derived Mulliken (atom 7) ===")
            _master_print("  %-6s %-12s %-12s %-12s %-12s" %
                          ("orb", "Mull(P S)", "Diag(P)", "API", "M-API"))
            for o in range(10):
                _master_print("  %-6s %-12.6f %-12.6f %-12.6f %+12.6f" %
                              (labels[o], Mull[7, o], Diag[7, o], api[7, o],
                               Mull[7, o] - api[7, o]))

            _master_print("\n=== Sums of |M_DM - M_API| across device ===")
            _master_print("  max|M_DM - M_API| = %.4e" %
                          np.abs(Mull - api).max())
            _master_print("  max|D_DM - M_API| = %.4e" %
                          np.abs(Diag - api).max())

        _master_print("\n=== Per-atom totals (sanity) ===")
        n_atom_DM_M = Mull.sum(axis=1)
        n_atom_DM_D = Diag.sum(axis=1)
        _master_print("  Mulliken from DM x S: total electrons = %.6f, "
                      "min,max per atom = %.6f, %.6f" %
                      (n_atom_DM_M.sum(), n_atom_DM_M.min(),
                       n_atom_DM_M.max()))
        _master_print("  Diagonal from DM   : total electrons = %.6f, "
                      "min,max per atom = %.6f, %.6f" %
                      (n_atom_DM_D.sum(), n_atom_DM_D.min(),
                       n_atom_DM_D.max()))


if __name__ == "__main__":
    main()
