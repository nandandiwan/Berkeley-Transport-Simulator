#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare calculateDensityMatrix vs arc-from-G on frozen intrinsic device."""
from __future__ import absolute_import
import os, sys
import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
from qatk_pn_ozaki_scf import _build_calculator, _build_device

ref = "tests/diagnostics/intrinsic_qatk"
kpts = np.load(os.path.join(ref, "kpoints_xy.npy"))
kpt = tuple(float(x) for x in kpts[0])
phi = np.load(os.path.join(ref, "phi_qatk_atom_V.npy"))
P_scf = np.load(os.path.join(ref, "density_matrix_kstack.npy"))[0]

device = _build_device(0.0)
shifts = [(i, -float(phi[i]) * eV) for i in range(phi.shape[0])]
device.centralRegion().setExternalPotential(AtomicShift(shifts))
device.setCalculator(_build_calculator(ozaki_poles=64, max_steps=0, tol=1e-5))
device.update()

def _as2d(arr):
    a = np.asarray(arr.toArray() if hasattr(arr, "toArray") else arr, dtype=np.complex128)
    if a.ndim == 3:
        return a.sum(axis=0) if a.shape[0] in (1, 2) else a[..., 0]
    return a

Pk = calculateDensityMatrix(device, kpoint=kpt)
Hk, Sk = calculateHamiltonianAndOverlap(device, kpoint=kpt)
H = _as2d(np.asarray(Hk.inUnitsOf(eV), dtype=np.complex128) if hasattr(Hk, "inUnitsOf") else Hk)
S = _as2d(Sk)
P = _as2d(Pk)

d = P - P_scf
print("frozen device calculateDensityMatrix vs SCF export:")
print("  ||dP||_F = %.3e" % np.linalg.norm(d))
print("  orb max me = %.2f" % (np.max(np.abs(np.real(np.diag(d @ S)))) * 1e3))

# Arc from G at same H,S,Sigma (Berkeley std formula)
cE = np.load(os.path.join("tests/diagnostics/intrinsic_qatk", "qatk_sigma_contour_E.npy"))
cw = np.load(os.path.join("tests/diagnostics/intrinsic_G_poles_k0", "contour_W.npy"))
n_lead = 80
n = H.shape[0]
I = np.eye(n, dtype=np.complex128)
se = RecursionSelfEnergy(tolerance=1e-13, maximum_iteration=400)
M = np.zeros((n, n), dtype=np.complex128)
for ip, z in enumerate(cE):
    e_real = float(z.real) * eV
    eta = max(float(z.imag), 1e-15) * eV
    sL = np.asarray(calculateSelfEnergy(
        device, energy=e_real, kpoint=kpt, contribution=Left,
        eta=eta, self_energy_calculator=se).inUnitsOf(eV), dtype=np.complex128)
    sR = np.asarray(calculateSelfEnergy(
        device, energy=e_real, kpoint=kpt, contribution=Right,
        eta=eta, self_energy_calculator=se).inUnitsOf(eV), dtype=np.complex128)
    Sig = np.zeros((n, n), dtype=np.complex128)
    Sig[:n_lead, :n_lead] = sL
    Sig[-n_lead:, -n_lead:] = sR
    G = np.linalg.inv(z * S - H - Sig)
    M += cw[ip] * G
Sinv = np.linalg.inv(S)
P_arc = 2.0 * (M.conj().T - M) / (2.0 * np.pi * 1j) + Sinv
d2 = P_arc - P
print("\nfrozen arc-from-G vs frozen calculateDensityMatrix:")
print("  ||dP||_F = %.3e" % np.linalg.norm(d2))
print("  orb max me = %.2f" % (np.max(np.abs(np.real(np.diag(d2 @ S)))) * 1e3))
d3 = P_arc - P_scf
print("\nfrozen arc-from-G vs SCF export:")
print("  ||dP||_F = %.3e" % np.linalg.norm(d3))
print("  orb max me = %.2f" % (np.max(np.abs(np.real(np.diag(d3 @ S)))) * 1e3))
