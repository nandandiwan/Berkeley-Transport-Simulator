#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export QATK arc tensor, μ⁽⁰⁾ pole, and live Σ at z=iR.

On a **live** Ozaki SCF intrinsic device (or HDF5 load + update):

  * ``P_live = calculateDensityMatrix`` @ k=0
  * ``arc_qatk = P_live − S⁻¹``
  * ``G_mu0 = calculateRetardedGreenFunction`` at ``z = i·R`` (large Im)
  * ``μ⁽⁰⁾ = z · G_mu0``  (Ozaki arc-at-infinity matrix)
  * ``SigmaL/R_mu0 = calculateSelfEnergy`` at the same point

Writes ``<output-dir>/``::

    P_live_k0.npy, S_k0.npy, H_k0.npy
    arc_qatk_k0.npy
    G_mu0_k0.npy, mu0_matrix_k0.npy
    SigmaL_mu0.npy, SigmaR_mu0.npy
    mu0_R_eV.npy, metadata.json

Run::

    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \\
        scripts/qatk/qatk_arc_mu0_export.py \\
        --reference-dir tests/diagnostics/intrinsic_qatk \\
        --output-dir tests/diagnostics/intrinsic_qatk_extras_k0
"""
from __future__ import absolute_import

import argparse
import json
import os
import sys
import time

import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from qatk_pn_ozaki_scf import _build_calculator, _build_device, _to_numpy  # noqa: E402

_HARTREE_TO_EV = 27.211386245988


def _spin_summed(arr):
    a = np.asarray(arr, dtype=np.complex128)
    if a.ndim == 3:
        return a.sum(axis=0) if a.shape[0] in (1, 2) else a[..., 0]
    return a


def _g_to_eV(x):
    try:
        return np.asarray(x.toArray(), dtype=np.complex128) / _HARTREE_TO_EV
    except Exception:
        try:
            return np.asarray(x.inUnitsOf(1 / Hartree), dtype=np.complex128) / _HARTREE_TO_EV
        except Exception:
            return np.asarray(x, dtype=np.complex128)


def _s_to_numpy(x):
    try:
        return np.asarray(x.toArray(), dtype=np.complex128)
    except Exception:
        return np.asarray(x, dtype=np.complex128)


def main(argv=None):
    p = argparse.ArgumentParser(description="Export QATK arc + mu0 pole")
    p.add_argument("--reference-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--hdf5", default=None)
    p.add_argument("--concentration", type=float, default=0.0)
    p.add_argument("--ozaki-poles", type=int, default=64)
    p.add_argument("--k-index", type=int, default=0)
    p.add_argument("--frozen-phi", action="store_true",
                   help="max_steps=0 + AtomicShift(-phi); skip full SCF")
    p.add_argument("--mu0-R-eV", type=float, default=1.0e4,
                   help="Im(z) for μ⁽⁰⁾ pole (eV)")
    args = p.parse_args(argv)

    ref_dir = os.path.abspath(args.reference_dir)
    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    phi_path = os.path.join(ref_dir, "phi_qatk_atom_V.npy")
    phi = np.load(phi_path) if os.path.isfile(phi_path) else None

    kpts = np.load(os.path.join(ref_dir, "kpoints_xy.npy"))
    ik = int(args.k_index)
    kpt = tuple(float(x) for x in kpts[ik])
    mu0_R = float(args.mu0_R_eV)

    if processIsMaster():
        print("=" * 72)
        print("QATK arc + μ⁽⁰⁾ export")
        print("=" * 72)
        print("  output : %s" % out_dir)
        print("  k      : %d  %s" % (ik, kpt))
        print("  μ⁽⁰⁾ R : %.3e eV" % mu0_R)

    t0 = time.time()
    if args.hdf5:
        devices = nlread(args.hdf5, DeviceConfiguration)
        device = devices[-1]
        if device.calculator() is None:
            device.setCalculator(
                _build_calculator(args.ozaki_poles, max_steps=40, tol=1e-5),
                initial_state=device)
        device.update()
    else:
        device = _build_device(args.concentration)
        if phi is not None:
            shifts = [(i, -float(phi[i]) * eV) for i in range(phi.shape[0])]
            device.centralRegion().setExternalPotential(AtomicShift(shifts))
        max_steps = 0 if args.frozen_phi else 40
        device.setCalculator(_build_calculator(args.ozaki_poles, max_steps=max_steps, tol=1e-5))
        if processIsMaster():
            print("\n  %s ..." % ("frozen phi update" if args.frozen_phi else "Ozaki SCF"))
        device.update()

    if processIsMaster():
        print("  device ready in %.1f s" % (time.time() - t0))

    se_calc = RecursionSelfEnergy(tolerance=1e-13, maximum_iteration=400)

    Pk = calculateDensityMatrix(device, kpoint=kpt)
    Hk, Sk = calculateHamiltonianAndOverlap(device, kpoint=kpt)
    H = _spin_summed(np.asarray(Hk.inUnitsOf(eV), dtype=np.complex128))
    S = _spin_summed(_s_to_numpy(Sk))
    P = _spin_summed(_to_numpy(Pk))
    n_orb = H.shape[0]
    Sinv = np.linalg.inv(S)
    arc = P - Sinv

    if processIsMaster():
        np.save(os.path.join(out_dir, "P_live_k0.npy"), P)
        np.save(os.path.join(out_dir, "H_k0.npy"), H)
        np.save(os.path.join(out_dir, "S_k0.npy"), S)
        np.save(os.path.join(out_dir, "arc_qatk_k0.npy"), arc)
        print("  saved P, S, arc")

    # μ⁽⁰⁾ pole: z = i R (real part = 0, Im = R)
    z_mu0 = 1j * mu0_R * eV  # PhysicalQuantity with imaginary energy
    e_real = 0.0 * eV
    eta = mu0_R * eV

    sL_mu0 = np.asarray(calculateSelfEnergy(
        device, energy=e_real, kpoint=kpt, contribution=Left,
        eta=eta, self_energy_calculator=se_calc).inUnitsOf(eV),
        dtype=np.complex128)
    sR_mu0 = np.asarray(calculateSelfEnergy(
        device, energy=e_real, kpoint=kpt, contribution=Right,
        eta=eta, self_energy_calculator=se_calc).inUnitsOf(eV),
        dtype=np.complex128)

    n_lead = sL_mu0.shape[0]
    Sig = np.zeros((n_orb, n_orb), dtype=np.complex128)
    Sig[:n_lead, :n_lead] = sL_mu0
    Sig[-n_lead:, -n_lead:] = sR_mu0

    G_api = calculateRetardedGreenFunction(
        device, energy=e_real, kpoint=kpt, eta=eta,
        self_energy_calculator=se_calc)
    G_mu0 = _g_to_eV(G_api)
    mu0_mat = (1j * mu0_R) * G_mu0

    if processIsMaster():
        np.save(os.path.join(out_dir, "G_mu0_k0.npy"), G_mu0)
        np.save(os.path.join(out_dir, "mu0_matrix_k0.npy"), mu0_mat)
        np.save(os.path.join(out_dir, "SigmaL_mu0.npy"), sL_mu0)
        np.save(os.path.join(out_dir, "SigmaR_mu0.npy"), sR_mu0)
        np.save(os.path.join(out_dir, "mu0_R_eV.npy"), np.array([mu0_R]))
        meta = {
            "k_index": ik,
            "kpoint": list(kpt),
            "n_orb": int(n_orb),
            "n_lead": int(n_lead),
            "mu0_R_eV": mu0_R,
            "arc_frobenius_norm": float(np.linalg.norm(arc)),
            "reference_dir": ref_dir,
        }
        with open(os.path.join(out_dir, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print("\n  ||arc|| = %.4f" % meta["arc_frobenius_norm"])
        print("  ||μ⁽⁰⁾|| = %.4e" % np.linalg.norm(mu0_mat))
        print("  saved -> %s" % out_dir)

    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
