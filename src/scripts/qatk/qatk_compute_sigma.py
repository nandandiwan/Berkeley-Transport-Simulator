# -*- coding: utf-8 -*-
"""Compute QATK lead self-energies at user-supplied (k, complex-E) points.

Reads
-----
    contour_E.npy     : complex array, shape (n_E,), complex energies
    kpoints.npy       : float array, shape (n_k, 3), fractional kpoints
                        (only the first 2 components are used for transverse
                        BZ; the third is set to 0)

Writes
------
    qatk_sigma_L.npy  : complex array, shape (n_k, n_E, n_lead, n_lead)
    qatk_sigma_R.npy  : complex array, shape (n_k, n_E, n_lead, n_lead)
    qatk_sigma_meta.json

Run:
    /usr/eesww/synopsys/quantumatk/W-2024.09/atkpython/bin/atkpython \
        qatk_scripts/qatk_compute_sigma.py \
        --hdf5 qatk_scripts/Device_Silicon_alpha_100_2e19.hdf5 \
        --contour-npy /tmp/contour_E.npy \
        --kpoints-npy /tmp/kpoints.npy \
        --output-dir /tmp/qatk_sigma
"""
from __future__ import absolute_import

import argparse
import json
import os
import sys
import time

import numpy as np
from NanoLanguage import *


_HARTREE_TO_EV = 27.21138386


def _to_numpy_eV(arr):
    if hasattr(arr, "inUnitsOf"):
        return np.array(arr.inUnitsOf(eV))
    return np.array(arr)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--hdf5", required=True,
                   help="path to Device_Silicon_alpha_100_2e19.hdf5")
    p.add_argument("--contour-npy", required=True,
                   help="path to .npy of complex contour energies (eV)")
    p.add_argument("--kpoints-npy", required=True,
                   help="path to .npy of (n_k, 3) transverse kpoints")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--tolerance", type=float, default=1.0e-13,
                   help="RecursionSelfEnergy tolerance")
    p.add_argument("--max-iter", type=int, default=400,
                   help="RecursionSelfEnergy maximum_iteration")
    args = p.parse_args(argv)

    if processIsMaster():
        print("=" * 60)
        print("QATK calculateSelfEnergy on user contour")
        print("=" * 60)

    contour_E = np.asarray(np.load(args.contour_npy), dtype=np.complex128)
    kpoints = np.asarray(np.load(args.kpoints_npy), dtype=float)
    if contour_E.ndim != 1:
        raise ValueError("contour_E must be 1D")
    if kpoints.ndim != 2 or kpoints.shape[1] != 3:
        raise ValueError("kpoints must have shape (n_k, 3)")
    n_E = contour_E.size
    n_k = kpoints.shape[0]
    if processIsMaster():
        print(f"  hdf5      : {args.hdf5}")
        print(f"  contour   : {n_E} pts, "
              f"Re=[{contour_E.real.min():+.3f}, {contour_E.real.max():+.3f}] eV"
              f"  Im=[{contour_E.imag.min():+.3f}, {contour_E.imag.max():+.3f}] eV")
        print(f"  kpoints   : {n_k} pts")
        print(f"  tolerance : {args.tolerance}")
        print(f"  max_iter  : {args.max_iter}")

    # Load device + calculator
    if processIsMaster():
        print(f"\n  Loading device from {args.hdf5}...")
    devices = nlread(args.hdf5, DeviceConfiguration)
    if not devices:
        raise SystemExit("ERROR: no DeviceConfiguration in HDF5")
    device = devices[-1]
    # calculateSelfEnergy demands a calculator-attached device. The HDF5
    # stores both the device and the converged calculator, but the
    # nlread call above only returns the device skeleton. Pull the
    # calculator separately and bind it.
    calc = None
    try:
        calc = device.calculator()
    except Exception:
        calc = None
    if calc is None:
        if processIsMaster():
            print("  device has no calculator attached; loading one from HDF5...")
        calcs = nlread(args.hdf5, DeviceSemiEmpiricalCalculator)
        if not calcs:
            calcs = nlread(args.hdf5, DeviceLCAOCalculator)
        if not calcs:
            raise SystemExit(
                "ERROR: HDF5 has no DeviceSemiEmpiricalCalculator")
        calc = calcs[-1]
        # We attach the calculator with initial_state=device so QATK
        # binds it without triggering a full SCF restart. We do NOT
        # call device.update() -- that would re-run the entire NEGF
        # SCF, which on this 1040-orbital system runs flat out for
        # tens of minutes per iteration. calculateSelfEnergy only needs
        # the lead Hamiltonian + overlap, which the bound calculator
        # exposes synchronously without iteration.
        try:
            device.setCalculator(calc, initial_state=device)
        except TypeError:
            # Fallback for older API: setCalculator without initial_state
            device.setCalculator(calc)
    if processIsMaster():
        print(f"  Loaded; calculator = {type(calc).__name__}")

    se_calc = RecursionSelfEnergy(
        tolerance=float(args.tolerance),
        maximum_iteration=int(args.max_iter),
    )

    # First call to learn Sigma matrix shape
    test_E_real = float(np.real(contour_E[0])) * eV
    test_E_imag = max(float(np.imag(contour_E[0])), 1.0e-12) * eV
    test_kpt = tuple(float(x) for x in kpoints[0])
    sL_test = calculateSelfEnergy(
        device,
        energy=test_E_real,
        kpoint=test_kpt,
        contribution=Left,
        eta=test_E_imag,
        self_energy_calculator=se_calc,
    )
    sL_test_arr = _to_numpy_eV(sL_test)
    n_lead = sL_test_arr.shape[0]
    if processIsMaster():
        print(f"\n  Lead Sigma shape: ({n_lead}, {n_lead})")
        print(f"  total entries  : {n_k * n_E} per side, "
              f"{2 * n_k * n_E * n_lead * n_lead * 16 / 1e6:.1f} MB total")

    sigma_L = np.zeros((n_k, n_E, n_lead, n_lead), dtype=np.complex128)
    sigma_R = np.zeros((n_k, n_E, n_lead, n_lead), dtype=np.complex128)

    if processIsMaster():
        print(f"\n  Computing Sigma on grid of {n_k * n_E} points/side...")
    t0 = time.time()
    for ik in range(n_k):
        kpt = tuple(float(x) for x in kpoints[ik])
        for iE in range(n_E):
            E_re = float(np.real(contour_E[iE])) * eV
            E_im = max(float(np.imag(contour_E[iE])), 1.0e-12) * eV
            sL = calculateSelfEnergy(
                device, energy=E_re, kpoint=kpt, contribution=Left,
                eta=E_im, self_energy_calculator=se_calc)
            sR = calculateSelfEnergy(
                device, energy=E_re, kpoint=kpt, contribution=Right,
                eta=E_im, self_energy_calculator=se_calc)
            sigma_L[ik, iE] = _to_numpy_eV(sL)
            sigma_R[ik, iE] = _to_numpy_eV(sR)
        if processIsMaster() and (ik + 1) % max(1, n_k // 8) == 0:
            elapsed = time.time() - t0
            est_total = elapsed * n_k / (ik + 1)
            print(f"    k {ik+1:>3}/{n_k} done, elapsed {elapsed:.1f}s, "
                  f"est. total {est_total:.1f}s")

    if processIsMaster():
        os.makedirs(args.output_dir, exist_ok=True)
        np.save(os.path.join(args.output_dir, "qatk_sigma_L.npy"), sigma_L)
        np.save(os.path.join(args.output_dir, "qatk_sigma_R.npy"), sigma_R)
        np.save(os.path.join(args.output_dir, "qatk_sigma_contour_E.npy"),
                contour_E)
        np.save(os.path.join(args.output_dir, "qatk_sigma_kpoints.npy"),
                kpoints)
        meta = {
            "hdf5": os.path.abspath(args.hdf5),
            "n_k": int(n_k),
            "n_E": int(n_E),
            "n_lead": int(n_lead),
            "tolerance": float(args.tolerance),
            "max_iter": int(args.max_iter),
            "elapsed_s": float(time.time() - t0),
        }
        with open(os.path.join(args.output_dir, "qatk_sigma_meta.json"),
                  "w") as f:
            json.dump(meta, f, indent=2)
        print(f"\n  Saved -> {args.output_dir}")
        print(f"  Total elapsed: {time.time() - t0:.1f}s "
              f"({(time.time() - t0) / (n_k * n_E):.3f}s per (k, E))")


if __name__ == "__main__":
    sys.exit(main() or 0)
