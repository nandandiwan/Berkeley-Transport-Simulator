# -*- coding: utf-8 -*-
"""Second NEGF solve on frozen converged phi: QATK calculateDensityMatrix only.

After a converged Ozaki SCF, the Hartree potential is fixed.  This script
rebuilds the device with the same ``AtomicShift(-phi)`` + doping tags,
attaches an ``OzakiContour(M)`` calculator with ``max_steps=0`` (no Poisson
SCF loop), runs **one** ``device.update()`` (NEGF at fixed phi), then dumps

    calculateDensityMatrix(device, k)
    calculateHamiltonianAndOverlap(device, k)

for every transverse k-point.  That is the QATK side of

    converged H  ->  Sigma + Ozaki contour  ->  P(k)

without re-running Poisson.  Compare the output to

  * ``density_matrix_kstack.npy`` from the original SCF export (should match
    closely if phi and contour settings are identical)
  * Berkeley ``P`` from ``kweighted_equilibrium_observables_pool`` on
    exported ``H_device_kstack_DM``.

Usage (doped Ozaki M=64 reference)::

    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \\
        scripts/qatk/qatk_frozen_dm_second_solve.py \\
        --phi-npy data/TB_pn_junction_2e19_ozakiM64/phi_qatk_atom_V.npy \\
        --kpoints-npy data/TB_pn_junction_2e19_ozakiM64/kpoints_xy.npy \\
        --kweights-npy data/TB_pn_junction_2e19_ozakiM64/kweights_xy.npy \\
        --concentration 2e19 \\
        --ozaki-poles 64 \\
        --output-dir /tmp/qatk_frozen_dm_2e19_M64

Optional: load converged state from HDF5 instead of rebuilding from phi::

    ... --hdf5 scripts/qatk/Device_Silicon_alpha_100_2e19.hdf5

(Use an Ozaki-converged HDF5 when available; SemiCircle HDF5 is not comparable.)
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

from qatk_pn_ozaki_scf import (  # noqa: E402
    _build_calculator,
    _build_device,
    _extract_density_matrix_kstack,
    _to_numpy,
)


def _load_device_from_hdf5(hdf5_path):
    devices = nlread(hdf5_path, DeviceConfiguration)
    device = devices[-1]
    if device.calculator() is None:
        for cls in (DeviceSemiEmpiricalCalculator, DeviceLCAOCalculator):
            calcs = nlread(hdf5_path, cls)
            if calcs:
                device.setCalculator(calcs[-1], initial_state=device)
                break
    if device.calculator() is None:
        raise RuntimeError("No calculator found in %s" % hdf5_path)
    return device


def main(argv=None):
    p = argparse.ArgumentParser(
        description="QATK frozen second solve: DM at fixed phi, no Poisson SCF.")
    p.add_argument("--phi-npy", default=None,
                   help="Per-atom phi (V) in QATK gauge (104 atoms). "
                        "Ignored if --hdf5 is set.")
    p.add_argument("--hdf5", default=None,
                   help="Load converged DeviceConfiguration (+ calculator).")
    p.add_argument("--kpoints-npy", required=True)
    p.add_argument("--kweights-npy", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--concentration", type=float, default=2.0e19)
    p.add_argument("--ozaki-poles", type=int, default=64)
    p.add_argument("--scf-reference-npy", default=None,
                   help="Optional path to SCF density_matrix_kstack.npy "
                        "for ||P_frozen - P_scf|| report.")
    args = p.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    kpts = np.asarray(np.load(args.kpoints_npy))
    kw = np.asarray(np.load(args.kweights_npy), dtype=float)

    if processIsMaster():
        print("=" * 72)
        print("QATK frozen second solve (calculateDensityMatrix, no Poisson SCF)")
        print("=" * 72)
        print("  ozaki_poles     : %d" % args.ozaki_poles)
        print("  concentration   : %.3e cm^-3" % args.concentration)
        print("  k-grid          : %s  sum(w)=%.6f" % (kpts.shape, kw.sum()))

    t0 = time.time()
    if args.hdf5:
        if processIsMaster():
            print("  loading device from %s" % args.hdf5)
        device = _load_device_from_hdf5(args.hdf5)
        # Replace contour with explicit Ozaki M if requested
        calc = _build_calculator(
            ozaki_poles=args.ozaki_poles, max_steps=0, tol=1.0e-5)
        device.setCalculator(calc)
    else:
        if args.phi_npy is None:
            raise SystemExit("--phi-npy required unless --hdf5 is given")
        phi_atom_V = np.asarray(np.load(args.phi_npy), dtype=float)
        if processIsMaster():
            print("  phi range (V)   : [%+.4f, %+.4f]" %
                  (phi_atom_V.min(), phi_atom_V.max()))
        device = _build_device(args.concentration)
        shifts = [(i, -float(phi_atom_V[i]) * eV)
                  for i in range(phi_atom_V.shape[0])]
        device.centralRegion().setExternalPotential(AtomicShift(shifts))
        calculator = _build_calculator(
            ozaki_poles=args.ozaki_poles, max_steps=0, tol=1.0e-5)
        device.setCalculator(calculator)

    if processIsMaster():
        print("  running device.update() once (NEGF @ fixed phi)...")
    t1 = time.time()
    device.update()
    if processIsMaster():
        print("  device.update() done in %.1f s" % (time.time() - t1))

    P_stack, S_stack, H_stack, Mull_per_orb, Mull_per_atom = (
        _extract_density_matrix_kstack(device, kpts, kw))

    if processIsMaster():
        np.save(os.path.join(args.output_dir, "density_matrix_kstack.npy"),
                P_stack)
        np.save(os.path.join(args.output_dir, "S_device_kstack_DM.npy"),
                S_stack)
        np.save(os.path.join(args.output_dir, "H_device_kstack_DM.npy"),
                H_stack)
        np.save(os.path.join(args.output_dir, "mulliken_qatk_per_atom.npy"),
                Mull_per_atom)
        np.save(os.path.join(args.output_dir,
                             "mulliken_qatk_per_orbital.npy"),
                Mull_per_orb)
        np.save(os.path.join(args.output_dir, "kpoints_xy.npy"), kpts)
        np.save(os.path.join(args.output_dir, "kweights_xy.npy"), kw)

        meta = {
            "mode": "frozen_second_solve",
            "ozaki_poles": int(args.ozaki_poles),
            "concentration_cm3": float(args.concentration),
            "max_iterations": 0,
            "mulliken_total_e": float(Mull_per_atom.sum()),
            "mulliken_min": float(Mull_per_atom.min()),
            "mulliken_max": float(Mull_per_atom.max()),
            "elapsed_s": float(time.time() - t0),
        }
        if args.phi_npy:
            meta["phi_npy"] = os.path.abspath(args.phi_npy)
        if args.hdf5:
            meta["hdf5"] = os.path.abspath(args.hdf5)
        with open(os.path.join(args.output_dir, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)

        print("\n  Mulliken total : %.6f e" % Mull_per_atom.sum())
        print("  Mulliken range : %.6f .. %.6f e/atom" %
              (Mull_per_atom.min(), Mull_per_atom.max()))

        if args.scf_reference_npy and os.path.isfile(args.scf_reference_npy):
            P_ref = np.load(args.scf_reference_npy)
            if P_ref.shape == P_stack.shape:
                dP = P_stack - P_ref
                frob = float(np.linalg.norm(dP))
                frob_ref = frob / max(float(np.linalg.norm(P_ref)), 1e-30)
                print("\n  vs SCF export density_matrix_kstack.npy:")
                print("    ||P_frozen - P_scf||_F = %.4e  (rel %.4e)" %
                      (frob, frob_ref))
                Mull_ref = np.zeros(P_ref.shape[1], dtype=float)
                for ik in range(P_ref.shape[0]):
                    Mull_ref += float(kw[ik]) * np.real(
                        np.diag(P_ref[ik] @ S_stack[ik]))
                Mull_ref = Mull_ref.reshape(-1, 10).sum(axis=1)
                dm_err = (Mull_per_atom - Mull_ref) * 1e3
                print("    Mulliken from P diff: max=%.4f me/atom" %
                      np.max(np.abs(dm_err)))
            else:
                print("  WARNING: SCF reference shape %s != %s" %
                      (P_ref.shape, P_stack.shape))

        print("\n  saved -> %s" % args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
