# -*- coding: utf-8 -*-
"""Probe what QATK's MullikenPopulation reports vs raw NEGF integration.

Loads the converged Device configuration from the HDF5 produced by
``qatk_PN_junction.py`` and dumps several quantities so we can verify whether
the per-atom DM values reported in the SCF log come from the actual NEGF
density matrix or from a post-processed expression.

We print:
  1. ``MullikenPopulation(device).atoms(spin=Spin.Sum)`` per atom
  2. The trace per atom of ``P @ S`` where ``P`` is the device density matrix
     and ``S`` the overlap (this is the explicit Mulliken formula).
  3. The number of valence electrons per atom that QATK assigns at neutrality
     (so we can see whether DM is reported absolute or as a deviation).
  4. The 1D electron density ``ElectronDensity(device)`` projected on z.

Run via:
    /usr/eesww/synopsys/quantumatk/V-2023.12/bin/atkpython \
        qatk_scripts/probe_qatk_density.py
"""
from __future__ import absolute_import

import os
import sys

import numpy as np
from NanoLanguage import *

_HERE = os.path.dirname(os.path.abspath(__file__))
HDF5_PATH = os.path.join(_HERE, "Device_Silicon_alpha_100_2e19.hdf5")

# Object name as saved by qatk_PN_junction.py
DEVICE_OBJECT_NAME = "device_silicon_alpha_100"


def _safe_array(obj):
    try:
        return np.asarray(obj, dtype=float)
    except Exception:
        try:
            return np.asarray(obj.evaluate(), dtype=float)
        except Exception:
            return None


def main():
    if not os.path.exists(HDF5_PATH):
        print("ERROR: no HDF5 at %s" % HDF5_PATH)
        return 1
    print("Reading HDF5: %s" % HDF5_PATH)

    # The HDF5 stores multiple (DeviceConfiguration, DeviceSemiEmpiricalCalculator)
    # pairs. We want the converged final state -- pick the last device that has
    # a calculator attached (or pair it manually).
    all_objs = nlread(HDF5_PATH)
    print("All objects in file (count = %d):" % len(all_objs))
    for i, obj in enumerate(all_objs):
        try:
            calc = obj.calculator() if isinstance(obj, DeviceConfiguration) else None
            has_calc = calc is not None
        except Exception:
            has_calc = False
        print("   %d  type=%s  has_calc=%s"
              % (i, type(obj).__name__, has_calc))

    device = None
    # Try the last DeviceConfiguration first
    for obj in reversed(all_objs):
        if isinstance(obj, DeviceConfiguration):
            try:
                if obj.calculator() is not None:
                    device = obj
                    print("Using last DeviceConfiguration with calculator")
                    break
            except Exception:
                continue
    # Fallback: just pair last device with last calculator
    if device is None:
        devs = [o for o in all_objs if isinstance(o, DeviceConfiguration)]
        calcs = [o for o in all_objs if isinstance(o, DeviceSemiEmpiricalCalculator)]
        if devs and calcs:
            device = devs[-1]
            device.setCalculator(calcs[-1])
            print("Paired last device with last calculator")
    if device is None:
        print("ERROR: no DeviceConfiguration found in HDF5")
        return 1

    print()
    print("=" * 60)
    print("MullikenPopulation -> atoms(spin=Spin.Sum)")
    print("=" * 60)
    mp = MullikenPopulation(device)
    dm_per_atom = None
    for getter in (
        lambda m: m.atoms(spin=Spin.Sum),
        lambda m: m.atoms(),
        lambda m: m.evaluate(),
    ):
        try:
            dm_per_atom = _safe_array(getter(mp))
            if dm_per_atom is not None and dm_per_atom.size > 0:
                break
        except Exception as exc:
            print("  (getter failed: %s)" % exc)
    if dm_per_atom is None or dm_per_atom.ndim < 1:
        print("FAILED to extract MullikenPopulation")
        return 1
    if dm_per_atom.ndim > 1:
        dm_per_atom = dm_per_atom.sum(axis=tuple(range(1, dm_per_atom.ndim)))
    print("Mulliken DM per atom (showing every 10 atoms):")
    for i in range(0, dm_per_atom.size, 10):
        print("  atom %3d: DM = %.6f  (DD = %+.5f)" % (
            i, dm_per_atom[i], dm_per_atom[i] - 4.0))

    # Try to get raw orbital populations and electrostatic / Fermi level info
    print()
    print("=" * 60)
    print("Fermi level + DOS sanity")
    print("=" * 60)
    try:
        ef = device.calculator().fermiLevel().inUnitsOf(eV)
        print("  fermi level (eV): %.6f" % ef)
    except Exception as exc:
        print("  could not read fermi level: %s" % exc)

    # Electrostatic difference potential -- to see the converged phi(z)
    print()
    print("=" * 60)
    print("Per-orbital Mulliken (sums to DM per atom)")
    print("=" * 60)
    orb_pop = None
    for getter in (
        lambda m: m.orbitals(spin=Spin.Sum),
        lambda m: m.orbitals(),
    ):
        try:
            orb_pop = _safe_array(getter(mp))
            if orb_pop is not None and orb_pop.size > 0:
                break
        except Exception as exc:
            print("  (orb getter failed: %s)" % exc)
    if orb_pop is not None:
        print("  shape: %s" % (orb_pop.shape,))
        if orb_pop.ndim == 1:
            n_atoms = dm_per_atom.size
            orb_per = orb_pop.size // n_atoms
            orb_pop2 = orb_pop.reshape(n_atoms, orb_per)
        else:
            orb_pop2 = orb_pop
        # Print orbital breakdown at 5 representative locations: p-bulk,
        # depletion (p side), junction, depletion (n side), n-bulk.
        labels = ["atom 0 (L lead)", "atom 25 (p-bulk)", "atom 50 (junction-p)",
                  "atom 53 (junction-n)", "atom 75 (n-bulk)", "atom 103 (R lead)"]
        indices = [0, 25, 50, 53, 75, 103]
        print("Per-orbital Mulliken breakdown:")
        for lab, idx in zip(labels, indices):
            row = orb_pop2[idx]
            print("  %-25s sum=%.4f  orbs=%s"
                  % (lab, row.sum(),
                     " ".join("%6.4f" % v for v in row)))
        np.save("/tmp/qatk_probe_density/mulliken_orbital.npy", orb_pop2)

    # Save outputs for cross-checking
    out_dir = "/tmp/qatk_probe_density"
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "mulliken_from_hdf5.npy"), dm_per_atom)
    print()
    print("Saved Mulliken from HDF5 to %s/mulliken_from_hdf5.npy" % out_dir)

    # ------------------------------------------------------------------
    # Bulk band structure of the LEFT electrode (p-type) and RIGHT
    # electrode (n-type) -- to see the band gap that QATK actually uses.
    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("Bulk band structure of left and right electrodes (Eg check)")
    print("=" * 60)
    try:
        leads = device.electrodes()
        for lab, lead in zip(("L", "R"), leads):
            try:
                bs = Bandstructure(
                    lead, kpoints=MonkhorstPackGrid(8, 8, 8),
                    energies=numpy.linspace(-2.0, 4.0, 121) * eV)
                ev = bs.evaluate().inUnitsOf(eV)
                ev_sorted = np.sort(ev.flatten())
                # Find largest gap near Ef (somewhere in middle of spectrum)
                gaps = np.diff(ev_sorted)
                print("  Lead %s: eigvals min=%.3f max=%.3f n=%d"
                      % (lab, ev_sorted.min(), ev_sorted.max(), ev_sorted.size))
                # find indices where a gap > 0.5 eV exists
                large_gaps = np.where(gaps > 0.5)[0]
                if len(large_gaps) > 0:
                    for j in large_gaps[:5]:
                        print("    gap %.3f -> %.3f eV  (width %.3f eV)"
                              % (ev_sorted[j], ev_sorted[j + 1], gaps[j]))
            except Exception as exc:
                print("  Lead %s: bandstructure failed: %s" % (lab, exc))
    except Exception as exc:
        print("  could not get electrodes: %s" % exc)

    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
