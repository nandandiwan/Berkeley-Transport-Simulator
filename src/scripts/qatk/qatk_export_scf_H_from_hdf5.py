# -*- coding: utf-8 -*-
"""Export the SELF-CONSISTENT (Hartree + applied-bias) device H(k) from an
already-converged QATK bias HDF5, straight into an existing Berkeley data dir.

Motivation (session 11): the bias datasets ship a BARE ``H_device_kstack``
(the canonical bare-array symlink policy in ``qatk_export_device_Hk.py``
overwrites it), so it is identical across biases and misses the SCF potential.
``calculateHamiltonianAndOverlap`` on the *converged* device DOES return the
Hartree-inclusive effective H (proven: ozaki ``H_device_kstack_DM`` differs from
bare by ~19 eV). This script loads the converged bias HDF5, recomputes the SCF
H(k) / DM(k) via the validated ``extract_density_matrix_kstack`` helper, and
writes them under the symlink-safe ``_DM`` names into the target data dir --
WITHOUT the 10-min ``device.update()`` or the expensive Sigma recompute of the
full bias script, and using that dir's existing ``kpoints_xy`` so the k-ordering
matches the already-exported ``Sigma_L_kstack``.

Run (atkpython, no MPI needed for the cheap H/DM export):
    /usr/eesww/synopsys/quantumatk/V-2023.12/bin/atkpython \
        scripts/qatk/qatk_export_scf_H_from_hdf5.py <HDF5_PATH> <DATA_DIR>

Outputs into DATA_DIR:
    H_device_kstack_DM.npy   -- SCF (Hartree+bias) device H(k_xy), (nk, N, N)
    S_device_kstack_DM.npy   -- overlap (nk, N, N)
    density_matrix_kstack.npy -- converged DM(k_xy), spin-summed
    scf_H_export_meta.json   -- onsite-ramp guard + provenance
"""
from __future__ import absolute_import

import json
import os
import sys

import numpy as np
from NanoLanguage import *  # noqa: F401,F403  (nlread, DeviceConfiguration, ...)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
from qatk_numpy_export import extract_density_matrix_kstack  # noqa: E402


def _read_back_bias_V(device):
    """Best-effort source-drain voltage read-back (V), else None."""
    for attr in ("_bias", "bias"):
        getter = getattr(device, attr, None)
        if getter is None:
            continue
        try:
            val = getter()
            try:
                return float(val.inUnitsOf(Volt))  # noqa: F405
            except Exception:
                return float(val)
        except Exception:
            continue
    return None


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    argv = [a for a in argv if a != "--"]
    if len(argv) < 2:
        raise SystemExit(
            "usage: atkpython qatk_export_scf_H_from_hdf5.py <HDF5> <DATA_DIR>")
    hdf5_path, data_dir = argv[0], argv[1]

    if not processIsMaster():  # noqa: F405
        return

    devices = nlread(hdf5_path, DeviceConfiguration)  # noqa: F405
    if not devices:
        raise SystemExit("no DeviceConfiguration in %s" % hdf5_path)
    device = devices[-1]
    # Ensure a calculator is attached (older HDF5 layouts store it separately).
    if device.calculator() is None:
        calcs = nlread(hdf5_path, DeviceSemiEmpiricalCalculator)  # noqa: F405
        if calcs:
            device.setCalculator(calcs[-1])

    v_read = _read_back_bias_V(device)
    print("[scf-H] %s : bias read-back = %s V"
          % (os.path.basename(hdf5_path),
             "None" if v_read is None else ("%+.5f" % v_read)))

    kpts = np.asarray(np.load(os.path.join(data_dir, "kpoints_xy.npy")))
    kw = np.asarray(np.load(os.path.join(data_dir, "kweights_xy.npy"))
                    ).astype(float)
    print("[scf-H] k-grid %s from %s" % (kpts.shape, data_dir))

    P_stack, S_stack, H_stack, Mull_orb, Mull_atom = \
        extract_density_matrix_kstack(device, kpts, kw)

    # Onsite-ramp guard: bare H has a FIXED ~-1.11 eV ramp; the SCF H's ramp
    # must move with the applied bias, else the bias did not enter the SCF.
    d0 = np.real(np.diag(H_stack[0]))
    n_lead = int(d0.size // 13)  # ~1 PL; only used for a coarse ramp readout
    nl = min(80, d0.size // 2)
    ramp = float(d0[-nl:].mean() - d0[:nl].mean())

    np.save(os.path.join(data_dir, "H_device_kstack_DM.npy"), H_stack)
    np.save(os.path.join(data_dir, "S_device_kstack_DM.npy"), S_stack)
    np.save(os.path.join(data_dir, "density_matrix_kstack.npy"), P_stack)

    meta = {
        "source_hdf5": os.path.abspath(hdf5_path),
        "bias_read_back_V": v_read,
        "onsite_ramp_last_minus_first_eV_k0": ramp,
        "n_orbitals": int(H_stack.shape[1]),
        "n_k": int(H_stack.shape[0]),
        "mulliken_total_e": float(np.sum(Mull_atom)),
        "note": ("SCF (Hartree+bias) H via calculateHamiltonianAndOverlap on "
                 "converged device; bare-H ramp is ~-1.11 eV fixed -- this "
                 "ramp MUST vary with applied bias."),
    }
    with open(os.path.join(data_dir, "scf_H_export_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    print("[scf-H] wrote H_device_kstack_DM %s  onsite ramp(k0)=%+.4f eV  "
          "Mulliken total=%.4f e" % (H_stack.shape, ramp, np.sum(Mull_atom)))


if __name__ == "__main__":
    main()
