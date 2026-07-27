# -*- coding: utf-8 -*-
"""Export QATK H(k), S(k) and generalized eigenvalues for bandstructure check.

Compare against Berkeley ``eigh(H_k, S_k)`` on the same k-grid and
``DFT_data/TB_pn_junction_2e19`` exports.

Also reports whether ``S`` from ``calculateHamiltonianAndOverlap`` is
identity (QATK may use an orthonormalized Bassani representation in export).

Run::

    /usr/eesww/synopsys/quantumatk/V-2023.12/bin/atkpython \\
        qatk_scripts/qatk_export_bandstructure_eigs.py

Outputs (``DFT_data/TB_pn_junction_2e19/``):
    qatk_evals_k.npy          (n_k, n_bands) real eigenvalues eV
    qatk_S_offdiag_max_k.npy  (n_k,) max |S - diag(S)|
    qatk_S_deviation_from_I.npy (n_k,) max |S - I|
"""
from __future__ import absolute_import

import json
import os
import sys

import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HDF5_PATH = os.path.join(_SCRIPT_DIR, "Device_Silicon_alpha_100_2e19.hdf5")
OUTPUT_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR),
                          "DFT_data", "TB_pn_junction_2e19")


def _master_print(msg):
    if processIsMaster():
        print(msg, flush=True)


def _to_numpy_eV(matrix):
    if hasattr(matrix, "inUnitsOf"):
        try:
            return np.array(matrix.inUnitsOf(eV))
        except Exception:
            pass
    return np.array(matrix)


def _load_device(hdf5_path):
    objs = nlread(hdf5_path)
    for obj in reversed(objs):
        if isinstance(obj, DeviceConfiguration):
            try:
                if obj.calculator() is not None:
                    return obj
            except Exception:
                continue
    devs = [o for o in objs if isinstance(o, DeviceConfiguration)]
    calcs = [o for o in objs if isinstance(o, DeviceSemiEmpiricalCalculator)]
    if devs and calcs:
        devs[-1].setCalculator(calcs[-1])
        return devs[-1]
    raise RuntimeError("No DeviceConfiguration with calculator in %s" % hdf5_path)


def main():
    _master_print("=" * 72)
    _master_print("QATK bandstructure / S audit @ equilibrium")
    _master_print("  HDF5: %s" % HDF5_PATH)
    if not os.path.isfile(HDF5_PATH):
        _master_print("ERROR: HDF5 not found")
        return 1

    device = _load_device(HDF5_PATH)
    kpts = np.load(os.path.join(OUTPUT_DIR, "kpoints_xy.npy"))
    kw = np.load(os.path.join(OUTPUT_DIR, "kweights_xy.npy")).astype(float)
    n_k = kpts.shape[0]

    H_probe, S_probe = calculateHamiltonianAndOverlap(device)
    n_orb = _to_numpy_eV(H_probe).shape[0]
    _master_print("  N_orb = %d, n_k = %d" % (n_orb, n_k))

    evals_k = np.zeros((n_k, n_orb), dtype=np.float64)
    s_offdiag = np.zeros(n_k, dtype=np.float64)
    s_dev_i = np.zeros(n_k, dtype=np.float64)
    h_diff_export = np.zeros(n_k, dtype=np.float64)
    s_diff_export = np.zeros(n_k, dtype=np.float64)

    H_export = np.load(os.path.join(OUTPUT_DIR, "H_device_kstack.npy"))
    S_export = np.load(os.path.join(OUTPUT_DIR, "S_device_kstack.npy"))

    I = np.eye(n_orb)
    for ik in range(n_k):
        kpt = kpts[ik].tolist()
        try:
            H, S = calculateHamiltonianAndOverlap(device, kpoint=kpt)
        except Exception:
            H, S = calculateHamiltonianAndOverlap(device, kpoint=kpt[:2])
        H = _to_numpy_eV(H).astype(np.complex128)
        S = _to_numpy_eV(S).astype(np.complex128)

        s_dev_i[ik] = float(np.max(np.abs(S - I)))
        s_offdiag[ik] = float(np.max(np.abs(S - np.diag(np.diag(S)))))

        # Generalized eigenvalues (same as Berkeley scipy eigh)
        from scipy.linalg import eigh
        evals_k[ik] = np.sort(eigh(H, S, eigvals_only=True).real)

        h_diff_export[ik] = float(np.max(np.abs(H - H_export[ik])))
        s_diff_export[ik] = float(np.max(np.abs(S - S_export[ik])))

        if ik == 0 or (ik + 1) % 4 == 0:
            _master_print(
                "  k %2d/%d  max|S-I|=%.3e  offdiag|S|=%.3e  "
                "max|H-H_export|=%.3e  max|S-S_export|=%.3e"
                % (ik + 1, n_k, s_dev_i[ik], s_offdiag[ik],
                   h_diff_export[ik], s_diff_export[ik]))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.save(os.path.join(OUTPUT_DIR, "qatk_evals_k.npy"), evals_k)
    np.save(os.path.join(OUTPUT_DIR, "qatk_S_offdiag_max_k.npy"), s_offdiag)
    np.save(os.path.join(OUTPUT_DIR, "qatk_S_deviation_from_I.npy"), s_dev_i)

    meta = {
        "hdf5": HDF5_PATH,
        "max_S_deviation_from_I": float(s_dev_i.max()),
        "max_S_offdiag": float(s_offdiag.max()),
        "max_H_diff_vs_export": float(h_diff_export.max()),
        "max_S_diff_vs_export": float(s_diff_export.max()),
        "evals_min_eV": float(evals_k.min()),
        "evals_max_eV": float(evals_k.max()),
    }
    with open(os.path.join(OUTPUT_DIR, "qatk_bandstructure_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    _master_print("\n  Saved qatk_evals_k.npy shape %s" % (evals_k.shape,))
    _master_print("  max|S-I| over k = %.3e" % s_dev_i.max())
    _master_print("  max offdiag|S| over k = %.3e" % s_offdiag.max())
    _master_print("  max|H - H_export| over k = %.3e" % h_diff_export.max())
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
