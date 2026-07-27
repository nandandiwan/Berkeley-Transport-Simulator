# -*- coding: utf-8 -*-
"""Verify QATK ``calculateHamiltonianAndOverlap`` returns bare TB H(k).

Compares H(k) from equilibrium, Vbias=0, and finite-bias HDF5 files.
Bare H should be identical for eq and Vbias=0; finite bias adds only a
uniform diagonal electrode shift (~V_bias), with zero off-diagonal change.

Run::

    atkpython qatk_scripts/qatk_verify_bare_Hk.py
"""
from __future__ import absolute_import

import json
import os
import sys

import numpy as np
from NanoLanguage import *

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)

HDF5_EQ = os.path.join(_SCRIPT_DIR, "Device_Silicon_alpha_100_2e19.hdf5")
HDF5_V0 = os.path.join(_SCRIPT_DIR, "Device_Silicon_alpha_100_2e19_Vbias_p0p0000V.hdf5")
HDF5_VP1 = os.path.join(_SCRIPT_DIR, "Device_Silicon_alpha_100_2e19_Vbias_p0p1000V.hdf5")
OUT_JSON = os.path.join(
    _PROJECT_ROOT, "DFT_data", "TB_pn_junction_2e19", "bare_hamiltonian_meta.json")


def _to_numpy_eV(matrix):
    if hasattr(matrix, "inUnitsOf"):
        return np.array(matrix.inUnitsOf(eV))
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


def _H_at_k(device, kpt):
    try:
        H, S = calculateHamiltonianAndOverlap(device, kpoint=kpt)
    except Exception:
        H, S = calculateHamiltonianAndOverlap(device, kpoint=list(kpt))
    return _to_numpy_eV(H).astype(np.complex128), _to_numpy_eV(S).astype(np.complex128)


def _diff_stats(A, B):
    d = A - B
    off = d.copy()
    np.fill_diagonal(off, 0.0)
    return {
        "max_abs": float(np.max(np.abs(d))),
        "max_diag_abs": float(np.max(np.abs(np.diag(d)))),
        "max_offdiag_abs": float(np.max(np.abs(off))),
        "mean_diag_real": float(np.mean(np.diag(d).real)),
    }


def main():
    if not processIsMaster():
        return 0

    print("=" * 72)
    print("QATK bare H(k) verification")
    kpt = [0.125, 0.125, 0.0]

    cases = []
    for label, path in [
        ("equilibrium_2e19", HDF5_EQ),
        ("Vbias_p0p0000V", HDF5_V0),
        ("Vbias_p0p1000V", HDF5_VP1),
    ]:
        if not os.path.isfile(path):
            print("  SKIP %s (missing %s)" % (label, path))
            continue
        dev = _load_device(path)
        H, S = _H_at_k(dev, kpt)
        I = np.eye(H.shape[0])
        cases.append({
            "label": label,
            "hdf5": path,
            "H": H,
            "S": S,
            "max_S_minus_I": float(np.max(np.abs(S - I))),
            "max_S_offdiag": float(np.max(np.abs(S - np.diag(np.diag(S))))),
        })
        print("  %-20s  max|S-I|=%.3e  offdiag|S|=%.3e" % (
            label, cases[-1]["max_S_minus_I"], cases[-1]["max_S_offdiag"]))

    if len(cases) < 2:
        print("ERROR: need at least two HDF5 files")
        return 1

    H_eq = cases[0]["H"]
    phi_path = os.path.join(
        _PROJECT_ROOT, "DFT_data", "TB_pn_junction_2e19", "phi_qatk_atom_V.npy")
    phi_corr = None
    if os.path.isfile(phi_path):
        phi_atom = np.load(phi_path)
        phi_orb = np.repeat(phi_atom, 10)
        diag_H = np.real(np.diag(H_eq))
        phi_corr = float(np.corrcoef(diag_H, phi_orb)[0, 1])
        print("\n  corr(diag H_eq, phi_qatk_orb) = %.4f  (bare => |corr| << 1)" % phi_corr)

    print("\n  Pairwise H differences @ k=%s:" % kpt)
    report = {"kpoint": kpt, "cases": [], "pairwise": []}
    for c in cases:
        report["cases"].append({
            "label": c["label"],
            "hdf5": c["hdf5"],
            "max_S_minus_I": c["max_S_minus_I"],
            "max_S_offdiag": c["max_S_offdiag"],
        })

    for i, a in enumerate(cases):
        for b in cases[i + 1:]:
            st = _diff_stats(a["H"], b["H"])
            print("    %s vs %s: max|dH|=%.4e  diag=%.4e  offdiag=%.4e  mean_diag=%+.4f" % (
                a["label"], b["label"], st["max_abs"], st["max_diag_abs"],
                st["max_offdiag_abs"], st["mean_diag_real"]))
            report["pairwise"].append({
                "a": a["label"], "b": b["label"], **st})

    eq_v0 = next((p for p in report["pairwise"]
                  if p["a"] == "equilibrium_2e19" and p["b"] == "Vbias_p0p0000V"), None)
    eq_vp = next((p for p in report["pairwise"]
                  if p["a"] == "equilibrium_2e19" and p["b"] == "Vbias_p0p1000V"), None)

    bare_ok = (
        eq_v0 is not None
        and eq_v0["max_abs"] == 0.0
        and eq_vp is not None
        and eq_vp["max_offdiag_abs"] == 0.0
        and abs(eq_vp["max_diag_abs"] - 0.1) < 0.005
    )
    report["hamiltonian_type"] = "bare_tb_semiempirical"
    report["includes_hartree_phi"] = False
    report["includes_applied_bias_in_export"] = False
    report["note"] = (
        "calculateHamiltonianAndOverlap returns bare lead-bulk TB H(k). "
        "SCF Hartree phi and applied bias enter separately in NEGF "
        "(H_eff = H_bare + delta_phi). Do not export H from finite-bias "
        "HDF5 into H_device_kstack.npy; use the canonical bare export."
    )
    report["phi_diagonal_correlation"] = phi_corr
    report["verification_passed"] = bare_ok
    report["canonical_hdf5"] = HDF5_EQ
    report["canonical_output_dir"] = os.path.join(
        _PROJECT_ROOT, "DFT_data", "TB_pn_junction_2e19")

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n  verification_passed = %s" % bare_ok)
    print("  wrote %s" % OUT_JSON)
    return 0 if bare_ok else 1


if __name__ == "__main__":
    sys.exit(main() or 0)
