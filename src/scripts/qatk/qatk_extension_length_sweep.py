# -*- coding: utf-8 -*-
"""Does QATK's uniform doped-bulk space-charge region track the electrode
extension length?  (Reverse-engineering the flat-region modification.)

Baseline device uses equivalent_electrode_lengths = 10.8612 Ang = 2 electrode
cells = 8 atoms/side (n_lead_orbitals = 80).  We rebuild + re-SCF the SAME
104-atom 2e19 PN central region with the extension set to k electrode cells
(k = 1,2,3,4 -> 4,8,12,16 atoms/side) and extract n(z) each time.

Prediction:
  * BC artifact  -> the uniform (unscreened, bulk) space-charge region near each
    contact grows exactly with the extension length; interior (depletion)
    n(z) is unchanged.
  * Physical     -> n(z) is independent of the extension length.

Per run we save per-atom charge (spin-summed diag, NO x2) and PSD stats.

Run (needs license; ~2-3 min per k)::

    /usr/eesww/synopsys/quantumatk/V-2023.12/bin/atkpython \\
        scripts/qatk/qatk_extension_length_sweep.py \\
        --output-dir /tmp/qatk_ext_sweep --cells 1 2 3 4
"""
from __future__ import absolute_import

import argparse
import json
import os
import sys
import time

import numpy as np
from NanoLanguage import *  # noqa: F401,F403

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import qatk_pn_ozaki_scf as base  # noqa: E402
from qatk_pn_ozaki_scf import _build_calculator  # noqa: E402


def _mp(m):
    if processIsMaster():  # noqa: F405
        print(m, flush=True)


def _build_device_ext(concentration_cm3, ext_len_ang):
    """Same 104-atom PN device as base._build_device, but with a chosen
    equivalent_electrode_lengths (extension length, Angstrom)."""
    central_coords = base._build_central_coords()
    elec_coords = base._build_electrode_coords()
    doping = float(concentration_cm3 * base._ATOM_VOLUME_CM3)
    a = [base._LATTICE_A_ANG, 0.0, 0.0] * Angstrom  # noqa: F405
    b = [0.0, base._LATTICE_A_ANG, 0.0] * Angstrom  # noqa: F405
    c_e = [0.0, 0.0, base._LATTICE_C_ELECTRODE_ANG] * Angstrom  # noqa: F405
    c_c = [0.0, 0.0, base._LATTICE_C_CENTRAL_ANG] * Angstrom  # noqa: F405
    ne = base._N_ATOMS_ELECTRODE
    si4 = [Silicon] * ne                       # noqa: F405
    sic = [Silicon] * len(central_coords)      # noqa: F405

    le = BulkConfiguration(bravais_lattice=UnitCell(a, b, c_e), elements=si4,  # noqa: F405
                           cartesian_coordinates=elec_coords * Angstrom)       # noqa: F405
    le.addTags("p_type", list(range(ne)))
    le.setExternalPotential(AtomicCompensationCharge([("p_type", -doping)]))   # noqa: F405
    re = BulkConfiguration(bravais_lattice=UnitCell(a, b, c_e), elements=si4,  # noqa: F405
                           cartesian_coordinates=elec_coords * Angstrom)       # noqa: F405
    re.addTags("n_type", list(range(ne)))
    re.setExternalPotential(AtomicCompensationCharge([("n_type", doping)]))    # noqa: F405
    cen = BulkConfiguration(bravais_lattice=UnitCell(a, b, c_c), elements=sic,  # noqa: F405
                            cartesian_coordinates=central_coords * Angstrom)    # noqa: F405
    cen.addTags("p_type", list(range(0, 52)))
    cen.addTags("n_type", list(range(52, 104)))
    cen.setExternalPotential(AtomicCompensationCharge(  # noqa: F405
        [("p_type", -doping), ("n_type", doping)]))
    dev = DeviceConfiguration(  # noqa: F405
        cen, [le, re],
        equivalent_electrode_lengths=[ext_len_ang, ext_len_ang] * Angstrom,  # noqa: F405
        transverse_electrode_repetitions=[[1, 1], [1, 1]],
    )
    return dev


def _n_per_atom(device, kpts, kw):
    """Spin-summed per-atom charge (diag of DM; NO x2) + occ-eig PSD stats."""
    opa = 10
    n_k = kpts.shape[0]
    # size probe
    P0 = np.asarray(calculateDensityMatrix(device, kpoint=kpts[0].tolist()))  # noqa: F405
    if P0.ndim == 3:
        P0 = P0.sum(axis=0) if P0.shape[0] in (1, 2) else P0[..., 0]
    n_orb = P0.shape[0]
    n_atoms = n_orb // opa
    diag_ksum = np.zeros(n_orb, dtype=float)
    Psum = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for ik in range(n_k):
        Pk = np.asarray(calculateDensityMatrix(device, kpoint=kpts[ik].tolist()))  # noqa: F405
        if Pk.ndim == 3:
            Pk = Pk.sum(axis=0) if Pk.shape[0] in (1, 2) else Pk[..., 0]
        diag_ksum += float(kw[ik]) * np.real(np.diag(Pk))
        Psum += float(kw[ik]) * Pk
    per_atom = diag_ksum.reshape(n_atoms, opa).sum(1)
    w = np.linalg.eigvalsh(0.5 * (Psum + Psum.conj().T))
    return per_atom, {"min_occ": float(w.min()), "max_occ": float(w.max()),
                      "neg_weight": float(np.sum(np.where(w < 0, -w, 0)))}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="/tmp/qatk_ext_sweep")
    p.add_argument("--ref-dir",
                   default="data/TB_pn_junction_2e19_ozakiM64")
    p.add_argument("--cells", type=int, nargs="+", default=[1, 2, 3, 4],
                   help="extension length in electrode cells (4 atoms each)")
    p.add_argument("--concentration", type=float, default=2.0e19)
    p.add_argument("--ozaki-poles", type=int, default=64)
    args = p.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    kpts = np.load(os.path.join(args.ref_dir, "kpoints_xy.npy")).astype(float)
    kw = np.load(os.path.join(args.ref_dir, "kweights_xy.npy")).astype(float)
    kw = kw / kw.sum()
    cell = base._LATTICE_C_ELECTRODE_ANG
    dz = 1.357650

    _mp("=" * 70)
    _mp("Extension-length sweep  (cell=%.4f Ang = 4 atoms)" % cell)
    _mp("=" * 70)

    summary = {}
    for k in args.cells:
        L = k * cell
        n_ext_atoms = 4 * k
        _mp("\n--- extension = %d cells = %.4f Ang = %d atoms/side ---"
            % (k, L, n_ext_atoms))
        try:
            dev = _build_device_ext(args.concentration, L)
            dev.setCalculator(_build_calculator(ozaki_poles=args.ozaki_poles,
                                                max_steps=200, tol=1e-5))
            t0 = time.time()
            dev.update()
            _mp("  SCF converged in %.1f s" % (time.time() - t0))
            per_atom, occ = _n_per_atom(dev, kpts, kw)
        except Exception as exc:
            _mp("  FAILED: %s" % exc)
            summary["cells_%d" % k] = {"error": str(exc)}
            continue
        sc = 1000.0 * (per_atom - 4.0)  # space charge, me/atom
        if processIsMaster():
            np.save(os.path.join(args.output_dir, "n_per_atom_cells%d.npy" % k),
                    per_atom)
        # how far does the uniform (|sc| near dopant, low-variance) region reach?
        _mp("  occ eig [%.4f, %.4f], neg weight %.3f e" %
            (occ["min_occ"], occ["max_occ"], occ["neg_weight"]))
        _mp("  space charge me/atom: contact L=%.3f  a8=%.3f  a16=%.3f  "
            "junction=%.3f" % (sc[0], sc[min(8, len(sc)-1)],
                               sc[min(16, len(sc)-1)], sc[len(sc)//2]))
        summary["cells_%d" % k] = {
            "ext_len_ang": L, "n_ext_atoms": n_ext_atoms,
            "occ": occ,
            "space_charge_me": sc.tolist(),
        }

    if processIsMaster():
        with open(os.path.join(args.output_dir, "sweep_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        _mp("\nWrote %s" % os.path.join(args.output_dir, "sweep_summary.json"))
        _mp("dz=%.5f Ang/atom; compare uniform-region extent to n_ext_atoms" % dz)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
