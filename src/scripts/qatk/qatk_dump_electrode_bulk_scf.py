# -*- coding: utf-8 -*-
"""Run QATK isolated electrode bulk SCF and export reference for Berkeley.

This reproduces the QuantumATK ``RepeatedElectrode`` pre-device step:

  1. Build a 4-atom periodic bulk electrode (p-type L, n-type R).
  2. Run ``BulkConfiguration.update()`` (Poisson + GreensFunction SCF).
  3. Export converged ``phi``, Mulliken ``n(z)``, k-resolved ``P(k)``, ``H(k)``,
     ``S(k)``, and principal-layer blocks ``H00(k)``, ``V01(k)`` (80 orbitals).

Berkeley compares against this dump via
``tests/diagnostics/probe_electrode_bulk_scf_vs_qatk.py``.

Run (on a QATK machine)::

    atkpython scripts/qatk/qatk_dump_electrode_bulk_scf.py \\
        --output-dir /tmp/qatk_electrode_bulk_scf \\
        --kpoints-npy data/TB_pn_junction_2e19/kpoints_xy.npy

Optional device extension overlay (converged device, no SCF rerun)::

    atkpython scripts/qatk/qatk_dump_electrode_bulk_scf.py \\
        --output-dir /tmp/qatk_electrode_bulk_scf \\
        --hdf5 scripts/qatk/Device_Silicon_alpha_100_2e19.hdf5 \\
        --kpoints-npy data/TB_pn_junction_2e19/kpoints_xy.npy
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
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))

_LATTICE_A_ANG = 3.8400140859116654
_LATTICE_C_ELECTRODE_ANG = 5.4306
_N_ATOMS_ELECTRODE = 4
_N_ORBS_PER_ATOM = 10
_N_PER = _N_ATOMS_ELECTRODE * _N_ORBS_PER_ATOM          # 40
_N_PRINCIPAL = 2 * _N_PER                               # 80

_ELEC_COORDS = np.asarray([
    [1.920007042956, 0.0, 0.678825],
    [1.920007042956, 1.920007042956, 2.036475],
    [0.0, 1.920007042956, 3.394125],
    [0.0, 0.0, 4.751775],
], dtype=float)


def _master_print(msg):
    if processIsMaster():
        print(msg, flush=True)


def _to_numpy_eV(arr):
    if hasattr(arr, "inUnitsOf"):
        return np.array(arr.inUnitsOf(eV), dtype=np.complex128)
    return np.asarray(arr, dtype=np.complex128)


def _grid_array_volts(grid_obj):
    """Robust phi-grid extractor; mirrors qatk_PN_junction.py.

    Walks several QATK API spellings:
      * ``np.asarray(grid.inUnitsOf(Volt))`` — some versions implement
        ``__array__`` directly on the property object.
      * ``grid.<accessor>().inUnitsOf(Volt)`` for accessor in
        ``toArray|gridArrayValues|values|array``.
      * ``grid[:, :, :].inUnitsOf(Volt)`` (QATK 2023+ materialisation).
      * fall back to Hartree -> Volt.
    """
    last_err = None
    for getter in (lambda g: np.asarray(g.inUnitsOf(Volt)),):
        try:
            return getter(grid_obj)
        except Exception as exc:
            last_err = exc
    for attr in ("toArray", "gridArrayValues", "values", "array"):
        method = getattr(grid_obj, attr, None)
        if method is None:
            continue
        try:
            obj = method() if callable(method) else method
            return np.asarray(obj.inUnitsOf(Volt))
        except Exception as exc:
            last_err = exc
    try:
        sliced = grid_obj[:, :, :]
        return np.asarray(sliced.inUnitsOf(Volt))
    except Exception as exc:
        last_err = exc
    try:
        return np.asarray(grid_obj.inUnitsOf(Hartree)) * 27.21138386
    except Exception as exc:
        last_err = exc
    raise RuntimeError(f"Could not extract phi grid in V: {last_err}")


def _build_isolated_lead(doping_per_atom, tag):
    a_vec = [_LATTICE_A_ANG, 0.0, 0.0] * Angstrom
    b_vec = [0.0, _LATTICE_A_ANG, 0.0] * Angstrom
    c_vec = [0.0, 0.0, _LATTICE_C_ELECTRODE_ANG] * Angstrom
    elec = BulkConfiguration(
        bravais_lattice=UnitCell(a_vec, b_vec, c_vec),
        elements=[Silicon] * _N_ATOMS_ELECTRODE,
        cartesian_coordinates=_ELEC_COORDS * Angstrom,
    )
    elec.addTags(tag, list(range(_N_ATOMS_ELECTRODE)))
    elec.setExternalPotential(
        AtomicCompensationCharge([(tag, doping_per_atom)]))
    return elec


def _run_bulk_scf(elec, side, NdNa_per_atom):
    hp = SlaterKosterHamiltonianParametrization(basis_set=Bassani.Si_Basis)
    nap = NumericalAccuracyParameters(
        k_point_sampling=MonkhorstPackGrid(4, 4, 100))
    icp = IterationControlParameters(max_steps=200, tolerance=1e-5)
    # Bulk TB SCF in QATK V-2023.12: SemiEmpiricalCalculator, not
    # LCAOCalculator (which is the DFT one and rejects
    # hamiltonian_parametrization).
    calc = SemiEmpiricalCalculator(
        hamiltonian_parametrization=hp,
        numerical_accuracy_parameters=nap,
        iteration_control_parameters=icp,
        checkpoint_handler=NoCheckpointHandler,
    )
    elec.setCalculator(calc)
    _master_print(f"  [{side}] isolated bulk SCF (NdNa={NdNa_per_atom:+.4e}/atom)...")
    t0 = time.time()
    elec.update()
    _master_print(f"  [{side}] SCF done in {time.time()-t0:.1f}s")
    return elec


def _mulliken_per_atom(elec):
    mull = MullikenPopulation(elec)
    charges = np.asarray(mull.atoms(spin=Spin.Sum), dtype=float)
    return charges


def _phi_bulk_mean(elec):
    edp = ElectrostaticDifferencePotential(elec)
    phi_grid = _grid_array_volts(edp)
    return float(np.mean(phi_grid)), phi_grid


def _coerce_2d(arr, n_orb):
    arr = np.asarray(arr, dtype=np.complex128)
    if arr.ndim == 3:
        arr = arr[0] if arr.shape[0] in (1, 2) else arr[..., 0]
    if arr.shape != (n_orb, n_orb):
        raise ValueError(f"expected ({n_orb}, {n_orb}), got {arr.shape}")
    return arr


def _principal_blocks_from_bulk(elec, kpts):
    """Fourier kz -> real-space principal-cell H00(k), V01(k), S00(k), S01(k)."""
    n_k = kpts.shape[0]
    nz = 16
    kz_grid = np.arange(nz) / float(nz)

    H_lead = np.zeros((n_k, _N_PRINCIPAL, _N_PRINCIPAL), dtype=np.complex128)
    V_lead = np.zeros((n_k, _N_PRINCIPAL, _N_PRINCIPAL), dtype=np.complex128)
    S_lead = np.zeros((n_k, _N_PRINCIPAL, _N_PRINCIPAL), dtype=np.complex128)
    SV_lead = np.zeros((n_k, _N_PRINCIPAL, _N_PRINCIPAL), dtype=np.complex128)

    for ik in range(n_k):
        kx, ky = float(kpts[ik, 0]), float(kpts[ik, 1])
        H_at_kz = np.zeros((nz, _N_PER, _N_PER), dtype=np.complex128)
        S_at_kz = np.zeros((nz, _N_PER, _N_PER), dtype=np.complex128)
        for iz, kz in enumerate(kz_grid):
            kpt = (kx, ky, kz)
            H_arr, S_arr = calculateHamiltonianAndOverlap(elec, kpoint=kpt)
            H_at_kz[iz] = _coerce_2d(_to_numpy_eV(H_arr), _N_PER)
            S_at_kz[iz] = _coerce_2d(_to_numpy_eV(S_arr), _N_PER)
        H_R0 = H_at_kz.mean(axis=0)
        H_R1 = (H_at_kz * np.exp(-2j * np.pi * kz_grid[:, None, None])).mean(axis=0)
        S_R0 = S_at_kz.mean(axis=0)
        S_R1 = (S_at_kz * np.exp(-2j * np.pi * kz_grid[:, None, None])).mean(axis=0)

        alpha_H = np.zeros((_N_PRINCIPAL, _N_PRINCIPAL), dtype=np.complex128)
        alpha_H[:_N_PER, :_N_PER] = H_R0
        alpha_H[_N_PER:, _N_PER:] = H_R0
        alpha_H[:_N_PER, _N_PER:] = H_R1
        alpha_H[_N_PER:, :_N_PER] = H_R1.conj().T
        Vp_H = np.zeros((_N_PRINCIPAL, _N_PRINCIPAL), dtype=np.complex128)
        Vp_H[_N_PER:, :_N_PER] = H_R1

        alpha_S = np.zeros((_N_PRINCIPAL, _N_PRINCIPAL), dtype=np.complex128)
        alpha_S[:_N_PER, :_N_PER] = S_R0
        alpha_S[_N_PER:, _N_PER:] = S_R0
        alpha_S[:_N_PER, _N_PER:] = S_R1
        alpha_S[_N_PER:, :_N_PER] = S_R1.conj().T
        Vp_S = np.zeros((_N_PRINCIPAL, _N_PRINCIPAL), dtype=np.complex128)
        Vp_S[_N_PER:, :_N_PER] = S_R1

        H_lead[ik] = alpha_H
        V_lead[ik] = Vp_H
        S_lead[ik] = alpha_S
        SV_lead[ik] = Vp_S

    return H_lead, V_lead, S_lead, SV_lead


def _density_matrix_kstack(elec, kpts):
    """k-resolved DM and H/S at kz=0 (transverse BZ slice)."""
    n_k = kpts.shape[0]
    P_stack = np.zeros((n_k, _N_PER, _N_PER), dtype=np.complex128)
    H_stack = np.zeros((n_k, _N_PER, _N_PER), dtype=np.complex128)
    S_stack = np.zeros((n_k, _N_PER, _N_PER), dtype=np.complex128)
    for ik in range(n_k):
        kx, ky = float(kpts[ik, 0]), float(kpts[ik, 1])
        kpt = (kx, ky, 0.0)
        try:
            P = calculateDensityMatrix(elec, kpoint=kpt)
        except TypeError:
            P = calculateDensityMatrix(elec, kpoint=list(kpt))
        H_arr, S_arr = calculateHamiltonianAndOverlap(elec, kpoint=kpt)
        P_stack[ik] = _coerce_2d(_to_numpy_eV(P), _N_PER)
        H_stack[ik] = _coerce_2d(_to_numpy_eV(H_arr), _N_PER)
        S_stack[ik] = _coerce_2d(_to_numpy_eV(S_arr), _N_PER)
        tr = float(np.real(np.trace(P_stack[ik] @ S_stack[ik])))
        if processIsMaster() and ik == 0:
            _master_print(f"  k=0 Tr(P S) = {tr:.6f} e")
    return P_stack, H_stack, S_stack


def _dump_side(side, NdNa_per_atom, tag, out_dir, kpts, kw):
    os.makedirs(out_dir, exist_ok=True)
    elec = _build_isolated_lead(NdNa_per_atom, tag)
    elec = _run_bulk_scf(elec, side, NdNa_per_atom)

    phi_bulk, _phi_grid = _phi_bulk_mean(elec)
    mull = _mulliken_per_atom(elec)
    _master_print(f"  [{side}] phi_bulk = {phi_bulk*1000:+.3f} mV, "
                  f"n_mean = {mull.mean():.6f} e/atom")

    P_stack, H_unit_stack, S_unit_stack = _density_matrix_kstack(elec, kpts)
    H_lead, V_lead, S_lead, SV_lead = _principal_blocks_from_bulk(elec, kpts)

    np.save(os.path.join(out_dir, "phi_bulk_V.npy"), np.array([phi_bulk]))
    np.save(os.path.join(out_dir, "mulliken_per_atom.npy"), mull)
    np.save(os.path.join(out_dir, "NdNa_per_atom.npy"), np.array([NdNa_per_atom]))
    np.save(os.path.join(out_dir, "density_matrix_kstack.npy"), P_stack)
    np.save(os.path.join(out_dir, "H_unit_kstack.npy"), H_unit_stack)
    np.save(os.path.join(out_dir, "S_unit_kstack.npy"), S_unit_stack)
    np.save(os.path.join(out_dir, f"H_lead_{side}_kstack.npy"), H_lead)
    np.save(os.path.join(out_dir, f"V_lead_{side}_kstack.npy"), V_lead)
    np.save(os.path.join(out_dir, f"S_lead_{side}_kstack.npy"), S_lead)
    np.save(os.path.join(out_dir, f"SV_lead_{side}_kstack.npy"), SV_lead)
    np.save(os.path.join(out_dir, "kpoints_xy.npy"), kpts[:, :2])
    np.save(os.path.join(out_dir, "kweights_xy.npy"), kw)

    return {
        "side": side,
        "NdNa_per_atom": float(NdNa_per_atom),
        "phi_bulk_V": float(phi_bulk),
        "mulliken_mean": float(mull.mean()),
        "mulliken_per_atom": mull.tolist(),
        "n_atoms": _N_ATOMS_ELECTRODE,
        "n_orbs_unit": _N_PER,
        "n_orbs_principal": _N_PRINCIPAL,
        "n_k": int(kpts.shape[0]),
    }


def _dump_device_extension(hdf5_path, out_dir):
    """Optional: extension phi/n from converged device HDF5."""
    os.makedirs(out_dir, exist_ok=True)
    devices = nlread(hdf5_path, DeviceConfiguration)
    if not devices:
        raise SystemExit(f"No DeviceConfiguration in {hdf5_path}")
    device = devices[-1]
    calc = None
    try:
        calc = device.calculator()
    except Exception:
        calc = None
    if calc is None:
        calcs = nlread(hdf5_path, DeviceSemiEmpiricalCalculator)
        if not calcs:
            raise SystemExit("No calculator in HDF5")
        device.setCalculator(calcs[-1], initial_state=device)

    phi_atom = np.load(os.path.join(
        _PROJECT_ROOT, "data", "TB_pn_junction_2e19", "phi_qatk_atom_V.npy"))
    mull = np.load(os.path.join(
        _PROJECT_ROOT, "data", "TB_pn_junction_2e19",
        "mulliken_qatk_per_atom.npy"))
    np.save(os.path.join(out_dir, "phi_ext_L_atom_V.npy"), phi_atom[:8])
    np.save(os.path.join(out_dir, "phi_ext_R_atom_V.npy"), phi_atom[-8:])
    np.save(os.path.join(out_dir, "mulliken_ext_L_atom.npy"), mull[:8])
    np.save(os.path.join(out_dir, "mulliken_ext_R_atom.npy"), mull[-8:])
    return {
        "phi_L_ext_mean_V": float(phi_atom[:8].mean()),
        "phi_R_ext_mean_V": float(phi_atom[-8:].mean()),
        "n_L_ext_mean": float(mull[:8].mean()),
        "n_R_ext_mean": float(mull[-8:].mean()),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--concentration", type=float, default=2.0e19,
                   help="Doping cm^-3")
    p.add_argument("--kpoints-npy", required=True,
                   help="Transverse k-grid (n_k, 2 or 3) matching device TB")
    p.add_argument("--hdf5", default=None,
                   help="Optional device HDF5 for extension phi/n overlay")
    args = p.parse_args(argv)

    if not processIsMaster():
        return 0

    kpts = np.load(args.kpoints_npy).astype(float)
    if kpts.ndim != 2 or kpts.shape[1] < 2:
        raise SystemExit("kpoints-npy must have shape (n_k, 2+) ")
    if kpts.shape[1] == 2:
        kpts = np.column_stack([kpts, np.zeros(kpts.shape[0])])
    kw = np.full(kpts.shape[0], 1.0 / kpts.shape[0])

    cm3 = 1.0e-24
    atom_vol = (_LATTICE_A_ANG ** 2 * _LATTICE_C_ELECTRODE_ANG /
                _N_ATOMS_ELECTRODE) * cm3
    doping = float(args.concentration * atom_vol)

    print("=" * 72)
    print("QATK isolated electrode bulk SCF reference dump")
    print(f"  output    : {args.output_dir}")
    print(f"  doping    : {doping:+.6e} e/atom (n-side magnitude)")
    print(f"  k-points  : {kpts.shape[0]}")
    print("=" * 72)

    os.makedirs(args.output_dir, exist_ok=True)
    meta_sides = {}
    for side, sign, tag in (("L", -1.0, "p_type"), ("R", +1.0, "n_type")):
        side_dir = os.path.join(args.output_dir, side)
        meta_sides[side] = _dump_side(
            side, sign * doping, tag, side_dir, kpts, kw)

    ext_meta = None
    if args.hdf5:
        ext_meta = _dump_device_extension(
            args.hdf5, os.path.join(args.output_dir, "device_extension"))

    meta = {
        "script": "qatk_dump_electrode_bulk_scf.py",
        "concentration_cm3": float(args.concentration),
        "doping_magnitude_e_per_atom": float(doping),
        "kpoints_file": os.path.abspath(args.kpoints_npy),
        "sides": meta_sides,
        "device_extension": ext_meta,
        "berkeley_probe": (
            "PYTHONPATH=. python tests/diagnostics/"
            "probe_electrode_bulk_scf_vs_qatk.py "
            f"--qatk-dir {args.output_dir}"),
    }
    meta_path = os.path.join(args.output_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\nWrote {meta_path}")
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
