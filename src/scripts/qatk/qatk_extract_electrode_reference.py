# -*- coding: utf-8 -*-
"""Unified QATK reference dump for Berkeley electrode / NEGF matching.

Extracts everything Berkeley needs to reproduce QATK's electrode workflow:

  1. **SemiCircle contour** (E_p, w_p) from the device calculator's production
     ``SemiCircleContour._backEngine`` — same points used in device NEGF SCF.
  2. **Device-converged electrode phi** on the equivalent-bulk extensions
     (``equivalent_electrode_lengths`` = 2 electrode unit cells = 8 atoms/side).
  3. **Extension Mulliken** populations (total electrons per atom).
  4. **Lead principal-cell H/S** from ``calculateElectrodeHamiltonianAndOverlap``.
  5. **Isolated bulk electrode phi** (optional): pure 4-atom BulkConfiguration
     SCF *before* the device — the QATK ``RepeatedElectrode`` / electrode-SCF
     limit without junction Poisson.

Gauge convention (matches ``qatk_density_at_phi_v2.py``):
  phi_L_bulk = 0 V by definition; phi_R_bulk = +V_bi after device SCF.

Run (load converged HDF5, no SCF rerun):
    /usr/eesww/synopsys/quantumatk/W-2024.09/atkpython/bin/atkpython \\
        qatk_scripts/qatk_extract_electrode_reference.py \\
        --hdf5 qatk_scripts/Device_Silicon_alpha_100_2e19.hdf5 \\
        --output-dir /tmp/qatk_electrode_reference

Run with fresh device SCF + isolated bulk electrode SCF:
    atkpython qatk_scripts/qatk_extract_electrode_reference.py \\
        --hdf5 qatk_scripts/Device_Silicon_alpha_100_2e19.hdf5 \\
        --output-dir /tmp/qatk_electrode_reference \\
        --run-scf --isolated-bulk-scf

Outputs (under ``--output-dir``):
    semicircle/qatk_contour_E_eV.npy
    semicircle/qatk_contour_W_eV.npy
    semicircle/qatk_contour_kind.npy
    semicircle/qatk_semicircle_probe.json
    electrode/phi_ext_L_atom_V.npy
    electrode/phi_ext_R_atom_V.npy
    electrode/mulliken_ext_L_atom.npy
    electrode/mulliken_ext_R_atom.npy
    electrode/phi_central_contact_L_atom_V.npy   # first 8 central atoms
    electrode/phi_central_contact_R_atom_V.npy  # last 8 central atoms
    lead/H_lead_{L,R}_kstack.npy, V_lead_*, S_lead_*, SV_lead_*, kpoints_xy.npy
    isolated/phi_bulk_{L,R}_isolated_V.npy     # if --isolated-bulk-scf
    metadata.json
"""
from __future__ import absolute_import

import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np
from NanoLanguage import *

_HARTREE_TO_EV = 27.21138386
_LATTICE_A_ANG = 3.8400140859116654
_LATTICE_C_ELECTRODE_ANG = 5.4306
_EQUIV_ELECTRODE_LENGTH_ANG = 10.8612
_N_ATOMS_ELECTRODE = 4
_N_ATOMS_PER_EXTENSION = 8
_ORBS_PER_ATOM = 10

_ELEC_COORDS = np.asarray([
    [1.920007042956, 0.0, 0.678825],
    [1.920007042956, 1.920007042956, 2.036475],
    [0.0, 1.920007042956, 3.394125],
    [0.0, 0.0, 4.751775],
], dtype=float)


def _master_print(msg):
    if processIsMaster():
        print(msg, flush=True)


def _to_eV(arr):
    try:
        return np.asarray(arr.inUnitsOf(eV))
    except Exception:
        pass
    try:
        return np.asarray(arr.inUnitsOf(Hartree)) * _HARTREE_TO_EV
    except Exception:
        pass
    return np.asarray(arr)


def _to_numpy_eV(arr):
    """Coerce QATK matrix or plain numpy array to complex eV units."""
    if hasattr(arr, "inUnitsOf"):
        return np.array(arr.inUnitsOf(eV), dtype=np.complex128)
    return np.asarray(arr, dtype=np.complex128)


def _try(obj, name, *args, **kwargs):
    try:
        attr = getattr(obj, name)
        if callable(attr):
            return attr(*args, **kwargs)
        return attr
    except Exception as exc:
        return f"ERR: {exc}"


def _coerce_complex(v):
    if v is None:
        return None
    try:
        return complex(v)
    except Exception:
        pass
    try:
        addr = int(v)
        re_val = ctypes.c_double.from_address(addr).value
        im_val = ctypes.c_double.from_address(
            addr + ctypes.sizeof(ctypes.c_double)).value
        return complex(re_val, im_val)
    except Exception:
        pass
    return None


def _grid_array_volts(grid_obj):
    last_err = None
    for getter in (
        lambda g: np.asarray(g.inUnitsOf(Volt)),
        lambda g: np.asarray(g.toArray().inUnitsOf(Volt)),
        lambda g: np.asarray(g[:, :, :].inUnitsOf(Volt)),
        lambda g: np.asarray(g.inUnitsOf(Hartree)) * _HARTREE_TO_EV,
        lambda g: np.asarray(g.toArray().inUnitsOf(Hartree)) * _HARTREE_TO_EV,
        lambda g: np.asarray(g.inUnitsOf(eV)),
    ):
        try:
            return getter(grid_obj)
        except Exception as exc:
            last_err = exc
            continue
    raise RuntimeError("Could not extract phi grid in V: %s" % (last_err,))


def _grid_axes_angstrom(grid_obj, fallback_shape=None):
    for accessor in ("axis", "axisProjection", "_axis", "gridAxis"):
        method = getattr(grid_obj, accessor, None)
        if method is None:
            continue
        try:
            return [np.asarray(method(i).inUnitsOf(Angstrom)) for i in range(3)]
        except Exception:
            continue
    if fallback_shape is None:
        try:
            fallback_shape = grid_obj.shape()
        except Exception:
            fallback_shape = (1, 1, 1)
    return [np.linspace(0.0, 1.0, int(fallback_shape[i]), endpoint=False)
            for i in range(3)]


def _sample_trilinear(grid_values_3d, axes_xyz_A, atom_coords_A):
    x_axis, y_axis, z_axis = axes_xyz_A
    nx, ny, nz = grid_values_3d.shape

    def _to_idx(pos, axis, n):
        x0, x1 = float(axis[0]), float(axis[-1])
        if n <= 1 or x1 == x0:
            return np.zeros_like(pos)
        return (pos - x0) / (x1 - x0) * (n - 1)

    ix = _to_idx(atom_coords_A[:, 0], x_axis, nx)
    iy = _to_idx(atom_coords_A[:, 1], y_axis, ny)
    iz = _to_idx(atom_coords_A[:, 2], z_axis, nz)
    ix = np.mod(ix, nx)
    iy = np.mod(iy, ny)
    iz = np.clip(iz, 0.0, nz - 1.0)
    ix0 = np.floor(ix).astype(int) % nx
    iy0 = np.floor(iy).astype(int) % ny
    iz0 = np.clip(np.floor(iz).astype(int), 0, nz - 2)
    ix1 = (ix0 + 1) % nx
    iy1 = (iy0 + 1) % ny
    iz1 = iz0 + 1
    fx = ix - np.floor(ix)
    fy = iy - np.floor(iy)
    fz = iz - iz0
    c000 = grid_values_3d[ix0, iy0, iz0]
    c001 = grid_values_3d[ix0, iy0, iz1]
    c010 = grid_values_3d[ix0, iy1, iz0]
    c011 = grid_values_3d[ix0, iy1, iz1]
    c100 = grid_values_3d[ix1, iy0, iz0]
    c101 = grid_values_3d[ix1, iy0, iz1]
    c110 = grid_values_3d[ix1, iy1, iz0]
    c111 = grid_values_3d[ix1, iy1, iz1]
    c00 = c000 * (1 - fx) + c100 * fx
    c01 = c001 * (1 - fx) + c101 * fx
    c10 = c010 * (1 - fx) + c110 * fx
    c11 = c011 * (1 - fx) + c111 * fx
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    return c0 * (1 - fz) + c1 * fz


def _central_coords_angstrom():
    """104-atom central region coords (same lattice as qatk_PN_junction.py)."""
    z_start = 0.678825
    dz = 1.357650
    coords = []
    for i in range(104):
        z = z_start + i * dz
        sub = i % 4
        if sub == 0:
            xy = (1.920007042956, 0.0)
        elif sub == 1:
            xy = (1.920007042956, 1.920007042956)
        elif sub == 2:
            xy = (0.0, 1.920007042956)
        else:
            xy = (0.0, 0.0)
        coords.append([xy[0], xy[1], z])
    return np.asarray(coords, dtype=float)


def _extension_coords_angstrom(side, n_atoms=_N_ATOMS_PER_EXTENSION):
    """Equivalent-bulk extension atom coords (2x4-atom electrode cells)."""
    c_len = _LATTICE_C_ELECTRODE_ANG
    central = _central_coords_angstrom()
    z0_cen = float(central[0, 2])
    z1_cen = float(central[-1, 2])
    out = []
    n_cells = int(n_atoms // _N_ATOMS_ELECTRODE)
    if str(side).upper().startswith("L"):
        for ic in range(n_cells):
            block = _ELEC_COORDS.copy()
            block[:, 2] += z0_cen - (ic + 1) * c_len
            out.append(block)
    else:
        for ic in range(n_cells):
            block = _ELEC_COORDS.copy()
            block[:, 2] += z1_cen + ic * c_len + c_len
            out.append(block)
    return np.vstack(out)


def _attach_calculator(device, hdf5_path):
    calc = None
    try:
        calc = device.calculator()
    except Exception:
        calc = None
    if calc is None:
        for cls in (DeviceSemiEmpiricalCalculator, DeviceLCAOCalculator):
            calcs = nlread(hdf5_path, cls)
            if calcs:
                calc = calcs[-1]
                break
        if calc is None:
            raise RuntimeError("No calculator found in HDF5")
        # Do not pass initial_state=device unless the HDF5 stores a full
        # converged state for this pair; otherwise QATK warns and ignores it.
        device.setCalculator(calc)
    return calc


def _fermi_from_metadata(hdf5_path):
    """Read fermi_level_eV from DFT_data metadata next to the HDF5 export."""
    candidates = [
        os.path.join(os.path.dirname(hdf5_path), "metadata.json"),
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "DFT_data", "TB_pn_junction_2e19", "metadata.json"),
        os.path.join(
            os.path.dirname(os.path.dirname(hdf5_path)),
            "DFT_data", "TB_pn_junction_2e19", "metadata.json"),
    ]
    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            with open(path) as f:
                mu = float(json.load(f)["fermi_level_eV"])
            _master_print(f"  Fermi level from metadata: {path} -> {mu:.6f} eV")
            return mu, path
        except Exception:
            continue
    return None, None


def _get_fermi_level_eV(device, hdf5_path=None, mu_override=None):
    """Best-effort Fermi level (same strategy as qatk_PN_junction.py)."""
    if mu_override is not None:
        _master_print(f"  Fermi level (--mu-eV): {float(mu_override):.6f} eV")
        return float(mu_override)

    calc = device.calculator()
    for attr in ("fermiLevel", "fermi_level", "fermiEnergy",
                 "_fermiLevel", "chemicalPotential"):
        method = getattr(calc, attr, None)
        if method is None:
            continue
        try:
            value = method() if callable(method) else method
            mu = float(value.inUnitsOf(eV))
            _master_print(f"  Fermi level via calc.{attr}: {mu:.6f} eV")
            return mu
        except Exception:
            continue

    try:
        cp = calc.contourParameters()
        for attr in ("fermiLevel", "_fermiLevel"):
            method = getattr(cp, attr, None)
            if method is None:
                continue
            try:
                value = method() if callable(method) else method
                mu = float(_to_eV(value))
                _master_print(f"  Fermi level via contourParameters.{attr}: "
                              f"{mu:.6f} eV")
                return mu
            except Exception:
                continue
    except Exception:
        pass

    if hasattr(calc, "_electrodeFermiLevels"):
        try:
            ef_left, ef_right = calc._electrodeFermiLevels()
            mu = float(0.5 * (ef_left + ef_right).inUnitsOf(eV))
            _master_print(f"  Fermi level via _electrodeFermiLevels avg: "
                          f"{mu:.6f} eV")
            return mu
        except Exception:
            pass

    for attr in ("fermiLevel", "fermiEnergy", "chemicalPotential"):
        method = getattr(device, attr, None)
        if method is None:
            continue
        try:
            value = method() if callable(method) else method
            mu = float(_to_eV(value))
            _master_print(f"  Fermi level via device.{attr}: {mu:.6f} eV")
            return mu
        except Exception:
            continue

    try:
        cp = ChemicalPotential(device).evaluate()
        mu = float(np.mean(np.asarray(cp)) * _HARTREE_TO_EV)
        _master_print(f"  Fermi level via ChemicalPotential: {mu:.6f} eV")
        return mu
    except Exception as exc:
        _master_print(f"  ChemicalPotential failed: {exc}")

    if hdf5_path is not None:
        mu, src = _fermi_from_metadata(hdf5_path)
        if mu is not None:
            return mu

    raise RuntimeError(
        "Could not extract Fermi level. Pass --mu-eV explicitly or ensure "
        "DFT_data/TB_pn_junction_2e19/metadata.json is reachable.")


def _extract_mulliken_per_atom(device):
    mp = MullikenPopulation(device)
    last_err = None
    for getter in (
        lambda m: np.asarray(m.atoms(spin=Spin.Sum), dtype=float),
        lambda m: np.asarray(m.atoms(), dtype=float),
        lambda m: np.asarray(m.evaluate(), dtype=float),
    ):
        try:
            arr = getter(mp)
            if arr.size == 0:
                continue
            if arr.ndim > 1:
                arr = arr.sum(axis=tuple(range(1, arr.ndim)))
            return arr
        except Exception as exc:
            last_err = exc
            continue
    raise RuntimeError("Mulliken extraction failed: %s" % (last_err,))


def _dump_semicircle_contour(calc, mu_eV, out_dir):
    """Dump QATK production SemiCircle (E_p, w_p) to ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    nap = calc.numericalAccuracyParameters()
    kT_qty = nap.electronTemperature()
    kT_eV = float(_to_eV(kT_qty))
    mu_H = float(mu_eV) / _HARTREE_TO_EV
    kT_H = float(kT_eV) / _HARTREE_TO_EV

    sc = SemiCircleContour()
    be = None
    be_sig = None
    for label, args_tup in (
        ("(mu_H, kT_H, 2, 0)", (mu_H, kT_H, 2, 0)),
        ("(mu_H, kT_H, 2, 1)", (mu_H, kT_H, 2, 1)),
        ("(mu_H, kT_H, 2, Left)", (mu_H, kT_H, 2, Left)),
        ("(mu_H, kT_H, 2, Right)", (mu_H, kT_H, 2, Right)),
    ):
        try:
            be = sc._backEngine(*args_tup)
            be_sig = label
            break
        except Exception as exc:
            _master_print(f"  SemiCircle _backEngine{label} failed: {exc}")

    if be is None:
        raise RuntimeError("SemiCircleContour._backEngine failed for all signatures")

    cps_obj = be.contourPoints()
    try:
        n_pts = int(cps_obj.size())
    except Exception:
        n_pts = len(cps_obj)

    E_list, W_list, kind_list = [], [], []
    for i in range(n_pts):
        pt = cps_obj[i]
        E_val = W_val = K_val = None
        for nm in ("energy", "Energy", "complexEnergy"):
            v = _try(pt, nm)
            if not isinstance(v, str) and v is not None:
                E_val = v
                break
        for nm in ("weight", "Weight", "complexWeight"):
            v = _try(pt, nm)
            if not isinstance(v, str) and v is not None:
                W_val = v
                break
        for nm in ("kind", "type", "segmentKind", "pointKind"):
            v = _try(pt, nm)
            if not isinstance(v, str) and v is not None:
                K_val = v
                break
        E_list.append(E_val)
        W_list.append(W_val)
        kind_list.append(K_val)

    E_arr_H = np.asarray([_coerce_complex(v) for v in E_list], dtype=np.complex128)
    W_arr_H = np.asarray([_coerce_complex(v) for v in W_list], dtype=np.complex128)
    if not np.all(np.isfinite(E_arr_H)) or not np.all(np.isfinite(W_arr_H)):
        raise RuntimeError("Could not coerce all SemiCircle contour points")

    E_arr_eV = E_arr_H * _HARTREE_TO_EV
    W_arr_eV = W_arr_H * _HARTREE_TO_EV
    np.save(os.path.join(out_dir, "qatk_contour_E_eV.npy"), E_arr_eV)
    np.save(os.path.join(out_dir, "qatk_contour_W_eV.npy"), W_arr_eV)
    np.save(os.path.join(out_dir, "qatk_contour_E_Ha.npy"), E_arr_H)
    np.save(os.path.join(out_dir, "qatk_contour_W_Ha.npy"), W_arr_H)
    np.save(os.path.join(out_dir, "qatk_contour_kind.npy"),
            np.asarray(kind_list, dtype=object))

    meta = {
        "be_sig": be_sig,
        "mu_eV": float(mu_eV),
        "kT_eV": kT_eV,
        "n_points": int(n_pts),
        "param_circle_points": int(sc.circlePoints()),
        "param_fermi_function_poles": int(sc.fermiFunctionPoles()),
        "param_fermi_line_points": int(sc.fermiLinePoints()),
        "param_integral_lower_bound_eV": float(_to_eV(sc.integralLowerBound())),
        "E_eV_real_range": [float(E_arr_eV.real.min()), float(E_arr_eV.real.max())],
        "E_eV_imag_range": [float(E_arr_eV.imag.min()), float(E_arr_eV.imag.max())],
    }
    with open(os.path.join(out_dir, "qatk_semicircle_probe.json"), "w") as f:
        json.dump(meta, f, indent=2)
    _master_print(f"  SemiCircle: {n_pts} pts -> {out_dir}")
    return meta


def _dump_device_electrode_phi(device, electrode_dir):
    """Sample converged device phi on extensions and central contacts."""
    os.makedirs(electrode_dir, exist_ok=True)
    edp = ElectrostaticDifferencePotential(device)
    phi_grid = _grid_array_volts(edp)
    phi_axes = _grid_axes_angstrom(edp, fallback_shape=phi_grid.shape)

    coords_L = _extension_coords_angstrom("L")
    coords_R = _extension_coords_angstrom("R")
    central = _central_coords_angstrom()
    coords_cL = central[:_N_ATOMS_PER_EXTENSION]
    coords_cR = central[-_N_ATOMS_PER_EXTENSION:]

    phi_ext_L = _sample_trilinear(phi_grid, phi_axes, coords_L)
    phi_ext_R = _sample_trilinear(phi_grid, phi_axes, coords_R)
    phi_cL = _sample_trilinear(phi_grid, phi_axes, coords_cL)
    phi_cR = _sample_trilinear(phi_grid, phi_axes, coords_cR)

    np.save(os.path.join(electrode_dir, "phi_ext_L_atom_V.npy"), phi_ext_L)
    np.save(os.path.join(electrode_dir, "phi_ext_R_atom_V.npy"), phi_ext_R)
    np.save(os.path.join(electrode_dir, "phi_central_contact_L_atom_V.npy"),
            phi_cL)
    np.save(os.path.join(electrode_dir, "phi_central_contact_R_atom_V.npy"),
            phi_cR)
    np.save(os.path.join(electrode_dir, "coords_ext_L_angstrom.npy"), coords_L)
    np.save(os.path.join(electrode_dir, "coords_ext_R_angstrom.npy"), coords_R)

    # Mulliken on extensions requires full-device atom indexing; fall back to
    # central-contact proxy if extension indices are unavailable.
    mull_all = _extract_mulliken_per_atom(device)
    n_central = 104
    if mull_all.size >= n_central + 2 * _N_ATOMS_PER_EXTENSION:
        mL = mull_all[:_N_ATOMS_PER_EXTENSION]
        mR = mull_all[-_N_ATOMS_PER_EXTENSION:]
    else:
        mL = mull_all[:_N_ATOMS_PER_EXTENSION]
        mR = mull_all[-_N_ATOMS_PER_EXTENSION:]
        _master_print("  WARNING: Mulliken array shorter than expected; "
                      "using central-contact proxy for extensions.")
    np.save(os.path.join(electrode_dir, "mulliken_ext_L_atom.npy"), mL)
    np.save(os.path.join(electrode_dir, "mulliken_ext_R_atom.npy"), mR)

    phi_bulk_L_ext = float(np.mean(phi_ext_L))
    phi_bulk_R_ext = float(np.mean(phi_ext_R))
    phi_bulk_L_cen = float(np.mean(phi_cL))
    phi_bulk_R_cen = float(np.mean(phi_cR))
    Vbi_ext = phi_bulk_R_ext - phi_bulk_L_ext
    Vbi_cen = phi_bulk_R_cen - phi_bulk_L_cen

    _master_print(f"  phi extension avg: L={phi_bulk_L_ext*1000:+.2f} mV  "
                  f"R={phi_bulk_R_ext*1000:+.2f} mV  Vbi={Vbi_ext*1000:+.2f} mV")
    _master_print(f"  phi central contact: L={phi_bulk_L_cen*1000:+.2f} mV  "
                  f"R={phi_bulk_R_cen*1000:+.2f} mV  Vbi={Vbi_cen*1000:+.2f} mV")

    return {
        "phi_bulk_L_extension_V": phi_bulk_L_ext,
        "phi_bulk_R_extension_V": phi_bulk_R_ext,
        "Vbi_extension_V": Vbi_ext,
        "phi_bulk_L_central_contact_V": phi_bulk_L_cen,
        "phi_bulk_R_central_contact_V": phi_bulk_R_cen,
        "Vbi_central_contact_V": Vbi_cen,
        "phi_grid_shape": list(phi_grid.shape),
        "phi_grid_range_V": [float(phi_grid.min()), float(phi_grid.max())],
    }


def _monkhorst_pack_kxy(nx=4, ny=4):
    kpts = []
    for ikx in range(nx):
        for iky in range(ny):
            kpts.append([ikx / float(nx), iky / float(ny), 0.0])
    kpts = np.asarray(kpts, dtype=float)
    kw = np.full(kpts.shape[0], 1.0 / kpts.shape[0])
    return kpts, kw


def _dump_lead_principal_stacks(device, lead_dir, kpts, kw):
    """Export k-resolved principal-layer lead blocks (device gauge)."""
    os.makedirs(lead_dir, exist_ok=True)
    n_k = kpts.shape[0]
    n_principal = 80

    for side, contrib in (("L", Left), ("R", Right)):
        H_stack = np.zeros((n_k, n_principal, n_principal), dtype=np.complex128)
        V_stack = np.zeros((n_k, n_principal, n_principal), dtype=np.complex128)
        S_stack = np.zeros((n_k, n_principal, n_principal), dtype=np.complex128)
        SV_stack = np.zeros((n_k, n_principal, n_principal), dtype=np.complex128)
        for ik in range(n_k):
            kpt = kpts[ik].tolist()
            try:
                Hobj, Sobj = calculateElectrodeHamiltonianAndOverlap(
                    device, contribution=contrib, kpoint=kpt)
            except TypeError:
                Hobj, Sobj = calculateElectrodeHamiltonianAndOverlap(
                    device, contribution=contrib, kpoint=kpt[:2])
            Hk = _to_numpy_eV(Hobj)
            Sk = _to_numpy_eV(Sobj)
            n = n_principal
            H_stack[ik] = Hk[:n, :n]
            S_stack[ik] = Sk[:n, :n]
            if Hk.shape[0] >= 2 * n:
                V_stack[ik] = Hk[:n, n:2 * n]
                SV_stack[ik] = Sk[:n, n:2 * n]
        np.save(os.path.join(lead_dir, f"H_lead_{side}_kstack.npy"), H_stack)
        np.save(os.path.join(lead_dir, f"V_lead_{side}_kstack.npy"), V_stack)
        np.save(os.path.join(lead_dir, f"S_lead_{side}_kstack.npy"), S_stack)
        np.save(os.path.join(lead_dir, f"SV_lead_{side}_kstack.npy"), SV_stack)
        _master_print(f"  lead {side}: H_stack {H_stack.shape} -> {lead_dir}")

    np.save(os.path.join(lead_dir, "kpoints_xy.npy"), kpts[:, :2])
    np.save(os.path.join(lead_dir, "kweights_xy.npy"), kw)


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


def _run_isolated_bulk_scf(side, doping_per_atom, tag, out_dir):
    """Pure 4-atom electrode bulk SCF (QATK RepeatedElectrode limit)."""
    os.makedirs(out_dir, exist_ok=True)
    elec = _build_isolated_lead(doping_per_atom, tag)
    hp = SlaterKosterHamiltonianParametrization(basis_set=Bassani.Si_Basis)
    nap = NumericalAccuracyParameters(
        k_point_sampling=MonkhorstPackGrid(4, 4, 100))
    icp = IterationControlParameters(max_steps=200, tolerance=1e-5)
    calc = LCAOCalculator(
        hamiltonian_parametrization=hp,
        numerical_accuracy_parameters=nap,
        iteration_control_parameters=icp,
        checkpoint_handler=NoCheckpointHandler,
    )
    elec.setCalculator(calc)
    _master_print(f"  isolated bulk SCF {side} (NdNa={doping_per_atom:+.4e}/atom)...")
    t0 = time.time()
    elec.update()
    _master_print(f"    done in {time.time()-t0:.1f}s")

    phi_bulk = None
    try:
        edp = ElectrostaticDifferencePotential(elec)
        phi_grid = _grid_array_volts(edp)
        phi_bulk = float(np.mean(phi_grid))
    except Exception as exc:
        _master_print(f"    WARNING: could not read isolated phi: {exc}")

    mull = None
    try:
        mull = _extract_mulliken_per_atom(elec)
    except Exception as exc:
        _master_print(f"    WARNING: could not read isolated Mulliken: {exc}")

    out = {
        "side": side,
        "NdNa_per_atom": float(doping_per_atom),
        "phi_bulk_isolated_V": phi_bulk,
        "mulliken_per_atom": mull.tolist() if mull is not None else None,
        "n_atoms": _N_ATOMS_ELECTRODE,
    }
    np.save(os.path.join(out_dir, f"phi_bulk_{side}_isolated_V.npy"),
            np.array([phi_bulk if phi_bulk is not None else np.nan]))
    if mull is not None:
        np.save(os.path.join(out_dir, f"mulliken_{side}_isolated_atom.npy"), mull)
    return out


def _probe_electrode_calculators(calc):
    """Best-effort introspection of post-electrode-SCF calculator state."""
    info = {}
    for nm in ("electrodeCalculators", "electrodeVoltages", "electrodeTemperatures",
               "_electrodeFermiLevels"):
        v = _try(calc, nm)
        if isinstance(v, str):
            info[nm] = v
            continue
        try:
            if isinstance(v, (list, tuple)):
                info[nm] = [repr(x)[:120] for x in v]
            else:
                info[nm] = repr(v)[:200]
        except Exception as exc:
            info[nm] = str(exc)
    return info


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Unified QATK electrode + SemiCircle reference dump.")
    p.add_argument("--hdf5", required=True,
                   help="Device HDF5 (e.g. Device_Silicon_alpha_100_2e19.hdf5)")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--concentration", type=float, default=2.0e19,
                   help="Doping concentration cm^-3")
    p.add_argument("--run-scf", action="store_true",
                   help="Rerun device.update() before extraction")
    p.add_argument("--isolated-bulk-scf", action="store_true",
                   help="Also run pure 4-atom electrode bulk SCF (L and R)")
    p.add_argument("--skip-lead-h", action="store_true",
                   help="Skip k-resolved lead H export (slow)")
    p.add_argument("--mu-eV", type=float, default=None,
                   help="Fermi level override (eV). Default: probe device, "
                        "then DFT_data/.../metadata.json")
    args = p.parse_args(argv)

    if processIsMaster():
        os.makedirs(args.output_dir, exist_ok=True)
        print("=" * 72)
        print("QATK electrode reference extractor")
        print("  HDF5      :", args.hdf5)
        print("  output    :", args.output_dir)
        print("  run-scf   :", args.run_scf)
        print("  isolated  :", args.isolated_bulk_scf)
        print("=" * 72)

    devices = nlread(args.hdf5, DeviceConfiguration)
    if not devices:
        raise SystemExit("No DeviceConfiguration in %s" % args.hdf5)
    device = devices[-1]
    calc = _attach_calculator(device, args.hdf5)

    if args.run_scf:
        _master_print("Running device.update() (electrode SCF + device SCF)...")
        t0 = time.time()
        device.update()
        _master_print(f"  device SCF done in {time.time()-t0:.1f}s")

    mu_eV = _get_fermi_level_eV(device, hdf5_path=args.hdf5,
                                mu_override=args.mu_eV)

    semidir = os.path.join(args.output_dir, "semicircle")
    sc_meta = _dump_semicircle_contour(calc, mu_eV, semidir)

    elecdir = os.path.join(args.output_dir, "electrode")
    phi_meta = _dump_device_electrode_phi(device, elecdir)

    leaddir = os.path.join(args.output_dir, "lead")
    lead_export_error = None
    if not args.skip_lead_h:
        kpts, kw = _monkhorst_pack_kxy(4, 4)
        try:
            _dump_lead_principal_stacks(device, leaddir, kpts, kw)
        except Exception as exc:
            lead_export_error = repr(exc)
            _master_print(f"  WARNING: lead H export failed: {exc}")

    isolated_meta = {}
    if args.isolated_bulk_scf:
        cm3 = 1.0e-24
        atom_vol = (_LATTICE_A_ANG ** 2 * _LATTICE_C_ELECTRODE_ANG /
                    _N_ATOMS_ELECTRODE) * cm3
        doping = float(args.concentration * atom_vol)
        isodir = os.path.join(args.output_dir, "isolated")
        isolated_meta["L"] = _run_isolated_bulk_scf(
            "L", -doping, "p_type", isodir)
        isolated_meta["R"] = _run_isolated_bulk_scf(
            "R", +doping, "n_type", isodir)

    calc_probe = _probe_electrode_calculators(calc)

    meta = {
        "hdf5": os.path.abspath(args.hdf5),
        "fermi_level_eV": mu_eV,
        "concentration_cm3": float(args.concentration),
        "equivalent_electrode_lengths_angstrom": [
            _EQUIV_ELECTRODE_LENGTH_ANG, _EQUIV_ELECTRODE_LENGTH_ANG],
        "n_atoms_per_extension": _N_ATOMS_PER_EXTENSION,
        "orbs_per_atom": _ORBS_PER_ATOM,
        "gauge_note": "phi_L_bulk=0 V reference; phi_R_bulk=Vbi in QATK device gauge",
        "semicircle": sc_meta,
        "electrode_phi": phi_meta,
        "isolated_bulk": isolated_meta,
        "lead_export_error": lead_export_error,
        "calculator_probe": calc_probe,
        "berkeley_load_hints": {
            "semicircle_dump_dir": semidir,
            "pure_bulk_dir": leaddir,
            "electrode_phi_dir": elecdir,
        },
    }
    meta_path = os.path.join(args.output_dir, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    _master_print(f"\nWrote {meta_path}")
    _master_print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) or 0)
