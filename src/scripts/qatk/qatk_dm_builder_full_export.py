#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Comprehensive QATK export for reverse-engineering the equilibrium DM builder.

Uses **available** W-2024.09 APIs (from ``qatk_inspect_density_api.py``):

  * ``calculateDensityMatrix``, ``calculateHamiltonianAndOverlap``
  * ``calculateSelfEnergy``, ``calculateRetardedGreenFunction``
  * ``calculateGreenFunctionComponent`` → QATK ``G·Γ·G†`` per lead (Left/Right)
  * ``MullikenPopulation``

**Not available** in this build (skipped): ``calculateSpectralDensityMatrix``,
``calculateAdvancedGreenFunction``, ``calculateLesserGreenFunction``.

Writes ``<output-dir>/`` — see ``metadata.json`` for comparison norms.

Run::

    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \\
        scripts/qatk/qatk_dm_builder_full_export.py \\
        --reference-dir tests/diagnostics/intrinsic_qatk \\
        --output-dir tests/diagnostics/intrinsic_qatk_dm_full_k0

Smoke::

    ... --pole-stop 4

Berkeley compare::

    PYTHONPATH=.:negf:poisson python tests/diagnostics/probe_qatk_full_export.py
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
_SRC_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from qatk_pn_ozaki_scf import _build_calculator, _build_device, _to_numpy  # noqa: E402
from qatk_ozaki_weights import KT_EV, load_contour_from_reference  # noqa: E402

_HARTREE_TO_EV = 27.211386245988


def _spin_summed(arr):
    a = np.asarray(arr, dtype=np.complex128)
    if a.ndim == 3:
        return a.sum(axis=0) if a.shape[0] in (1, 2) else a[..., 0]
    return a


def _to_numpy_eV(x):
    if hasattr(x, "inUnitsOf"):
        return np.asarray(x.inUnitsOf(eV), dtype=np.complex128)
    return np.asarray(x, dtype=np.complex128)


def _to_numpy_overlap(x):
    try:
        return np.asarray(x.toArray(), dtype=np.complex128)
    except Exception:
        return np.asarray(x, dtype=np.complex128)


def _to_numpy_inv_eV(x):
    try:
        arr = np.asarray(x.toArray(), dtype=np.complex128)
    except Exception:
        arr = np.asarray(x, dtype=np.complex128)
    return arr / _HARTREE_TO_EV


def _gfc_to_numpy(x):
    """``calculateGreenFunctionComponent`` → numpy in 1/eV (QATK inverse-energy units)."""
    if hasattr(x, "inUnitsOf"):
        try:
            return np.asarray(x.inUnitsOf(eV), dtype=np.complex128)
        except Exception:
            try:
                return np.asarray(x.inUnitsOf(1 / eV), dtype=np.complex128)
            except Exception:
                pass
    try:
        arr = np.asarray(x.toArray(), dtype=np.complex128)
    except Exception:
        arr = np.asarray(x, dtype=np.complex128)
    return arr / _HARTREE_TO_EV


def _gfc_doc_left(G, sL, n_lead):
    """QATK manual recipe for Left: ``G[:,:n] @ Γ @ G†[:n,:]`` (no 2π)."""
    g = 1j * (sL - sL.conj().T)
    return G[:, :n_lead] @ g @ G.conj().T[:n_lead, :]


def _gfc_doc_right(G, sR, n_lead):
    """Right-lead analogue: ``G[:,-n:] @ Γ @ G†[-n:,:]``."""
    g = 1j * (sR - sR.conj().T)
    return G[:, -n_lead:] @ g @ G.conj().T[-n_lead:, :]


def _manual_rho_meir_wingreen(G, Gamma, side, n_lead):
    """Textbook ``G Γ G† / (2π)`` with embedded lead Γ (Berkeley transport convention)."""
    return _manual_rho_lead(G, Gamma, side, n_lead)


def _pole_energy(z_complex):
    z = complex(z_complex)
    return float(z.real) * eV, max(float(z.imag), 1e-15) * eV


def _green_manual(z, H, S, sL, sR, n_lead):
    n = H.shape[0]
    A = complex(z) * S - H
    A[:n_lead, :n_lead] -= sL
    A[-n_lead:, -n_lead:] -= sR
    return np.linalg.inv(A)


def _embed_gamma(n_orb, n_lead, sL, sR):
    G = np.zeros((n_orb, n_orb), dtype=np.complex128)
    G[:n_lead, :n_lead] = 1j * (sL - sL.conj().T)
    G[-n_lead:, -n_lead:] = 1j * (sR - sR.conj().T)
    return G


def _manual_rho_lead(G, Gamma, side, n_lead):
    n = G.shape[0]
    Gam = np.zeros_like(Gamma)
    if side == "L":
        Gam[:n_lead, :n_lead] = Gamma[:n_lead, :n_lead]
    else:
        Gam[-n_lead:, -n_lead:] = Gamma[-n_lead:, -n_lead:]
    return G @ Gam @ G.conj().T / (2.0 * np.pi)


def _load_contour(ref_dir, ozaki_poles, fermi_eV):
    return load_contour_from_reference(ref_dir, ozaki_poles, fermi_eV, KT_EV)


_HARTREE_TO_EV = 27.211386245988


def _load_scf_H_S_sigma(ref_dir, ik, n_lead):
    """Converged SCF ``H_device_kstack_DM`` + cached ``qatk_sigma`` (Berkeley gauge)."""
    meta_path = os.path.join(ref_dir, "metadata.json")
    meta = {}
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    H = np.load(os.path.join(ref_dir, "H_device_kstack_DM.npy")).astype(np.complex128)
    units = str(meta.get("hamiltonian_units", ""))
    if "Hartree" in units or float(np.max(np.abs(H))) < 3.0:
        H = H * _HARTREE_TO_EV
    S = np.load(os.path.join(ref_dir, "S_device_kstack_DM.npy")).astype(np.complex128)
    sigL = np.load(os.path.join(ref_dir, "qatk_sigma_L.npy"))[ik]
    sigR = np.load(os.path.join(ref_dir, "qatk_sigma_R.npy"))[ik]
    phi_path = os.path.join(ref_dir, "phi_qatk_atom_V.npy")
    shift = 0.0
    if os.path.isfile(phi_path):
        phi = np.load(phi_path)
        Vbi = float(phi[-8:].mean() - phi[:8].mean())
        shift = -0.5 * Vbi
    Hk = H[ik].copy()
    n = Hk.shape[0]
    Hk[np.arange(n), np.arange(n)] -= shift
    return Hk, S[ik], sigL, sigR, shift, meta


def _arc_from_poles(H, S, sigL_poles, sigR_poles, cE, cw, n_lead):
    M_acc = np.zeros((H.shape[0], H.shape[0]), dtype=np.complex128)
    for ip, z in enumerate(cE):
        sL = sigL_poles[ip]
        sR = sigR_poles[ip]
        M_acc += complex(cw[ip]) * _green_manual(z, H, S, sL, sR, n_lead)
    arc_spin = (M_acc.conj().T - M_acc) / (2.0 * np.pi * 1j)
    return 2.0 * arc_spin + np.linalg.inv(S)


def main(argv=None):
    p = argparse.ArgumentParser(description="QATK DM-builder full export")
    p.add_argument("--reference-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--concentration", type=float, default=0.0)
    p.add_argument("--ozaki-poles", type=int, default=64)
    p.add_argument("--k-index", type=int, default=0)
    p.add_argument("--fermi-eV", type=float, default=0.5786711605941421)
    p.add_argument("--pole-start", type=int, default=0)
    p.add_argument("--pole-stop", type=int, default=None)
    p.add_argument("--mu0-R-eV", type=float, default=1.0e4)
    p.add_argument("--overlap-tol", type=float, default=1e-12)
    p.add_argument("--save-full-G-stack", action="store_true")
    p.add_argument("--save-full-gfc-stacks", action="store_true",
                   help="full-device G·Γ·G† per pole (large)")
    p.add_argument("--use-scf-kstack", action="store_true",
                   help="use converged H_device_kstack_DM + qatk_sigma from "
                        "reference-dir (not live calculateHamiltonianAndOverlap)")
    p.add_argument("--all-k", action="store_true",
                   help="build P_from_arc for every k; write "
                        "P_from_arc_scf_kstack.npy")
    args = p.parse_args(argv)

    ref_dir = os.path.abspath(args.reference_dir)
    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    probe_log = {
        "qatk_version": "W-2024.09",
        "available": [
            "calculateDensityMatrix",
            "calculateHamiltonianAndOverlap",
            "calculateSelfEnergy",
            "calculateRetardedGreenFunction",
            "calculateGreenFunctionComponent",
            "MullikenPopulation",
        ],
        "missing": [
            "calculateSpectralDensityMatrix",
            "calculateAdvancedGreenFunction",
            "calculateLesserGreenFunction",
        ],
    }

    kpts = np.load(os.path.join(ref_dir, "kpoints_xy.npy"))
    k_indices = list(range(kpts.shape[0])) if args.all_k else [int(args.k_index)]
    ik = k_indices[0]
    kpt = tuple(float(x) for x in kpts[ik])
    meta_path = os.path.join(ref_dir, "metadata.json")
    ref_meta = {}
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            ref_meta = json.load(f)
    if "fermi_level_eV" in ref_meta:
        args.fermi_eV = float(ref_meta["fermi_level_eV"])

    n_lead = 80
    meta_sig = os.path.join(ref_dir, "qatk_sigma_meta.json")
    if os.path.isfile(meta_sig):
        with open(meta_sig) as f:
            n_lead = int(json.load(f).get("n_lead", n_lead))
    n_2pl = 2 * n_lead
    sl2 = np.s_[:n_2pl, :n_2pl]

    cE_all, cw_berk, _cw_file = _load_contour(ref_dir, args.ozaki_poles, args.fermi_eV)
    n_E_total = min(int(args.ozaki_poles), cE_all.size)
    p0 = max(0, int(args.pole_start))
    p1 = int(args.pole_stop) if args.pole_stop is not None else n_E_total
    p1 = min(p1, n_E_total)
    pole_ix = np.arange(p0, p1, dtype=int)
    cE = cE_all[pole_ix]
    cw = cw_berk[pole_ix]
    n_p = pole_ix.size

    phi_path = os.path.join(ref_dir, "phi_qatk_atom_V.npy")
    phi_atom = np.load(phi_path) if os.path.isfile(phi_path) else np.zeros(104)

    if processIsMaster():
        print("=" * 76)
        print("QATK DM-builder full export")
        print("=" * 76)
        print("  output : %s" % out_dir)
        print("  k      : %d  %s" % (ik, kpt))
        print("  poles  : %d..%d of %d" % (p0, p1, n_E_total))

    t0 = time.time()
    device = _build_device(args.concentration)
    shifts = [(i, -float(phi_atom[i]) * eV) for i in range(phi_atom.shape[0])]
    device.centralRegion().setExternalPotential(AtomicShift(shifts))
    device.setCalculator(_build_calculator(
        ozaki_poles=args.ozaki_poles, max_steps=0, tol=1.0e-5))
    device.update()
    se_calc = RecursionSelfEnergy(tolerance=1e-13, maximum_iteration=400)

    Pk = calculateDensityMatrix(device, kpoint=kpt)
    Hk, Sk = calculateHamiltonianAndOverlap(device, kpoint=kpt)
    if args.use_scf_kstack:
        H, S, sigL_scf, sigR_scf, h_shift, _ = _load_scf_H_S_sigma(
            ref_dir, ik, n_lead)
        P = _spin_summed(_to_numpy(Pk))  # diagnostic only
        probe_log["hamiltonian_source"] = "H_device_kstack_DM.npy"
        probe_log["H_diagonal_shift_eV"] = float(h_shift)
    else:
        H = _spin_summed(_to_numpy_eV(Hk))
        S = _spin_summed(_to_numpy_overlap(Sk))
        P = _spin_summed(_to_numpy(Pk))
        sigL_scf = sigR_scf = None
        probe_log["hamiltonian_source"] = "calculateHamiltonianAndOverlap"
    n_orb = H.shape[0]
    Sinv = np.linalg.inv(S)
    arc = P - Sinv

    mull_orb_api = mull_atom_api = None
    try:
        mp = MullikenPopulation(device)
        mull_orb_api = np.asarray(mp.orbitals(spin=Spin.Sum), dtype=float)
        mull_atom_api = np.asarray(mp.atoms(spin=Spin.Sum), dtype=float)
        probe_log["MullikenPopulation"] = {"ok": True}
    except Exception as exc:
        probe_log["MullikenPopulation"] = {"ok": False, "error": str(exc)}

    mull_orb_ps = np.real(np.diag(P @ S))
    mull_atom_ps = mull_orb_ps.reshape(n_orb // 10, 10).sum(axis=1)

    P_scf = None
    scf_path = os.path.join(ref_dir, "density_matrix_kstack.npy")
    if os.path.isfile(scf_path):
        P_scf = np.load(scf_path)[ik]

    mu0_R = float(args.mu0_R_eV)
    e0 = 0.0 * eV
    eta0 = mu0_R * eV
    sL_mu0 = _to_numpy_eV(calculateSelfEnergy(
        device, energy=e0, kpoint=kpt, contribution=Left,
        eta=eta0, self_energy_calculator=se_calc))
    sR_mu0 = _to_numpy_eV(calculateSelfEnergy(
        device, energy=e0, kpoint=kpt, contribution=Right,
        eta=eta0, self_energy_calculator=se_calc))
    try:
        G_mu0 = _spin_summed(_to_numpy_inv_eV(calculateRetardedGreenFunction(
            device, energy=e0, kpoint=kpt, eta=eta0,
            self_energy_calculator=se_calc)))
        probe_log["G_mu0_retarded"] = {"ok": True}
    except Exception as exc:
        G_mu0 = _green_manual(1j * mu0_R, H, S, sL_mu0, sR_mu0, n_lead)
        probe_log["G_mu0_retarded"] = {"ok": False, "error": str(exc)}
    mu0_mat = (1j * mu0_R) * G_mu0

    sigL_stack = np.zeros((n_p, n_lead, n_lead), dtype=np.complex128)
    sigR_stack = np.zeros((n_p, n_lead, n_lead), dtype=np.complex128)
    gamL_stack = np.zeros((n_p, n_lead, n_lead), dtype=np.complex128)
    gamR_stack = np.zeros((n_p, n_lead, n_lead), dtype=np.complex128)
    G_stack_2pl = np.zeros((n_p, n_2pl, n_2pl), dtype=np.complex128)
    gfcL_stack_2pl = np.zeros((n_p, n_2pl, n_2pl), dtype=np.complex128)
    gfcR_stack_2pl = np.zeros((n_p, n_2pl, n_2pl), dtype=np.complex128)
    rhoL_man_stack_2pl = np.zeros((n_p, n_2pl, n_2pl), dtype=np.complex128)
    rhoR_man_stack_2pl = np.zeros((n_p, n_2pl, n_2pl), dtype=np.complex128)
    gfcL_vs_doc = np.zeros(n_p, dtype=float)
    gfcR_vs_doc = np.zeros(n_p, dtype=float)
    gfcL_vs_meir = np.zeros(n_p, dtype=float)
    g_api_check = np.zeros(n_p, dtype=float)

    M_acc = np.zeros((n_orb, n_orb), dtype=np.complex128)
    D_gfc_acc = np.zeros((n_orb, n_orb), dtype=np.complex128)
    D_man_acc = np.zeros((n_orb, n_orb), dtype=np.complex128)

    G_stack_full = (np.zeros((n_p, n_orb, n_orb), dtype=np.complex128)
                    if args.save_full_G_stack else None)
    gfcL_full = (np.zeros((n_p, n_orb, n_orb), dtype=np.complex128)
                 if args.save_full_gfc_stacks else None)
    gfcR_full = (np.zeros((n_p, n_orb, n_orb), dtype=np.complex128)
                 if args.save_full_gfc_stacks else None)

    if processIsMaster():
        print("\n  pole loop (%d) ..." % n_p)

    for ip, z in enumerate(cE):
        e_real, eta = _pole_energy(z)
        if args.use_scf_kstack:
            sL = sigL_scf[ip]
            sR = sigR_scf[ip]
        else:
            sL = _to_numpy_eV(calculateSelfEnergy(
                device, energy=e_real, kpoint=kpt, contribution=Left,
                eta=eta, self_energy_calculator=se_calc))
            sR = _to_numpy_eV(calculateSelfEnergy(
                device, energy=e_real, kpoint=kpt, contribution=Right,
                eta=eta, self_energy_calculator=se_calc))
        sigL_stack[ip] = sL
        sigR_stack[ip] = sR
        gamL_stack[ip] = 1j * (sL - sL.conj().T)
        gamR_stack[ip] = 1j * (sR - sR.conj().T)

        G_man = _green_manual(z, H, S, sL, sR, n_lead)
        if ip == 0:
            try:
                G_api = _spin_summed(_to_numpy_inv_eV(
                    calculateRetardedGreenFunction(
                        device, energy=e_real, kpoint=kpt, eta=eta,
                        self_energy_calculator=se_calc)))
                g_api_check[ip] = float(np.max(np.abs(G_api - G_man)))
            except Exception as exc:
                probe_log["G_retarded_pole0"] = {"ok": False, "error": str(exc)}

        Gamma = _embed_gamma(n_orb, n_lead, sL, sR)
        rhoL_doc = _gfc_doc_left(G_man, sL, n_lead)
        rhoR_doc = _gfc_doc_right(G_man, sR, n_lead)
        rhoL_meir = _manual_rho_meir_wingreen(G_man, Gamma, "L", n_lead)
        rhoR_meir = _manual_rho_meir_wingreen(G_man, Gamma, "R", n_lead)

        gfcL = _spin_summed(_gfc_to_numpy(calculateGreenFunctionComponent(
            device, energy=e_real, kpoint=kpt, contribution=Left,
            eta=eta, self_energy_calculator=se_calc)))
        gfcR = _spin_summed(_gfc_to_numpy(calculateGreenFunctionComponent(
            device, energy=e_real, kpoint=kpt, contribution=Right,
            eta=eta, self_energy_calculator=se_calc)))

        gfcL_vs_doc[ip] = float(np.max(np.abs(gfcL - rhoL_doc)))
        gfcR_vs_doc[ip] = float(np.max(np.abs(gfcR - rhoR_doc)))
        gfcL_vs_meir[ip] = float(np.max(np.abs(gfcL - rhoL_meir)))

        w = complex(cw[ip])
        M_acc += w * G_man
        # NOTE: Σ w·(GΓG†) is NOT the Ozaki arc DM integrator — diagnostic only.
        D_gfc_acc += w * (gfcL + gfcR)
        D_man_acc += w * (rhoL_doc + rhoR_doc)

        G_stack_2pl[ip] = G_man[sl2]
        gfcL_stack_2pl[ip] = gfcL[sl2]
        gfcR_stack_2pl[ip] = gfcR[sl2]
        rhoL_man_stack_2pl[ip] = rhoL_doc[sl2]
        rhoR_man_stack_2pl[ip] = rhoR_doc[sl2]

        if G_stack_full is not None:
            G_stack_full[ip] = G_man
        if gfcL_full is not None:
            gfcL_full[ip] = gfcL
            gfcR_full[ip] = gfcR

        if processIsMaster() and (ip == 0 or (ip + 1) % 8 == 0 or ip + 1 == n_p):
            print("    pole %3d  gfc vs doc max L/R=%.2e/%.2e  vs meir/2pi=%.2e"
                  % (int(pole_ix[ip]), gfcL_vs_doc[ip], gfcR_vs_doc[ip],
                     gfcL_vs_meir[ip]))

    arc_spin = (M_acc.conj().T - M_acc) / (2.0 * np.pi * 1j)
    P_from_arc = 2.0 * arc_spin + Sinv

    P_arc_stack = None
    if args.all_k and args.use_scf_kstack:
        n_k = kpts.shape[0]
        P_arc_stack = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)
        for jk in k_indices:
            Hj, Sj, sLj, sRj, _, _ = _load_scf_H_S_sigma(ref_dir, jk, n_lead)
            P_arc_stack[jk] = _arc_from_poles(Hj, Sj, sLj, sRj, cE, cw, n_lead)
            if processIsMaster():
                print("  P_from_arc k=%d  ||P||=%.2f" % (jk, np.linalg.norm(P_arc_stack[jk])))
        if ik != int(args.k_index) and not args.all_k:
            pass
        elif int(args.k_index) in k_indices:
            P_from_arc = P_arc_stack[int(args.k_index)].copy()
    P_from_gfc = 2.0 * D_gfc_acc + Sinv
    P_from_man_rho = 2.0 * D_man_acc + Sinv

    def _save(name, arr):
        if arr is not None:
            np.save(os.path.join(out_dir, name), arr)

    _save("P_calculateDensityMatrix_k0.npy", P)
    _save("H_k0.npy", H)
    _save("S_k0.npy", S)
    _save("Sinv_k0.npy", Sinv)
    _save("arc_k0.npy", arc)
    _save("overlap_support_mask.npy", np.abs(S) > float(args.overlap_tol))
    _save("H_support_mask.npy", np.abs(H) > 1e-12)
    _save("mulliken_orbital_from_P_S.npy", mull_orb_ps)
    _save("mulliken_atom_from_P_S.npy", mull_atom_ps)
    if mull_orb_api is not None:
        _save("mulliken_orbital_api.npy", mull_orb_api)
        _save("mulliken_atom_api.npy", mull_atom_api)
    if P_scf is not None:
        _save("P_scf_export_k0.npy", P_scf)
    _save("G_mu0_k0.npy", G_mu0)
    _save("mu0_matrix_k0.npy", mu0_mat)
    _save("SigmaL_mu0.npy", sL_mu0)
    _save("SigmaR_mu0.npy", sR_mu0)
    _save("mu0_R_eV.npy", np.array([mu0_R]))
    _save("contour_E.npy", cE)
    _save("contour_W.npy", cw)
    _save("pole_indices.npy", pole_ix)
    _save("SigmaL_stack.npy", sigL_stack)
    _save("SigmaR_stack.npy", sigR_stack)
    _save("GammaL_stack.npy", gamL_stack)
    _save("GammaR_stack.npy", gamR_stack)
    _save("G_stack_2pl.npy", G_stack_2pl)
    _save("gfcL_stack_2pl.npy", gfcL_stack_2pl)
    _save("gfcR_stack_2pl.npy", gfcR_stack_2pl)
    _save("rhoL_manual_stack_2pl.npy", rhoL_man_stack_2pl)
    _save("rhoR_manual_stack_2pl.npy", rhoR_man_stack_2pl)
    _save("gfcL_vs_doc_max.npy", gfcL_vs_doc)
    _save("gfcR_vs_doc_max.npy", gfcR_vs_doc)
    _save("gfcL_vs_meir_max.npy", gfcL_vs_meir)
    _save("M_accum_k0.npy", M_acc)
    _save("arc_from_M_spin_k0.npy", arc_spin)
    _save("P_from_arc_k0.npy", P_from_arc)
    if P_arc_stack is not None:
        _save("P_from_arc_scf_kstack.npy", P_arc_stack)
    _save("D_gfc_sum_spin_k0.npy", D_gfc_acc)
    _save("P_from_gfc_sum_k0.npy", P_from_gfc)
    _save("D_manual_rho_sum_spin_k0.npy", D_man_acc)
    _save("P_from_manual_rho_sum_k0.npy", P_from_man_rho)
    if G_stack_full is not None:
        _save("G_stack_full.npy", G_stack_full)
    if gfcL_full is not None:
        _save("gfcL_stack_full.npy", gfcL_full)
        _save("gfcR_stack_full.npy", gfcR_full)

    def _norm(a, b):
        if a is None or b is None:
            return None
        return float(np.linalg.norm(a - b))

    meta = {
        "reference_dir": ref_dir,
        "use_scf_kstack": bool(args.use_scf_kstack),
        "all_k": bool(args.all_k),
        "hamiltonian_source": probe_log.get("hamiltonian_source", ""),
        "k_index": ik,
        "kpoint": list(kpt),
        "n_orb": int(n_orb),
        "n_lead": int(n_lead),
        "n_2pl": int(n_2pl),
        "pole_start": int(p0),
        "pole_stop": int(p1),
        "fermi_eV": float(args.fermi_eV),
        "mu0_R_eV": mu0_R,
        "max_gfcL_vs_qatk_doc": float(np.max(gfcL_vs_doc)),
        "max_gfcR_vs_qatk_doc": float(np.max(gfcR_vs_doc)),
        "max_gfcL_vs_meir_2pi": float(np.max(gfcL_vs_meir)),
        "max_gfcL_vs_manual": float(np.max(gfcL_vs_doc)),
        "max_gfcR_vs_manual": float(np.max(gfcR_vs_doc)),
        "max_G_api_vs_manual_pole0": float(g_api_check[0]),
        "elapsed_s": float(time.time() - t0),
        "norms_vs_P_calculateDensityMatrix": {
            "P_from_arc": _norm(P_from_arc, P),
            "P_from_gfc_sum": _norm(P_from_gfc, P),
            "P_from_manual_rho_sum": _norm(P_from_man_rho, P),
        },
        "norms_vs_P_scf_export": {
            "P_calculateDensityMatrix": _norm(P, P_scf),
            "P_from_arc": _norm(P_from_arc, P_scf),
            "P_from_gfc_sum": _norm(P_from_gfc, P_scf),
            "P_from_manual_rho_sum": _norm(P_from_man_rho, P_scf),
        },
    }

    with open(os.path.join(out_dir, "api_probe.json"), "w") as f:
        json.dump(probe_log, f, indent=2)
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    if processIsMaster():
        print("\n  Norms vs calculateDensityMatrix P:")
        for k, v in meta["norms_vs_P_calculateDensityMatrix"].items():
            print("    %-28s  %.4e" % (k, v))
        if P_scf is not None:
            print("\n  Norms vs SCF export P:")
            for k, v in meta["norms_vs_P_scf_export"].items():
                if v is not None:
                    print("    %-28s  %.4e" % (k, v))
        print("\n  saved -> %s  (%.1f s)" % (out_dir, meta["elapsed_s"]))

    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
