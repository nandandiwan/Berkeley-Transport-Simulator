# -*- coding: utf-8 -*-
"""Decisive in-session test: QATK calculateDensityMatrix vs the Ozaki arc.

Everything is computed in ONE atkpython session, at the SAME kpoints and the
SAME (physical, phi-built-in) gauge, so there is zero cross-file / k-convention
ambiguity:

  For each transverse k:
    H(k), S(k)            = calculateHamiltonianAndOverlap(device, k)
    D_qatk(k)             = calculateDensityMatrix(device, k)          [spin-summed]
    Sigma_{L,R}(k, z_p)   = calculateSelfEnergy(device, z_p, k)        [Ozaki poles]
    G(k,z_p)              = inv(z_p S - H - Sigma)                     [embedded corners]
    M(k)                  = sum_p w_p G(k,z_p)
    arc(k)                = (M^dag - M)/(2 pi i)
    D_arc(k)              = 2 arc(k) + S^{-1}                          [spin, Ozaki baseline]

  n_qatk(atom)  = sum_k w_k Re diag(D_qatk(k) S(k))   -> per-atom Mulliken
  n_arc(atom)   = sum_k w_k Re diag(D_arc(k)  S(k))

If n_qatk - n_arc is the known +-0.34 me antisymmetric ramp, then QATK's
calculateDensityMatrix is NOT the plain Ozaki contour of its own H,Sigma --
there is an added boundary/electrode term, and (D_qatk - D_arc) IS that term,
now available at machine precision with no convention doubt.

Also compares the electrode-extension diagonal of D_qatk to the isolated bulk
electrode DM (if --bulk-dir given) to test the electrode-DM-injection picture.

Run (smoke, 4 poles):
    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \
        scripts/qatk/qatk_arc_vs_calcdm_insession.py \
        --ref-dir data/TB_pn_junction_2e19_ozakiM64 \
        --output-dir /tmp/qatk_arc_vs_calcdm --poles 4

Full M64:
    ... --poles 64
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

from qatk_pn_ozaki_scf import _build_calculator, _build_device  # noqa: E402
from qatk_numpy_export import extract_density_matrix_kstack  # noqa: E402
from qatk_ozaki_weights import (  # noqa: E402
    KT_EV,
    ozaki_contour_points_and_weights,
)

_HARTREE_TO_EV = 27.211386245988
OPA = 10


def _ss(arr):
    """Spin-sum a possibly (nspin, n, n) array -> (n, n)."""
    a = np.asarray(arr, dtype=np.complex128)
    if a.ndim == 3:
        return a.sum(axis=0) if a.shape[0] in (1, 2) else a[..., 0]
    return a


def _sig_eV(x):
    if hasattr(x, "inUnitsOf"):
        return np.asarray(x.inUnitsOf(eV), dtype=np.complex128)
    return np.asarray(x, dtype=np.complex128)


def _green(z, H, S, sL, sR, nl):
    A = complex(z) * S - H
    A[:nl, :nl] -= sL
    A[-nl:, -nl:] -= sR
    return np.linalg.inv(A)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ref-dir", required=True,
                   help="dataset dir with phi_qatk_atom_V, kpoints_xy, kweights_xy")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--concentration", type=float, default=2.0e19)
    p.add_argument("--poles", type=int, default=64)
    p.add_argument("--bulk-dir", default="/tmp/qatk_electrode_bulk_scf",
                   help="isolated bulk electrode SCF dir with L/R density_matrix_kstack")
    args = p.parse_args(argv)

    os.makedirs(args.output_dir, exist_ok=True)
    ref = args.ref_dir
    phi = np.load(os.path.join(ref, "phi_qatk_atom_V.npy")).astype(float)
    kpts = np.load(os.path.join(ref, "kpoints_xy.npy"))
    kw = np.load(os.path.join(ref, "kweights_xy.npy")).astype(float)
    kw = kw / kw.sum()
    Ef = float(json.load(open(os.path.join(ref, "metadata.json")))["fermi_level_eV"])

    # Ozaki contour in the PHYSICAL gauge (mu = Ef); phi is built into H via AtomicShift.
    cE, cw = ozaki_contour_points_and_weights(Ef, KT_EV, int(args.poles))
    n_p = cE.size

    master = processIsMaster()
    if master:
        print("=" * 74)
        print("QATK calculateDensityMatrix vs Ozaki arc  (single session, matched k)")
        print("=" * 74)
        print("  poles=%d  n_k=%d  Ef=%.6f eV  conc=%.2e" %
              (n_p, kpts.shape[0], Ef, args.concentration))

    device = _build_device(args.concentration)
    shifts = [(i, -float(phi[i]) * eV) for i in range(phi.shape[0])]
    device.centralRegion().setExternalPotential(AtomicShift(shifts))
    device.setCalculator(_build_calculator(
        ozaki_poles=int(args.poles), max_steps=0, tol=1.0e-5))
    t1 = time.time()
    device.update()
    if master:
        print("  device.update() done in %.1f s" % (time.time() - t1))

    se = RecursionSelfEnergy(tolerance=1e-13, maximum_iteration=400)

    # QATK reference DM (spin-summed) + H,S at all k, matched convention.
    P_qatk, S_stack, H_stack, _, mull_qatk_atom = \
        extract_density_matrix_kstack(device, kpts, kw)
    n_k, n_orb, _ = P_qatk.shape

    # UNITS/SPIN GUARDS. extract_density_matrix_kstack spin-SUMS H and S too;
    # for a spin-degenerate calc that doubles them. G = inv(zS - H - Sigma)
    # needs SINGLE-spin H,S in eV to be consistent with Sigma (single-spin, eV)
    # and P_arc = 2*arc + Sinv. Detect + correct.
    hmax = float(np.max(np.abs(H_stack)))
    smax_off = float(np.max(np.abs(S_stack[0] - np.diag(np.diag(S_stack[0])))))
    sdiag = float(np.median(np.real(np.diag(S_stack[0]))))
    if master:
        print("  RAW extract: max|H|=%.3f  S diag median=%.3f  S max offdiag=%.3e"
              % (hmax, sdiag, smax_off))
    # If S diagonal ~2 -> spin-summed identity (2*I); halve H,S back to single spin.
    if abs(sdiag - 2.0) < 0.1:
        H_stack = H_stack / 2.0
        S_stack = S_stack / 2.0
        if master:
            print("  -> detected spin-summed H,S (S diag~2); halved to single spin.")
        hmax = float(np.max(np.abs(H_stack)))
    # Hartree vs eV: single-spin TB H should span ~tens of eV; if <3 it is Hartree.
    if hmax < 3.0:
        H_stack = H_stack * _HARTREE_TO_EV
        if master:
            print("  -> H looked like Hartree (max<3); converted to eV.")
    nl = _sig_eV(calculateSelfEnergy(
        device, energy=float(cE[0].real) * eV, kpoint=tuple(kpts[0]),
        contribution=Left, eta=max(float(cE[0].imag), 1e-12) * eV,
        self_energy_calculator=se)).shape[0]
    if master:
        print("  n_orb=%d  n_lead=%d  building arc ..." % (n_orb, nl))

    def _qatk_green(e_re, eta, kpt):
        """QATK's OWN retarded Green's function G(z) in 1/eV (correct Sigma).

        Units: calculateRetardedGreenFunction returns G in atomic (1/Hartree)
        via toArray(); divide by HARTREE_TO_EV to get 1/eV. This is the
        convention validated in qatk_dm_builder_full_export (_to_numpy_inv_eV),
        where G_api matched manual inv(zS-H-Sigma) to ~0.029 at pole 0.
        """
        g = calculateRetardedGreenFunction(
            device, energy=e_re, kpoint=kpt, eta=eta,
            self_energy_calculator=se)
        # g is a PhysicalQuantity (no toArray). np.asarray -> native atomic
        # units (1/Hartree); /HART -> 1/eV. Matches builder _to_numpy_inv_eV
        # (validated: G_api vs manual inv ~0.029 at pole 0).
        arr = np.asarray(g, dtype=np.complex128) / _HARTREE_TO_EV
        return _ss(arr)

    P_arc = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)      # manual G
    P_arcQ = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)     # QATK's G
    t2 = time.time()
    for ik in range(n_k):
        kpt = tuple(float(x) for x in kpts[ik])
        H = H_stack[ik].astype(np.complex128)
        S = S_stack[ik].astype(np.complex128)
        Sinv = np.linalg.inv(S)
        M = np.zeros((n_orb, n_orb), dtype=np.complex128)
        MQ = np.zeros((n_orb, n_orb), dtype=np.complex128)
        for ip in range(n_p):
            z = cE[ip]
            e_re = float(z.real) * eV
            eta = max(float(z.imag), 1e-15) * eV
            sL = _sig_eV(calculateSelfEnergy(
                device, energy=e_re, kpoint=kpt, contribution=Left,
                eta=eta, self_energy_calculator=se))
            sR = _sig_eV(calculateSelfEnergy(
                device, energy=e_re, kpoint=kpt, contribution=Right,
                eta=eta, self_energy_calculator=se))
            Gman = _green(z, H, S, sL, sR, nl)
            M += complex(cw[ip]) * Gman
            try:
                Gq = _qatk_green(e_re, eta, kpt)
                MQ += complex(cw[ip]) * Gq
                if master and ik == 0 and ip == 0:
                    print("  [units] pole0 max|G_qatk - G_manual| = %.4f "
                          "(expect ~0.03 if units OK)" % np.max(np.abs(Gq - Gman)))
            except Exception as exc:
                if master and ik == 0 and ip == 0:
                    print("  [warn] calculateRetardedGreenFunction failed: %s" % exc)
        P_arc[ik] = 2.0 * (M.conj().T - M) / (2.0 * np.pi * 1j) + Sinv
        P_arcQ[ik] = 2.0 * (MQ.conj().T - MQ) / (2.0 * np.pi * 1j) + Sinv
        if master:
            print("    k=%2d done (%.1f s elapsed)" % (ik, time.time() - t2))

    # Per-atom Mulliken (S=I here, but keep P@S for generality), k-summed.
    def mull_atom(Pst):
        acc = np.zeros(n_orb)
        for ik in range(n_k):
            acc += kw[ik] * np.real(np.diag(Pst[ik] @ S_stack[ik]))
        return acc.reshape(-1, OPA).sum(axis=1)

    n_qatk = mull_atom(P_qatk)
    n_arc = mull_atom(P_arc)
    n_arcQ = mull_atom(P_arcQ)
    dn = (n_qatk - n_arc) * 1e3  # me/atom
    dnQ = (n_qatk - n_arcQ) * 1e3  # QATK-G arc vs calculateDensityMatrix

    if master:
        np.save(os.path.join(args.output_dir, "n_qatk_per_atom.npy"), n_qatk)
        np.save(os.path.join(args.output_dir, "n_arc_per_atom.npy"), n_arc)
        np.save(os.path.join(args.output_dir, "density_matrix_kstack_qatk.npy"), P_qatk)
        np.save(os.path.join(args.output_dir, "density_matrix_kstack_arc.npy"), P_arc)
        np.save(os.path.join(args.output_dir, "S_device_kstack_DM.npy"), S_stack)
        np.save(os.path.join(args.output_dir, "H_device_kstack_DM.npy"), H_stack)
        print("\n" + "=" * 74)
        print("RESULT: calculateDensityMatrix vs in-session Ozaki arc (k-summed)")
        print("=" * 74)
        print("  [manual-G arc]  max|dn|=%.4f  L(0:8)=%+.4f  R(-8:)=%+.4f me"
              % (np.max(np.abs(dn)), dn[:8].mean(), dn[-8:].mean()))
        print("  DECISIVE >>> [QATK-G arc] vs calculateDensityMatrix:")
        print("     max|dnQ|=%.4f  mean=%.4f  L(0:8)=%+.4f  R(-8:)=%+.4f me"
              % (np.max(np.abs(dnQ)), np.mean(np.abs(dnQ)), dnQ[:8].mean(), dnQ[-8:].mean()))
        print("     interior(8:96) max=%.4f me" % np.max(np.abs(dnQ[8:96])))
        print("     -> if ~0: calculateDensityMatrix = contour(QATK G); arc method is CORRECT,")
        print("        Berkeley just needs QATK-accurate G/Sigma. if ~0.34 ramp: QATK adds a term.")
        print("  sum n_qatk=%.5f  sum n_arc(man)=%.5f  sum n_arcQ=%.5f"
              % (n_qatk.sum(), n_arc.sum(), n_arcQ.sum()))
        np.save(os.path.join(args.output_dir, "n_arcQ_per_atom.npy"), n_arcQ)

        # VALIDATION vs on-disk reference (only meaningful at full poles).
        try:
            n_qatk_disk = np.load(os.path.join(ref, "mulliken_qatk_per_atom.npy"))
            print("  [valid] max|n_qatk_live - mulliken_qatk_disk| = %.4f me"
                  % (np.max(np.abs(n_qatk - n_qatk_disk)) * 1e3))
        except Exception as exc:
            print("  [valid] qatk disk compare skipped: %s" % exc)
        try:
            Parc_disk = np.load(os.path.join(ref, "density_matrix_kstack_arc.npy"))
            n_arc_disk = np.zeros(n_orb)
            for ik in range(n_k):
                n_arc_disk += kw[ik] * np.real(np.diag(Parc_disk[ik] @ S_stack[ik]))
            n_arc_disk = n_arc_disk.reshape(-1, OPA).sum(axis=1)
            print("  [valid] max|n_arc_live - n_arc_disk|        = %.4f me"
                  % (np.max(np.abs(n_arc - n_arc_disk)) * 1e3))
        except Exception as exc:
            print("  [valid] arc disk compare skipped: %s" % exc)

        # electrode-DM-injection test: does D_qatk extension diag == bulk lead DM?
        try:
            PbL = np.load(os.path.join(args.bulk_dir, "L", "density_matrix_kstack.npy"))
            PbR = np.load(os.path.join(args.bulk_dir, "R", "density_matrix_kstack.npy"))
            bkw = np.load(os.path.join(args.bulk_dir, "L", "kweights_xy.npy")).astype(float)
            bkw = bkw / bkw.sum()
            nbulkL = sum(bkw[k] * np.real(np.diag(PbL[k])) for k in range(len(bkw)))
            nbulkR = sum(bkw[k] * np.real(np.diag(PbR[k])) for k in range(len(bkw)))
            nbulkL = nbulkL.reshape(-1, OPA).sum(axis=1)  # 4 atoms
            nbulkR = nbulkR.reshape(-1, OPA).sum(axis=1)
            print("\n  electrode-DM-injection test (per-atom n, first/last 8):")
            print("    n_qatk L 0:8 :", np.round(n_qatk[:8], 4))
            print("    bulk  L      :", np.round(nbulkL, 4), "(4-atom cell)")
            print("    n_arc  L 0:8 :", np.round(n_arc[:8], 4))
            print("    n_qatk R -8: :", np.round(n_qatk[-8:], 4))
            print("    bulk  R      :", np.round(nbulkR, 4))
            print("    n_arc  R -8: :", np.round(n_arc[-8:], 4))
        except Exception as exc:
            print("  bulk compare skipped: %s" % exc)

        meta = {
            "poles": int(args.poles), "n_k": int(n_k), "Ef_eV": Ef,
            "max_dn_me": float(np.max(np.abs(dn))),
            "L_contact_me": float(dn[:8].mean()),
            "R_contact_me": float(dn[-8:].mean()),
            "sum_n_qatk": float(n_qatk.sum()), "sum_n_arc": float(n_arc.sum()),
            "elapsed_s": float(time.time() - t1),
        }
        json.dump(meta, open(os.path.join(args.output_dir, "metadata.json"), "w"),
                  indent=2)
        print("\n  saved -> %s" % args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
