# -*- coding: utf-8 -*-
"""Investigate exactly how QuantumATK constructs calculateDensityMatrix, and
why the exported k-DM is non-positive-definite.

Runs a pure periodic bulk Si (Bassani orthogonal TB) SCF -- NO device, NO
leads, NO junction -- then, at a single genuine 3-component Bloch k:

  1. D_qatk(k) = calculateDensityMatrix(k)          (what QATK exports)
  2. H(k), S(k) = calculateHamiltonianAndOverlap(k)
  3. D_true(k) = 2 * V f(eps) V^H  = 2 f(H(k))       (true occupied projector)

and reports whether D_qatk(k) == D_true(k), the PSD spectra of each, and the
structure of their difference. Also introspects the DensityMatrix object to
expose its real-space storage / sparsity / neighbour list (the suspected
truncation).

Run (QATK machine)::

    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \\
        scripts/qatk/qatk_investigate_dm.py --output-dir /tmp/qatk_dm_investigate
"""
from __future__ import absolute_import
import argparse, json, os, time
import numpy as np
from NanoLanguage import *

_LATTICE_A_ANG = 3.8400140859116654
_LATTICE_C_ELECTRODE_ANG = 5.4306
_N_ATOMS = 4
_N_OPA = 10
_N = _N_ATOMS * _N_OPA  # 40
_COORDS = np.asarray([
    [1.920007042956, 0.0, 0.678825],
    [1.920007042956, 1.920007042956, 2.036475],
    [0.0, 1.920007042956, 3.394125],
    [0.0, 0.0, 4.751775],
], dtype=float)
_EF = 0.5786711605941421
_KT = 0.025852


def pr(m):
    if processIsMaster():
        print(m, flush=True)


def _np_eV(a):
    if hasattr(a, "inUnitsOf"):
        return np.array(a.inUnitsOf(eV), dtype=np.complex128)
    return np.asarray(a, dtype=np.complex128)


def _np_dimensionless(a):
    # DM / overlap: never inUnitsOf(eV); use toArray/asarray
    if hasattr(a, "toArray"):
        return np.asarray(a.toArray(), dtype=np.complex128)
    return np.asarray(a, dtype=np.complex128)


def fermi(e):
    x = np.clip((e - _EF) / _KT, -40, 40)
    return 1.0 / (1.0 + np.exp(x))


def build_bulk():
    a = [_LATTICE_A_ANG, 0.0, 0.0] * Angstrom
    b = [0.0, _LATTICE_A_ANG, 0.0] * Angstrom
    c = [0.0, 0.0, _LATTICE_C_ELECTRODE_ANG] * Angstrom
    elec = BulkConfiguration(
        bravais_lattice=UnitCell(a, b, c),
        elements=[Silicon] * _N_ATOMS,
        cartesian_coordinates=_COORDS * Angstrom,
    )
    hp = SlaterKosterHamiltonianParametrization(basis_set=Bassani.Si_Basis)
    nap = NumericalAccuracyParameters(k_point_sampling=MonkhorstPackGrid(4, 4, 100))
    icp = IterationControlParameters(max_steps=200, tolerance=1e-5)
    calc = SemiEmpiricalCalculator(
        hamiltonian_parametrization=hp,
        numerical_accuracy_parameters=nap,
        iteration_control_parameters=icp,
        checkpoint_handler=NoCheckpointHandler,
    )
    elec.setCalculator(calc)
    t0 = time.time()
    elec.update()
    pr("  bulk SCF done in %.1fs" % (time.time() - t0))
    return elec


def psd(name, M):
    Mh = (M + M.conj().T) / 2
    e = np.linalg.eigvalsh(Mh)
    pr("    %-18s eig=[%.4f, %.4f]  n_neg=%d  trace=%.4f  ||antiherm||=%.2e"
       % (name, e.min(), e.max(), int(np.sum(e < -1e-6)), np.trace(M).real,
          np.linalg.norm(M - M.conj().T)))
    return e


def introspect_dm(dm):
    pr("  --- DensityMatrix object introspection ---")
    pr("    type: %s" % type(dm))
    names = [n for n in dir(dm) if not n.startswith("__")]
    pr("    public methods/attrs: %s" % ", ".join(names))
    # Try common real-space / sparsity accessors
    for m in ("nonzeros", "sparsityPattern", "numberOfNonZeros", "shape",
              "cutoffRadius", "interactionRange"):
        if hasattr(dm, m):
            try:
                val = getattr(dm, m)()
                pr("    dm.%s() = %s" % (m, val))
            except Exception as e:
                pr("    dm.%s -> %s" % (m, e))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default="/tmp/qatk_dm_investigate")
    args = p.parse_args()
    if processIsMaster():
        os.makedirs(args.output_dir, exist_ok=True)

    elec = build_bulk()

    # Introspect the DM object once
    try:
        dm_obj = elec.calculator().densityMatrix()
        introspect_dm(dm_obj)
    except Exception as e:
        pr("  (densityMatrix() introspection failed: %s)" % e)

    # Test at several genuine 3-component Bloch k
    test_k = [[0.0, 0.0, 0.0], [0.1, 0.2, 0.0], [0.25, 0.25, 0.25],
              [0.1, 0.2, 0.37]]
    results = {}
    for kpt in test_k:
        pr("\n  === k = %s ===" % kpt)
        try:
            Dq = _np_dimensionless(calculateDensityMatrix(elec, kpoint=kpt))
        except Exception:
            Dq = _np_dimensionless(calculateDensityMatrix(elec, kpoint=list(kpt)))
        if Dq.ndim == 3:
            Dq = Dq.sum(axis=0) if Dq.shape[0] in (1, 2) else Dq[0]
        H, S = calculateHamiltonianAndOverlap(elec, kpoint=kpt)
        Hk = _np_eV(H)
        Sk = _np_dimensionless(S)
        pr("    max|S-I| = %.2e" % np.abs(Sk - np.eye(Sk.shape[0])).max())
        Hk = (Hk + Hk.conj().T) / 2
        w, V = np.linalg.eigh(Hk)
        Dtrue = (V * (2 * fermi(w))[None, :]) @ V.conj().T
        psd("D_qatk(k)", Dq)
        psd("D_true=2f(H(k))", Dtrue)
        Delta = Dq - Dtrue
        nn = ~np.eye(Dq.shape[0], dtype=bool)
        pr("    D_qatk - D_true : max|Δ|=%.3e  diag=%.3e  off=%.3e  ||F||=%.3e"
           % (np.abs(Delta).max(), np.abs(np.diag(Delta)).max(),
              np.abs(Delta[nn]).max(), np.linalg.norm(Delta)))
        results["k=%s" % kpt] = dict(
            max_abs=float(np.abs(Delta).max()),
            qatk_min_eig=float(np.linalg.eigvalsh((Dq + Dq.conj().T) / 2).min()),
            true_min_eig=float(np.linalg.eigvalsh((Dtrue + Dtrue.conj().T) / 2).min()),
        )
    if processIsMaster():
        json.dump(results, open(os.path.join(args.output_dir, "summary.json"), "w"),
                  indent=2)
        pr("\n  wrote %s/summary.json" % args.output_dir)


if __name__ == "__main__":
    main()
