# -*- coding: utf-8 -*-
"""Extract the Bassani Si TB basis (Slater orbital coefficients) from QATK.

The Bassani.Si_Basis is an extended sp3d5s* Slater-Koster Tight-Binding
basis with 10 orbitals per Si atom. Each orbital is a Slater function

    phi_{nlm}(r, theta, phi) = R_n(r) * Y_l_m(theta, phi)

with radial part

    R_n(r) = N_n r^{n-1} sum_k coef_k * exp(-zeta_k * r)

For an atomic Slater-Koster basis, the radial part is typically a
sum of one or two Slater functions (single- or double-zeta). The
parameters we need from QATK are, per orbital:

    n    : principal quantum number
    l    : orbital angular momentum
    m    : magnetic quantum number (or label)
    zeta_k : exponent(s) (in 1/Bohr or 1/Angstrom)
    coef_k : contraction coefficient(s) (when present)

These values are stored inside the SlaterKosterTable / OrbitalParameters
objects associated with the calculator's hamiltonianParametrization().

This script:
  1. Loads the converged DeviceConfiguration.
  2. Walks the basis set / hamiltonian parametrization tree.
  3. Dumps every orbital's Slater parameters (best-effort).
  4. Saves a JSON+npy bundle to DFT_data/TB_pn_junction_2e19/ .

Run:
  /usr/eesww/synopsys/quantumatk/V-2023.12/bin/atkpython \
      qatk_scripts/qatk_extract_bassani_basis.py
"""
from __future__ import absolute_import

import json
import os
import sys

import numpy as np
from NanoLanguage import *


_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HDF5_PATH = os.path.join(_SCRIPT_DIR, "Device_Silicon_alpha_100_2e19.hdf5")
OUT_DIR = os.path.join(
    os.path.dirname(_SCRIPT_DIR), "DFT_data", "TB_pn_junction_2e19")


def _print(*args):
    if processIsMaster():
        print(" ".join(str(a) for a in args), flush=True)


def _safe_call(obj, name):
    try:
        attr = getattr(obj, name)
        return attr() if callable(attr) else attr
    except Exception as exc:
        return ("<ERR %s>" % exc)


def _walk(obj, prefix="root", depth=0, max_depth=4):
    if depth > max_depth:
        return
    _print("  " * depth, prefix, "type:", type(obj).__name__)
    for n in sorted(dir(obj)):
        if n.startswith("_"):
            continue
        if n in {"copy", "save", "load"}:
            continue
        try:
            val = getattr(obj, n)
        except Exception:
            continue
        if callable(val):
            try:
                val = val()
            except Exception as exc:
                continue
        if val is None:
            continue
        s = repr(val)
        if len(s) > 200:
            s = s[:200] + "..."
        _print("  " * (depth + 1), n, "->", s)


def _serialize(obj):
    """Best-effort recursive conversion of a QATK object to JSON-friendly."""
    if obj is None:
        return None
    if isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_serialize(o) for o in obj]
    if isinstance(obj, dict):
        return {str(k): _serialize(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    try:
        return float(obj)
    except Exception:
        pass
    try:
        return str(obj)
    except Exception:
        return None


def _try_inUnits(val, unit, fallback=None):
    try:
        return float(val.inUnitsOf(unit))
    except Exception:
        try:
            return [float(x.inUnitsOf(unit)) for x in val]
        except Exception:
            return fallback


def main():
    _print("=" * 78)
    _print("Bassani Si basis extractor")
    _print("=" * 78)
    _print("HDF5  :", HDF5_PATH)
    _print("OUT   :", OUT_DIR)

    if not os.path.exists(HDF5_PATH):
        for alt in (
            "Device_Silicon_alpha_100_2e19.hdf5",
            "Device_Silicon_alpha_100.hdf5",
            "Device_Silicon_alpha_100_5e20.hdf5",
        ):
            cand = os.path.join(_SCRIPT_DIR, alt)
            if os.path.exists(cand):
                _print("HDF5 fallback ->", cand)
                globals()["HDF5_PATH"] = cand
                break

    if not os.path.exists(HDF5_PATH):
        raise SystemExit("ERROR: HDF5 not found")

    device = nlread(HDF5_PATH, DeviceConfiguration)[-1]
    _print("Loaded device:", type(device).__name__)

    # ---- Calculator (try multiple paths)
    calc = None
    try:
        calc = device.calculator()
    except Exception:
        pass
    if calc is None:
        _print("device.calculator() is None -- loading separately from HDF5")
        try:
            calcs = nlread(HDF5_PATH, DeviceSemiEmpiricalCalculator)
            if calcs:
                calc = calcs[-1]
                device.setCalculator(calc)
                _print("  attached calculator from HDF5: %s" %
                       type(calc).__name__)
        except Exception as exc:
            _print("  fallback nlread DSEC failed:", exc)
    _print("Calculator:", type(calc).__name__ if calc is not None else None)
    if calc is None:
        # Try Bassani import directly without device
        _print("\n=== Direct Bassani.Si_Basis access (no device)")
        try:
            from QuantumATK.SemiEmpirical import Bassani
            sib = getattr(Bassani, "Si_Basis", None)
            _print("Bassani.Si_Basis:", repr(sib)[:300])
            if sib is not None:
                _walk(sib, "Bassani.Si_Basis", depth=0, max_depth=2)
        except Exception as exc:
            _print("import failed:", exc)
        # try the simple top-level too
        for name in ("Bassani",):
            try:
                mod = __import__(name)
                _print("\nimported", name, "; dir:")
                for n in sorted(dir(mod)):
                    if not n.startswith("_"):
                        _print("  ", n)
                sib = getattr(mod, "Si_Basis", None)
                if sib is not None:
                    _walk(sib, "%s.Si_Basis" % name, depth=0, max_depth=2)
            except Exception as exc:
                _print("import %s failed: %s" % (name, exc))
        raise SystemExit(0)

    # ---- Print all calculator-level methods (find the basis path)
    _print("\n=== Calculator methods (non-private):")
    for n in sorted(dir(calc)):
        if n.startswith("_"):
            continue
        try:
            val = getattr(calc, n)
            if callable(val):
                _print("  %s()" % n)
            else:
                _print("  %s = %s" % (n, repr(val)[:120]))
        except Exception:
            pass

    # ---- Try several paths to get the SK parametrization object
    sk_param = None
    for nm in ("hamiltonianParametrization",
               "slaterKosterTable",
               "semiEmpiricalParameters",
               "parameterSet",
               "parametrization",
               "basisSet"):
        try:
            attr = getattr(calc, nm)
            val = attr() if callable(attr) else attr
            if val is not None:
                _print("\nFOUND calc.%s() -> type=%s" % (nm, type(val).__name__))
                sk_param = val
                break
        except Exception as exc:
            _print("calc.%s() failed: %s" % (nm, exc))

    if sk_param is None:
        # Try Bassani module directly
        _print("\n=== Try direct Bassani module imports")
        try:
            import Bassani
            _print("  Bassani module loaded; dir():")
            for n in sorted(dir(Bassani)):
                if not n.startswith("_"):
                    _print("    %s" % n)
            for nm in ("Si_Basis", "Si_DZP", "Silicon"):
                obj = getattr(Bassani, nm, None)
                if obj is not None:
                    _print("\n  Bassani.%s type=%s" % (nm, type(obj).__name__))
                    _walk(obj, "Bassani.%s" % nm, depth=0, max_depth=2)
                    sk_param = obj
                    break
        except Exception as exc:
            _print("  Bassani import failed:", exc)

    if sk_param is None:
        # Try to access through hamiltonianParametrization on the calculator's
        # internal slater-koster object
        try:
            _print("\n=== Try elementOnsite via the SemiEmpiricalCalculator API")
            for nm in ("onsiteEnergies", "energies", "effectiveOrbitalEnergies",
                       "elementSet", "elementParameters", "configurations"):
                try:
                    val = getattr(calc, nm)
                    val = val() if callable(val) else val
                    _print("  calc.%s -> %s" % (nm, repr(val)[:150]))
                except Exception:
                    pass
        except Exception as exc:
            _print("attempt failed:", exc)

    hp = sk_param
    _print("\nHamiltonianParametrization (best):",
           type(hp).__name__ if hp is not None else None)

    if hp is not None:
        # The SlaterKosterHamiltonianParametrization has a basisSet() field.
        for nm in ("basisSet", "basis_set", "_basisSet", "_basis_set"):
            try:
                bs = getattr(hp, nm)
                bs = bs() if callable(bs) else bs
                if bs is not None:
                    _print("\nFOUND hp.%s -> type=%s" % (nm, type(bs).__name__))
                    sk_param = bs
                    break
            except Exception as exc:
                _print("hp.%s failed: %s" % (nm, exc))
        # Also dump every public method on hp
        _print("\n=== hp methods:")
        for n in sorted(dir(hp)):
            if n.startswith("_"):
                continue
            try:
                val = getattr(hp, n)
                if callable(val):
                    _print("  %s()" % n)
                else:
                    _print("  %s = %s" % (n, repr(val)[:120]))
            except Exception:
                pass

        # Walk the basis set object (one level deeper)
        bs = sk_param
        _print("\n=== basisSet methods:")
        for n in sorted(dir(bs)):
            if n.startswith("_"):
                continue
            try:
                val = getattr(bs, n)
                if callable(val):
                    _print("  %s()" % n)
                else:
                    _print("  %s = %s" % (n, repr(val)[:200]))
            except Exception:
                pass

        # Try standard accessors
        for nm in ("basisFunctions", "orbitals", "shells",
                    "elementParameters", "uniqueElements", "elements"):
            try:
                val = getattr(bs, nm)
                val = val() if callable(val) else val
                if isinstance(val, (list, tuple)):
                    _print("\nbs.%s -> list of len %d" % (nm, len(val)))
                    for i, x in enumerate(val[:5]):
                        _print("  [%d] type=%s repr=%s" % (
                            i, type(x).__name__, repr(x)[:120]))
                else:
                    _print("\nbs.%s -> type=%s" % (nm, type(val).__name__))
            except Exception as exc:
                _print("bs.%s failed: %s" % (nm, exc))

    # ---- Walk the basis / hamiltonian tree
    _print("\n--- hp shallow walk ---")
    if hp is not None:
        _walk(hp, "hp", depth=0, max_depth=2)
    _print("\n--- device walk ---")
    _walk(device, "device", depth=0, max_depth=2)

    # ---- Extract per-element basis function parameters
    out = {"version": "qatk_extract_bassani_basis_v1"}
    bf_by_element = {}

    # SlaterKosterTable typically has elementParameters() for each Element.
    elements_seen = set()
    try:
        all_elements = device.elements()
        unique_elements = []
        for el in all_elements:
            n = str(el)
            if n not in elements_seen:
                elements_seen.add(n)
                unique_elements.append(el)
        _print("\n=== Unique elements:", [str(e) for e in unique_elements])
    except Exception as exc:
        _print("elements() failed:", exc)
        unique_elements = []

    # ---- Try to extract orbital functions from the basis set
    bs = None
    try:
        bs = device.basisSet()
    except Exception:
        pass
    if bs is None:
        try:
            bs = hp.basisSet() if hp is not None else None
        except Exception:
            bs = None
    _print("\n=== Basis set:", type(bs).__name__ if bs is not None else None)
    if bs is not None:
        _walk(bs, "basisSet", depth=0, max_depth=2)
        try:
            bf_method = getattr(bs, "basisFunctions", None)
            if bf_method is not None:
                bfs = bf_method() if callable(bf_method) else bf_method
                _print("\n=== basisFunctions(): n =", len(bfs))
                for i, bf in enumerate(bfs[:20]):
                    _print("  bf[%d] type=%s" % (i, type(bf).__name__))
                    _walk(bf, "bf[%d]" % i, depth=1, max_depth=1)
        except Exception as exc:
            _print("basisFunctions failed:", exc)

    # ---- Try the "OrbitalParameters" path used in BassaniBasis
    # In V-2023.12 and later, hp typically exposes
    # hp.elementParameters(element) -> ElementParameters with orbitals.
    try:
        for el in unique_elements:
            try:
                ep = hp.elementParameters(el)
            except Exception as exc:
                _print("elementParameters(%s) failed: %s" % (el, exc))
                continue
            _print("\n=== elementParameters[%s] type=%s ===" % (
                str(el), type(ep).__name__))
            _walk(ep, "ep", depth=0, max_depth=2)
            try:
                orbs = ep.orbitals()
            except Exception:
                try:
                    orbs = ep.basisFunctions()
                except Exception:
                    orbs = []
            element_dump = []
            for j, orb in enumerate(orbs):
                _print("  orbital[%d] type=%s" % (j, type(orb).__name__))
                _walk(orb, "orb[%d]" % j, depth=2, max_depth=1)
                # Try to extract Slater parameters
                rec = {"index": j}
                for nm in ["principalQuantumNumber",
                          "angularMomentum",
                          "magneticQuantumNumber",
                          "label",
                          "name",
                          "shellLabel",
                          "occupation",
                          "neutralOccupation",
                          "valenceOccupation"]:
                    try:
                        val = getattr(orb, nm)
                        if callable(val):
                            val = val()
                        rec[nm] = _serialize(val)
                    except Exception:
                        pass
                # Slater coefficients / exponents
                for nm in ["slaterCoefficients", "exponents",
                          "contractionCoefficients", "zeta",
                          "exponent", "coefficient"]:
                    try:
                        val = getattr(orb, nm)
                        if callable(val):
                            val = val()
                        # Convert to 1/Bohr if it's a unit-bearing quantity
                        try:
                            zeta_bohr = _try_inUnits(val, 1.0 / Bohr)
                            if zeta_bohr is not None:
                                rec[nm + "_per_Bohr"] = zeta_bohr
                                continue
                        except Exception:
                            pass
                        rec[nm] = _serialize(val)
                    except Exception:
                        pass
                element_dump.append(rec)
            bf_by_element[str(el)] = element_dump
    except Exception as exc:
        _print("Top-level basis extraction failed:", exc)

    # ---- Save
    out["basis_functions"] = bf_by_element
    out_path = os.path.join(OUT_DIR, "qatk_bassani_basis.json")
    if not os.path.isdir(OUT_DIR):
        os.makedirs(OUT_DIR)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    _print("\nSaved ->", out_path)

    # ---- Also try to dump per-orbital evaluation on a coarse radial grid
    try:
        if "Si" in bf_by_element:
            r_grid_A = np.linspace(0.05, 6.0, 256)    # Bohr radii out to 6 A
            r_bohr = r_grid_A / 0.529177
            radials = {}
            for orb in bf_by_element["Si"]:
                idx = orb.get("index")
                # Evaluate Slater radial: r^{n-1} * sum_k coef_k * exp(-zeta_k * r)
                n_qn = orb.get("principalQuantumNumber")
                zetas = orb.get("slaterCoefficients_per_Bohr") or \
                        orb.get("exponents_per_Bohr") or \
                        orb.get("zeta_per_Bohr")
                coefs = orb.get("contractionCoefficients") or \
                        orb.get("coefficients")
                if not zetas or n_qn is None:
                    continue
                if not isinstance(zetas, list):
                    zetas = [zetas]
                if coefs is None:
                    coefs = [1.0] * len(zetas)
                if not isinstance(coefs, list):
                    coefs = [coefs]
                if len(coefs) < len(zetas):
                    coefs = coefs + [0.0] * (len(zetas) - len(coefs))
                R = np.zeros_like(r_bohr)
                for c, z in zip(coefs, zetas):
                    R += float(c) * np.exp(-float(z) * r_bohr)
                R *= r_bohr ** (int(n_qn) - 1)
                radials["orb_%02d" % idx] = R
            if radials:
                np.savez(
                    os.path.join(OUT_DIR, "qatk_bassani_radial.npz"),
                    r_A=r_grid_A, **radials)
                _print("Saved radial profiles ->",
                       os.path.join(OUT_DIR, "qatk_bassani_radial.npz"))
    except Exception as exc:
        _print("radial dump failed:", exc)

    _print("=" * 78)
    _print("DONE")
    _print("=" * 78)


if __name__ == "__main__":
    main()
