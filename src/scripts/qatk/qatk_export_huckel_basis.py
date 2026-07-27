# -*- coding: utf-8 -*-
"""Export QATK's Hoffmann Extended-Huckel basis/atom parameters as static JSON.

These are the ONLY inputs (besides the bare TB H/S) needed to reconstruct the bare
Extended-Huckel Hamiltonian from scratch and run a self-consistent-charge (SCC)
NEGF-Poisson loop:

    H0_ii = ionization potential of orbital i        (vacuum onsite)
    H0_ij = 0.5 * K * (H0_ii + H0_jj) * S_ij         (Wolfsberg-Helmholtz)
    SCC:  dH_ii = U_i * dq_i  -  phi_i                (Hubbard-U + long-range Hartree)

Introspected from HoffmannHuckelParameters.{Carbon,Hydrogen}_Basis:
  orbitals() -> SlaterOrbital with principalQuantumNumber / angularMomentum /
                slaterCoefficients (1/Bohr, single-zeta here),
  ionizationPotential() (per orbital, eV), onsiteHartreeShift() (Hubbard U, eV),
  wolfsbergHelmholtzConstant() (K), occupations(), numberOfValenceElectrons(),
  vacuumLevel().

Run:  /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \
          scripts/qatk/qatk_export_huckel_basis.py
Writes -> data/TB_ch_gnr_pn_0/huckel_params.json  and  .../TB_ch_gnr_pn_0.004/...
"""
import json
import os

import numpy as np
from QuantumATK import *

_SD = os.path.dirname(os.path.abspath(__file__))
_SRC_ROOT = os.path.dirname(os.path.dirname(_SD))
OUT_DIRS = [
    os.path.join(_SRC_ROOT, "data", "TB_ch_gnr_pn_0"),
    os.path.join(_SRC_ROOT, "data", "TB_ch_gnr_pn_0.004"),
]

BASES = {
    "C": HoffmannHuckelParameters.Carbon_Basis,
    "H": HoffmannHuckelParameters.Hydrogen_Basis,
}
Z_OF = {"C": 6, "H": 1}


def _arr(pq, unit):
    """PhysicalQuantity (scalar or vector) -> python float / list."""
    v = np.asarray(pq.inUnitsOf(unit)).reshape(-1)
    return [float(x) for x in v]


def element_params(bas):
    orbs = bas.orbitals()
    orbitals = []
    ip = _arr(bas.ionizationPotential(), eV)
    for k, o in enumerate(orbs):
        sc = _arr(o.slaterCoefficients(), Bohr ** -1)   # 1/Bohr
        orbitals.append({
            "index": k,
            "n": int(o.principalQuantumNumber()),
            "l": int(o.angularMomentum()),
            "zeta_invBohr": sc,                          # list (single-zeta -> len 1)
            "ionization_potential_eV": ip[k],
        })
    # onsiteHartreeShift may be per-orbital (equal values) -> take the scalar
    U = _arr(bas.onsiteHartreeShift(), eV)
    return {
        "orbitals": orbitals,
        "hubbard_U_eV": U,                               # per orbital (usually equal)
        "wolfsberg_helmholtz_K": float(bas.wolfsbergHelmholtzConstant()),
        "occupations": [float(x) for x in bas.occupations()],
        "n_valence_electrons": float(bas.numberOfValenceElectrons()),
        "vacuum_level_eV": _arr(bas.vacuumLevel(), eV)
        if hasattr(bas.vacuumLevel(), "inUnitsOf") else float(bas.vacuumLevel()),
    }


if processIsMaster():
    params = {
        "parametrization": "HoffmannHuckelParameters",
        "bohr_to_angstrom": float((1.0 * Bohr).inUnitsOf(Angstrom)),
        "elements": {},
    }
    for sym, bas in BASES.items():
        params["elements"][sym] = element_params(bas)
        params["elements"][sym]["Z"] = Z_OF[sym]

    txt = json.dumps(params, indent=2)
    for d in OUT_DIRS:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "huckel_params.json"), "w") as f:
            f.write(txt)
    print(txt)
    print("wrote huckel_params.json ->", OUT_DIRS)
