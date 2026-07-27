"""Analytic test of Berkeley's Ozaki residues using a single-level GF.

For G^R(z) = 1/(z - eps + i*0+) the equilibrium occupation is exactly
the Fermi function:

    n(eps) = ∫ dE [-1/π Im G^R(E)] f(E - mu)
           = ∫ dE δ(E - eps) f(E - mu)
           = f(eps - mu).

Berkeley's Ozaki claims:

    n = 0.5 - 2 kT  Σ_p R_p  Re G^R(mu + i z_p kT).

Compute this for varying M and compare to the analytic answer.
This is the simplest possible end-to-end test of the Pade closure.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from energy_integration import OzakiContour, ozaki_poles_and_weights
from negf_functions import KT


def main():
    print("=" * 78)
    print("Analytic Ozaki test: single-level GF  G^R = 1/(z - eps)")
    print("Compare to f(eps - mu).  kT =", KT, "eV")
    print("=" * 78)

    mu = 0.0
    test_levels = [
        ("eps = -2 eV (well below mu)",   -2.0),
        ("eps = -0.5 eV (1 eV below mu)", -0.5),
        ("eps = -2 kT below mu",          -2 * KT),
        ("eps = +2 kT above mu",          +2 * KT),
        ("eps = +0.5 eV (above mu)",      +0.5),
        ("eps = +2 eV (above mu)",        +2.0),
    ]
    Ms = [8, 16, 32, 64, 128, 256, 512]

    for label, eps in test_levels:
        f_exact = 1.0 / (1.0 + np.exp((eps - mu) / KT))
        print(f"\n  {label}:  f_exact = {f_exact:.10f}")
        for M in Ms:
            z_p, R_p = ozaki_poles_and_weights(M)
            E_p = mu + 1j * z_p * KT
            G_p = 1.0 / (E_p - eps)
            n = 0.5 - 2.0 * KT * np.sum(R_p * np.real(G_p))
            err = n - f_exact
            print(f"    M={M:>3}: n = {n:.10f},  err = {err:+.3e}")


if __name__ == "__main__":
    main()
