"""Probe Ozaki Pade-approximant internals to see why M=128/256 do not
converge. Compare:
  - z_p ranges
  - R_p ranges
  - Sum of R_p × z_p^2 (this should stay bounded; if it diverges, the
    cfrac has lost precision)
  - Direct integration of f(x) = 1 / (1+e^x) using Ozaki residues:
      ∫_{-∞}^{0} f(x) dx = ln 2 ≈ 0.6931472
    This is the standard Ozaki test.

We test M = 32, 64, 128, 256, 512 and see if the integral converges.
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
    print("=" * 70)
    print("Ozaki cfrac internals")
    print("=" * 70)

    for M in [16, 32, 64, 128, 256, 512]:
        z_p, R_p = ozaki_poles_and_weights(M)
        print(f"\n  M = {M}")
        print(f"    z_p range: [{z_p.min():.3e}, {z_p.max():.3e}]")
        print(f"    R_p range: [{R_p.min():.3e}, {R_p.max():.3e}]")
        print(f"    |R_p| range: [{np.abs(R_p).min():.3e}, "
              f"{np.abs(R_p).max():.3e}]")
        print(f"    sum |R_p| = {np.abs(R_p).sum():.6f}")
        print(f"    sum R_p * z_p^2 = {(R_p * z_p**2).sum():.3e}")
        # finite integrand g(x)=1 (so ∫ f) -- check if Ozaki residues
        # reproduce ∫_{-∞}^{0} 1*f(x) dx = ln 2 =0.693147
        # Ozaki: ∫f = -2 sum R_p * Re[1] = -2 sum R_p
        approx = -2.0 * R_p.sum()
        ref = 0.6931471805599453
        print(f"    ∫_{{-∞}}^{{0}} f dx Ozaki = {approx:.10f} "
              f"(ref ln2 = {ref:.10f}, err = {approx-ref:+.2e})")

        # check pole position for kT = 0.025 eV
        oc = OzakiContour(mu=0.0, kT=KT, n_poles=M)
        cE, cw = oc.points_and_weights()
        print(f"    cE.imag (eV) range: [{cE.imag.min():.4e}, "
              f"{cE.imag.max():.4e}]")
        print(f"    |cw| range: [{np.abs(cw).min():.3e}, "
              f"{np.abs(cw).max():.3e}]")


if __name__ == "__main__":
    main()
