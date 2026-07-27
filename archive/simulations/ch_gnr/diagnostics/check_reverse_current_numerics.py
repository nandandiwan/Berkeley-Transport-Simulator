"""Is the reverse-bias current gap NUMERICS or PHYSICS?

From-scratch reverse branch vs QATK:
    V=-0.450   ours 4.25e-17   QATK 4.43e-17   ratio 0.96   (both at their floor)
    V=-0.675   ours 2.42e-16   QATK 2.51e-13   ratio 0.001  <-- 1000x low
    V=-0.900   ours 8.12e-10   QATK 1.45e-09   ratio 0.56

QATK's reverse current rises 4.4e-17 -> 2.5e-13 -> 1.5e-9 across those three points, so
-0.675 is the TUNNELLING ONSET, where I depends exponentially on the barrier and on how
well the energy integral resolves the band tails.  Two candidate explanations:

  (a) NUMERICS -- the window grid (601 pts) or eta (1e-5) under-resolves a sharp
      tail feature, so our integral misses it.  Then I should MOVE when we refine.
  (b) PHYSICS  -- our barrier is a few mV off and tunnelling amplifies that
      exponentially.  Then I should be STABLE under refinement.

This settles it by recomputing I from the SAME converged from-scratch potential while
sweeping the energy-grid density and eta.  If I is flat to a few percent, it is (b).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_SIM = _HERE.parent
_SRC = _SIM.parents[1]
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _SIM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from negf_functions import KT
from ch_gnr_equilibrium import load_device, dftb_perturb
from ch_gnr_transmission import transmission_curve, landauer_current
import ch_gnr_bias as B

WORKERS = 24
DATA = _SRC / "data" / "TB_ch_gnr_pn_0.004"
DATA0 = _SRC / "data" / "TB_ch_gnr_pn_0"
dev = load_device(DATA)
Ef, b, opa = dev["Ef"], dev["block"], dev["opa"]
S = dev["S"].astype(np.complex128)
H_neutral = np.load(DATA0 / "H_device.npy").astype(np.complex128)
qiv = np.load(DATA / "qatk_iv.npz")

CASES = [(-0.675, "m0p6750"), (-0.900, "m0p9000"), (-0.450, "m0p4500")]
print(f"{'V':>8}{'ne_T':>7}{'eta':>9}{'I (A)':>14}{'QATK (A)':>14}{'ratio':>10}"
      f"{'maxT':>12}")
for V, tag in CASES:
    f = _SIM / f"ch_gnr_bias_ABS_result_{tag}.npz"
    if not f.exists():
        print(f"{V:+8.3f}   [no result file {f.name}]")
        continue
    r = np.load(f, allow_pickle=True)
    H = dftb_perturb(H_neutral, r["phi"], S, opa)
    mu_L, mu_R = Ef, Ef - V
    j = int(np.argmin(np.abs(qiv["V"] - V)))
    Iq = float(qiv["I"][j]) if abs(float(qiv["V"][j]) - V) < 1e-6 else np.nan
    for ne in (601, 2001, 6001):
        for eta in (1e-5, 1e-6):
            Eg = B._window_grid(mu_L, mu_R, ne)
            T = transmission_curve(Eg, H, S, b, eta=eta, n_workers=WORKERS)
            I = B.QATK_CURRENT_SIGN * landauer_current(Eg, T, mu_L, mu_R, KT)
            print(f"{V:+8.3f}{ne:7d}{eta:9.0e}{I:+14.4e}{Iq:+14.4e}"
                  f"{abs(I)/abs(Iq) if Iq else float('nan'):10.4f}{T.max():12.3e}",
                  flush=True)
    print()
print("Flat under refinement => the gap is the BARRIER (physics), not the integral.")
