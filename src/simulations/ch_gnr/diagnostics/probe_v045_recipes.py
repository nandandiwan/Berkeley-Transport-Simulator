"""Which SCF recipe converges at V=+0.45 -- the bias that actually breaks?

At +0.225 the semi-implicit lam_TF=1.0 / no-mixing recipe converges monotonically.
At +0.45 it descends to 1.10e-3 by iteration 21 and then LIMIT-CYCLES at ~6e-3: the
bias window there carries ~10.6 e, so dn/dphi is far stiffer and lam_TF=1.0 no longer
damps enough.

Probe candidates AT +0.45 rather than extrapolating from the easier bias:
  (a) stronger semi-implicit damping (lam_TF=0.5) -- monotonic but slow at 0.225
  (b) Kerker + Anderson -- measured 0.6446/iter at 0.225 (vs 0.8431 baseline)
  (c) stationary grid map + Anderson -- the structural fix
  (d) both damping mechanisms together

Reports the trajectory, the MINIMUM reached and where, and whether it is still
descending at the end -- a recipe that dives then diverges is worse than a slower
monotonic one, because we only checkpoint the final iterate.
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
from ch_gnr_equilibrium import load_device
import ch_gnr_bias as B

WORKERS = 16
V = 0.45
N_IT = 26
dev = load_device(_SRC / "data" / "TB_ch_gnr_pn_0.004")

CONFIGS = [
    ("a) semi-impl lam_TF=0.5, no mix   ",
     dict(lam_TF=0.5, anderson=0, mixp=1.0, kerker=0.0, grid_anderson=0)),
    ("b) Kerker 1.0 + stateless + And(8)",
     dict(lam_TF=0.0, anderson=8, mixp=0.5, kerker=1.0, grid_anderson=0)),
    ("c) grid map + Anderson(8), TF=1.0 ",
     dict(lam_TF=1.0, anderson=0, mixp=1.0, kerker=0.0, grid_anderson=8)),
    ("d) Kerker 1.0 + semi-impl 1.0 + And(8)",
     dict(lam_TF=1.0, anderson=8, mixp=0.5, kerker=1.0, grid_anderson=0)),
    ("e) grid map + Anderson(8), TF=0.5 ",
     dict(lam_TF=0.5, anderson=0, mixp=1.0, kerker=0.0, grid_anderson=8)),
]

print(f"V={V:+.3f}  (the bias that limit-cycles)   {N_IT} iters   workers={WORKERS}\n",
      flush=True)
for label, kw in CONFIGS:
    traj = []

    class _Tap:
        def write(self, s):
            if "|dphi|=" in s:
                try:
                    traj.append(float(s.split("|dphi|=")[1].split()[0]))
                except (ValueError, IndexError):
                    pass
        def flush(self):
            pass

    _real = sys.stdout
    sys.stdout = _Tap()
    try:
        B.solve_bias(dev, V, max_iter=N_IT, tol=1e-9, eta=1e-5, n_window=256,
                     workers=WORKERS, verbose=True, **kw)
    except Exception as exc:                      # a diverging recipe can blow up
        sys.stdout = _real
        print(f"{label}\n   RAISED {type(exc).__name__}: {exc}\n", flush=True)
        continue
    finally:
        sys.stdout = _real

    t = np.array(traj)
    if not len(t):
        print(f"{label}\n   no output\n", flush=True); continue
    imin = int(np.argmin(t))
    tail_rising = len(t) > 5 and t[-1] > t[imin] * 1.5
    print(f"{label}")
    print("   " + " ".join(f"{x:.1e}" for x in t))
    print(f"   -> min {t.min():.2e} @ iter {imin}   final {t[-1]:.2e}   "
          f"{'LIMIT-CYCLES/RISES' if tail_rising else 'still descending — OK'}\n",
          flush=True)
