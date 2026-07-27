"""Does making the semi-implicit map STATIONARY (iterate on the grid deviation, feed
it explicitly as the linearisation point) let Anderson cut 40 iterations to 5-10?

Baseline: per-atom phi, kappa2*prev self-updating, mixing OFF. Converges monotonically
but at ~0.845/iter early and ~0.96/iter in the tail -- the tail is the depletion
region, where mu sits in the 1.1 eV gap so the true response is ~0 while a uniform
kappa2 keeps damping it.

Test: dphi_grid_{k+1} = Solve(rho(n(phi(dphi_grid_k)))/eps0 + kappa2 dphi_grid_k),
Anderson on dphi_grid. Fixed point identical (kappa2*dphi cancels), so any speedup is
free.

Runs LONG enough to see the tail (that is where the baseline dies), and reports the
iteration count to reach 1e-3 and 2e-4 -- the numbers that actually matter.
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
V = 0.225
N_IT = 30
dev = load_device(_SRC / "data" / "TB_ch_gnr_pn_0.004")

CONFIGS = [
    ("baseline: per-atom, no mixing        ", dict(anderson=0, mixp=1.0,
                                                  grid_anderson=0)),
    ("grid + Anderson(6, beta=1.0)         ", dict(anderson=0, mixp=1.0,
                                                  grid_anderson=6)),
    ("grid + Anderson(10, beta=1.0)        ", dict(anderson=0, mixp=1.0,
                                                  grid_anderson=10)),
    ("grid + Anderson(6,  beta=0.7)        ", dict(anderson=0, mixp=0.7,
                                                  grid_anderson=6)),
]

print(f"V={V:+.3f}, lam_TF=1.0, {N_IT} iters max, workers={WORKERS}\n", flush=True)
for label, kw in CONFIGS:
    traj = []

    class _Tap:                       # capture |dphi| without touching solve_bias
        def write(self, s):
            if "|dphi|=" in s:
                try:
                    traj.append(float(s.split("|dphi|=")[1].split()[0]))
                except (ValueError, IndexError):
                    pass
            _real.write(s)

        def flush(self):
            _real.flush()

    _real = sys.stdout
    sys.stdout = _Tap()
    try:
        B.solve_bias(dev, V, max_iter=N_IT, tol=1e-9, lam_TF=1.0, eta=1e-5,
                     n_window=256, workers=WORKERS, verbose=True, **kw)
    finally:
        sys.stdout = _real

    t = np.array(traj)
    def first_below(x):
        w = np.where(t < x)[0]
        return f"{w[0] + 1}" if len(w) else f">{len(t)}"
    print(f"\n{label}")
    print("   " + " ".join(f"{x:.1e}" for x in t))
    print(f"   -> iters to 1e-3: {first_below(1e-3):>4}   "
          f"to 2e-4: {first_below(2e-4):>4}   final {t[-1]:.2e}\n", flush=True)
