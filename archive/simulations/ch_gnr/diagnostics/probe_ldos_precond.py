"""Does the LDOS preconditioner get us to 5-10 iterations?

The tail rate (~0.96/iter) comes from using ONE global lam_TF for a device that is
metallic at the degenerate contacts and gapped through the depletion region. The
literature answer for inhomogeneous systems is a position-resolved response:
Herbst & Levitt's parameter-free LDOS preconditioner, or Lin & Yang's elliptic
preconditioner. NEGF gives us the LDOS for free, so this is cheap here.

Solves (I - K.D) x = r matrix-free by GMRES, D_a = LDOS at the window centre.

Compares against the two best schemes found so far at the SAME bias, and prints the
LDOS spread -- the number that shows why a single lam_TF cannot work.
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
N_IT = 20
V = float(sys.argv[1]) if len(sys.argv) > 1 else 0.225
dev = load_device(_SRC / "data" / "TB_ch_gnr_pn_0.004")

# UNTESTED configs first. The two reference schemes are already measured at this
# bias, so re-running them would waste ~26 min:
#   baseline (semi-impl TF=1.0, no mix): to 1e-3 = 12, to 2e-4 > 20, final 5.57e-4
#   grid map + Anderson(6)             : to 1e-3 =  9, to 2e-4 = 16, final 1.82e-5
CONFIGS = [
    ("LDOS(window-avg) Newton, TF=0        ",
     dict(lam_TF=0.0, anderson=0, mixp=1.0, grid_anderson=0, ldos_precond=True)),
    ("LDOS(window-avg) Newton + Anderson(6)",
     dict(lam_TF=0.0, anderson=6, mixp=1.0, grid_anderson=0, ldos_precond=True)),
    ("LDOS + semi-impl TF=1.0 (same start) ",
     dict(lam_TF=1.0, anderson=0, mixp=1.0, grid_anderson=0, ldos_precond=True)),
    ("baseline semi-impl TF=1.0, no mix    ",
     dict(lam_TF=1.0, anderson=0, mixp=1.0, grid_anderson=0, ldos_precond=False)),
]

print(f"V={V:+.3f}   {N_IT} iters   workers={WORKERS}\n", flush=True)
for label, kw in CONFIGS:
    traj = []

    class _Tap:
        def write(self, s):
            if "|dphi|=" in s:
                try:
                    traj.append(float(s.split("|dphi|=")[1].split()[0]))
                except (ValueError, IndexError):
                    pass
            elif "LDOS preconditioner:" in s:
                _real.write(s)
        def flush(self):
            _real.flush()

    _real = sys.stdout
    sys.stdout = _Tap()
    try:
        B.solve_bias(dev, V, max_iter=N_IT, tol=1e-9, eta=1e-5, n_window=256,
                     workers=WORKERS, verbose=True, **kw)
    except Exception as exc:
        sys.stdout = _real
        print(f"{label}\n   RAISED {type(exc).__name__}: {exc}\n", flush=True)
        continue
    finally:
        sys.stdout = _real

    t = np.array(traj)
    if not len(t):
        print(f"{label}\n   no output\n", flush=True); continue
    def first_below(x):
        w = np.where(t < x)[0]
        return str(w[0] + 1) if len(w) else f">{len(t)}"
    print(f"{label}")
    print("   " + " ".join(f"{x:.1e}" for x in t))
    print(f"   -> to 1e-3: {first_below(1e-3):>4}   to 2e-4: {first_below(2e-4):>4}"
          f"   to 1e-5: {first_below(1e-5):>4}   final {t[-1]:.2e}\n", flush=True)
