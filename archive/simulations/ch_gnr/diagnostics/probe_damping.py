"""Find a stable damping setting for the corrected-H bias SCF.

The DFTB perturbation H = H0 - 0.5 S (v_i+v_j) touches every matrix element (S has
off-diagonals up to 0.49), so dn/dphi is much larger than with the old diagonal-only
form -- the loop that used to converge now sloshes.  kappa2 = 1/lam_TF^2 in
DeviationPoisson is a Kerker-style preconditioner; the standard cure for charge
sloshing is to make that screening length comparable to (or shorter than) the
interatomic spacing.  Probe (lam_TF, beta) at V=+0.15 and report the |dphi| trend.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
from pathlib import Path
import numpy as np

_SRC = Path("/home/nandan_diwan/Desktop/NEGF_project/Berkeley-Transport-Simulator/src")
_HERE = _SRC / "simulations" / "ch_gnr"
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from ch_gnr_equilibrium import load_device
import ch_gnr_bias as B

WORKERS = 16
N_IT = 14
V = 0.15
dev = load_device(_SRC / "data" / "TB_ch_gnr_pn_0.004")

print(f"probe at V={V:+.3f}, {N_IT} iters, workers={WORKERS}")
print(f"{'lam_TF':>7} {'beta':>6} {'and':>4} | {'|dphi| trajectory (V)':<58} {'last':>9}")
results = []
for lam_TF in (2.0, 1.0, 0.5):
    for beta, anderson in ((0.3, 6), (0.1, 6), (0.1, 0)):
        traj = []
        # capture the printed trend by re-implementing the loop inline is fragile;
        # instead run solve_bias with verbose=False and a small max_iter, then read
        # the residual it reports back via a monkeypatched print-free path.
        r = B.solve_bias(dev, V, max_iter=N_IT, mixp=beta, tol=0.0,
                         lam_TF=lam_TF, eta=1e-5, n_window=256, workers=WORKERS,
                         verbose=False, anderson=anderson, orbital_hartree=False,
                         return_context=False)
        # recompute the final residual explicitly
        phi = r["phi"]
        n_ref = dev["n_ref"]; phi_q = dev["phi_qatk_at"]
        z = dev["coords"][:, 2]
        ramp = V * (z - z.min()) / (z.max() - z.min())
        Ef = dev["Ef"]
        mu_L, mu_R = Ef, Ef - V
        lo, hi = min(mu_L, mu_R), max(mu_L, mu_R)
        from ch_gnr_equilibrium import ArcDensity, DeviationPoisson
        dens = ArcDensity(dev, sigma="sancho_rubio", mu=lo)
        pois = DeviationPoisson(dev["phi_grid"], dev["dsp"], dev["coords"],
                                a_orb=3.0, lam_TF=lam_TF)
        n_at, _ = B.density_under_bias(dens, phi, phi_q, lo, hi,
                                       "L" if mu_L >= mu_R else "R",
                                       n_window=256, eta=1e-5, workers=WORKERS)
        dphi_at, _ = pois.step(n_at - n_ref)
        res = float(np.abs(phi_q + dphi_at + ramp - phi).max())
        results.append((lam_TF, beta, anderson, res, n_at.sum()))
        print(f"{lam_TF:7.1f} {beta:6.2f} {anderson:4d} | "
              f"n_tot={n_at.sum():10.3f}  final |dphi| = {res:.3e}", flush=True)

print()
results.sort(key=lambda t: t[3])
print("best:", results[0])
