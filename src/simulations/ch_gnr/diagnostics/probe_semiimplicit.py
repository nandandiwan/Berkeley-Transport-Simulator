"""The consistent semi-implicit (Newton-linearised) scheme -- NO extra mixing.

b += kappa2*self.prev is the standard linearisation:  n(phi) ~ n_old + D(phi-phi_old),
kappa2 = e D/eps0  =>  (-lap + kappa2) phi = rho(n_old)/eps0 + kappa2 phi_old.
`prev` is therefore the LINEARISATION POINT and must equal the deviation of the phi
at which the density was evaluated.  Applying linear/Anderson mixing on top breaks
that correspondence (phi_at != phi_qatk + prev + ramp), which is what makes the loop
wander.  Iterating dphi_{k+1} = step(n(phi_k)) with NO mixing keeps it exact, and the
kappa2 term supplies the damping by itself.

Scan lam_TF: shorter screening length = stronger damping (and kappa2 = e D/eps0 with
the TRUE local DOS would be the optimal choice).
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
from ch_gnr_equilibrium import load_device, ArcDensity, DeviationPoisson, dftb_perturb
import ch_gnr_bias as B

WORKERS = 16
N_IT = 16
V = 0.225
dev = load_device(_SRC / "data" / "TB_ch_gnr_pn_0.004")
Ef, opa, S = dev["Ef"], dev["opa"], dev["S"]
z = dev["coords"][:, 2]
n_ref, phi_q = dev["n_ref"], dev["phi_qatk_at"]
ramp = V * (z - z.min()) / (z.max() - z.min())
mu_L, mu_R = Ef, Ef - V
lo, hi = min(mu_L, mu_R), max(mu_L, mu_R)
in_lead = "L" if mu_L >= mu_R else "R"

d2 = dict(dev); d2["H"] = dftb_perturb(dev["H"], ramp, S, opa)
dens = ArcDensity(d2, sigma="sancho_rubio", mu=lo)
dens.H0 = dev["H"]
print(f"V={V:+.3f}, {N_IT} iters, leads on ramp, NO mixing (pure semi-implicit)\n",
      flush=True)

for lam_TF in (3.0, 2.0, 1.0, 0.5):
    pois = DeviationPoisson(dev["phi_grid"], dev["dsp"], dev["coords"],
                            a_orb=3.0, lam_TF=lam_TF)
    phi = phi_q + ramp
    traj, ntot = [], []
    for it in range(N_IT):
        n_at, _ = B.density_under_bias(dens, phi, phi_q, lo, hi, in_lead,
                                       n_window=256, eta=1e-5, workers=WORKERS)
        dphi_at, _ = pois.step(n_at - n_ref)
        phi_new = phi_q + dphi_at + ramp
        traj.append(float(np.abs(phi_new - phi).max()))
        ntot.append(float(n_at.sum()))
        phi = phi_new                      # no mixing: prev IS the evaluation point
    print(f"lam_TF={lam_TF}", flush=True)
    print("   |dphi| " + " ".join(f"{t:.1e}" for t in traj), flush=True)
    print("   n_tot  " + " ".join(f"{t-1200:+.2f}" for t in ntot), flush=True)
