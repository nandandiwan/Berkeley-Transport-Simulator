"""Kerker preconditioner vs the semi-implicit scheme, head to head.

Baseline (session-15 winner): semi-implicit, kappa2*prev inside the Poisson source
(lam_TF=1.0), NO mixing -> monotonic but only ~0.845 per iteration.

Kerker (Kerker, PRB 23, 3082 (1981); the standard sloshing cure, and the partner
Anderson wants): filter the RESIDUAL by q^2/(q^2+q0^2), q0 = 1/lam_TF, with a
STATELESS Poisson (lam_TF=0). Because the filter is a fixed linear operator the SCF
map stays stationary, so Anderson is valid on top -- the combination the NEGF-Poisson
literature recommends (predictor-corrector + Anderson).

Reports the |dphi| trajectory and the average contraction factor per iteration.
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
print(f"V={V:+.3f}, {N_IT} iters, leads on ramp\n", flush=True)

CONFIGS = [
    # (label, lam_TF_poisson, kerker_len, anderson_depth, beta)
    ("semi-implicit lam_TF=1.0, no mix  (BASELINE)", 1.0, 0.0, 0, 1.0),
    ("Kerker 1.0 + stateless, no mix",               0.0, 1.0, 0, 1.0),
    ("Kerker 1.0 + stateless + Anderson(8,0.5)",     0.0, 1.0, 8, 0.5),
    ("Kerker 2.0 + stateless + Anderson(8,0.5)",     0.0, 2.0, 8, 0.5),
    ("Kerker 1.0 + semi-impl 1.0 + Anderson(8,0.5)", 1.0, 1.0, 8, 0.5),
]

for label, lam_p, kerk, depth, beta in CONFIGS:
    pois = DeviationPoisson(dev["phi_grid"], dev["dsp"], dev["coords"],
                            a_orb=3.0, lam_TF=lam_p)
    kfilt = B._Kerker(z, kerk) if kerk > 0 else None
    mixer = B._Anderson(depth=depth, beta=beta) if depth else None
    phi = phi_q + ramp
    traj, ntot = [], []
    for it in range(N_IT):
        n_at, _ = B.density_under_bias(dens, phi, phi_q, lo, hi, in_lead,
                                       n_window=256, eta=1e-5, workers=WORKERS)
        dphi_at, _ = pois.step(n_at - n_ref)
        phi_new = phi_q + dphi_at + ramp
        traj.append(float(np.abs(phi_new - phi).max()))
        ntot.append(float(n_at.sum()))
        if kfilt is not None:
            phi_new = phi + kfilt(phi_new - phi)
        phi = (mixer.step(phi, phi_new) if mixer
               else (1 - beta) * phi + beta * phi_new)
    t = np.array(traj)
    good = t[-1] < t[0] and np.isfinite(t).all()
    rate = (t[-1] / t[0]) ** (1.0 / (len(t) - 1)) if good and t[0] > 0 else float("nan")
    print(f"{label}", flush=True)
    print("   |dphi| " + " ".join(f"{x:.1e}" for x in traj), flush=True)
    print("   n_tot  " + " ".join(f"{x-1200:+.2f}" for x in ntot), flush=True)
    print(f"   -> final {t[-1]:.2e}   contraction/iter {rate:.4f}"
          f"   {'OK' if good else 'DIVERGED/FLAT'}\n", flush=True)
