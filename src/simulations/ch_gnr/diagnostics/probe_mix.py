"""Why won't the bias loop converge, now that the operator is right?

Hypothesis: DeviationPoisson.step() carries INTERNAL STATE -- the Debye/Kerker
history `self.prev`, added as kappa2*prev to the source each call.  That makes the
SCF map F(phi) NON-STATIONARY (it depends on call history, not just phi), which
violates the assumption Anderson mixing is built on.  With lam_TF=0 the state
disappears and F becomes a clean fixed-point map that Anderson can actually solve.

Prints the |dphi| trajectory for a few settings at V=+0.225 so the trend is visible
(converging / flat / diverging), rather than one final number.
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

# leads on the ramp (session-15 fix), built once and reused for every setting
d2 = dict(dev); d2["H"] = dftb_perturb(dev["H"], ramp, S, opa)
dens = ArcDensity(d2, sigma="sancho_rubio", mu=lo)
dens.H0 = dev["H"]
print(f"V={V:+.3f}, {N_IT} iters, leads on ramp\n")

for lam_TF, beta, depth in ((2.0, 0.30, 6),     # current default
                            (0.0, 0.30, 8),     # stateless Poisson + Anderson
                            (0.0, 0.15, 8),
                            (0.0, 0.50, 10)):
    pois = DeviationPoisson(dev["phi_grid"], dev["dsp"], dev["coords"],
                            a_orb=3.0, lam_TF=lam_TF)
    mixer = B._Anderson(depth=depth, beta=beta)
    phi = phi_q + ramp
    traj = []
    for it in range(N_IT):
        n_at, _ = B.density_under_bias(dens, phi, phi_q, lo, hi, in_lead,
                                       n_window=256, eta=1e-5, workers=WORKERS)
        dphi_at, _ = pois.step(n_at - n_ref)
        phi_new = phi_q + dphi_at + ramp
        traj.append(float(np.abs(phi_new - phi).max()))
        phi = mixer.step(phi, phi_new)
    tag = f"lam_TF={lam_TF:<4} beta={beta:<5} depth={depth}"
    print(f"{tag}\n   " + " ".join(f"{t:.1e}" for t in traj), flush=True)
