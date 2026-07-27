"""Does solve_bias's OPERATOR (leads from the ramped H, baseline H_eq) reproduce
QATK when handed QATK's own converged bias potential?

This evaluates one step of the SCF map at the true fixed point:
   phi = phi_qatk_bias  ->  n(phi)  vs  QATK bias Mulliken.
With the lead bug (contacts left at V=0) this should be clearly worse than the
~1 me the fully-consistent frozen-H construction gives.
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
from ch_gnr_equilibrium import load_device, ArcDensity, dftb_perturb
import ch_gnr_bias as B

WORKERS = 16
DATA = _SRC / "data" / "TB_ch_gnr_pn_0.004"
dev = load_device(DATA)
Ef, opa, S = dev["Ef"], dev["opa"], dev["S"]
z = dev["coords"][:, 2]
phi_eq = dev["phi_qatk_at"]

for V, tag in ((0.45, "p0p4500"), (-0.45, "m0p4500")):
    phi_b = np.load(DATA / f"phi_qatk_atom_Vbias_{tag}.npy")
    n_qatk = np.load(DATA / f"mulliken_qatk_Vbias_{tag}.npy")
    mu_L, mu_R = Ef, Ef - V
    lo, hi = min(mu_L, mu_R), max(mu_L, mu_R)
    in_lead = "L" if mu_L >= mu_R else "R"
    ramp = V * (z - z.min()) / (z.max() - z.min())

    print(f"--- V={V:+.3f} ---")
    for label, lead_shift in (("leads at V=0 (OLD, buggy)", None),
                              ("leads on ramp (NEW)", ramp),
                              ("leads on QATK dphi (ideal)", phi_b - phi_eq)):
        d2 = dict(dev)
        d2["H"] = (dev["H"] if lead_shift is None
                   else dftb_perturb(dev["H"], lead_shift, S, opa))
        dens = ArcDensity(d2, sigma="sancho_rubio", mu=lo)
        dens.H0 = dev["H"]
        n_at, _ = B.density_under_bias(dens, phi_b, phi_eq, lo, hi, in_lead,
                                       n_window=256, eta=1e-5, workers=WORKERS)
        dn = (n_at - n_qatk) * 1e3
        print(f"   {label:28s}: n(z) rms={np.sqrt((dn**2).mean()):8.3f} me  "
              f"max={np.abs(dn).max():8.3f} me   sum={n_at.sum():.4f}")
    print()
