"""Does making the bias ramp FLAT over the terminal principal layers remove the
contact spikes?

Diagnosis: the NEGF partitioning assumes the terminal PLs are bulk electrode at the
applied voltage (flat phi).  Our linear ramp instead tilts them by ~9.9 mV, where
QATK's true dphi is flat to <1 mV.  That (a) makes Sigma inconsistent with the block
it was built from and (b) plants a dipole at the contact.  Result: terminal-layer
residual 1.52 me rms vs 0.33 me in the interior.

Fix under test: ramp(z) = 0 over the first `flat` PLs, V over the last `flat` PLs,
linear in between -- i.e. apply the Dirichlet condition at the INNER edge of the
contact layers.  Used both for the lead construction and as the additive ramp.

Guard rail (learned the hard way, see memory ch-gnr-leadclamp-vs-reporting-buffer):
clamping MORE than one PL erases the depletion overshoot and bleeds error inward, so
`flat` is scanned, not assumed.

Evaluated at QATK's OWN converged bias phi, so this isolates the boundary treatment
from SCF convergence entirely.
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
from ch_gnr_equilibrium import load_device, ArcDensity, dftb_perturb
import ch_gnr_bias as B

WORKERS = 16
DATA = _SRC / "data" / "TB_ch_gnr_pn_0.004"
dev = load_device(DATA)
Ef, opa, S = dev["Ef"], dev["opa"], dev["S"]
z = dev["coords"][:, 2]
phi_eq = dev["phi_qatk_at"]
T_per = float(dev["meta"]["armchair_period_angstrom"])
nPL = int(round((z.max() - z.min()) / T_per)) + 1
per = np.clip(np.floor((z - z.min()) / T_per + 1e-6).astype(int), 0, nPL - 1)


_uper = np.unique(per)                     # actually-occupied layer indices


def flat_contact_ramp(V, flat):
    """0 over the first `flat` PLs, V over the last `flat`, linear between."""
    if flat <= 0:
        return V * (z - z.min()) / (z.max() - z.min())
    lo = z[per == _uper[flat - 1]].max()    # inner edge of the left contact block
    hi = z[per == _uper[-flat]].min()       # inner edge of the right contact block
    r = np.clip((z - lo) / (hi - lo), 0.0, 1.0)
    return V * r


for V, tag in ((0.225, "p0p2250"), (0.45, "p0p4500")):
    nqf = DATA / f"mulliken_qatk_Vbias_{tag}.npy"
    pqf = DATA / f"phi_qatk_atom_Vbias_{tag}.npy"
    if not (nqf.exists() and pqf.exists()):
        print(f"[skip] V={V:+.3f}: QATK reference missing"); continue
    n_qatk = np.load(nqf); phi_b = np.load(pqf)
    mu_L, mu_R = Ef, Ef - V
    lo_, hi_ = min(mu_L, mu_R), max(mu_L, mu_R)
    in_lead = "L" if mu_L >= mu_R else "R"
    interior = (per >= 2) & (per <= nPL - 3)
    term = (per == 0) | (per == nPL - 1)

    print(f"=== V={V:+.3f} (evaluated at QATK's own converged phi) ===")
    print(f"{'flat PLs':>9} {'all rms':>9} {'interior':>9} {'terminal':>9} {'max':>8}"
          f"   {'ramp tilt over PL0 (mV)':>24}")
    for flat in (0, 1, 2, 3):
        ramp = flat_contact_ramp(V, flat)
        tilt = (ramp[per == 0].max() - ramp[per == 0].min()) * 1e3
        d2 = dict(dev)
        d2["H"] = dftb_perturb(dev["H"], ramp, S, opa)
        dens = ArcDensity(d2, sigma="sancho_rubio", mu=lo_)
        dens.H0 = dev["H"]
        n_at, _ = B.density_under_bias(dens, phi_b, phi_eq, lo_, hi_, in_lead,
                                       n_window=256, eta=1e-5, workers=WORKERS)
        dn = (n_at - n_qatk) * 1e3
        print(f"{flat:9d} {np.sqrt((dn**2).mean()):9.3f} "
              f"{np.sqrt((dn[interior]**2).mean()):9.3f} "
              f"{np.sqrt((dn[term]**2).mean()):9.3f} {np.abs(dn).max():8.3f}"
              f"   {tilt:24.2f}", flush=True)
    print()
