"""Is QATK's (n, phi) a fixed point of the from-scratch operators?

  phi* = ramp + VacuumPoisson(n_qatk - n_neutral - dop)      [should ~= phi_qatk]
  n'   = NEGF_abs(phi*)                                       [compare to n_qatk]

If n' ~= n_qatk in the interior, QATK's solution IS a fixed point and the loop
just needs better convergence (mixing/Anderson).  If not, the operators don't
share QATK's fixed point -> a systematic charge/Poisson/Ef error to hunt.
"""
import os, sys
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")
from pathlib import Path
import numpy as np
_SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_SRC / "simulations" / "ch_gnr"))
for p in ("", "negf", "poisson"):
    sys.path.insert(0, str(_SRC / p))
from ch_gnr_equilibrium import (load_device, ArcDensity, DeviationPoisson,
                                dftb_perturb, dopant_ion_per_atom)

Dd = _SRC / "data" / "TB_ch_gnr_pn_0.004"; D0 = _SRC / "data" / "TB_ch_gnr_pn_0"
dev = load_device(str(Dd))
H_neutral = np.load(D0 / "H_device.npy").astype(np.complex128)
n_neutral = np.load(D0 / "mulliken_qatk_per_atom.npy").astype(float)
S = dev["S"]; opa = dev["opa"]; off = dev["off"]; b = dev["block"]
N = dev["H"].shape[0]; nb = N // b
z = dev["coords"][:, 2]; lay = np.array([off[a] // b for a in range(len(opa))])
Vbi = float(dev["phi_grid"][:, :, -1].mean() - dev["phi_grid"][:, :, 0].mean())
nq = dev["n_ref"]; dop = dopant_ion_per_atom(dev)
buffer_layers = 2
it = (lay >= buffer_layers) & (lay <= nb - buffer_layers - 1)

# phi* from QATK charge (a_orb=3, vacuum)
pois = DeviationPoisson(dev["phi_grid"], dev["dsp"], dev["coords"], a_orb=3.0, lam_TF=0.0)
phi_star, _ = pois.step_abs((nq - n_neutral) - dop, Vbi)
phi_star[lay < buffer_layers] = 0.0
phi_star[lay >= nb - buffer_layers] = Vbi

# leads: rigid-shifted neutral (same as loop)
phi_lead = np.where(lay <= buffer_layers - 1, 0.0,
                    np.where(lay >= nb - buffer_layers, Vbi,
                             Vbi * (lay - (buffer_layers - 1)) / (nb - 2 * buffer_layers + 1)))
dev["H"] = dftb_perturb(H_neutral, phi_lead, S, opa)
dens = ArcDensity(dev, sigma="sancho_rubio")
dens.H_baseline = H_neutral

nprime = dens.n_atom_abs(phi_star)
dphi = (phi_star - dev["phi_qatk_at"]) * 1e3
dn = (nprime - nq) * 1e3
print("phi* vs phi_qatk : interior rms=%.2f mV  max=%.2f mV" % (
    np.sqrt((dphi[it]**2).mean()), np.abs(dphi[it]).max()))
print("NEGF(phi*) vs n_qatk : interior rms=%.4f me  max=%.4f me" % (
    np.sqrt((dn[it]**2).mean()), np.abs(dn[it]).max()))
print("  -> if n' rms << 3 me, QATK is a fixed point (converge better);"
      " if ~3 me, operator mismatch.")
for L in range(nb):
    m = lay == L
    print("  L%d: dn=%+.3f me  dphi=%+.2f mV" % (L, dn[m].mean(), dphi[m].mean()))
