"""Is the from-scratch loop's BASELINE really parameter-only?

`solve_bias_absolute` / `run_absolute` use `TB_ch_gnr_pn_0/H_device.npy` as
`H_neutral`.  That file is QATK's CONVERGED NEUTRAL-DEVICE Hamiltonian, i.e. it
already contains the neutral device's self-consistent Hartree term
`0.5 S (v_i + v_j)`.  The docstring claims this is fine because `bare_huckel.py`
reconstructs it exactly from the static parameters -- but bare_huckel reconstructs
H0 (IP + Wolfsberg-Helmholtz), which is the VACUUM matrix, not the converged one.

So: quantify the gap.  If  H_neutral_qatk - H0_bare  is non-negligible, the loop is
starting from a (mild) QATK crutch and the honest from-scratch baseline is H0_bare
plus a self-consistently determined neutral v.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import sys, json
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_SIM = _HERE.parent
_SRC = _SIM.parents[1]
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _SIM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bare_huckel import (load_huckel_params, ip_per_orbital, wolfsberg_K,
                         build_bare_H)

D0 = _SRC / "data" / "TB_ch_gnr_pn_0"
D = _SRC / "data" / "TB_ch_gnr_pn_0.004"

Z = np.load(D0 / "atomic_numbers.npy")
opa = np.load(D0 / "orbs_per_atom.npy").astype(int)
off = np.concatenate([[0], np.cumsum(opa)])
S = np.load(D0 / "S_device.npy").real
Hn = np.load(D0 / "H_device.npy").real          # QATK converged NEUTRAL device
Hd = np.load(D / "H_device.npy").real           # QATK converged DOPED device
par = load_huckel_params(D0)
ip = ip_per_orbital(Z, opa, par)
K = wolfsberg_K(par)
H0 = build_bare_H(S, ip, K).real                # vacuum Extended-Huckel

va = lambda v: np.array([v[off[a]:off[a + 1]].mean() for a in range(len(opa))])
fro = lambda A: float(np.sqrt((A ** 2).sum()))

print(f"K = {K}   n_orb = {len(ip)}")
print(f"\nfro(H0_bare)                     = {fro(H0):12.4f} eV")
print(f"fro(H_neutral_qatk)              = {fro(Hn):12.4f} eV")
print(f"fro(H_neutral_qatk - H0_bare)    = {fro(Hn - H0):12.4f} eV   "
      f"max = {np.abs(Hn - H0).max():.4f} eV")
print(f"fro(H_doped_qatk  - H_neutral)   = {fro(Hd - Hn):12.4f} eV   "
      f"max = {np.abs(Hd - Hn).max():.4f} eV")

# The neutral SCF shift as an equivalent per-atom potential:
#   H_n - H0 = 0.5 (p S + S p),  p = repeat(v, opa)  =>  diagonal gives v directly
dif = Hn - H0
v_diag = np.diag(dif) / np.maximum(np.diag(S), 1e-12)     # since S_ii = 1
v_at = va(v_diag)
print(f"\nneutral SCF onsite shift v (per atom, from the diagonal):")
print(f"   mean = {v_at.mean():+.4f} eV   rms = {np.sqrt((v_at**2).mean()):.4f} eV"
      f"   min = {v_at.min():+.4f}   max = {v_at.max():+.4f}")
for zz, nm in ((6, "C"), (1, "H")):
    m = Z == zz
    print(f"   {nm}: mean {v_at[m].mean():+.4f}  rms {np.sqrt((v_at[m]**2).mean()):.4f}"
          f"  range [{v_at[m].min():+.4f}, {v_at[m].max():+.4f}] eV")

# does the SCC-DFTB form reproduce H_neutral from H0 with that single v?
p = np.repeat(v_at, opa)
Hrec = H0 + 0.5 * (p[:, None] * S + S * p[None, :])
print(f"\nSCC-DFTB reconstruction H0 + 0.5 S(v_i+v_j) vs H_neutral_qatk:")
print(f"   fro = {fro(Hrec - Hn):.4e} eV   max = {np.abs(Hrec - Hn).max():.4e} eV")
print("   -> if ~0, the neutral baseline is EXACTLY H0_bare plus a per-atom v,")
print("      so a from-scratch loop must SOLVE for that neutral v (it is not zero).")
np.savez(_HERE / "baseline_provenance.npz", v_neutral_at=v_at, H0=H0)
print("\ndone")
