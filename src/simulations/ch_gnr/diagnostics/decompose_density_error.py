"""Where does the remaining n(z) error come from -- phi, or the density functional?

The from-scratch loop converges to phi within ~2 mV of phi_exact yet n(z) is still
0.46-0.52 me off QATK.  Feeding the EXACT phi is known to give 0.006-0.05 me, so the
two facts imply a very steep phi->n gain.  Decompose it exactly:

    n(phi_ours) - n_qatk  =  [n(phi_ours) - n(phi_exact)]   <- OUR phi error
                          +  [n(phi_exact) - n_qatk]        <- functional/contour floor

Both terms are computed here with the SAME machinery, at V=0 (equilibrium only, so
n_atom_abs suffices and no bias window is involved).  Also reports the empirical gain
dn/dphi so we can predict what a better kernel would buy, and localises both the phi
error and the n error along z (junction at 42.6 A).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_SIM = _HERE.parent
_SRC = _SIM.parents[1]
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _SIM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ch_gnr_equilibrium as E

WORKERS = 16
D = _SRC / "data" / "TB_ch_gnr_pn_0.004"
D0 = _SRC / "data" / "TB_ch_gnr_pn_0"

# --- 1. converged from-scratch V=0 solution -------------------------------------
print("=== from-scratch V=0 solve (orbital Hartree) ===", flush=True)
res = E.run_absolute(D, D0, sigma="sancho_rubio", max_iter=120, buffer_layers=2,
                     lead_clamp=1, verbose=False)
dev = res["dev"]
phi_ours = res["phi_at"]
n_loop = res["n_atom"]
lay = res["lay"]
off, opa, Z = dev["off"], dev["opa"], dev["Z"]
b = dev["block"]; nb = dev["H"].shape[0] // b
interior = (lay >= 2) & (lay < nb - 2)
z = dev["coords"][:, 2]
n_qatk = np.load(D / "mulliken_qatk_per_atom.npy").astype(float)

# --- 2. phi_exact ----------------------------------------------------------------
J = json.loads((D0 / "huckel_params.json").read_text())


def _ipl(el):
    o = []
    for x in J["elements"][el]["orbitals"]:
        o += [x["ionization_potential_eV"]] * (2 * x["l"] + 1)
    return o


ip = np.concatenate([(_ipl("C") if Z[a] == 6 else _ipl("H")) for a in range(len(opa))])
va = lambda v: np.array([v[off[a]:off[a + 1]].mean() for a in range(len(opa))])
H0 = np.load(D0 / "H_device.npy").real
Hd = np.load(D / "H_device.npy").real
phi_exact = va(np.diag(H0) - ip) - va(np.diag(Hd) - ip)

dphi = (phi_ours - phi_exact) * 1e3
print(f"\nphi_ours - phi_exact: interior rms {np.sqrt((dphi[interior]**2).mean()):.3f} mV"
      f"  demeaned {np.sqrt(((dphi[interior]-dphi[interior].mean())**2).mean()):.3f}"
      f"  max|.| {np.abs(dphi[interior]).max():.3f} mV")

# --- 3. open-loop densities at BOTH potentials -----------------------------------
H_neutral = np.load(D0 / "H_device.npy").astype(np.complex128)
dev_l = dict(dev)
dens = E.ArcDensity(dev_l, sigma="sancho_rubio")
dens.H_baseline = H_neutral

print("\n=== open-loop density evaluations ===", flush=True)
n_at_exact = dens.n_atom_abs(phi_exact, workers=WORKERS)
n_at_ours = dens.n_atom_abs(phi_ours, workers=WORKERS)


def rep(name, d):
    di = d[interior] * 1e3
    print(f"  {name:<34s} interior rms {np.sqrt((di**2).mean()):8.4f} me   "
          f"max {np.abs(di).max():8.4f} me   sum {d.sum()*1e3:+9.3f} me")


rep("n(phi_exact) - n_qatk   [FLOOR]", n_at_exact - n_qatk)
rep("n(phi_ours)  - n_qatk   [TOTAL]", n_at_ours - n_qatk)
rep("n(phi_ours)  - n(phi_exact)", n_at_ours - n_at_exact)
rep("n_loop       - n(phi_ours)", n_loop - n_at_ours)

di = (n_at_ours - n_at_exact)[interior]
dp = (phi_ours - phi_exact)[interior]
gain = float(np.sqrt((di ** 2).mean()) / np.sqrt((dp ** 2).mean()) * 1e-3 * 1e3)
print(f"\n  empirical gain |dn|/|dphi| = {gain:.4f} me/mV")
print(f"  => to reach n < 0.1 me interior we need phi within "
      f"{0.1/max(gain,1e-9):.2f} mV of phi_exact")

# --- 4. localisation along z -----------------------------------------------------
print("\n=== per principal layer (junction at z=42.6 A) ===")
print(f"  {'PL':>3s} {'z range (A)':>16s} {'dphi rms(mV)':>13s} "
      f"{'n-nq FLOOR(me)':>15s} {'n-nq TOTAL(me)':>15s}")
for i in range(nb):
    m = lay == i
    print(f"  {i:3d} {z[m].min():7.1f}-{z[m].max():6.1f} "
          f"{np.sqrt((dphi[m]**2).mean()):13.3f} "
          f"{np.sqrt((((n_at_exact-n_qatk)[m])*1e3)**2).mean()**0.5:15.4f} "
          f"{np.sqrt((((n_at_ours-n_qatk)[m])*1e3)**2).mean()**0.5:15.4f}")

np.savez(_HERE / "decompose_density_error.npz",
         phi_ours=phi_ours, phi_exact=phi_exact, n_qatk=n_qatk,
         n_at_exact=n_at_exact, n_at_ours=n_at_ours, n_loop=n_loop,
         lay=lay, interior=interior, z=z, Z=Z)
print("\ndone")
