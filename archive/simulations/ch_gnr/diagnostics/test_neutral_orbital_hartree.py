"""Can an ORBITAL-RESOLVED (bond-charge-aware) Hartree produce the NEUTRAL baseline?

Why this is the critical-path test
----------------------------------
Only RAW QATK data is admissible (bare H/S + static parameters); QATK's converged
neutral-device H is NOT.  Its entire content is a per-atom onsite shift v_neutral of
rms 66 meV, and predicting that with a per-atom SPHERICAL charge model FAILS (22 meV
error, ch_gnr_neutral_scf.py).  Meanwhile the DOPING response is fine at ~2 mV with the
same spherical model.

That asymmetry says the neutral bonding density is genuinely NON-spherical (bond
charge), which is exactly what a real-space DM projection represents and a sphere-per-
atom cannot.  So test the orbital-resolved route on the neutral baseline:

    dn(r) = sum_ij P_ij phi_i phi_j  -  sum_ij P0_ij phi_i phi_j        (P0 = isolated atoms)
    solve  -lap phi = -e dn / eps0   (vacuum, same grid/BC as the loop)
    v = -phi reduced to per atom     (point sample AND shell average)
    compare to v_neutral (rms 66 meV).  Target: << 22 meV (the spherical result).

Isolating the functional: P is the arc DM evaluated at QATK's neutral H, so any SCF
error is removed and ONLY the Hartree/charge model is under test.  (That uses a
converged H as a *diagnostic reference*, which is fine here -- it is not being fed to a
loop.)

Charge bookkeeping caveat: the projection is over the DEVICE block only, so it misses
the ~6.3 e of device<->lead spill (Tr(PS) = 1193.7 vs 1200 valence).  A net charge would
swamp the potential, so the atomic reference is rescaled to make int dn = 0 exactly and
the residual monopole is reported.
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

from ch_gnr_equilibrium import (load_device, ArcDensity, DeviationPoisson,
                                dftb_charge_widths)
from realspace_density import realspace_density, neutral_density_matrix
from bare_huckel import (load_huckel_params, ip_per_orbital, wolfsberg_K,
                         build_bare_H)

WORKERS = 16
EPS0 = 8.8541878128e-12
QE = 1.602176634e-19
D0 = _SRC / "data" / "TB_ch_gnr_pn_0"

dev = load_device(D0)
S = dev["S"]; opa = dev["opa"]; off = dev["off"]; Z = dev["Z"]
coords = dev["coords"]; dsp = dev["dsp"]
b = dev["block"]; nb = dev["H"].shape[0] // b
lay = np.array([off[a] // b for a in range(len(opa))])
interior = (lay >= 2) & (lay < nb - 2)
va = lambda v: np.array([v[off[a]:off[a + 1]].mean() for a in range(len(opa))])

# ---- ground truth v_neutral from QATK's converged neutral H ----
par = load_huckel_params(D0)
H0 = build_bare_H(np.real(S), ip_per_orbital(Z, opa, par), wolfsberg_K(par)).real
Hn_q = np.load(D0 / "H_device.npy").real
v_q = va(np.diag(Hn_q - H0) / np.maximum(np.diag(np.real(S)), 1e-12))
print(f"target v_neutral: rms {np.sqrt((v_q**2).mean())*1e3:.3f} meV  "
      f"range [{v_q.min()*1e3:+.2f},{v_q.max()*1e3:+.2f}] meV")
print(f"spherical-model result to beat: 22.4 meV interior / 30.2 meV all\n")

# ---- density matrix at QATK's neutral H (isolates the Hartree functional) ----
dens = ArcDensity(dev, sigma="sancho_rubio")   # no cached QATK Sigma in the neutral dir
                                              # (and our own SR is the from-scratch one)
P = np.real(dens.density_matrix(np.zeros(len(opa)), workers=WORKERS))
trPS = float(np.trace(P @ np.real(S)))
print(f"Tr(P S) = {trPS:.4f} e   (valence 1200; deficit = device-only, misses spill)")

grid = dev["phi_grid"].shape
dvol = float(np.prod(dsp))
n_r = realspace_density(P, coords, Z, off, grid, dsp)
P0 = neutral_density_matrix(Z, off, P.shape[0])
n0_r = realspace_density(P0, coords, Z, off, grid, dsp)
I1, I0 = n_r.sum() * dvol, n0_r.sum() * dvol
print(f"int n_device(r) = {I1:.4f} e     int n_atoms(r) = {I0:.4f} e")

# enforce exact neutrality of the difference (see docstring)
scale = I1 / I0
dn_r = n_r - scale * n0_r
print(f"atomic reference rescaled by {scale:.6f}  ->  int dn = "
      f"{dn_r.sum()*dvol:+.3e} e")

# ---- Poisson on the grid source, same operator/BC as the loop (kappa2 = 0) ----
pois = DeviationPoisson(dev["phi_grid"], dsp, coords, lam_TF=0.0,
                        widths=dftb_charge_widths(dev))
rhs = ((-QE) * dn_r * 1e30 / EPS0)[:, :, 1:-1].copy()
phi_g = np.zeros(grid)
phi_g[:, :, 1:-1] = pois._solve(rhs.reshape(-1)).reshape(pois.nx, pois.ny, pois.Kz)

results = {}
for name, red in (("point sample", pois.sample),
                  ("shell average", pois.shell_average)):
    v_ours = -red(phi_g)
    for lbl, vv in ((f"{name}", v_ours),
                    (f"{name} (demeaned)", v_ours - v_ours.mean() + v_q.mean())):
        d = (vv - v_q) * 1e3
        results[lbl] = (np.sqrt((d[interior] ** 2).mean()), np.sqrt((d ** 2).mean()),
                        np.corrcoef(vv, v_q)[0, 1])

print(f"\n{'reduction':<28}{'int rms (meV)':>15}{'all rms (meV)':>15}{'corr':>9}")
for k, (ri, ra, c) in results.items():
    print(f"  {k:<26}{ri:15.3f}{ra:15.3f}{c:9.4f}")

# per-species means, the place the spherical model failed worst
v_pt = -pois.shell_average(phi_g)
print(f"\nper-species mean v (meV):   {'ours(shell)':>13}{'QATK':>10}"
      f"{'spherical':>12}")
for zz, nm, sph in ((6, "C", 21.063), (1, "H", -25.350)):
    m = Z == zz
    print(f"  {nm}: {'':21}{v_pt[m].mean()*1e3:13.3f}{v_q[m].mean()*1e3:10.3f}"
          f"{sph:12.3f}")
np.savez(_HERE / "neutral_orbital_hartree.npz", v_q=v_q, phi_g=phi_g,
         v_point=-pois.sample(phi_g), v_shell=v_pt, dn_r=dn_r)
print("\nVERDICT: beat 22.4 meV interior => the orbital-resolved route is the fix;")
print("         no better => the neutral baseline needs something else again.")
