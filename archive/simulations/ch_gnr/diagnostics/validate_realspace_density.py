"""GATE TEST for removing the monopole approximation.

QATK never uses per-atom monopoles: it builds the real-space electron density from
the density matrix and the ACTUAL basis orbitals,

    n(r) = sum_ij P_ij phi_i(r) phi_j(r),

and solves Poisson for that.  This carries the p-orbital lobes and, crucially, the
OFF-DIAGONAL bond charge -- which a sphere-on-each-atom model cannot represent at
all.  That approximation is the origin of the width trade-off we measured (a 0.42 A
shell reproduces the on-site self-energy but gives a 19%-narrow depletion; a 3.0 A
smear gives the right profile but too small an on-site shift).

Before wiring this into the Poisson we must check the projection itself against
QATK's own exported grids.  Correct targets (memory ch-gnr-realspace-basis-mismatch):
    full-P projection            -> ne_qatk_grid_invA3.npy   (ElectronDensity)
    (P_doped - P_neutral) proj.  -> edd_qatk_grid_invA3.npy  (difference density, ~0)
Comparing a full-P projection against the DIFFERENCE grid was the earlier mistake.

Reports integrated charge, correlation, and rms -- and the same for the difference
density, which is what the Poisson actually needs.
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

from ch_gnr_equilibrium import load_device, ArcDensity
from realspace_density import realspace_density, neutral_density_matrix

WORKERS = 16
D = _SRC / "data" / "TB_ch_gnr_pn_0.004"
D0 = _SRC / "data" / "TB_ch_gnr_pn_0"

dev = load_device(D)
coords, Z, off, opa = dev["coords"], dev["Z"], dev["off"], dev["opa"]
dsp = dev["dsp"]
ne_q = np.load(D / "ne_qatk_grid_invA3.npy")
edd_q = np.load(D / "edd_qatk_grid_invA3.npy")
shape = ne_q.shape
dvol = float(np.prod(dsp))
print(f"grid {shape}  spacing {dsp}  dvol {dvol:.5f} A^3")
print(f"QATK ne  integral = {ne_q.sum() * dvol:12.4f} e")
print(f"QATK edd integral = {edd_q.sum() * dvol:12.4f} e   (difference density ~0)")
print()

# --- density matrix at QATK's own converged potential (so P is as close to QATK's
#     as our NEGF can make it; this isolates the PROJECTION, not the SCF) ---
dens = ArcDensity(dev, sigma="qatk")
P = dens.density_matrix(dev["phi_qatk_at"], workers=WORKERS)
S = np.real(np.asarray(dev["S"]))
print(f"Tr(P S) = {np.real(np.trace(np.real(P) @ S)):.4f} e   (device electron count)")

n_r = realspace_density(np.real(P), coords, Z, off, shape, dsp)
tot = n_r.sum() * dvol
print(f"\n--- FULL density  vs  QATK ne ---")
print(f"  ours integral = {tot:12.4f} e     QATK = {ne_q.sum() * dvol:12.4f} e"
      f"   ratio = {tot / (ne_q.sum() * dvol):.4f}")
c = np.corrcoef(n_r.ravel(), ne_q.ravel())[0, 1]
print(f"  corr = {c:.6f}   rms(ours-QATK) = {np.sqrt(((n_r - ne_q) ** 2).mean()):.5e} e/A^3"
      f"   max|QATK| = {np.abs(ne_q).max():.4f}")

# --- difference density: what the Poisson source actually is ---
P0 = neutral_density_matrix(Z, off, P.shape[0])
n0_r = realspace_density(P0, coords, Z, off, shape, dsp)
dn_r = n_r - n0_r
print(f"\n--- DIFFERENCE density  vs  QATK edd ---")
print(f"  ours integral = {dn_r.sum() * dvol:12.4f} e     QATK = {edd_q.sum() * dvol:12.4f} e")
cd = np.corrcoef(dn_r.ravel(), edd_q.ravel())[0, 1]
print(f"  corr = {cd:.6f}   rms = {np.sqrt(((dn_r - edd_q) ** 2).mean()):.5e} e/A^3"
      f"   max|QATK edd| = {np.abs(edd_q).max():.5f}")

np.savez(_HERE / "realspace_validation.npz", n_r=n_r, dn_r=dn_r, dvol=dvol)
print("\nGATE: corr>0.9 on the FULL density means the basis+projection are right.")
print("      The difference density is the harder test (bond dipoles, near-zero mean).")
