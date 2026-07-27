"""Validate QATK's Poisson kernel: does -eps0 * lap(phi_qatk) == rho_qatk?

If the implied charge density -eps0*lap(phi) matches the electron difference
density (x -e), QATK's ElectrostaticDifferencePotential is a standard vacuum
(eps_r=1) 3D Poisson solve -> that's the kernel to reproduce. A constant ratio
!= 1 reveals an effective eps_r; a poor match reveals extra structure.
"""
import numpy as np
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "data" / "TB_gnr_pn_0.004"
EPS0 = 8.8541878128e-12      # F/m
QE = 1.602176634e-19        # C
ANG = 1e-10

phi = np.load(D / "phi_qatk_grid_V.npy")                 # V, (nx,ny,nz)
edd = np.load(D / "edd_qatk_grid_invA3.npy")             # electron diff dens, 1/A^3
dx, dy, dz = (np.load(D / "grid_spacing_A.npy") * ANG)   # m

def lap(f):
    L = np.zeros_like(f)
    L[1:-1, :, :] += (f[2:, :, :] - 2*f[1:-1, :, :] + f[:-2, :, :]) / dx**2
    L[:, 1:-1, :] += (f[:, 2:, :] - 2*f[:, 1:-1, :] + f[:, :-2, :]) / dy**2
    L[:, :, 1:-1] += (f[:, :, 2:] - 2*f[:, :, 1:-1] + f[:, :, :-2]) / dz**2
    return L

lp = lap(phi)
rho_implied = -EPS0 * lp                                 # C/m^3 implied by phi
rho_e = -QE * (edd * 1e30)                               # C/m^3 from electron diff dens

# interior mask (avoid boundary stencil gaps)
m = np.zeros_like(phi, dtype=bool)
m[1:-1, 1:-1, 1:-1] = True
a = rho_implied[m]; b = rho_e[m]

corr = np.corrcoef(a, b)[0, 1]
# best-fit scale rho_implied ~ s * rho_e  (s = 1 => vacuum eps_r=1)
s = float(np.dot(a, b) / np.dot(b, b))
resid = a - s * b
print("=" * 62)
print("QATK Poisson kernel validation (GNR)")
print(f"  grid {phi.shape}  spacing {dx/ANG:.3f},{dy/ANG:.3f},{dz/ANG:.3f} A")
print(f"  phi range [{phi.min():+.3f},{phi.max():+.3f}] V")
print(f"  corr(-eps0*lap(phi), -e*edd) = {corr:.4f}")
print(f"  best-fit scale s = {s:.4f}   (s=1 => vacuum eps_r=1; s=eps_r otherwise)")
print(f"  implied 1/s (eps_r?) = {1.0/s:.4f}")
print(f"  residual rms / signal rms = {np.std(resid)/np.std(b):.4f}")
# net-charge sanity
dv = dx*dy*dz
print(f"  integral rho_e   = {b.sum()*dv/QE:+.4f} e (electron diff, want ~ -sum NdNa contribs)")
print(f"  integral rho_impl= {a.sum()*dv/QE:+.4f} e")
