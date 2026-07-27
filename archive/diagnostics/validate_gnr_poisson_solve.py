"""BVP validation: solve the 3D vacuum Poisson with QATK's edd source + Dirichlet
boundary from phi_qatk, and check the interior reproduces phi_qatk. Confirms the
FD solver + operator we'll use in the self-consistent loop.
"""
import numpy as np
from pathlib import Path
import scipy.sparse as sp
from scipy.sparse.linalg import cg

D = Path(__file__).resolve().parents[2] / "data" / "TB_gnr_pn_0.004"
EPS0 = 8.8541878128e-12; QE = 1.602176634e-19; ANG = 1e-10

phi_q = np.load(D / "phi_qatk_grid_V.npy")
edd = np.load(D / "edd_qatk_grid_invA3.npy")
dx, dy, dz = (np.load(D / "grid_spacing_A.npy") * ANG)
nx, ny, nz = phi_q.shape
rho = -QE * (edd * 1e30)                       # C/m^3

# 7-point negative-Laplacian on interior nodes; Dirichlet = phi_q on all faces
ix, iy, iz = np.arange(1, nx-1), np.arange(1, ny-1), np.arange(1, nz-1)
Nx, Ny, Nz = len(ix), len(iy), len(iz)
N = Nx*Ny*Nz
cx, cy, cz = 1/dx**2, 1/dy**2, 1/dz**2
def idx(i, j, k): return (i*Ny + j)*Nz + k     # local interior index

rows, cols, vals = [], [], []
b = np.zeros(N)
# rhs = rho/eps0 for -lap(phi)=rho/eps0
rhs_full = rho / EPS0
for a, i in enumerate(ix):
    for bb, j in enumerate(iy):
        for c, k in enumerate(iz):
            p = idx(a, bb, c)
            rows.append(p); cols.append(p); vals.append(2*(cx+cy+cz))
            b[p] = rhs_full[i, j, k]
            for (di, dj, dk, co, ai, aj, ak, amax_i, amax_j, amax_k) in [
                (-1,0,0,cx,a-1,bb,c,Nx,Ny,Nz),(1,0,0,cx,a+1,bb,c,Nx,Ny,Nz),
                (0,-1,0,cy,a,bb-1,c,Nx,Ny,Nz),(0,1,0,cy,a,bb+1,c,Nx,Ny,Nz),
                (0,0,-1,cz,a,bb,c-1,Nx,Ny,Nz),(0,0,1,cz,a,bb,c+1,Nx,Ny,Nz)]:
                ni, nj, nk = i+di, j+dj, k+dk
                if 0 <= ai < amax_i and 0 <= aj < amax_j and 0 <= ak < amax_k:
                    rows.append(p); cols.append(idx(ai,aj,ak)); vals.append(-co)
                else:
                    b[p] += co * phi_q[ni, nj, nk]     # Dirichlet neighbour
A = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
x, info = cg(A, b, rtol=1e-8, maxiter=2000)
phi_s = phi_q.copy()
phi_s[1:-1,1:-1,1:-1] = x.reshape(Nx, Ny, Nz)
err = (phi_s - phi_q)[1:-1,1:-1,1:-1]
print("="*60)
print("3D vacuum Poisson BVP solve vs QATK phi (edd source, phi_q Dirichlet)")
print(f"  grid {phi_q.shape}  cg info={info}")
print(f"  interior phi err: rms={np.sqrt(np.mean(err**2))*1e3:.3f} mV  max={np.abs(err).max()*1e3:.3f} mV")
print(f"  (phi range {phi_q.min():.3f}..{phi_q.max():.3f} V)")
