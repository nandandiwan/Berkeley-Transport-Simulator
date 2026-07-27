"""Is QATK's exported density grid a CELL AVERAGE rather than a point sample?

n(r) = sum_ij P_ij phi_i(r) phi_j(r) is the right formula and we implement it, but our
projection is 3.7x too PEAKED vs QATK's exported grid, and the mismatch is already there
in the ATOMIC reference alone (corr 0.768, peak 2.05 vs 0.54 e/A^3) -- which would mean
QATK's density functions are far more diffuse than the zeta=1.625 Slaters that reproduce
its own S to 1e-6.  That is odd enough to be suspicious.

Innocent alternative: QATK's grid stores the CELL AVERAGE of the density over each
0.366 A voxel, not the value at the node.  A sharp Slater cusp averaged over a 0.0497 A^3
cell is suppressed by several x, which is exactly the direction and rough size needed.

Test it on the DM-FREE object (atomic superposition = ne_qatk - edd_qatk), so no density
matrix, spill, or SCF enters:
  * point-sampled projection at the nodes                    (what we did before)
  * CELL-AVERAGED projection: project on a 3x-finer grid and average each 3x3x3 block
    centred on the original node
If cell-averaging brings peak ratio -> 1 and corr -> ~1, then sum P phi phi is CORRECT
and only the comparison convention was wrong.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "16")
import sys
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_SIM = _HERE.parent
_SRC = _SIM.parents[1]
for _p in (_SRC, _SIM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from realspace_density import realspace_density, neutral_density_matrix

REF = 3                      # sub-samples per axis per cell
D = _SRC / "data" / "TB_ch_gnr_pn_0.004"

Z = np.load(D / "atomic_numbers.npy")
coords = np.load(D / "central_coords_angstrom.npy")
opa = np.load(D / "orbs_per_atom.npy").astype(int)
off = np.concatenate([[0], np.cumsum(opa)])
dsp = np.load(D / "grid_spacing_A.npy")
ne = np.load(D / "ne_qatk_grid_invA3.npy")
edd = np.load(D / "edd_qatk_grid_invA3.npy")
ref = ne - edd                              # DM-FREE atomic superposition
shape = ne.shape
dvol = float(np.prod(dsp))
print(f"grid {shape}  spacing {dsp}  dvol {dvol:.6f}")
print(f"QATK atomic superposition: int {ref.sum()*dvol:.4f} e   "
      f"peak {ref.max():.4f} e/A^3")

P0 = neutral_density_matrix(Z, off, int(off[-1]))

# ---- (a) point-sampled at the nodes ----
n_pt = realspace_density(P0, coords, Z, off, shape, dsp)
print(f"\npoint-sampled projection: int {n_pt.sum()*dvol:.4f} e   "
      f"peak {n_pt.max():.4f}   peak ratio {n_pt.max()/ref.max():.3f}   "
      f"corr {np.corrcoef(n_pt.ravel(), ref.ravel())[0,1]:.6f}")

# ---- (b) cell-averaged via a REF x finer grid ----
# fine grid: spacing dsp/REF, n_fine = REF*(n-1)+1 so fine index REF*k == node k.
# Then average fine indices REF*k-1 .. REF*k+1 (a 3x3x3 block centred on the node).
fine_shape = tuple(REF * (n - 1) + 1 for n in shape)
fine_dsp = dsp / REF
print(f"\nprojecting on the fine grid {fine_shape} (spacing {fine_dsp}) ...", flush=True)
n_fine = realspace_density(P0, coords, Z, off, fine_shape, fine_dsp)
print(f"  fine int {n_fine.sum()*float(np.prod(fine_dsp)):.4f} e   "
      f"peak {n_fine.max():.4f}", flush=True)

h = REF // 2
n_avg = np.zeros(shape)
cnt = np.zeros(shape)
for a in range(-h, h + 1):
    for bb in range(-h, h + 1):
        for c in range(-h, h + 1):
            ix = np.clip(REF * np.arange(shape[0]) + a, 0, fine_shape[0] - 1)
            iy = np.clip(REF * np.arange(shape[1]) + bb, 0, fine_shape[1] - 1)
            iz = np.clip(REF * np.arange(shape[2]) + c, 0, fine_shape[2] - 1)
            n_avg += n_fine[np.ix_(ix, iy, iz)]
            cnt += 1.0
n_avg /= cnt
print(f"\ncell-averaged projection: int {n_avg.sum()*dvol:.4f} e   "
      f"peak {n_avg.max():.4f}   peak ratio {n_avg.max()/ref.max():.3f}   "
      f"corr {np.corrcoef(n_avg.ravel(), ref.ravel())[0,1]:.6f}")

print("\n--- radial cut along x (perpendicular to the ribbon plane) through an "
      "interior C ---")
ic = int(np.argmin(np.abs(coords[:, 2] - coords[:, 2].mean()) + (Z != 6) * 1e3))
gx = np.arange(shape[0]) * dsp[0]
gy = np.arange(shape[1]) * dsp[1]
gz = np.arange(shape[2]) * dsp[2]
iy = int(np.argmin(np.abs(gy - coords[ic, 1])))
iz = int(np.argmin(np.abs(gz - coords[ic, 2])))
print(f"  {'x-x0 (A)':>10s}{'point':>12s}{'cell-avg':>12s}{'QATK':>12s}")
for ix in range(shape[0]):
    dx = gx[ix] - coords[ic, 0]
    if abs(dx) < 2.2:
        print(f"  {dx:10.3f}{n_pt[ix,iy,iz]:12.5f}{n_avg[ix,iy,iz]:12.5f}"
              f"{ref[ix,iy,iz]:12.5f}")
np.savez(_HERE / "cell_average_density.npz", n_pt=n_pt, n_avg=n_avg, ref=ref)
print("\nIf cell-averaging fixes the peak and corr, sum P phi phi is RIGHT and the")
print("earlier 'QATK's atoms are diffuse' conclusion was a sampling-convention artefact.")
