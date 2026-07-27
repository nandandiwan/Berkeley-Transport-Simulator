"""DECISIVE: is QATK's semi-empirical density a per-atom GAUSSIAN charge model rather
than the orbital projection n(r) = sum_ij P_ij phi_i phi_j?

Evidence pointing that way:
  * QATK's ATOMIC superposition (ne - edd, DM-free) is spherical to corr 0.997 but far
    more DIFFUSE than the zeta=1.625 Slaters that reproduce QATK's own S to 1e-6:
    at 2 A from a carbon it is 31x larger than our projection.  Cell-averaging the
    projection does NOT fix it (peak ratio 3.81 -> 3.25 only), so it is not a sampling
    convention.
  * its apparent Gaussian sigma ~ 1.09 A is essentially sigma = sqrt(2/pi)/U = 1.1256 A,
    the width our best Hartree kernel derives from the Hubbard U.
  * the DIFFERENCE density fits sum_a dq_a g_Z(r) at corr 0.95 from Mulliken alone.
  * QATK's H depends on the potential only through ONE scalar per atom (exact, 1e-13).

So test it directly against the DM-FREE object: rebuild the atomic superposition as

    n_atomic(r) = sum_a valence_a * Gauss(|r - R_a|, sigma_a)

with sigma_a = sqrt(2/pi)/U_a, and compare to ne_qatk - edd_qatk.  Also scan sigma to
see whether the best-fit width really is the U-derived one.  If this beats the orbital
projection (corr 0.768, peak 3.8x) by a wide margin, QATK is NOT using sum P phi phi for
this calculator and the whole real-space-projection route was aimed at the wrong model.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "16")
import sys, json
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_SIM = _HERE.parent
_SRC = _SIM.parents[1]
for _p in (_SRC, _SIM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

BOHR_A = 0.529177249
HARTREE_eV = 27.211386245988
D = _SRC / "data" / "TB_ch_gnr_pn_0.004"

Z = np.load(D / "atomic_numbers.npy")
coords = np.load(D / "central_coords_angstrom.npy")
dsp = np.load(D / "grid_spacing_A.npy")
ne = np.load(D / "ne_qatk_grid_invA3.npy")
edd = np.load(D / "edd_qatk_grid_invA3.npy")
ref = ne - edd
shape = ne.shape
dvol = float(np.prod(dsp))
gx = np.arange(shape[0]) * dsp[0]
gy = np.arange(shape[1]) * dsp[1]
gz = np.arange(shape[2]) * dsp[2]

J = json.loads((D / "huckel_params.json").read_text())
U = {int(e["Z"]): float(e["hubbard_U_eV"][0]) for e in J["elements"].values()}
sig_U = {z: (np.sqrt(2.0 / np.pi) / (u / HARTREE_eV)) * BOHR_A for z, u in U.items()}
print("sigma from U = sqrt(2/pi)/U :  " +
      "  ".join(f"Z={z}: {s:.4f} A" for z, s in sig_U.items()))
valence = np.where(Z == 6, 4.0, 1.0)
print(f"QATK atomic superposition: int {ref.sum()*dvol:.4f} e  peak {ref.max():.4f}")
print(f"orbital projection scored: corr 0.768, peak ratio 3.81 (to beat)\n")


def build(sigma_of_Z):
    rho = np.zeros(shape)
    for a in range(len(Z)):
        s = float(sigma_of_Z[int(Z[a])])
        cut = 5.0 * s
        ix = np.where(np.abs(gx - coords[a, 0]) < cut)[0]
        iy = np.where(np.abs(gy - coords[a, 1]) < cut)[0]
        iz = np.where(np.abs(gz - coords[a, 2]) < cut)[0]
        X, Y, Zc = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
        r2 = ((X - coords[a, 0]) ** 2 + (Y - coords[a, 1]) ** 2
              + (Zc - coords[a, 2]) ** 2)
        g = np.exp(-0.5 * r2 / s ** 2)
        g *= valence[a] / (g.sum() * dvol)          # exact valence charge per atom
        rho[np.ix_(ix, iy, iz)] += g
    return rho


print(f"  {'model':<34}{'int (e)':>10}{'peak':>9}{'peak/QATK':>11}{'corr':>10}"
      f"{'rms':>11}")
rows = []
for lbl, sof in ([("U-derived sigma=sqrt(2/pi)/U", sig_U)]
                 + [(f"uniform scale {f:.2f} x sigma_U",
                     {z: f * s for z, s in sig_U.items()}) for f in
                    (0.8, 0.9, 1.0, 1.1, 1.2)]):
    rho = build(sof)
    c = np.corrcoef(rho.ravel(), ref.ravel())[0, 1]
    rms = np.sqrt(((rho - ref) ** 2).mean())
    print(f"  {lbl:<34}{rho.sum()*dvol:10.3f}{rho.max():9.4f}"
          f"{rho.max()/ref.max():11.3f}{c:10.6f}{rms:11.4e}")
    rows.append((lbl, c, rms))

best = max(rows, key=lambda r: r[1])
print(f"\nbest: {best[0]}  corr {best[1]:.6f}")
print("\nradial cut along x (perpendicular to the ribbon) through an interior C:")
ic = int(np.argmin(np.abs(coords[:, 2] - coords[:, 2].mean()) + (Z != 6) * 1e3))
rho = build(sig_U)
iy = int(np.argmin(np.abs(gy - coords[ic, 1])))
iz = int(np.argmin(np.abs(gz - coords[ic, 2])))
print(f"  {'x-x0 (A)':>10s}{'gaussian':>12s}{'QATK':>12s}{'ratio':>9s}")
for ix in range(shape[0]):
    dx = gx[ix] - coords[ic, 0]
    if abs(dx) < 2.6:
        q = ref[ix, iy, iz]
        print(f"  {dx:10.3f}{rho[ix,iy,iz]:12.5f}{q:12.5f}"
              f"{(rho[ix,iy,iz]/q if q else np.nan):9.3f}")
np.savez(_HERE / "qatk_density_gaussian.npz", rho=rho, ref=ref)
