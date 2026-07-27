"""What IS QATK's real-space charge representation?  (measure it, don't guess)

audit_realspace_reference.py proved QATK's ATOMIC SUPERPOSITION (ne - edd, which
contains no density matrix) already disagrees with our Slater-orbital projection by
corr 0.77 / peak 3.8x -- i.e. the whole "3.7x too peaked" discrepancy is in the
atomic reference, NOT the DM.

So: recover QATK's per-species radial profile numerically.

  (A) n_atomic(r) = sum_a f_{Z_a}(|r - R_a|)     -- solve for f_C, f_H on a radial mesh
  (B) edd(r)      =? sum_a dq_a g_{Z_a}(|r - R_a|) -- is the DIFFERENCE density also
                                                      per-atom SPHERICAL?  If yes, a
                                                      per-atom monopole source is
                                                      EXACTLY right (only the width
                                                      was wrong) and the "30% of
                                                      electrons live in bonds"
                                                      objection is irrelevant to the
                                                      electrostatics.
  (C) compare the recovered width to analytic candidates derivable from parameters
      (so the model stays parameter-only, not fitted to a QATK grid).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "16")
import sys, json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

_HERE = Path(__file__).resolve().parent
_SIM = _HERE.parent
_SRC = _SIM.parents[1]
for _p in (_SRC, _SIM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

BOHR_A = 0.529177249
HARTREE_eV = 27.211386245988

D = _SRC / "data" / "TB_ch_gnr_pn_0.004"
D0 = _SRC / "data" / "TB_ch_gnr_pn_0"

RCUT = 7.0
DR = 0.10


def design(coords, Z, shape, dsp, rcut=RCUT, dr=DR):
    """Sparse (npts, 2*nbin) matrix: column (species, bin) counts atoms at that r."""
    nx, ny, nz = shape
    gx = np.arange(nx) * dsp[0]; gy = np.arange(ny) * dsp[1]; gz = np.arange(nz) * dsp[2]
    nbin = int(np.ceil(rcut / dr))
    rows, cols, vals = [], [], []
    for a in range(len(Z)):
        ix = np.where(np.abs(gx - coords[a, 0]) < rcut)[0]
        iy = np.where(np.abs(gy - coords[a, 1]) < rcut)[0]
        iz = np.where(np.abs(gz - coords[a, 2]) < rcut)[0]
        X, Y, Zg = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
        r = np.sqrt((X - coords[a, 0]) ** 2 + (Y - coords[a, 1]) ** 2
                    + (Zg - coords[a, 2]) ** 2)
        flat = (ix[:, None, None] * ny * nz + iy[None, :, None] * nz
                + iz[None, None, :]) * np.ones_like(r, dtype=int)
        m = r < rcut
        b = (r[m] / dr).astype(int)
        sp_off = 0 if Z[a] == 6 else nbin
        rows.append(flat[m].ravel()); cols.append(b + sp_off)
        vals.append(np.ones(m.sum()))
    A = sp.coo_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(nx * ny * nz, 2 * nbin)).tocsr()
    return A, nbin


def design_weighted(coords, Z, w, shape, dsp, rcut=RCUT, dr=DR):
    """Same but each atom contributes with weight w[a] (for the dq-weighted fit)."""
    nx, ny, nz = shape
    gx = np.arange(nx) * dsp[0]; gy = np.arange(ny) * dsp[1]; gz = np.arange(nz) * dsp[2]
    nbin = int(np.ceil(rcut / dr))
    rows, cols, vals = [], [], []
    for a in range(len(Z)):
        ix = np.where(np.abs(gx - coords[a, 0]) < rcut)[0]
        iy = np.where(np.abs(gy - coords[a, 1]) < rcut)[0]
        iz = np.where(np.abs(gz - coords[a, 2]) < rcut)[0]
        X, Y, Zg = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
        r = np.sqrt((X - coords[a, 0]) ** 2 + (Y - coords[a, 1]) ** 2
                    + (Zg - coords[a, 2]) ** 2)
        flat = (ix[:, None, None] * ny * nz + iy[None, :, None] * nz
                + iz[None, None, :]) * np.ones_like(r, dtype=int)
        m = r < rcut
        b = (r[m] / dr).astype(int)
        sp_off = 0 if Z[a] == 6 else nbin
        rows.append(flat[m].ravel()); cols.append(b + sp_off)
        vals.append(np.full(m.sum(), float(w[a])))
    A = sp.coo_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(nx * ny * nz, 2 * nbin)).tocsr()
    return A, nbin


def solve_reg(A, b, nbin, lam=1e-3):
    """Least squares with a mild 2nd-difference smoothness penalty per species."""
    n = 2 * nbin
    L = sp.lil_matrix((n, n))
    for s in range(2):
        for i in range(1, nbin - 1):
            k = s * nbin + i
            L[k, k - 1] = 1.0; L[k, k] = -2.0; L[k, k + 1] = 1.0
    L = L.tocsr()
    M = (A.T @ A + lam * (L.T @ L)).tocsc()
    return spla.spsolve(M, A.T @ b)


coords = np.load(D / "central_coords_angstrom.npy")
Z = np.load(D / "atomic_numbers.npy")
dsp = np.load(D / "grid_spacing_A.npy")
ne = np.load(D / "ne_qatk_grid_invA3.npy")
edd = np.load(D / "edd_qatk_grid_invA3.npy")
edd0 = np.load(D0 / "edd_qatk_grid_invA3.npy")
shape = ne.shape
dvol = float(np.prod(dsp))
ref = (ne - edd).ravel()

print(f"grid {shape}  dvol {dvol:.6f}   atoms {len(Z)}  "
      f"({int((Z==6).sum())} C, {int((Z==1).sum())} H)")

# ---------------- (A) atomic superposition -> f_C, f_H ----------------
print("\n" + "=" * 90)
print("(A) fit  n_atomic(r) = sum_a f_Z(|r-R_a|)   [DM-free object]")
A, nbin = design(coords, Z, shape, dsp)
f = solve_reg(A, ref, nbin)
rec = A @ f
c = np.corrcoef(rec, ref)[0, 1]
print(f"    reconstruction corr = {c:.6f}   rms = {np.sqrt(((rec-ref)**2).mean()):.4e}"
      f"   (max|ref| {np.abs(ref).max():.4f})")
rad = (np.arange(nbin) + 0.5) * DR
fC, fH = f[:nbin], f[nbin:]
qC = 4 * np.pi * np.sum(fC * rad ** 2) * DR
qH = 4 * np.pi * np.sum(fH * rad ** 2) * DR
print(f"    integrated charge: C {qC:.4f} e   H {qH:.4f} e   "
      f"(total {280*qC + 80*qH:.2f} vs {ref.sum()*dvol:.2f})")
print(f"\n    {'r (A)':>7s} {'f_C':>12s} {'f_H':>12s}")
for i in range(0, min(nbin, 45), 2):
    print(f"    {rad[i]:7.2f} {fC[i]:12.5f} {fH[i]:12.5f}")

# Gaussian / Slater characterisation of f_C
pos = (fC > 1e-4) & (rad < 3.0)
sig2 = -(rad[pos] ** 2) / (2.0 * np.log(np.maximum(fC[pos], 1e-30) / fC[0]))
print(f"\n    Gaussian sigma(r) from f_C/f_C(0) (should be flat if Gaussian):")
print("      " + "  ".join(f"{rad[i]:.2f}:{np.sqrt(sig2[k]):.3f}"
                           for k, i in enumerate(np.where(pos)[0][1::3])))

with open(D / "huckel_params.json") as fh:
    hp = json.load(fh)
print(f"\n(C) analytic width candidates from parameters:")


def _findU(hp, sym):
    s = json.dumps(hp)
    import re
    for key in (f'"{sym}"', sym):
        pass
    return None


txt = json.dumps(hp)
print(f"    huckel_params keys: {list(hp.keys())[:12]}")
for sym, U in (("C", None), ("H", None)):
    pass
np.savez(_HERE / "qatk_atomic_profile.npz", rad=rad, fC=fC, fH=fH, dr=DR, rcut=RCUT)

# ---------------- (B) is the DIFFERENCE density per-atom spherical? ----------------
print("\n" + "=" * 90)
print("(B) fit  edd(r) = sum_a dq_a g_Z(|r-R_a|)   [is the SOURCE per-atom spherical?]")
mull = np.load(D / "mulliken_qatk_per_atom.npy").astype(float)
val = np.where(Z == 6, 4.0, 1.0)
dq = mull - val
print(f"    Mulliken deviation dq: sum {dq.sum():+.5f} e   max|dq| {np.abs(dq).max():.5f}"
      f"   rms {np.sqrt((dq**2).mean()):.5f}")
Aw, _ = design_weighted(coords, Z, dq, shape, dsp)
g = solve_reg(Aw, edd.ravel(), nbin, lam=1e-6)
recb = Aw @ g
cb = np.corrcoef(recb, edd.ravel())[0, 1]
print(f"    reconstruction corr = {cb:.6f}   rms = {np.sqrt(((recb-edd.ravel())**2).mean()):.4e}"
      f"   (max|edd| {np.abs(edd).max():.5f})")
gC, gH = g[:nbin], g[nbin:]
print(f"    integrated g_C = {4*np.pi*np.sum(gC*rad**2)*DR:.4f}  (1.0 if edd is a pure"
      f" monopole redistribution)")
print(f"    integrated g_H = {4*np.pi*np.sum(gH*rad**2)*DR:.4f}")
print(f"\n    {'r (A)':>7s} {'g_C':>12s} {'g_H':>12s}")
for i in range(0, min(nbin, 45), 2):
    print(f"    {rad[i]:7.2f} {gC[i]:12.5f} {gH[i]:12.5f}")
np.savez(_HERE / "qatk_edd_profile.npz", rad=rad, gC=gC, gH=gH, dq=dq, corr=cb)
print("\ndone")
