"""DM-FREE audit of the real-space density conventions.

The record says the real-space projection is "24x too large" in the difference
density and "3.7x too peaked" in the full density, and concluded the DENSITY MATRIX
is the blocker.  Before accepting that, isolate the DM out of the problem entirely.

    ne_qatk  = QATK ElectronDensity                 (full  n(r))
    edd_qatk = QATK ElectronDifferenceDensity       (n(r) - n_atomic_superposition)
    =>  ne_qatk - edd_qatk  ==  n_atomic_superposition(r)

That last object is a plain SUM OF NEUTRAL ATOMIC DENSITIES.  It contains no
density matrix, no bonds, no SCF, no junction -- only QATK's atomic basis
functions and its grid representation.  So comparing it against our own
`neutral_density_matrix` projection tests EXACTLY our basis normalization,
orbital order, zeta, and grid conventions, with the DM removed.

If this fails, "the DM is the blocker" is premature.

Note the test is robust to the C 2s/2p occupation split: in this single-zeta
Hoffmann basis 2s and 2p share zeta=1.625 and the same r*exp(-zeta r) radial
part, so any split totalling 4 e gives the same spherical sum.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import sys
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_SIM = _HERE.parent
_SRC = _SIM.parents[1]
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _SIM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from realspace_density import (realspace_density, neutral_density_matrix,
                               ZETA_C, ZETA_H, BOHR_A)

D = _SRC / "data" / "TB_ch_gnr_pn_0.004"
D0 = _SRC / "data" / "TB_ch_gnr_pn_0"


def load(d):
    return dict(
        ne=np.load(d / "ne_qatk_grid_invA3.npy"),
        edd=np.load(d / "edd_qatk_grid_invA3.npy"),
        dsp=np.load(d / "grid_spacing_A.npy"),
        Z=np.load(d / "atomic_numbers.npy"),
        coords=np.load(d / "central_coords_angstrom.npy"),
        opa=np.load(d / "orbs_per_atom.npy").astype(int),
    )


def stats(name, a, b, dvol):
    """Compare grids a (ours) and b (QATK)."""
    ia, ib = a.sum() * dvol, b.sum() * dvol
    c = np.corrcoef(a.ravel(), b.ravel())[0, 1]
    rms = np.sqrt(((a - b) ** 2).mean())
    print(f"  {name:34s} int(ours)={ia:11.4f}  int(QATK)={ib:11.4f}  "
          f"ratio={ia/ib if ib else float('nan'):7.4f}")
    print(f"  {'':34s} corr={c:9.6f}  rms={rms:.4e}  "
          f"max|ours|={np.abs(a).max():.4f}  max|QATK|={np.abs(b).max():.4f}  "
          f"peakratio={np.abs(a).max()/np.abs(b).max():.3f}")
    return c


for tag, d in (("doped 0.004", D), ("neutral 0", D0)):
    g = load(d)
    dvol = float(np.prod(g["dsp"]))
    Z, coords, opa = g["Z"], g["coords"], g["opa"]
    off = np.concatenate([[0], np.cumsum(opa)])
    nC, nH = int((Z == 6).sum()), int((Z == 1).sum())
    val = 4 * nC + 1 * nH
    print("=" * 100)
    print(f"### {tag}   grid {g['ne'].shape}  spacing {g['dsp']}  dvol {dvol:.6f} A^3")
    print(f"    atoms: {nC} C + {nH} H = {len(Z)}   valence electrons = {val}")
    print(f"    int(ne)  = {g['ne'].sum()*dvol:12.4f} e")
    print(f"    int(edd) = {g['edd'].sum()*dvol:12.4f} e   (should be ~0)")

    # --- THE DM-FREE REFERENCE ---
    ref = g["ne"] - g["edd"]          # QATK's atomic superposition
    print(f"    int(ne-edd) = {ref.sum()*dvol:12.4f} e   <-- QATK atomic superposition"
          f"   (valence {val})")

    n0 = realspace_density(neutral_density_matrix(Z, off, int(off[-1])),
                           coords, Z, off, g["ne"].shape, g["dsp"])
    print(f"\n  -- our isolated-atom projection vs QATK (ne - edd) --")
    stats("atomic superposition", n0, ref, dvol)

    # radial cut through an interior carbon, to expose a width/shape mismatch
    ic = int(np.argmin(np.abs(coords[:, 2] - coords[:, 2].mean()) + (Z != 6) * 1e3))
    gx = np.arange(g["ne"].shape[0]) * g["dsp"][0]
    gy = np.arange(g["ne"].shape[1]) * g["dsp"][1]
    gz = np.arange(g["ne"].shape[2]) * g["dsp"][2]
    iy = int(np.argmin(np.abs(gy - coords[ic, 1])))
    iz = int(np.argmin(np.abs(gz - coords[ic, 2])))
    print(f"\n  -- radial cut along x through C atom {ic} at "
          f"({coords[ic,0]:.2f},{coords[ic,1]:.2f},{coords[ic,2]:.2f}) "
          f"[y idx {iy}, z idx {iz}] --")
    print(f"     {'x-x0 (A)':>10s} {'ours':>12s} {'QATK ref':>12s} {'QATK ne':>12s}")
    for ix in range(len(gx)):
        dx = gx[ix] - coords[ic, 0]
        if abs(dx) < 2.2:
            print(f"     {dx:10.3f} {n0[ix,iy,iz]:12.5f} {ref[ix,iy,iz]:12.5f} "
                  f"{g['ne'][ix,iy,iz]:12.5f}")
    print()

np.save("/tmp/audit_done", np.array([1]))
print("done")
