"""Grid-CONVERGED charge width.

scan_grid_refine.py found that refining the Poisson grid makes every kernel WORSE
monotonically -- so the nice 2.9 mV (DFTB shell) / 1.6 mV (sigma=1.10 Gaussian) at
QATK's own 0.366 A spacing is NOT a converged answer: the coarse grid was supplying
numerical smoothing that stood in for a physically broader charge.

So scan width AND refinement together.  Two questions:
  1. at each refinement, what width is optimal?  (if w_opt grows as h shrinks and the
     best rms stays low, there is a grid-converged width and we should use it)
  2. does the optimum converge to something stable as h -> 0?

Note: matching QATK at QATK's OWN spacing is defensible (same discretisation it uses),
but a solver that only works at one grid spacing is fragile -- worth knowing which.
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
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _SIM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ch_gnr_equilibrium import load_device, DeviationPoisson

D = _SRC / "data" / "TB_ch_gnr_pn_0.004"
TAGS = ["0", "p0p2250", "p0p4500"]

dev = load_device(D)
coords, Z = dev["coords"], dev["Z"]
c = np.load(_HERE / "calib_bias_kernel.npz")
interior = c["interior"]
phi_ex = {t: c[f"phi_exact_{t}"] for t in TAGS}
src = {t: c[f"src_{t}"] for t in TAGS}
Vtot = {t: float(c[f"Vtot_{t}"]) for t in TAGS}

shape0 = np.array(dev["phi_grid"].shape)
dsp0 = np.asarray(dev["dsp"], float)
L = dsp0 * (shape0 - 1)


def score(sigma, f_refine, readback="point"):
    shape = tuple(int(round((n - 1) * f_refine)) + 1 for n in shape0)
    dsp = L / (np.array(shape) - 1)
    p = DeviationPoisson(np.zeros(shape), dsp, coords, lam_TF=0.0,
                         widths=np.full(len(Z), sigma))
    gx, gy, gz = p.grids
    stamps = []
    for a, (x, y, zc) in enumerate(coords):
        cut = 4.5 * sigma
        ix = np.where(np.abs(gx - x) < cut)[0]
        iy = np.where(np.abs(gy - y) < cut)[0]
        iz = np.where(np.abs(gz - zc) < cut)[0]
        X, Y, Zc = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
        g = np.exp(-0.5 * ((X - x) ** 2 + (Y - y) ** 2 + (Zc - zc) ** 2) / sigma ** 2)
        g /= g.sum() * p.dvol
        stamps.append((ix, iy, iz, g))
    p.stamps = stamps
    p.orbital_resolved = (readback == "avg")
    out = []
    for t in TAGS:
        p.prev = np.zeros((p.nx, p.ny, p.nz))
        phi_at, _ = p.step_abs(src[t], Vtot[t])
        d = (phi_at - phi_ex[t])[interior] * 1e3
        out.append(np.sqrt(((d - d.mean()) ** 2).mean()))
    return np.array(out), dsp[0]


SIGMAS = [0.9, 1.1, 1.3, 1.5, 1.7, 2.0, 2.3]
print("=" * 96)
print("Gaussian charge, POINT readback: demeaned rms vs phi_exact (mV), mean over "
      "V=0,+0.225,+0.45")
print("=" * 96)
best = {}
rows = {}
for fr in (1.0, 1.5, 2.0):
    line = []
    for s in SIGMAS:
        v, h = score(s, fr)
        line.append(v.mean())
    rows[fr] = (line, h)
    i = int(np.argmin(line))
    best[fr] = (SIGMAS[i], line[i], h)
print(f"  {'refine':>7s}{'h_x (A)':>9s}" + "".join(f"{s:>9.1f}" for s in SIGMAS)
      + f"{'best':>16s}")
for fr in (1.0, 1.5, 2.0):
    line, h = rows[fr]
    bs, bv, _ = best[fr]
    print(f"  {fr:7.2f}{h:9.4f}" + "".join(f"{x:9.2f}" for x in line)
          + f"   sigma={bs:.1f} ({bv:.2f} mV)")

print("\nInterpretation:")
print("  if best sigma GROWS with refinement -> the coarse grid was faking width;")
print("  if best rms stays ~flat -> there IS a grid-converged width, use it;")
print("  if best rms degrades with refinement -> the per-atom spherical model itself")
print("     is the floor and QATK's own grid spacing is part of the reference.")
np.savez(_HERE / "scan_width_vs_grid.npz",
         sigmas=np.array(SIGMAS),
         **{f"refine_{fr}": np.array(rows[fr][0]) for fr in rows})
print("\ndone")
