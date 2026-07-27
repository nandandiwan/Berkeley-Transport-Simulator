"""Is the residual phi error a GRID-RESOLUTION artefact of the narrow DFTB shell?

calib_bias_kernel.py: DFTB shell tau=3.2U (w_C = 0.441 A) / shell-avg leaves 2.9 mV
vs phi_exact, while a much broader Gaussian (sigma = 1.10 A) reaches 1.8 mV and the
profile fitted to QATK's grid reaches 0.9 mV.  QATK's grid spacing is 0.37 A, so a
0.44 A shell is resolved by barely one grid point -- its stamp and its shell-average
readback are both badly discretised, whereas sigma=1.10 A is well resolved.

If that is the story, refining the Poisson grid should make the NARROW shell improve
sharply while the broad Gaussian barely moves.  That matters because it says the
principled parameter-only kernel (3.2U) is right and only its DISCRETISATION was
holding it back -- no QATK-fitted profile needed.

phi_exact is a per-atom quantity, so it is grid-independent: a fair comparison.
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

from ch_gnr_equilibrium import load_device, DeviationPoisson, dftb_charge_widths

D = _SRC / "data" / "TB_ch_gnr_pn_0.004"
TAGS = ["0", "p0p2250", "m0p2250", "p0p4500", "m0p4500"]

dev = load_device(D)
coords, Z = dev["coords"], dev["Z"]
c = np.load(_HERE / "calib_bias_kernel.npz")
interior = c["interior"]
phi_ex = {t: c[f"phi_exact_{t}"] for t in TAGS}
src = {t: c[f"src_{t}"] for t in TAGS}
Vtot = {t: float(c[f"Vtot_{t}"]) for t in TAGS}

shape0 = dev["phi_grid"].shape
dsp0 = np.asarray(dev["dsp"], float)
L = dsp0 * (np.array(shape0) - 1)          # keep the SAME physical box
wref = dftb_charge_widths(dev)
base = float(np.median(wref[Z == 6]))
print(f"base grid {shape0}  spacing {dsp0}  box {L} A")
print(f"C shell width (3.2U) = {base:.4f} A  -> {base/dsp0[0]:.2f} grid points\n")


def score(kind, f_refine):
    """kind: ('slater', w_scale) or ('gauss', sigma_A)."""
    shape = tuple(int(round((n - 1) * f_refine)) + 1 for n in shape0)
    dsp = L / (np.array(shape) - 1)
    dummy = np.zeros(shape)
    if kind[0] == "slater":
        widths = wref * kind[1]
        p = DeviationPoisson(dummy, dsp, coords, lam_TF=0.0, widths=widths)
        p.orbital_resolved = True
    else:
        widths = np.full(len(Z), kind[1])
        p = DeviationPoisson(dummy, dsp, coords, lam_TF=0.0, widths=widths)
        gx, gy, gz = p.grids
        stamps = []
        for a, (x, y, zc) in enumerate(coords):
            w = float(widths[a]); cut = 5.0 * w
            ix = np.where(np.abs(gx - x) < cut)[0]
            iy = np.where(np.abs(gy - y) < cut)[0]
            iz = np.where(np.abs(gz - zc) < cut)[0]
            X, Y, Zc = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
            g = np.exp(-0.5 * ((X - x) ** 2 + (Y - y) ** 2 + (Zc - zc) ** 2) / w ** 2)
            g /= g.sum() * p.dvol
            stamps.append((ix, iy, iz, g))
        p.stamps = stamps
        p.orbital_resolved = False           # point readback (best for the Gaussian)
    out = []
    for t in TAGS:
        p.prev = np.zeros((p.nx, p.ny, p.nz))
        phi_at, _ = p.step_abs(src[t], Vtot[t])
        d = (phi_at - phi_ex[t])[interior] * 1e3
        out.append(np.sqrt(((d - d.mean()) ** 2).mean()))
    return np.array(out), shape, dsp


print("=" * 104)
print("demeaned rms vs phi_exact (mV) as the Poisson grid is refined")
print("=" * 104)
print(f"  {'kernel':<28s}{'refine':>7s}{'grid':>18s}{'h_x (A)':>9s}"
      + "".join(f"{t:>10s}" for t in TAGS) + f"{'mean':>8s}")
for kind, label in ((("slater", 1.0), "DFTB shell 3.2U/shell-avg"),
                    (("gauss", 1.102), "gauss sigma=1.10/point")):
    for fr in (1.0, 1.25, 1.5, 2.0):
        s, shape, dsp = score(kind, fr)
        print(f"  {label:<28s}{fr:7.1f}{str(shape):>18s}{dsp[0]:9.4f}"
              + "".join(f"{x:10.2f}" for x in s) + f"{s.mean():8.2f}")
    print()
print("If the shell improves strongly with refinement and the Gaussian does not,")
print("the 2.9 mV was DISCRETISATION, not physics -- keep tau=3.2U (parameter-only).")
