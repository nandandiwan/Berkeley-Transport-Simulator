"""How good can a PARAMETER-ONLY charge shell get, and does the optimum have an
analytic meaning?

calib_bias_kernel.py established (scored against the exact phi_exact):
    DFTB shell tau=3.2U / shell-avg      2.9  3.4  2.3  4.1  1.8  mV
    measured QATK atomic prof. / point   0.9  1.2  0.6  1.7  0.5  mV
The second is better but is fitted to QATK's exported density grid (a QATK input).
Scan single-parameter families that need ONLY the Huckel parameters, to see how much
of that gap is reachable analytically, and whether the best width corresponds to a
recognisable quantity (3.2U is the DFTB2 gamma choice; 1/(U*sqrt(pi)) is the Gaussian
whose self-Hartree energy equals U; etc.).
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
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _SIM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ch_gnr_equilibrium import load_device, DeviationPoisson, dftb_charge_widths

BOHR_A = 0.529177249
HARTREE_eV = 27.211386245988
D = _SRC / "data" / "TB_ch_gnr_pn_0.004"
D0 = _SRC / "data" / "TB_ch_gnr_pn_0"
TAGS = ["0", "p0p2250", "m0p2250", "p0p4500", "m0p4500"]

dev = load_device(D)
coords, Z = dev["coords"], dev["Z"]
c = np.load(_HERE / "calib_bias_kernel.npz")
interior = c["interior"]
phi_ex = {t: c[f"phi_exact_{t}"] for t in TAGS}
src = {t: c[f"src_{t}"] for t in TAGS}
Vtot = {t: float(c[f"Vtot_{t}"]) for t in TAGS}

J = json.loads((D / "huckel_params.json").read_text())
U = {int(e["Z"]): float(e["hubbard_U_eV"][0]) for e in J["elements"].values()}
print("Hubbard U (eV):", {k: round(v, 3) for k, v in U.items()})
Uh = {k: v / HARTREE_eV for k, v in U.items()}
print("analytic width candidates (Angstrom, per species):")
print(f"  DFTB2 slater w = 1/(3.2 U)   : "
      + "  ".join(f"Z={k}:{BOHR_A/(3.2*u):.4f}" for k, u in Uh.items()))
print(f"  slater  w = 1/(16/5 U)=5/(16U): same as above")
print(f"  gaussian sigma = 1/(U sqrt(pi)): "
      + "  ".join(f"Z={k}:{BOHR_A/(u*np.sqrt(np.pi)):.4f}" for k, u in Uh.items()))
print(f"  slater  w = 1/(U) (self=U?)   : "
      + "  ".join(f"Z={k}:{BOHR_A/u:.4f}" for k, u in Uh.items()))


def build(shape, widths, readback):
    p = DeviationPoisson(dev["phi_grid"], dev["dsp"], coords, lam_TF=0.0,
                         widths=widths)
    if shape == "gauss":                       # rebuild stamps as Gaussians
        gx, gy, gz = p.grids
        stamps = []
        for a, (x, y, zc) in enumerate(coords):
            w = float(widths[a]); cut = 5.0 * w
            ix = np.where(np.abs(gx - x) < cut)[0]
            iy = np.where(np.abs(gy - y) < cut)[0]
            iz = np.where(np.abs(gz - zc) < cut)[0]
            X, Y, Zc = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
            r2 = (X - x) ** 2 + (Y - y) ** 2 + (Zc - zc) ** 2
            g = np.exp(-0.5 * r2 / w ** 2)
            g /= g.sum() * p.dvol
            stamps.append((ix, iy, iz, g))
        p.stamps = stamps
    p.orbital_resolved = (readback == "avg")
    return p


def score(p):
    out = []
    for t in TAGS:
        p.prev = np.zeros((p.nx, p.ny, p.nz))
        phi_at, _ = p.step_abs(src[t], Vtot[t])
        d = (phi_at - phi_ex[t])[interior] * 1e3
        out.append(np.sqrt(((d - d.mean()) ** 2).mean()))
    return np.array(out)


wref = dftb_charge_widths(dev)                     # per-atom, = BOHR/(3.2 U)
base = float(np.median(wref[Z == 6]))
print(f"\nreference C shell width (3.2U) = {base:.4f} A")
print("\n" + "=" * 96)
print("scan: width = f * w_3.2U  (same scaling for C and H, so still parameter-only)")
print("=" * 96)
print(f"  {'shape':<8s}{'readback':<10s}{'f':>6s}{'w_C (A)':>9s}"
      + "".join(f"{t:>11s}" for t in TAGS) + f"{'mean':>9s}")
best = {}
for shape in ("slater", "gauss"):
    for readback in ("point", "avg"):
        rows = []
        for f in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0):
            s = score(build(shape, wref * f, readback))
            rows.append((f, s))
            print(f"  {shape:<8s}{readback:<10s}{f:6.2f}{base*f:9.3f}"
                  + "".join(f"{x:11.2f}" for x in s) + f"{s.mean():9.2f}")
        bf, bs = min(rows, key=lambda r: r[1].mean())
        best[(shape, readback)] = (bf, bs)
        print(f"    -> best f={bf:.2f} (w_C={base*bf:.3f} A) mean {bs.mean():.2f} mV")

print("\n" + "=" * 96)
print("BEST per family")
for k, (f, s) in sorted(best.items(), key=lambda kv: kv[1][1].mean()):
    print(f"  {k[0]:<8s}{k[1]:<7s} f={f:5.2f}  w_C={base*f:6.3f} A  "
          f"mean {s.mean():6.2f} mV   per-bias " + " ".join(f"{x:.2f}" for x in s))
np.savez(_HERE / "scan_kernel_width.npz",
         **{f"{k[0]}_{k[1]}": np.concatenate([[v[0]], v[1]]) for k, v in best.items()})
print("\ndone")
