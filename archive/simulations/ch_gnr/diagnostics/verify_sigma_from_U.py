"""Is the winning charge width DERIVED from the Huckel parameters, not fitted to QATK?

The width scans preferred a Gaussian charge of sigma ~ 1.10 A with a POINT readback,
which I had called empirical (nearest node of a coarse 0.9/1.1/1.3 grid, and separately
matching the sigma~1.09 A fitted to QATK's atomic density).  But there is an analytic
condition that lands in the same place.

For a normalised Gaussian charge rho(r) = q (2 pi sigma^2)^(-3/2) exp(-r^2/2 sigma^2),
the potential AT THE NUCLEUS is (atomic units)

    phi(0) = sqrt(2/pi) / sigma        [Hartree per electron]

Requiring that on-site response to equal the Hubbard U -- the DFTB2 condition, but for a
POINT readback instead of a shell average -- gives

    sigma = sqrt(2/pi) / U             (U in Hartree, sigma in Bohr)

That is why tau = 3.2 U underperformed: 3.2U is the condition for a SHELL-AVERAGED
Slater, a different reduction.

If sigma_U scores as well as the scanned 1.10 A on BOTH targets (the doping response and
the neutral baseline), the kernel is fully parameter-derived and needs nothing from
QATK's grids.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import sys, json
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_SIM = _HERE.parent
_SRC = _SIM.parents[1]
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _SIM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ch_gnr_equilibrium import load_device, DeviationPoisson
from bare_huckel import (load_huckel_params, ip_per_orbital, wolfsberg_K,
                         build_bare_H)

BOHR_A = 0.529177249
HARTREE_eV = 27.211386245988
D = _SRC / "data" / "TB_ch_gnr_pn_0.004"
D0 = _SRC / "data" / "TB_ch_gnr_pn_0"

dev = load_device(D)
S = np.real(dev["S"]); opa = dev["opa"]; off = dev["off"]; Z = dev["Z"]
coords = dev["coords"]; b = dev["block"]; nb = dev["H"].shape[0] // b
lay = np.array([off[a] // b for a in range(len(opa))])
interior = (lay >= 2) & (lay < nb - 2)
va = lambda v: np.array([v[off[a]:off[a + 1]].mean() for a in range(len(opa))])

J = json.loads((D / "huckel_params.json").read_text())
U_eV = {int(e["Z"]): float(e["hubbard_U_eV"][0]) for e in J["elements"].values()}
sig = {}
print("sigma from the Hubbard U alone:   sigma = sqrt(2/pi)/U  (a.u.)")
for z, u in U_eV.items():
    uh = u / HARTREE_eV
    s_bohr = np.sqrt(2.0 / np.pi) / uh
    sig[z] = s_bohr * BOHR_A
    print(f"   Z={z}: U={u:7.3f} eV = {uh:.5f} Ha  ->  sigma = {s_bohr:.4f} Bohr"
          f" = {sig[z]:.4f} A   (phi(0) = {uh*HARTREE_eV:.3f} eV by construction)")
sigma_at = np.array([sig[int(z)] for z in Z])
print(f"\n   scanned optimum was 1.102 A (coarse grid); analytic sigma_C = "
      f"{sig[6]:.4f} A")


def build(sigma_at):
    p = DeviationPoisson(dev["phi_grid"], dev["dsp"], coords, lam_TF=0.0,
                         widths=sigma_at)
    gx, gy, gz = p.grids
    st = []
    for a, (x, y, zc) in enumerate(coords):
        w = float(sigma_at[a]); cut = 4.5 * w
        ix = np.where(np.abs(gx - x) < cut)[0]
        iy = np.where(np.abs(gy - y) < cut)[0]
        iz = np.where(np.abs(gz - zc) < cut)[0]
        X, Y, Zc = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
        g = np.exp(-0.5 * ((X - x) ** 2 + (Y - y) ** 2 + (Zc - zc) ** 2) / w ** 2)
        g /= g.sum() * p.dvol
        st.append((ix, iy, iz, g))
    p.stamps = st
    p.orbital_resolved = False              # POINT readback
    return p


# ---------- target 1: the doping response (phi_exact at each bias) ----------
c = np.load(_HERE / "calib_bias_kernel.npz")
TAGS = ["0", "p0p2250", "m0p2250", "p0p4500", "m0p4500"]
print("\n" + "=" * 88)
print("TARGET 1 -- doping response: demeaned rms vs phi_exact (mV)")
print("=" * 88)
for lbl, sa in (("analytic sigma=sqrt(2/pi)/U", sigma_at),
                ("scanned sigma_C=1.102 A", sigma_at * (1.102 / sig[6]))):
    p = build(sa)
    out = []
    for t in TAGS:
        p.prev = np.zeros((p.nx, p.ny, p.nz))
        phi_at, _ = p.step_abs(c[f"src_{t}"], float(c[f"Vtot_{t}"]))
        d = (phi_at - c[f"phi_exact_{t}"])[c["interior"]] * 1e3
        out.append(np.sqrt(((d - d.mean()) ** 2).mean()))
    print(f"  {lbl:<30}" + "".join(f"{x:9.2f}" for x in out)
          + f"   mean {np.mean(out):.2f}")

# ---------- target 2: the neutral baseline (v_neutral) ----------
par = load_huckel_params(D0)
H0 = build_bare_H(np.real(np.load(D0 / "S_device.npy")),
                  ip_per_orbital(Z, opa, par), wolfsberg_K(par)).real
Hn = np.load(D0 / "H_device.npy").real
S0 = np.real(np.load(D0 / "S_device.npy"))
v_q = va(np.diag(Hn - H0) / np.maximum(np.diag(S0), 1e-12))
n_q0 = np.load(D0 / "mulliken_qatk_per_atom.npy").astype(float)
src0 = n_q0 - np.where(Z == 6, 4.0, 1.0)
print("\n" + "=" * 88)
print(f"TARGET 2 -- neutral baseline: rms vs v_neutral (meV), target rms "
      f"{np.sqrt((v_q**2).mean())*1e3:.1f} meV")
print("=" * 88)
for lbl, sa in (("analytic sigma=sqrt(2/pi)/U", sigma_at),
                ("scanned sigma_C=1.102 A", sigma_at * (1.102 / sig[6]))):
    p = build(sa)
    p.prev = np.zeros((p.nx, p.ny, p.nz))
    phi, _ = p.step_abs(src0, 0.0)
    v = -phi
    d = (v - v_q) * 1e3
    dd = d - d.mean()
    print(f"  {lbl:<30} raw {np.sqrt((d[interior]**2).mean()):8.2f}"
          f"   demeaned {np.sqrt((dd[interior]**2).mean()):8.2f}"
          f"   corr {np.corrcoef(v, v_q)[0,1]:.4f}")
print("\nIf the analytic sigma matches the scanned one, the kernel needs NOTHING from")
print("QATK's grids -- it follows from the Hubbard U in huckel_params.json.")
