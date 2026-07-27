"""Is v_neutral reachable by a SPHERICAL kernel at some other width?

The from-scratch neutral SCF (ch_gnr_neutral_scf.py) got the neutral charge transfer to
3.7 me of a ~29 me signal (13%) but v to 22 meV of 66 meV (33%) -- so the CHARGES are
respectable and the KERNEL is the weak link.  And there is a reason the doping-calibrated
width need not work here: neutral charge transfer is dominated by C-H pairs at ~1.1 A,
where the DFTB gamma function is far more width-sensitive than for the long-range
doping response that tau=3.2U was calibrated on ([[phi-exact-is-the-only-valid-reference]]).

So calibrate the kernel against v_neutral directly, feeding QATK's OWN neutral Mulliken
so ONLY the kernel varies (same logic as calib_bias_kernel.py -- a diagnostic use of a
converged quantity, not a loop input).

    source_a = n_qatk_neutral[a] - valence[a]        (valence = 4 C, 1 H)
    solve vacuum Poisson, reduce to per-atom, v = -phi
    target  = v_neutral from diag(H_neutral_qatk - H0_bare)/diag(S),  rms 66.3 meV

If some parameter-only width lands at a few meV, the neutral baseline is predictable and
H_neutral can be eliminated.  If nothing does, the neutral bond dipole is genuinely
beyond any per-atom spherical model and the baseline needs a different construction.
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

from ch_gnr_equilibrium import load_device, DeviationPoisson, dftb_charge_widths
from bare_huckel import (load_huckel_params, ip_per_orbital, wolfsberg_K,
                         build_bare_H)

D0 = _SRC / "data" / "TB_ch_gnr_pn_0"
dev = load_device(D0)
S = np.real(dev["S"]); opa = dev["opa"]; off = dev["off"]; Z = dev["Z"]
coords = dev["coords"]; b = dev["block"]; nb = dev["H"].shape[0] // b
lay = np.array([off[a] // b for a in range(len(opa))])
interior = (lay >= 2) & (lay < nb - 2)
va = lambda v: np.array([v[off[a]:off[a + 1]].mean() for a in range(len(opa))])

par = load_huckel_params(D0)
H0 = build_bare_H(S, ip_per_orbital(Z, opa, par), wolfsberg_K(par)).real
Hn = np.load(D0 / "H_device.npy").real
v_q = va(np.diag(Hn - H0) / np.maximum(np.diag(S), 1e-12))

n_q = np.load(D0 / "mulliken_qatk_per_atom.npy").astype(float)
valence = np.where(Z == 6, 4.0, 1.0)
src = n_q - valence
print(f"target v_neutral rms {np.sqrt((v_q**2).mean())*1e3:.3f} meV")
print(f"source dq: sum {src.sum():+.5f} e   rms {np.sqrt((src**2).mean())*1e3:.3f} me"
      f"   C mean {src[Z==6].mean()*1e3:+.3f} me   H mean {src[Z==1].mean()*1e3:+.3f} me")
print(f"self-consistent spherical SCF gave: 22.4 meV interior / 30.2 meV all\n")

wref = dftb_charge_widths(dev)
baseC = float(np.median(wref[Z == 6]))


def score(shape, wC, readback):
    w = np.where(Z == 6, wC, wC * float(np.median(wref[Z == 1])) / baseC)
    p = DeviationPoisson(dev["phi_grid"], dev["dsp"], coords, lam_TF=0.0, widths=w)
    if shape == "gauss":
        gx, gy, gz = p.grids
        st = []
        for a, (x, y, zc) in enumerate(coords):
            ww = float(w[a]); cut = 4.5 * ww
            ix = np.where(np.abs(gx - x) < cut)[0]
            iy = np.where(np.abs(gy - y) < cut)[0]
            iz = np.where(np.abs(gz - zc) < cut)[0]
            X, Y, Zc = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
            g = np.exp(-0.5 * ((X - x) ** 2 + (Y - y) ** 2 + (Zc - zc) ** 2) / ww ** 2)
            g /= g.sum() * p.dvol
            st.append((ix, iy, iz, g))
        p.stamps = st
    p.orbital_resolved = (readback == "avg")
    p.prev = np.zeros((p.nx, p.ny, p.nz))
    phi, _ = p.step_abs(src, 0.0)
    v = -phi
    d = (v - v_q) * 1e3
    dd = d - d.mean()
    return (np.sqrt((d[interior] ** 2).mean()), np.sqrt((dd[interior] ** 2).mean()),
            np.corrcoef(v, v_q)[0, 1], np.sqrt((v ** 2).mean()) * 1e3)


print(f"  {'shape':<8}{'readback':<9}{'w_C (A)':>9}{'f/3.2U':>8}"
      f"{'raw rms':>10}{'demeaned':>10}{'corr':>8}{'|v| rms':>10}")
best = None
for shape in ("slater", "gauss"):
    for rb in ("point", "avg"):
        for f in (0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
            wC = baseC * f
            ri, rd, c, vr = score(shape, wC, rb)
            print(f"  {shape:<8}{rb:<9}{wC:9.3f}{f:8.2f}{ri:10.2f}{rd:10.2f}"
                  f"{c:8.4f}{vr:10.2f}")
            if best is None or rd < best[0]:
                best = (rd, shape, rb, wC, f, c)
        print()
print(f"BEST: demeaned {best[0]:.2f} meV  ({best[1]}, {best[2]} readback, "
      f"w_C={best[3]:.3f} A = {best[4]:.2f}x w(3.2U), corr {best[5]:.4f})")
print("Compare: target rms 66.3 meV, spherical SCF error 22.4 meV interior.")
