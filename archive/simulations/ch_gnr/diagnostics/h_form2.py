"""Validate the corrected Huckel H construction end-to-end, and inspect the shape
of QATK's bias-induced dphi(z) (what the Poisson step must reproduce).

  H(V) = H_eq - 0.5 * S * (dv_i + dv_j),   dv = per-orbital (phi_bias - phi_eq)

If density+current built this way from QATK's OWN dphi match the frozen-H numbers,
the construction is validated and the only remaining unknown is dphi itself.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import sys
from pathlib import Path
import numpy as np

_SRC = Path("/home/nandan_diwan/Desktop/NEGF_project/Berkeley-Transport-Simulator/src")
_HERE = _SRC / "simulations" / "ch_gnr"
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from negf_functions import KT
from ch_gnr_equilibrium import load_device, ArcDensity
from ch_gnr_transmission import transmission_curve, landauer_current
from ch_gnr_bias import neq_window_orbital

WORKERS = 16
DATA = _SRC / "data" / "TB_ch_gnr_pn_0.004"
dev = load_device(DATA)
Ef, b, opa, off = dev["Ef"], dev["block"], dev["opa"], dev["off"]
H_eq = np.asarray(dev["H"]); S = np.asarray(dev["S"])
phi_eq = dev["phi_qatk_at"]
z = dev["coords"][:, 2]
T_per = float(dev["meta"]["armchair_period_angstrom"])
q = np.load(DATA / "qatk_iv.npz"); qV, qI = q["V"], q["I"]

# ---- shape of QATK's bias dphi(z): linear ramp, or screened/junction-localised?
print("=== shape of QATK bias dphi(z) = phi_bias - phi_eq (period averages) ===")
per = np.clip(np.floor((z - z.min()) / T_per + 1e-6).astype(int), 0,
              int(round((z.max() - z.min()) / T_per)) - 1)
uper = np.unique(per)
zp = np.array([z[per == p].mean() for p in uper])
for Vq, tag in ((0.45, "p0p4500"), (-0.45, "m0p4500")):
    dphi = np.load(DATA / f"phi_qatk_atom_Vbias_{tag}.npy") - phi_eq
    dp = np.array([dphi[per == p].mean() for p in uper])
    lin = Vq * (zp - z.min()) / (z.max() - z.min())
    print(f"  V={Vq:+.3f}: dphi/V per period = " +
          " ".join(f"{x/Vq:+.3f}" for x in dp))
    print(f"           linear ramp /V       = " +
          " ".join(f"{x/Vq:+.3f}" for x in lin))
    print(f"           max|dphi - linear| = {np.abs(dp-lin).max():.4f} V "
          f"({np.abs(dp-lin).max()/abs(Vq)*100:.1f}% of V)")
print()

print("=== corrected H construction: density + current from QATK's own dphi ===")
for Vq, tag in ((0.45, "p0p4500"), (-0.45, "m0p4500")):
    phi_b = np.load(DATA / f"phi_qatk_atom_Vbias_{tag}.npy")
    n_qatk = np.load(DATA / f"mulliken_qatk_Vbias_{tag}.npy")
    dv = np.repeat(phi_b - phi_eq, opa)
    H = H_eq - 0.5 * S * (dv[:, None] + dv[None, :])          # SCC-DFTB / Huckel form
    Hb_true = np.load(DATA / f"H_qatk_Vbias_{tag}.npy")
    print(f"--- V={Vq:+.3f} ---")
    print(f"  |H_built - H_qatk|: max={np.abs(H-Hb_true).max():.4e} eV  "
          f"rel_fro={np.linalg.norm(H-Hb_true)/np.linalg.norm(Hb_true-H_eq):.4e}")

    mu_L, mu_R = Ef, Ef - Vq
    lo, hi = min(mu_L, mu_R), max(mu_L, mu_R)
    fake = dict(dev); fake["H"] = H.astype(np.complex128); fake["S"] = S.astype(np.complex128)
    dens = ArcDensity(fake, sigma="sancho_rubio", mu=lo)
    n_eq = dens._n_from_P(*dens._accumulate(H.astype(np.complex128), WORKERS))
    in_lead = "L" if mu_L >= mu_R else "R"
    nwo = neq_window_orbital(dens, H.astype(np.complex128), lo, hi, in_lead,
                             n_pts=512, eta=1e-5, workers=WORKERS)
    n_win = 2.0 * np.array([nwo[off[i]:off[i+1]].sum() for i in range(len(opa))])
    n_tot = n_eq + n_win
    dn = (n_tot - n_qatk) * 1e3
    print(f"  n(z) vs QATK: rms={np.sqrt((dn**2).mean()):.3f} me  "
          f"max={np.abs(dn).max():.3f} me   sum={n_tot.sum():.4f} (QATK {n_qatk.sum():.4f})")

    Eg = np.linspace(lo - 10*KT, hi + 10*KT, 401)
    Tc = transmission_curve(Eg, H.astype(np.complex128), S.astype(np.complex128),
                            b, eta=1e-4, n_workers=WORKERS)
    I = landauer_current(Eg, Tc, mu_L, mu_R, KT)
    Iq = float(qI[int(np.argmin(np.abs(qV - Vq)))])
    print(f"  I = {I:+.6e} A   QATK = {Iq:+.6e} A   |I|/|Iq| = {abs(I)/abs(Iq):.4g}")
    print()
