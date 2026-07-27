"""Decisive open-loop test: T(E) and I(V) from QATK's FROZEN converged bias H.

The frozen-H density already matches QATK to 0.06 me (-0.45) / 0.85 me (+0.45),
so if the current also matches here, the transport engine + mu-convention + sign
are all correct and the ONLY remaining gap is the SCF electrostatics.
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
from ch_gnr_equilibrium import load_device
from ch_gnr_transmission import transmission_curve, landauer_current, G0_SIEMENS

WORKERS = 16
DATA = _SRC / "data" / "TB_ch_gnr_pn_0.004"

dev = load_device(DATA)
Ef, b = dev["Ef"], dev["block"]
q = np.load(DATA / "qatk_iv.npz")
qV, qI = q["V"], q["I"]

print(f"=== FROZEN QATK-H transmission / current check ===")
print(f"  Ef={Ef:.4f} eV   block b={b}   N={dev['H'].shape[0]}   workers={WORKERS}")
print(f"  convention: mu_L=Ef, mu_R=Ef-V  (validated by the frozen density check)")
print()

out = {}
for Vq, tag in ((0.45, "p0p4500"), (-0.45, "m0p4500")):
    H = np.load(DATA / f"H_qatk_Vbias_{tag}.npy").astype(np.complex128)
    Sf = DATA / f"S_qatk_Vbias_{tag}.npy"
    S = (np.load(Sf).astype(np.complex128) if Sf.exists() else dev["S"])

    mu_L, mu_R = Ef, Ef - Vq
    lo, hi = min(mu_L, mu_R), max(mu_L, mu_R)
    d0 = np.real(np.diag(H)); nl = min(80, d0.size // 2)
    ramp = float(d0[-nl:].mean() - d0[:nl].mean())

    print(f"--- QATK V={Vq:+.3f} (tag {tag}) ---")
    print(f"  H onsite ramp(end-start)={ramp:+.4f} eV   "
          f"mu_L={mu_L:.4f}  mu_R={mu_R:.4f}   window=[{lo:.4f},{hi:.4f}]")

    # grid must SPAN the bias window (the old _current_at centred +-V/2 on Ef,
    # which mis-covers it under the asymmetric mu convention)
    for ne in (201, 401, 801):
        Eg = np.linspace(lo - 10 * KT, hi + 10 * KT, ne)
        T = transmission_curve(Eg, H, S, b, eta=1e-4, n_workers=WORKERS)
        I = landauer_current(Eg, T, mu_L, mu_R, KT)
        j = int(np.argmin(np.abs(qV - Vq)))
        Iq = float(qI[j])
        ratio = abs(I) / abs(Iq) if Iq else float("nan")
        print(f"  ne={ne:4d}: max T={T.max():.4e}  mean T={T.mean():.4e}  "
              f"I={I:+.6e} A   QATK={Iq:+.6e} A   |I|/|Iq|={ratio:.4g}")
        out[(Vq, ne)] = (Eg, T, I, Iq)
    print()

np.savez(Path(__file__).with_name("frozen_iv.npz"),
         **{f"E_{v:+.2f}_{ne}".replace("+", "p").replace("-", "m").replace(".", "p"): out[(v, ne)][0]
            for (v, ne) in out},
         **{f"T_{v:+.2f}_{ne}".replace("+", "p").replace("-", "m").replace(".", "p"): out[(v, ne)][1]
            for (v, ne) in out})
print("saved frozen_iv.npz")
