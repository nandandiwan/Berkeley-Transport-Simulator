"""How low must the transmission broadening eta go to match QATK?

Our T(E) shows smooth exponential tails through the gap where QATK's drops
vertically to ~1e-22. That is our finite eta leaking spectral weight into the gap.
kT is NOT the issue -- both codes are at 300 K.

Scans eta on QATK's own frozen bias H (so only eta varies) and reports:
  * the in-gap floor (min T inside the gap) -- where eta shows up
  * the in-window mean T and the current -- what actually matters physically
  * agreement with QATK in the BANDS, where T is real
so we can tell the difference between "matching QATK better" and "chasing a number
that does not affect any observable".
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_SIM = _HERE.parent
_SRC = _SIM.parents[1]
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _SIM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from negf_functions import KT
from ch_gnr_equilibrium import load_device
from ch_gnr_transmission import transmission_curve, landauer_current

WORKERS = 16
DATA = _SRC / "data" / "TB_ch_gnr_pn_0.004"
dev = load_device(DATA)
Ef, b = dev["Ef"], dev["block"]
print(f"kT = {KT*1e3:.3f} meV  (T = 300 K, same as QATK's default)\n")

for V, tag in ((0.225, "p0p2250"), (0.45, "p0p4500")):
    qf = DATA / f"T_qatk_Vbias_{tag}.npz"
    Hf = DATA / f"H_qatk_Vbias_{tag}.npy"
    if not (qf.exists() and Hf.exists()):
        print(f"[skip] V={V:+.3f}"); continue
    q = np.load(qf)
    E_abs = q["E"] + (Ef - V / 2.0)
    Tq = q["T"] / 2.0
    Iq = float(q["I"])
    H = np.load(Hf).astype(np.complex128)
    Sf = DATA / f"S_qatk_Vbias_{tag}.npy"
    Smat = np.load(Sf).astype(np.complex128) if Sf.exists() else dev["S"]
    mu_L, mu_R = Ef, Ef - V

    x = q["E"]
    win = (x >= -abs(V) / 2 - 8 * KT) & (x <= abs(V) / 2 + 8 * KT)
    band = Tq > 1e-3                       # where QATK has real transmission
    gap = (Tq < 1e-12) & (np.abs(x) < 1.0)  # QATK's true gap

    print(f"=== V={V:+.3f} ===   QATK: gap floor {Tq[gap].min() if gap.any() else np.nan:.2e}"
          f"   I={Iq:+.4e} A")
    print(f"{'eta':>8} {'gap floor':>11} {'band med.err':>13} {'win mean T':>12} "
          f"{'I (A)':>13} {'|I/Iq|':>8}")
    for eta in (1e-4, 1e-5, 1e-6, 1e-7):
        Tb = transmission_curve(E_abs, H, Smat, b, eta=eta, n_workers=WORKERS)
        Ib = -landauer_current(E_abs, Tb, mu_L, mu_R, KT)
        gf = Tb[gap].min() if gap.any() else np.nan
        be = np.median(np.abs(Tb - Tq)[band] / Tq[band]) if band.any() else np.nan
        print(f"{eta:8.0e} {gf:11.2e} {be:13.3e} {Tb[win].mean():12.4e} "
              f"{Ib:+13.4e} {abs(Ib)/abs(Iq) if Iq else np.nan:8.4f}", flush=True)
    print()
