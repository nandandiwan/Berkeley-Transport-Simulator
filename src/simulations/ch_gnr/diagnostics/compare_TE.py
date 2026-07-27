"""Point-by-point T(E) comparison, Berkeley RGF Caroli vs QATK, on the FROZEN
QATK bias H.  Much stronger than the window-integral (current) agreement: it tests
the whole spectrum, gap included.

Energy frame: QATK's TransmissionSpectrum energies are relative to the AVERAGE
electrode Fermi level.  With mu_L=Ef, mu_R=Ef-V that average is Ef-V/2, so
    E_abs = E_qatk + (Ef - V/2).
We verify that mapping independently by re-integrating QATK's own T(E) over the
window [-V/2,+V/2] and checking it reproduces QATK's reported current.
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
from ch_gnr_transmission import (transmission_curve, landauer_current, _fermi,
                                 G0_SIEMENS)

WORKERS = 16
DATA = _SRC / "data" / "TB_ch_gnr_pn_0.004"
dev = load_device(DATA)
Ef, b = dev["Ef"], dev["block"]
S_eq = dev["S"]

for Vq, tag in ((0.45, "p0p4500"), (-0.45, "m0p4500")):
    f = DATA / f"T_qatk_Vbias_{tag}.npz"
    if not f.exists():
        print(f"[skip] {f.name} not written yet")
        continue
    q = np.load(f)
    Eq, Tq, Iq = q["E"], q["T"], float(q["I"])
    print(f"=== V={Vq:+.3f} ({tag}) ===")
    print(f"  QATK: {len(Eq)} energies in [{Eq.min():+.2f},{Eq.max():+.2f}] eV, "
          f"max T={Tq.max():.4f}, reported I={Iq:+.6e} A")

    # --- verify the energy frame from QATK's own data ---
    for lbl, muL_r, muR_r in (("avg-Ef zero (E0=Ef-V/2)", +Vq / 2, -Vq / 2),
                              ("left-Ef zero (E0=Ef)",    0.0, -Vq),
                              ("right-Ef zero (E0=Ef-V)", +Vq, 0.0)):
        w = _fermi(Eq, muL_r, KT) - _fermi(Eq, muR_r, KT)
        Ichk = G0_SIEMENS * float((getattr(np,'trapezoid',None) or np.trapz)(Tq * w, Eq))
        print(f"    frame {lbl:26s}: I_recomputed={Ichk:+.6e} A  "
              f"ratio to QATK={abs(Ichk)/abs(Iq) if Iq else float('nan'):.4f}")

    # --- Berkeley T(E) on the frozen QATK H, same absolute energies ---
    H = np.load(DATA / f"H_qatk_Vbias_{tag}.npy").astype(np.complex128)
    Sf = DATA / f"S_qatk_Vbias_{tag}.npy"
    S = (np.load(Sf).astype(np.complex128) if Sf.exists() else S_eq)
    E_abs = Eq + (Ef - Vq / 2.0)                    # assumed frame
    Tb = transmission_curve(E_abs, H, S, b, eta=1e-4, n_workers=WORKERS)

    lo = min(Tb.min(), Tq.min())
    ok = (Tq > 1e-6) | (Tb > 1e-6)
    rel = np.abs(Tb - Tq)[ok] / np.maximum(Tq[ok], 1e-30)
    print(f"  Berkeley T(E): max={Tb.max():.4f}   corr(T_b,T_q)={np.corrcoef(Tb,Tq)[0,1]:.6f}")
    print(f"    where T>1e-6 ({ok.sum()} pts): median rel err={np.median(rel):.4e}  "
          f"90th pct={np.percentile(rel,90):.4e}  max={rel.max():.4e}")
    # in-window agreement (what sets the current)
    win = (Eq >= -abs(Vq) / 2 - 8 * KT) & (Eq <= abs(Vq) / 2 + 8 * KT)
    print(f"    in bias window ({win.sum()} pts): "
          f"QATK mean T={Tq[win].mean():.5e}  Berkeley mean T={Tb[win].mean():.5e}  "
          f"ratio={Tb[win].mean()/max(Tq[win].mean(),1e-30):.4f}")
    np.savez(Path(__file__).with_name(f"TE_cmp_{tag}.npz"),
             E=Eq, E_abs=E_abs, T_qatk=Tq, T_berk=Tb, I_qatk=Iq, V=Vq)
    print()
