"""T(E) of the FROM-SCRATCH self-consistent H vs QATK -- the strong transport test.

The I(V) agreement is a single window integral and can hide compensating errors.  This
compares the whole transmission spectrum produced by our OWN converged from-scratch
potential (no QATK H anywhere in the loop) against QATK's TransmissionSpectrum.

Differs from compare_TE.py, which runs Berkeley's RGF on the FROZEN QATK bias H (a test
of the transmission engine alone).  Here the H is ours:
    H = dftb_perturb(H_neutral, phi_ours, S, opa)
rebuilt exactly from the phi stored in ch_gnr_bias_ABS_result_<tag>.npz.

Conventions (both verified previously):
  * QATK's T is SPIN-SUMMED  => T_qatk = 2 * T_ours
  * QATK energies are relative to the AVERAGE electrode Fermi level, and with
    mu_L = Ef, mu_R = Ef - V that is Ef - V/2  =>  E_abs = E_qatk + (Ef - V/2)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
_SIM = _HERE.parent
_SRC = _SIM.parents[1]
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _SIM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from negf_functions import KT
from ch_gnr_equilibrium import load_device, dftb_perturb
from ch_gnr_transmission import (transmission_curve, landauer_current, _fermi,
                                 G0_SIEMENS)

WORKERS = 16
ETA = 1e-5
DATA = _SRC / "data" / "TB_ch_gnr_pn_0.004"
DATA0 = _SRC / "data" / "TB_ch_gnr_pn_0"
OUT = _SIM / "plots"
OUT.mkdir(exist_ok=True)

dev = load_device(DATA)
Ef, b, opa = dev["Ef"], dev["block"], dev["opa"]
S = dev["S"].astype(np.complex128)
H_neutral = np.load(DATA0 / "H_device.npy").astype(np.complex128)

CASES = [(0.225, "p0p2250"), (-0.225, "m0p2250"), (0.450, "p0p4500"),
         (-0.450, "m0p4500")]
rows = []
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for k, (V, tag) in enumerate(CASES):
    qf = DATA / f"T_qatk_Vbias_{tag}.npz"
    rf = _SIM / f"ch_gnr_bias_ABS_result_{tag}.npz"
    ax = axes.ravel()[k]
    if not (qf.exists() and rf.exists()):
        ax.set_title(f"V={V:+.3f}: missing input"); continue
    q = np.load(qf)
    r = np.load(rf, allow_pickle=True)
    Eq, Tq = q["E"], q["T"]
    phi = r["phi"]

    # rebuild OUR self-consistent H exactly as the loop did
    H = dftb_perturb(H_neutral, phi, S, opa)
    E_abs = Eq + (Ef - V / 2.0)
    Tb = transmission_curve(E_abs, H, S, b, eta=ETA, n_workers=WORKERS)
    Tb2 = 2.0 * Tb                                   # spin-sum to QATK's convention

    mu_L, mu_R = Ef, Ef - V
    w = _fermi(E_abs, mu_L, KT) - _fermi(E_abs, mu_R, KT)
    trap = getattr(np, "trapezoid", None) or np.trapz
    I_ours = G0_SIEMENS * float(trap(Tb2 * w, E_abs)) / 2.0   # G0 already spin-folded
    I_q = float(q["I"])

    inwin = np.abs(Eq) <= abs(V) / 2 + 5 * KT
    m = Tq[inwin] > 1e-12
    rel = (np.abs(Tb2[inwin][m] - Tq[inwin][m]) / Tq[inwin][m]) if m.any() else np.array([np.nan])
    rows.append((V, Tq.max(), Tb2.max(), float(np.nanmedian(rel)), I_ours, I_q))
    print(f"V={V:+.3f}  maxT QATK {Tq.max():.4e} ours {Tb2.max():.4e}   "
          f"median rel.err in window {np.nanmedian(rel):.3f}   "
          f"I ours {I_ours:+.3e} QATK {I_q:+.3e}", flush=True)

    ax.semilogy(Eq, np.maximum(Tq, 1e-20), "-", lw=2.0, color="k", label="QATK")
    ax.semilogy(Eq, np.maximum(Tb2, 1e-20), "--", lw=1.5, color="tab:purple",
                label="ours (from scratch)")
    ax.axvspan(-abs(V) / 2, abs(V) / 2, color="tab:orange", alpha=0.15,
               label="bias window")
    ax.set_xlim(-max(0.6, abs(V)), max(0.6, abs(V)))
    ax.set_ylim(1e-14, 10)
    ax.set_xlabel("E − (Ef − V/2)  (eV)"); ax.set_ylabel("T(E) (spin-summed)")
    ax.set_title(f"V = {V:+.3f} V", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.25)

fig.suptitle("QATK vs ours — CH-GNR PN T(E) from the SELF-CONSISTENT from-scratch H "
             "— doping 0.004 e/C, 360 atoms", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "ch_gnr_abs_TE.png", dpi=150)
print("\nwrote", OUT / "ch_gnr_abs_TE.png")
print(f"\n{'V':>8}{'maxT QATK':>13}{'maxT ours':>13}{'med rel err':>13}"
      f"{'I ours':>14}{'I QATK':>14}{'ratio':>8}")
for V, tq, tb, re_, io, iq in rows:
    print(f"{V:+8.3f}{tq:13.4e}{tb:13.4e}{re_:13.3f}{io:+14.3e}{iq:+14.3e}"
          f"{abs(io)/abs(iq) if iq else float('nan'):8.4f}")
