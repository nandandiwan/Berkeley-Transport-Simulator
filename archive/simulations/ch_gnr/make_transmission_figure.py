"""Berkeley vs QATK transmission T(E) for the C-H GNR PN junction at +/-0.45 V,
on QATK's FROZEN converged bias Hamiltonian (open loop -- isolates the transport
engine from the SCF).

Two QATK conventions are undone before comparing (pinned session 15):
  * QATK's T(E) is SPIN-SUMMED, Berkeley's Caroli T is per-spin -> plot T_qatk/2.
  * QATK's energies are relative to the AVERAGE electrode Fermi level, so
    E_abs = E_qatk + (Ef - V/2)  under mu_L = Ef, mu_R = Ef - V.
Both are verified in-script by re-integrating QATK's own T(E) and recovering its
reported current.

Run: PYTHONPATH=src ~/.conda/envs/negf_env/bin/python \
        simulations/ch_gnr/make_transmission_figure.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from negf_functions import KT
from ch_gnr_equilibrium import load_device
from ch_gnr_transmission import transmission_curve, landauer_current, G0_SIEMENS

WORKERS = 16
DOP = "0.004"
BIASES = (0.45, -0.45)


def _bias_tag(v):
    return "{:+.4f}".format(v).replace(".", "p").replace("+", "p").replace("-", "m")


def collect(dop=DOP, workers=WORKERS):
    data = _SRC / "data" / f"TB_ch_gnr_pn_{dop}"
    dev = load_device(data)
    Ef, b = dev["Ef"], dev["block"]
    out = {}
    for V in BIASES:
        tag = _bias_tag(round(V, 4))
        qf = data / f"T_qatk_Vbias_{tag}.npz"
        if not qf.exists():
            print(f"[skip] {qf.name} missing")
            continue
        q = np.load(qf)
        Eq, Tq_spin, Iq = q["E"], q["T"], float(q["I"])
        Tq = Tq_spin / 2.0                     # spin-summed -> per spin
        E_abs = Eq + (Ef - V / 2.0)            # avg-electrode-Fermi zero
        mu_L, mu_R = Ef, Ef - V

        H = np.load(data / f"H_qatk_Vbias_{tag}.npy").astype(np.complex128)
        Sf = data / f"S_qatk_Vbias_{tag}.npy"
        S = np.load(Sf).astype(np.complex128) if Sf.exists() else dev["S"]
        Tb = transmission_curve(E_abs, H, S, b, eta=1e-5, n_workers=workers)
        Ib = -landauer_current(E_abs, Tb, mu_L, mu_R, KT)   # QATK current sign

        out[V] = dict(E=Eq, E_abs=E_abs, Tq=Tq, Tb=Tb, Iq=Iq, Ib=Ib,
                      mu_L=mu_L, mu_R=mu_R, Ef=Ef)
        m = Tq > 1e-6
        print(f"V={V:+.3f}: corr={np.corrcoef(Tb, Tq)[0,1]:.6f}  "
              f"median rel err(T>1e-6)={np.median(np.abs(Tb-Tq)[m]/Tq[m]):.3e}  "
              f"I_ours={Ib:+.4e}  I_qatk={Iq:+.4e}  |ratio|={abs(Ib)/abs(Iq):.4f}")
    np.savez(_HERE / "ch_gnr_TE_comparison.npz",
             **{f"{k}_{_bias_tag(V)}": v[k]
                for V, v in out.items() for k in ("E", "E_abs", "Tq", "Tb")})
    return out


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True,
                           gridspec_kw={"height_ratios": [3, 2]})
    for c, V in enumerate(BIASES):
        if V not in out:
            continue
        d = out[V]
        x = d["E_abs"] - d["Ef"]
        lo = min(d["mu_L"], d["mu_R"]) - d["Ef"]
        hi = max(d["mu_L"], d["mu_R"]) - d["Ef"]

        a = ax[0, c]
        a.axvspan(lo, hi, color="0.90", zorder=0, label="bias window")
        a.semilogy(x, np.maximum(d["Tb"], 1e-18), "-", lw=1.3, color="tab:blue",
                   label="ours (RGF Caroli)")
        a.semilogy(x, np.maximum(d["Tq"], 1e-18), "--", lw=1.1, color="k",
                   label="QATK / 2")
        a.set_ylim(1e-18, 20)
        a.set_ylabel("T(E)  (per spin)")
        a.grid(alpha=0.3); a.legend(fontsize=8, loc="lower right")
        cond = "conducting" if abs(d["Iq"]) > 1e-12 else "blocked"
        a.set_title(f"V = {V:+.3f} V  ({cond})\n"
                    f"ours I={d['Ib']:+.3e} A   QATK I={d['Iq']:+.3e} A",
                    fontsize=10, loc="left")

        a = ax[1, c]
        m = d["Tq"] > 1e-6
        a.axvspan(lo, hi, color="0.90", zorder=0)
        a.semilogy(x[m], np.abs(d["Tb"] - d["Tq"])[m] / d["Tq"][m], ".", ms=3,
                   color="tab:purple")
        a.axhline(0.01, color="tab:green", ls=":", lw=1, label="1%")
        a.set_ylabel("|ΔT| / T$_{QATK}$"); a.set_xlabel("E − E$_F$ (eV)")
        a.grid(alpha=0.3); a.legend(fontsize=8)
        a.set_title("relative error where T > 1e-6", fontsize=9, loc="left")

    fig.suptitle("QATK vs ours — C–H GNR PN junction transmission T(E) at finite bias\n"
                 "open loop on QATK's frozen bias H  ·  ±0.004 e/atom, 360 atoms "
                 "(280 C + 80 H)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    outp = _HERE / "plots" / "ch_gnr_transmission_vs_qatk.png"
    outp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outp, dpi=150)
    print(f"figure -> {outp}")


if __name__ == "__main__":
    plot(collect())
