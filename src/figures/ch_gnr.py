"""Figures for the from-scratch CH-GNR run.  Reads only the saved `results/*.npz`
(written by `run_ch_gnr.py`) plus the QATK yardsticks -- it never recomputes NEGF, so
it is instant and cannot disagree with the numbers that were reported.

    PYTHONPATH=src ~/.conda/envs/negf_env/bin/python src/figures/ch_gnr.py \
        [--Vs 0,0.225,-0.225] [--dop 0.004]

Plot conventions (fixed by preference, memory `nz-comparison-plot-style`): densities are
PER-PERIOD AVERAGES, not scatter; species are split (C, H) with a summed panel; the
residual is plain ours-minus-QATK with the excluded terminal PLs shaded; the title is
"QATK vs ours -- <system> n(z) -- <doping>, <size>".
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                       # noqa: E402
import numpy as np                                                    # noqa: E402

import sys                                                            # noqa: E402
SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from systems.ch_gnr import CHGNR                                      # noqa: E402
from systems.ch_gnr_reference import CHGNRReference, bias_tag          # noqa: E402

PLOTS = SRC / "figures" / "plots"
RESULTS = SRC / "results"


class PeriodAverage:
    """Bin atoms into armchair periods along z and average within each bin."""

    def __init__(self, z, period):
        self.z = np.asarray(z)
        n = max(int(round((self.z.max() - self.z.min()) / period)), 1)
        self.p = np.clip(np.floor((self.z - self.z.min()) / period + 1e-6).astype(int),
                         0, n - 1)
        self.bins = np.unique(self.p)

    def __call__(self, arr, mask=None):
        m = np.ones(len(self.z), bool) if mask is None else np.asarray(mask)
        sel = [(m & (self.p == b)) for b in self.bins]
        keep = [s.any() for s in sel]
        zc = np.array([self.z[s].mean() for s, k in zip(sel, keep) if k])
        av = np.array([np.asarray(arr)[s].mean() for s, k in zip(sel, keep) if k])
        return zc, av


def load(Vs, dop):
    system = CHGNR(SRC / "data" / f"TB_ch_gnr_pn_{dop}",
                   SRC / "data" / "TB_ch_gnr_pn_0")
    ref = CHGNRReference(system)
    out = {}
    for V in Vs:
        f = RESULTS / f"ch_gnr_bias_ABS_result_{bias_tag(round(V, 4))}.npz"
        if not f.exists():
            print(f"  (missing {f.name}, skipped)")
            continue
        d = dict(np.load(f))
        d["n_q"] = ref.n(V)[0]
        d["phi_e"] = d.get("phi_exact")
        d["I_q"] = ref.current(V)
        tq = ref.transmission(V)
        d["T_q"] = tq
        d["Ef"] = system.Ef
        out[round(V, 4)] = d
    return system, ref, out


def figure_profiles(system, out, dop, name="ch_gnr_nz_phiz_TE_vs_qatk.png"):
    """One column per bias; rows phi(z) / n_C / n_H / n_sum / residual / T(E)."""
    if not out:
        print("nothing to plot")
        return None
    Vs = sorted(out, key=lambda v: (abs(v), v))
    T_per = float(system.dev["meta"]["armchair_period_angstrom"])
    zj = float(system.dev["meta"]["junction_z_angstrom"])
    nC = int((system.Z == 6).sum()); nH = int((system.Z == 1).sum())

    fig, ax = plt.subplots(6, len(Vs), figsize=(6.6 * len(Vs), 19.0), squeeze=False,
                           gridspec_kw={"height_ratios": [3, 3, 3, 3, 2, 3]})
    for c, V in enumerate(Vs):
        d = out[V]
        z, Z, n, phi = d["z"], d["Z"], d["n"], d["phi"]
        C, Hm = Z == 6, Z == 1
        pa = PeriodAverage(z, T_per)
        intr = d["interior"]

        # --- phi(z): the only valid reference is phi_exact
        a = ax[0, c]
        a.plot(*pa(phi), "-", lw=1.7, color="tab:purple", label="ours")
        if d["phi_e"] is not None:
            a.plot(*pa(d["phi_e"]), "o", ms=4, mfc="none", color="k",
                   label=r"$\varphi_{\rm exact}$ (QATK $H$)")
            dp = (phi - d["phi_e"]) * 1e3
            di = dp[intr] - dp[intr].mean()
            sub = (f"  |  interior vs $\\varphi_{{\\rm exact}}$: "
                   f"{np.sqrt((di ** 2).mean()):.2f} mV demeaned")
        else:
            sub = "  |  no QATK bias $H$ at this V"
        a.set_ylabel(r"$\varphi(z)$  (V)")
        a.set_title(f"V = {V:+.3f} V — self-consistent potential\n{sub.strip(' |')}",
                    fontsize=10.5, loc="left")

        # --- n(z) per species, then the sum
        rows = ((C, "tab:red", "C"), (Hm, "tab:blue", "H"),
                (None, "tab:green", "all atoms"))
        for k, (m, col, lab) in enumerate(rows):
            a = ax[1 + k, c]
            a.plot(*pa(n, m), "-", lw=1.7, color=col, label="ours")
            a.plot(*pa(d["n_q"], m), "o", ms=4, mfc="none", color="k", label="QATK")
            a.set_ylabel(f"$\\langle n\\rangle$ per {lab} atom  (e)")
            a.set_title(f"{lab} density (period average)", fontsize=10, loc="left")

        # --- plain residual
        a = ax[4, c]
        zin = z[intr]
        a.axvspan(z.min() - 1, zin.min(), color="0.88", zorder=0)
        a.axvspan(zin.max(), z.max() + 1, color="0.88", zorder=0,
                  label="terminal PL (excluded)")
        dn = (n - d["n_q"]) * 1e3
        for m, col, lab in ((C, "tab:red", "carbons"), (Hm, "tab:blue", "hydrogens")):
            o = np.argsort(z[m])
            a.plot(z[m][o], dn[m][o], ".-", ms=4, lw=0.6, color=col, label=lab)
        a.axhline(0, color="k", lw=0.5)
        a.set_ylabel("ours − QATK  (me/atom)")
        a.set_title(f"residual — INTERIOR rms {np.sqrt((dn[intr] ** 2).mean()):.2f} me"
                    f"  (terminal {np.sqrt((dn[~intr] ** 2).mean()):.2f},"
                    f" all {np.sqrt((dn ** 2).mean()):.2f})", fontsize=9.5, loc="left")

        # --- T(E) with the bias window shaded
        a = ax[5, c]
        Ef = d["Ef"]
        x = d["E"] - Ef
        mu_L, mu_R = Ef, Ef - V
        a.axvspan(min(mu_L, mu_R) - Ef, max(mu_L, mu_R) - Ef, color="0.90", zorder=0,
                  label="bias window")
        a.semilogy(x, np.maximum(d["T"], 1e-18), "-", lw=1.4, color="tab:blue",
                   label="ours (RGF Caroli)")
        if d["T_q"] is not None:
            # CHGNRReference.transmission already converted QATK's grid out of its
            # average-electrode-Fermi frame into our absolute one.
            Eq, Tq = d["T_q"]
            a.semilogy(Eq - Ef, np.maximum(Tq / 2.0, 1e-18), "--", lw=1.1, color="k",
                       label="QATK / 2")
        a.set_ylim(1e-18, 20)
        # Our grid covers only the bias window (that is all the current integral needs);
        # QATK's export spans >10 eV, so clip to OUR range or our curve is invisible.
        a.set_xlim(x.min(), x.max())
        a.set_xlabel(r"$E - E_F$  (eV)"); a.set_ylabel("T(E)  (per spin)")
        Iq = d["I_q"]
        rat = abs(float(d["I"])) / abs(Iq) if np.isfinite(Iq) and Iq else np.nan
        ttl = ("transmission — equilibrium, no current"
               if abs(V) < 1e-12 else
               f"transmission —  I ours {float(d['I']):+.3e} A\n"
               f"QATK {Iq:+.3e} A   |ratio| {rat:.4f}")
        a.set_title(ttl, fontsize=10, loc="left")

        for r in range(5):
            ax[r, c].axvline(zj, color="0.8", ls="--")
        for r in range(6):
            ax[r, c].grid(alpha=0.3)
            ax[r, c].legend(fontsize=8.5)
        for r in range(4):
            ax[r, c].set_xlabel("")
        ax[4, c].set_xlabel("z (Å)")

    fig.suptitle("QATK vs ours — C–H GNR PN junction "
                 r"$n(z)$, $\varphi(z)$, $T(E)$ at finite bias" "\n"
                 "from-scratch NEGF + 3D vacuum Poisson  ·  "
                 f"±{float(dop):g} e/atom, {nC + nH} atoms ({nC} C + {nH} H)",
                 fontsize=13, y=0.996)
    fig.tight_layout(rect=[0, 0, 1, 0.958])
    return _save(fig, name)


def figure_iv(out, ref, dop, name="ch_gnr_iv_vs_qatk.png"):
    """I(V) on a linear scale (rectification), |I(V)| on a log scale (the reverse-bias
    floor), and the ratio for the FORWARD branch only -- reverse bias is a fully
    depleted gapped junction where both codes sit at their own numerical floor, so the
    ratio there is noise and would otherwise set the whole y-scale."""
    Vs = np.array(sorted(out))
    if len(Vs) < 2:
        return None
    I = np.array([float(out[V]["I"]) for V in Vs])
    Iq = np.array([out[V]["I_q"] for V in Vs])
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.6))

    a = ax[0]
    a.plot(Vs, I * 1e6, "o-", lw=1.6, color="tab:blue", label="ours")
    a.plot(Vs, Iq * 1e6, "s--", lw=1.2, mfc="none", color="k", label="QATK")
    a.set_xlabel("V (V)"); a.set_ylabel("I  (µA)"); a.grid(alpha=0.3)
    a.legend(); a.set_title("I(V) — linear", fontsize=11, loc="left")

    a = ax[1]
    a.semilogy(Vs, np.maximum(np.abs(I), 1e-20), "o-", lw=1.6, color="tab:blue",
               label="ours")
    ok = np.isfinite(Iq)
    a.semilogy(Vs[ok], np.maximum(np.abs(Iq[ok]), 1e-20), "s--", lw=1.2, mfc="none",
               color="k", label="QATK")
    a.set_xlabel("V (V)"); a.set_ylabel("|I|  (A)"); a.grid(alpha=0.3); a.legend()
    a.set_title("|I(V)| — log: reverse bias is at the\nnumerical floor of each code",
                fontsize=10, loc="left")

    a = ax[2]
    fwd = ok & (Vs > 1e-12) & (Iq != 0)
    rat = np.abs(I[fwd]) / np.abs(Iq[fwd])
    a.plot(Vs[fwd], rat, "o-", lw=1.6, color="tab:red")
    a.axhline(1.0, color="k", lw=0.7)
    a.axhspan(0.95, 1.05, color="tab:green", alpha=0.12, label="±5 %")
    a.set_ylim(0.7, 1.15)
    a.set_xlabel("V (V)"); a.set_ylabel("|I ours| / |I QATK|")
    a.grid(alpha=0.3); a.legend(fontsize=9)
    a.set_title("FORWARD-bias ratio — the validated branch", fontsize=10, loc="left")

    fig.suptitle(f"QATK vs ours — C–H GNR PN junction I(V) — ±{float(dop):g} e/atom",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return _save(fig, name)


def _save(fig, name):
    PLOTS.mkdir(parents=True, exist_ok=True)
    p = PLOTS / name
    fig.savefig(p, dpi=145)
    plt.close(fig)
    print(f"figure -> {p}")
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dop", default="0.004")
    ap.add_argument("--Vs", default="0,0.225,-0.225,0.45,-0.45,0.675,-0.675,0.9,-0.9")
    ap.add_argument("--profiles-Vs", dest="pVs", default="0,0.225,0.45",
                    help="biases to draw profile columns for (I(V) uses all of --Vs)")
    a = ap.parse_args()
    allV = [float(x) for x in a.Vs.split(",") if x.strip()]
    system, ref, out = load(allV, a.dop)
    pV = [round(float(x), 4) for x in a.pVs.split(",") if x.strip()]
    figure_profiles(system, {v: out[v] for v in pV if v in out}, a.dop)
    figure_iv(out, ref, a.dop)
