"""Self-consistent CH-GNR PN junction at finite bias: n(z), phi(z) and T(E)
overlaid against QATK, one column per bias.

Reads the converged state saved by `ch_gnr_bias.debug_bias_nz`
(`ch_gnr_bias_result_<tag>.npz`), rebuilds the converged device H from the
converged phi (H = H_eq - 0.5 S (v_i+v_j), `dftb_perturb`), and recomputes T(E) on
QATK's own energy grid so all three quantities come from ONE self-consistent state.

QATK conventions undone before overlaying (session 15):
  * T(E) is SPIN-SUMMED in QATK, per-spin for us  -> plot T_qatk/2
  * QATK transmission energies are relative to the AVERAGE electrode Fermi level
    -> E_abs = E_qatk + (Ef - V/2)   for mu_L = Ef, mu_R = Ef - V
  * QATK reports the current with the opposite sign (QATK_CURRENT_SIGN).

Run: PYTHONPATH=src ~/.conda/envs/negf_env/bin/python \
        simulations/ch_gnr/make_bias_comparison_figure.py [dop]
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
from ch_gnr_equilibrium import load_device, dftb_perturb
from ch_gnr_transmission import transmission_curve, landauer_current

WORKERS = 32
BIASES = (0.45, -0.45)          # overridden by argv[2] (comma-separated)
ETA_T = 1e-5


def _bias_tag(v):
    return "{:+.4f}".format(v).replace(".", "p").replace("+", "p").replace("-", "m")


def collect(dop="0.004", workers=WORKERS):
    data = _SRC / "data" / f"TB_ch_gnr_pn_{dop}"
    dev = load_device(data)
    Ef, b, opa, S = dev["Ef"], dev["block"], dev["opa"], dev["S"]
    phi_eq = dev["phi_qatk_at"]
    out = {}
    for V in BIASES:
        tag = _bias_tag(round(V, 4))
        rf = _HERE / f"ch_gnr_bias_result_{tag}.npz"
        if not rf.exists():
            print(f"[skip] {rf.name} not written yet (SCF still running?)")
            continue
        r = np.load(rf)
        phi, n = r["phi"], r["n"]
        # Load the QATK reference from the data dir rather than the result npz: the
        # SCF may have finished BEFORE the QATK export did, in which case the npz
        # carries empty reference arrays.
        nq_f = data / f"mulliken_qatk_Vbias_{tag}.npy"
        pq_f = data / f"phi_qatk_atom_Vbias_{tag}.npy"
        n_q = np.load(nq_f) if nq_f.exists() else (
            r["n_qatk"] if r["n_qatk"].size else None)
        phi_q = np.load(pq_f) if pq_f.exists() else (
            r["phi_qatk"] if r["phi_qatk"].size else None)

        # rebuild the converged H from the converged potential, then T(E)
        H = dftb_perturb(dev["H"], phi - phi_eq, S, opa).astype(np.complex128)
        mu_L, mu_R = Ef, Ef - V
        qf = data / f"T_qatk_Vbias_{tag}.npz"
        if qf.exists():
            q = np.load(qf)
            E_abs = q["E"] + (Ef - V / 2.0)
            Tq, Iq = q["T"] / 2.0, float(q["I"])
        else:
            lo, hi = min(mu_L, mu_R), max(mu_L, mu_R)
            E_abs = np.linspace(lo - 10 * KT, hi + 10 * KT, 401)
            Tq, Iq = None, float("nan")
        Tb = transmission_curve(E_abs, H, S.astype(np.complex128), b,
                                eta=ETA_T, n_workers=workers)
        Ib = -landauer_current(E_abs, Tb, mu_L, mu_R, KT)   # QATK sign convention

        out[V] = dict(dev=dev, V=V, z=r["z"], Z=r["Z"], n=n, phi=phi,
                      n_q=n_q, phi_q=phi_q, E=E_abs, Tb=Tb, Tq=Tq, Ib=Ib, Iq=Iq,
                      mu_L=mu_L, mu_R=mu_R, Ef=Ef)
        # Interior mask: drop the outermost principal layer at each end.  Those
        # atoms carry the electrode/surface-GF floor (our Sancho-Rubio g from the
        # device's own boundary block vs QATK's separately converged semi-infinite
        # electrode), which is an electrode-representation difference, not device
        # physics -- so it is reported separately rather than mixed into the rms.
        zc = r["z"]
        T_per = float(dev["meta"]["armchair_period_angstrom"])
        per = np.floor((zc - zc.min()) / T_per + 1e-6).astype(int)
        up = np.unique(per)
        interior = (per != up[0]) & (per != up[-1])
        out[V]["interior"] = interior

        msg = f"V={V:+.3f}: I_ours={Ib:+.4e} A"
        if np.isfinite(Iq):
            msg += f"  I_qatk={Iq:+.4e} A  |ratio|={abs(Ib)/abs(Iq):.4f}"
        if n_q is not None:
            dn = (n - n_q) * 1e3
            msg += (f"   n(z) INTERIOR rms={np.sqrt((dn[interior]**2).mean()):.3f} me"
                    f" max={np.abs(dn[interior]).max():.3f}"
                    f"  | terminal rms={np.sqrt((dn[~interior]**2).mean()):.3f}"
                    f"  | all={np.sqrt((dn**2).mean()):.3f}")
        if phi_q is not None:
            dp = (phi - phi_q) * 1e3; dp -= dp[interior].mean()
            msg += f"   phi INTERIOR rms={np.sqrt((dp[interior]**2).mean()):.2f} mV"
        print(msg, flush=True)
    return out


def plot(out, dop="0.004", suffix=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not out:
        print("nothing to plot"); return
    any_d = next(iter(out.values()))
    dev = any_d["dev"]
    T_per = float(dev["meta"]["armchair_period_angstrom"])
    zj = float(dev["meta"]["junction_z_angstrom"])

    npanel = len([v for v in BIASES if v in out])
    fig, ax = plt.subplots(5, npanel, figsize=(7.0 * npanel, 16.5), squeeze=False,
                           gridspec_kw={"height_ratios": [3, 3, 3, 2, 3]})
    present = [v for v in BIASES if v in out]
    for c, V in enumerate(present):
        d = out[V]
        z, Z, n, phi = d["z"], d["Z"], d["n"], d["phi"]
        C, Hm = Z == 6, Z == 1
        per = np.clip(np.floor((z - z.min()) / T_per + 1e-6).astype(int), 0,
                      int(round((z.max() - z.min()) / T_per)) - 1)
        uper = np.unique(per)
        zp = np.array([z[per == p].mean() for p in uper])
        pav = lambda m, a: np.array([a[m & (per == p)].mean() for p in uper])
        zc = lambda m: np.array([z[m & (per == p)].mean() for p in uper])

        # --- phi(z)
        a = ax[0, c]
        a.plot(zp, pav(np.ones_like(C, bool), phi), "-", lw=1.6,
               color="tab:purple", label="ours")
        if d["phi_q"] is not None:
            a.plot(zp, pav(np.ones_like(C, bool), d["phi_q"]), "o", ms=4,
                   mfc="none", color="k", label="QATK")
        a.set_ylabel("V(z)  (V)"); a.legend(fontsize=9); a.grid(alpha=0.3)
        a.set_title(f"V = {V:+.3f} V — self-consistent potential",
                    fontsize=11, loc="left")

        # --- n(z): carbon, then hydrogen (period averages, per the plot-style pref)
        for k, (m, col, lab) in enumerate(((C, "tab:red", "C"), (Hm, "tab:blue", "H"))):
            a = ax[1 + k, c]
            a.plot(zc(m), pav(m, n), "-", lw=1.6, color=col, label="ours")
            if d["n_q"] is not None:
                a.plot(zc(m), pav(m, d["n_q"]), "o", ms=4, mfc="none", color="k",
                       label="QATK")
            a.set_ylabel(f"⟨n⟩ per {lab} atom  (e)")
            a.legend(fontsize=9); a.grid(alpha=0.3)
            a.set_title(f"{lab} density (period average)", fontsize=10, loc="left")

        # --- residual
        a = ax[3, c]
        if d["n_q"] is not None:
            intr = d.get("interior")
            if intr is not None:                    # grey out the excluded contacts
                zin = z[intr]
                a.axvspan(z.min() - 1, zin.min(), color="0.88", zorder=0)
                a.axvspan(zin.max(), z.max() + 1, color="0.88", zorder=0,
                          label="terminal PL (excluded)")
            for m, col, lab in ((C, "tab:red", "carbons"), (Hm, "tab:blue", "hydrogens")):
                o = np.argsort(z[m])
                a.plot(z[m][o], ((n - d["n_q"]) * 1e3)[m][o], ".-", ms=4, lw=0.6,
                       color=col, label=lab)
            dn = (n - d["n_q"]) * 1e3
            if intr is not None:
                a.set_title(f"residual — INTERIOR rms {np.sqrt((dn[intr]**2).mean()):.2f} me "
                            f"(terminal {np.sqrt((dn[~intr]**2).mean()):.2f}, "
                            f"all {np.sqrt((dn**2).mean()):.2f})",
                            fontsize=9.5, loc="left")
            else:
                a.set_title(f"residual  (rms {np.sqrt((dn**2).mean()):.2f} me)",
                            fontsize=10, loc="left")
        a.axhline(0, color="k", lw=0.5)
        a.set_ylabel("ours − QATK  (me/atom)"); a.set_xlabel("z (Å)")
        a.legend(fontsize=9); a.grid(alpha=0.3)

        # --- T(E)
        a = ax[4, c]
        x = d["E"] - d["Ef"]
        lo = min(d["mu_L"], d["mu_R"]) - d["Ef"]; hi = max(d["mu_L"], d["mu_R"]) - d["Ef"]
        a.axvspan(lo, hi, color="0.90", zorder=0, label="bias window")
        a.semilogy(x, np.maximum(d["Tb"], 1e-18), "-", lw=1.4, color="tab:blue",
                   label="ours (RGF Caroli)")
        if d["Tq"] is not None:
            a.semilogy(x, np.maximum(d["Tq"], 1e-18), "--", lw=1.1, color="k",
                       label="QATK / 2")
        a.set_ylim(1e-18, 20); a.set_xlabel("E − E$_F$  (eV)")
        a.set_ylabel("T(E)  (per spin)"); a.legend(fontsize=8, loc="lower right")
        a.grid(alpha=0.3)
        rat = (abs(d["Ib"]) / abs(d["Iq"])) if np.isfinite(d["Iq"]) and d["Iq"] else np.nan
        a.set_title(f"transmission —  I ours {d['Ib']:+.3e} A   QATK {d['Iq']:+.3e} A"
                    f"   |ratio| {rat:.4f}", fontsize=10, loc="left")

        for row in range(4):
            ax[row, c].axvline(zj, color="0.8", ls="--")

    nC = int((any_d["Z"] == 6).sum()); nH = int((any_d["Z"] == 1).sum())
    fig.suptitle("QATK vs ours — C–H GNR PN junction at finite bias\n"
                 f"self-consistent NEGF + 3D vacuum Poisson  ·  ±{float(dop):g} e/atom, "
                 f"{nC + nH} atoms ({nC} C + {nH} H)", fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    outp = _HERE / "plots" / f"ch_gnr_bias_nz_phiz_TE_vs_qatk{suffix}.png"
    outp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outp, dpi=145)
    print(f"figure -> {outp}")


if __name__ == "__main__":
    dop = sys.argv[1] if len(sys.argv) > 1 else "0.004"
    if len(sys.argv) > 2:
        BIASES = tuple(round(float(x), 4) for x in sys.argv[2].split(",") if x.strip())
    suffix = sys.argv[3] if len(sys.argv) > 3 else ""
    plot(collect(dop), dop, suffix)
