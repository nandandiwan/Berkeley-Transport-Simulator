"""Figures for the FROM-SCRATCH finite-bias CH-GNR result (no QATK frame).

Reads every `ch_gnr_bias_ABS_result_<tag>.npz` written by ch_gnr_bias_absolute.py.

  fig 1  ch_gnr_abs_iv.png        I(V): from-scratch vs QATK, both branches + ratio
  fig 2  ch_gnr_abs_nz_<tag>.png  per-bias n(z)/phi(z) in the user's preferred style:
                                  period AVERAGES (not scatter), species split (C, H),
                                  a total-per-period sum panel, and a plain residual.

phi is compared to phi_exact (the SCC-DFTB onsite shift from the H diagonals), NOT
the point-sampled phi_qatk_atom -- the loop's phi IS the onsite shift, and phi_qatk
is offset ~49 mV by construction (memory phi-exact-is-the-only-valid-reference).

Run:  ~/miniforge3/envs/tsp/bin/python simulations/ch_gnr/make_bias_figures_abs.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
DATA = SRC / "data" / "TB_ch_gnr_pn_0.004"
DATA0 = SRC / "data" / "TB_ch_gnr_pn_0"
OUT = HERE / "plots"
OUT.mkdir(exist_ok=True)

meta = json.loads((DATA / "metadata.json").read_text())
T_per = float(meta["armchair_period_angstrom"])
zj = float(meta["junction_z_angstrom"])
dop = float(meta["doping_per_atom"])

files = sorted(HERE.glob("ch_gnr_bias_ABS_result_*.npz"))
res = {}
for f in files:
    d = np.load(f, allow_pickle=True)
    res[float(d["V"])] = d
print(f"found {len(res)} bias results: {sorted(res)}")

qiv = np.load(DATA / "qatk_iv.npz") if (DATA / "qatk_iv.npz").exists() else None

# ============================================================ fig 1: I(V)
Vs = np.array(sorted(res))
Io = np.array([float(res[v]["I"]) for v in Vs])
Iq = np.full(len(Vs), np.nan)
if qiv is not None:
    for i, v in enumerate(Vs):
        j = int(np.argmin(np.abs(qiv["V"] - v)))
        if abs(float(qiv["V"][j]) - v) < 1e-6:
            Iq[i] = float(qiv["I"][j])

fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
ax[0].plot(Vs, Io * 1e6, "-s", ms=6, lw=1.6, color="tab:purple",
           label="ours (from scratch)")
if qiv is not None:
    ax[0].plot(qiv["V"], qiv["I"] * 1e6, "-o", ms=6, mfc="none", color="k",
               label="QATK")
ax[0].axhline(0, color="0.8", lw=0.6); ax[0].axvline(0, color="0.8", lw=0.6)
ax[0].set_xlabel("V (V)"); ax[0].set_ylabel("I (µA)")
ax[0].set_title("I(V), linear"); ax[0].legend(fontsize=8)

ax[1].semilogy(Vs, np.abs(Io), "-s", ms=6, lw=1.6, color="tab:purple", label="ours")
if qiv is not None:
    ax[1].semilogy(qiv["V"], np.abs(qiv["I"]), "-o", ms=6, mfc="none", color="k",
                   label="QATK")
ax[1].axhspan(1e-18, 1e-15, color="0.9", zorder=0)
ax[1].text(0.02, 0.06, "numerical floor of BOTH codes", transform=ax[1].transAxes,
           fontsize=7, color="0.4")
ax[1].set_xlabel("V (V)"); ax[1].set_ylabel("|I| (A)")
ax[1].set_title("|I(V)|, log"); ax[1].legend(fontsize=8)

# LOG ratio axis, and every point above the floor shown.  A linear 0.8-1.2 window
# silently pushes the failing reverse-bias points off-scale and makes the agreement look
# far better than it is (V=-0.675 is 0.0013).
good = np.isfinite(Iq) & (np.abs(Iq) > 1e-15)
ax[2].semilogy(Vs[good], np.abs(Io[good]) / np.abs(Iq[good]), "-s", ms=7,
               color="tab:green")
ax[2].axhline(1.0, color="k", lw=0.8, ls="--")
ax[2].axhspan(0.9, 1.1, color="tab:green", alpha=0.10, zorder=0)
for v, r in zip(Vs[good], np.abs(Io[good]) / np.abs(Iq[good])):
    ax[2].annotate(f"{r:.3f}", (v, r), textcoords="offset points",
                   xytext=(0, 7), ha="center", fontsize=7)
ax[2].set_ylim(5e-4, 5)
ax[2].set_xlabel("V (V)"); ax[2].set_ylabel("|I_ours| / |I_QATK|")
ax[2].set_title("ratio, LOG scale (all points above the floor)\n"
                "forward 0.97-0.99; reverse tunnelling onset under-predicted",
                fontsize=9)
for a in ax:
    a.grid(alpha=0.25)
fig.suptitle(f"QATK vs ours — CH-GNR PN from-scratch I(V) — doping {dop} e/C, "
             f"360 atoms / 1200 orbitals", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "ch_gnr_abs_iv.png", dpi=150)
print("wrote", OUT / "ch_gnr_abs_iv.png")

# ======================================================= fig 2: n(z), phi(z)
J = json.loads((DATA0 / "huckel_params.json").read_text())


def _ipl(el):
    o = []
    for x in J["elements"][el]["orbitals"]:
        o += [x["ionization_potential_eV"]] * (2 * x["l"] + 1)
    return o


def tag_of(v):
    return "{:+.4f}".format(v).replace(".", "p").replace("+", "p").replace("-", "m")


for V in sorted(res):
    d = res[V]
    z, n, phi, Z = d["z"], d["n"], d["phi"], d["Z"]
    interior = d["interior"].astype(bool)
    tg = tag_of(round(V, 4))
    nqf = DATA / f"mulliken_qatk_Vbias_{tg}.npy"
    if abs(V) < 1e-9:
        nqf = DATA / "mulliken_qatk_per_atom.npy"
    if not nqf.exists():
        print(f"  V={V:+.3f}: no QATK Mulliken reference, skipping n(z) figure")
        continue
    nq = np.load(nqf).astype(float)
    pe = d["phi_exact"] if "phi_exact" in d.files else None

    C = Z == 6
    Hm = ~C
    per = np.floor((z - z.min()) / T_per + 1e-6).astype(int)
    per = np.clip(per, 0, int(round((z.max() - z.min()) / T_per)) - 1)
    uper = np.unique(per)

    def pavg(mask, arr):
        return (np.array([z[mask & (per == p)].mean() for p in uper]),
                np.array([arr[mask & (per == p)].mean() for p in uper]))

    zc, nCq = pavg(C, nq); _, nCb = pavg(C, n)
    zh, nHq = pavg(Hm, nq); _, nHb = pavg(Hm, n)
    zp = np.array([z[per == p].mean() for p in uper])
    sumq = np.array([nq[per == p].sum() for p in uper])
    sumb = np.array([n[per == p].sum() for p in uper])
    errn = (n - nq) * 1e3

    npan = 5 if pe is None else 6
    fig, ax = plt.subplots(npan, 1, figsize=(11, 2.35 * npan), sharex=True)
    k = 0
    # phi
    php = np.array([phi[per == p].mean() for p in uper])
    # QATK underneath as markers+line, ours dashed ON TOP -- otherwise the two agree so
    # closely that whichever is drawn second completely hides the other.
    if pe is not None:
        pep = np.array([pe[per == p].mean() for p in uper])
        ax[k].plot(zp, pep, "-o", ms=5, mfc="none", lw=2.2, color="k",
                   label="QATK (onsite shift, diag H)")
    ax[k].plot(zp, php, "--", lw=1.5, color="tab:purple", label="ours (NEGF+Poisson)")
    ax[k].set_ylabel("V(z)  (V)"); ax[k].legend(fontsize=8)
    k += 1
    if pe is not None:
        e = (phi - pe) * 1e3
        e = e - e[interior].mean()
        ax[k].plot(z[C], e[C], ".", ms=3, color="tab:red", label="carbons")
        ax[k].plot(z[Hm], e[Hm], ".", ms=3, color="tab:blue", label="hydrogens")
        ax[k].axhline(0, color="k", lw=0.5)
        ax[k].set_ylabel("φ − φ_exact  (mV)")
        ax[k].legend(fontsize=8, ncol=2)
        ax[k].set_title(f"interior rms {np.sqrt((e[interior]**2).mean()):.2f} mV",
                        fontsize=9)
        k += 1
    ax[k].plot(zc, nCq, "-o", ms=5, mfc="none", lw=2.2, color="k", label="QATK")
    ax[k].plot(zc, nCb, "--", lw=1.5, color="tab:red", label="ours")
    ax[k].set_ylabel("⟨n⟩ per C atom (e)"); ax[k].legend(fontsize=8); k += 1
    ax[k].plot(zh, nHq, "-o", ms=5, mfc="none", lw=2.2, color="k", label="QATK")
    ax[k].plot(zh, nHb, "--", lw=1.5, color="tab:blue", label="ours")
    ax[k].set_ylabel("⟨n⟩ per H atom (e)"); ax[k].legend(fontsize=8); k += 1
    ax[k].plot(zp, sumq, "-o", ms=5, mfc="none", lw=2.2, color="k", label="QATK")
    ax[k].plot(zp, sumb, "--", lw=1.5, color="tab:green", label="ours")
    ax[k].set_ylabel("Σn per period (e)"); ax[k].legend(fontsize=8); k += 1
    ax[k].plot(z[C], errn[C], ".", ms=3, color="tab:red", label="carbons")
    ax[k].plot(z[Hm], errn[Hm], ".", ms=3, color="tab:blue", label="hydrogens")
    ax[k].axhline(0, color="k", lw=0.5)
    ax[k].set_ylabel("n − n_QATK (me)"); ax[k].set_xlabel("z (Å)")
    ax[k].set_title(f"interior rms {np.sqrt((errn[interior]**2).mean()):.3f} me",
                    fontsize=9)
    ax[k].legend(fontsize=8, ncol=2)
    for a in ax:
        a.axvline(zj, color="0.8", ls="--")
        a.grid(alpha=0.25)
    fig.suptitle(f"QATK vs ours — CH-GNR PN n(z) — doping {dop} e/C, "
                 f"360 atoms / 1200 orb — V = {V:+.3f} V (from scratch)", fontsize=11)
    fig.tight_layout()
    out = OUT / f"ch_gnr_abs_nz_{tg}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)
print("done")
