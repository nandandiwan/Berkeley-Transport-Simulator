"""Multi-bias overview of the FROM-SCRATCH SCF (no QATK frame anywhere in the loop).

Overlays all converged bias points from ch_gnr_bias_ABS_result_<tag>.npz:

  fig  ch_gnr_abs_multibias.png
    (a) phi(z)  -- the self-consistent potential profile, per armchair period
    (b) n(z) - n_neutral  -- the induced charge, per period (carbons)
    (c) T(E)    -- transmission in each bias window
    (d) I(V)    -- with QATK overlaid
    (e) phi - phi_exact  -- error vs QATK ground truth where a QATK bias H exists
    (f) n - n_QATK       -- ditto for the density

Loop inputs are geometry + S + the neutral bare H + the static Huckel parameters + the
scalars Vbi/Ef.  The Poisson kernel is the U-derived Gaussian (sigma = sqrt(2/pi)/U).
QATK appears only as a yardstick.

Run:  ~/miniforge3/envs/tsp/bin/python simulations/ch_gnr/make_multibias_figure.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
DATA = SRC / "data" / "TB_ch_gnr_pn_0.004"
OUT = HERE / "plots"
OUT.mkdir(exist_ok=True)

meta = json.loads((DATA / "metadata.json").read_text())
T_per = float(meta["armchair_period_angstrom"])
zj = float(meta["junction_z_angstrom"])
dop = float(meta["doping_per_atom"])
Ef = float(meta["fermi_level_eV"])

res = {}
for f in sorted(HERE.glob("ch_gnr_bias_ABS_result_*.npz")):
    d = np.load(f, allow_pickle=True)
    res[float(d["V"])] = d
Vs = sorted(res)
print(f"{len(Vs)} bias points: {Vs}")
qiv = np.load(DATA / "qatk_iv.npz") if (DATA / "qatk_iv.npz").exists() else None

# colour by bias: blue (reverse) -> red (forward)
vmax = max(abs(v) for v in Vs)
norm = mcolors.Normalize(-vmax, vmax)
cmap = matplotlib.colormaps["coolwarm"]
col = {v: cmap(norm(v)) for v in Vs}
# V=0 lands on the colormap midpoint (near-white, invisible); draw equilibrium in black
# and slightly thicker so it reads as the reference curve it is.
col[0.0] = "k"
lw_of = {v: (2.2 if v == 0.0 else 1.5) for v in Vs}
zo_of = {v: (5 if v == 0.0 else 2) for v in Vs}

d0 = res[Vs[0]]
z, Z = d0["z"], d0["Z"]
C = Z == 6
per = np.floor((z - z.min()) / T_per + 1e-6).astype(int)
per = np.clip(per, 0, int(round((z.max() - z.min()) / T_per)) - 1)
uper = np.unique(per)
zp = np.array([z[per == p].mean() for p in uper])
zc = np.array([z[C & (per == p)].mean() for p in uper])


def pavg(arr, mask=None):
    m = np.ones_like(z, bool) if mask is None else mask
    return np.array([arr[m & (per == p)].mean() for p in uper])


fig, ax = plt.subplots(3, 2, figsize=(14, 12))
axA, axB, axC, axD, axE, axF = ax.ravel()

for v in Vs:
    d = res[v]
    c = col[v]
    lbl = f"{v:+.3f} V"
    axA.plot(zp, pavg(d["phi"]), "-", lw=lw_of[v], color=c, label=lbl,
             zorder=zo_of[v])
    axB.plot(zc, pavg(d["n"] - d["n_neutral"], C) * 1e3, "-", lw=lw_of[v],
             color=c, label=lbl, zorder=zo_of[v])
    E, T = d["E"], d["T"]
    axC.semilogy(E - Ef, np.maximum(2.0 * T, 1e-16), "-", lw=lw_of[v],
                 color=c, label=lbl, zorder=zo_of[v])
    if "phi_exact" in d.files:
        e = (d["phi"] - d["phi_exact"]) * 1e3
        intr = d["interior"].astype(bool)
        e = e - e[intr].mean()
        axE.plot(zp, pavg(e), "-o", ms=3, lw=1.3, color=c, label=lbl)
    tg = "{:+.4f}".format(round(v, 4)).replace(".", "p").replace("+", "p").replace("-", "m")
    nqf = DATA / f"mulliken_qatk_Vbias_{tg}.npy"
    if nqf.exists():
        dn = (d["n"] - np.load(nqf)) * 1e3
        axF.plot(zp, pavg(dn), "-o", ms=3, lw=1.3, color=c, label=lbl)

axA.set_ylabel("φ(z)  (V)"); axA.set_xlabel("z (Å)")
axA.set_title("(a) self-consistent potential, from scratch\n"
              "(the roll-off past z~74 A is the terminal-PL clamp artefact)",
              fontsize=10)
axB.set_ylabel("⟨n − n_neutral⟩ per C  (me)"); axB.set_xlabel("z (Å)")
axB.set_title("(b) induced charge (carbons)", fontsize=10)
axC.set_xlabel("E − Ef  (eV)"); axC.set_ylabel("T(E) (spin-summed)")
axC.set_title("(c) transmission at each bias\n"
              "(the ~1e-10 floor outside each window is our eta broadening; "
              "QATK's gap T is identically 0)", fontsize=10)
axC.set_ylim(1e-16, 20)

Io = np.array([float(res[v]["I"]) for v in Vs])
axD.plot(Vs, Io * 1e6, "-s", ms=6, color="tab:purple", label="ours (from scratch)")
if qiv is not None:
    axD.plot(qiv["V"], qiv["I"] * 1e6, "-o", ms=6, mfc="none", color="k", label="QATK")
axD.axhline(0, color="0.8", lw=0.6); axD.axvline(0, color="0.8", lw=0.6)
axD.set_xlabel("V (V)"); axD.set_ylabel("I (µA)")
axD.set_title("(d) I(V) vs QATK", fontsize=10); axD.legend(fontsize=8)

axE.set_ylabel("φ − φ_exact  (mV)"); axE.set_xlabel("z (Å)")
axE.set_title("(e) potential error vs QATK ground truth\n"
              "(only where a QATK bias H was exported)", fontsize=10)
axF.set_ylabel("n − n_QATK  (me)"); axF.set_xlabel("z (Å)")
axF.set_title("(f) density error vs QATK Mulliken", fontsize=10)
for a in (axA, axB, axE, axF):
    a.axvline(zj, color="0.8", ls="--")
for a in ax.ravel():
    a.grid(alpha=0.25)
for a in (axA, axB, axC, axE, axF):
    a.legend(fontsize=7, ncol=2)
fig.suptitle("FROM-SCRATCH NEGF+Poisson (no QATK frame) — CH-GNR PN junction, "
             f"doping {dop} e/C, 360 atoms / 1200 orbitals\n"
             "Poisson kernel: per-atom Gaussian, σ = √(2/π)/U from the Hückel "
             "parameters — QATK used only as a yardstick", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "ch_gnr_abs_multibias.png", dpi=150)
print("wrote", OUT / "ch_gnr_abs_multibias.png")
