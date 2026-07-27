"""Figures for the FROM-SCRATCH (--mode absolute) C-H GNR NEGF+Poisson result:
period-averaged n(z) and phi(z), ours vs QATK.

Reads `ch_gnr_scf_abs_result.npz` (written by run_absolute).  phi is compared to
phi_exact = v_neutral - v_doped (the true per-atom DFTB onsite shift from the H
diagonals), NOT the point-sampled grid phi_qatk_at -- the loop's phi IS the onsite
shift, so phi_exact is the apples-to-apples reference (phi_qatk_at is offset ~49 mV
by construction and would show a spurious disagreement).

Layout per the user's preferred n(z) style: period AVERAGES (not scatter), species
split (C, H) + a total-per-period sum panel, plain residual, standard title.

Run:  PYTHONPATH=src:src/negf:src/poisson python simulations/ch_gnr/make_figures_abs.py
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

res = np.load(HERE / "ch_gnr_scf_abs_result.npz")
meta = json.loads((DATA / "metadata.json").read_text())
T = float(meta["armchair_period_angstrom"]); zj = float(meta["junction_z_angstrom"])
dop = float(meta["doping_per_atom"])

z, n, nq = res["z"], res["n"], res["n_qatk"]
phi = res["phi"]; Z = res["Z"]; lay = res["lay"]; interior = res["interior"].astype(bool)
C = Z == 6; Hm = ~C
nC, nH = int(C.sum()), int(Hm.sum())

# --- phi_exact = v_neutral - v_doped, per atom (from H diagonals - IP) ----------
J = json.load(open(DATA0 / "huckel_params.json"))
def _ipl(el):
    o = []
    for x in J["elements"][el]["orbitals"]:
        o += [x["ionization_potential_eV"]] * (2 * x["l"] + 1)
    return o
# orbital offsets: reconstruct per-atom orbital counts from block layout
from simulations.ch_gnr.ch_gnr_equilibrium import load_device
dev = load_device(DATA); off = dev["off"]; opa = dev["opa"]
IPC, IPH = _ipl("C"), _ipl("H")
ip = np.concatenate([(IPC if Z[a] == 6 else IPH) for a in range(len(opa))])
H0 = np.load(DATA0 / "H_device.npy").real
Hd = np.load(DATA / "H_device.npy").real
_va = lambda v: np.array([v[off[a]:off[a + 1]].mean() for a in range(len(opa))])
phi_exact = _va(np.diag(H0) - ip) - _va(np.diag(Hd) - ip)

# --- period binning -------------------------------------------------------------
per = np.floor((z - z.min()) / T + 1e-6).astype(int)
per = np.clip(per, 0, int(round((z.max() - z.min()) / T)) - 1)
uper = np.unique(per)

def pavg(mask, arr):
    return (np.array([z[mask & (per == p)].mean() for p in uper]),
            np.array([arr[mask & (per == p)].mean() for p in uper]))

zc, nCq = pavg(C, nq); _, nCb = pavg(C, n)
zh, nHq = pavg(Hm, nq); _, nHb = pavg(Hm, n)
zp = np.array([z[per == p].mean() for p in uper])
phiP_ex = np.array([phi_exact[per == p].mean() for p in uper])
phiP_b = np.array([phi[per == p].mean() for p in uper])
sumq = np.array([nq[per == p].sum() for p in uper])
sumb = np.array([n[per == p].sum() for p in uper])

errn = (n - nq) * 1e3
errp = (phi - phi_exact) * 1e3
n_rms_int = np.sqrt((errn[interior] ** 2).mean())
p_rms_int = np.sqrt((errp[interior] ** 2).mean())

# ================================================================= figure
fig, ax = plt.subplots(5, 1, figsize=(11, 13), sharex=True,
                       gridspec_kw={"height_ratios": [3, 3, 3, 3, 2]})
Lz = z.max() - z.min() + T / 4
fig.suptitle(f"QATK vs ours — C–H GNR PN junction n(z) & V(z)  [from-scratch NEGF+Poisson]\n"
             f"±{dop:g} e/atom, {len(z)} atoms ({nC} C + {nH} H), L = {Lz:.1f} Å",
             fontsize=12)

ax[0].plot(zp, phiP_ex, "-o", ms=4, color="k", mfc="none", label="QATK (onsite shift, diag H)")
ax[0].plot(zp, phiP_b, "-", lw=1.4, color="tab:purple", label="ours (NEGF+Poisson)")
ax[0].axvline(zj, color="0.8", ls="--"); ax[0].set_ylabel("V(z)  (V)")
ax[0].legend(fontsize=9, loc="upper left"); ax[0].grid(alpha=0.3)
ax[0].set_title("self-consistent potential (period average)", fontsize=10, loc="left")

ax[1].plot(zc, nCq, "-o", ms=4, color="k", mfc="none", label="QATK")
ax[1].plot(zc, nCb, "-", lw=1.4, color="tab:red", label="ours")
ax[1].axvline(zj, color="0.8", ls="--"); ax[1].set_ylabel("⟨n⟩ per C atom (e)")
ax[1].legend(fontsize=9, loc="upper left"); ax[1].grid(alpha=0.3)
ax[1].set_title("carbon density (period average)", fontsize=10, loc="left")

ax[2].plot(zh, nHq, "-o", ms=4, color="k", mfc="none", label="QATK")
ax[2].plot(zh, nHb, "-", lw=1.4, color="tab:blue", label="ours")
ax[2].axvline(zj, color="0.8", ls="--"); ax[2].set_ylabel("⟨n⟩ per H atom (e)")
ax[2].legend(fontsize=9, loc="upper left"); ax[2].grid(alpha=0.3)
ax[2].set_title("hydrogen density (period average)", fontsize=10, loc="left")

ax[3].plot(zp, sumq, "-o", ms=4, color="k", mfc="none", label="QATK")
ax[3].plot(zp, sumb, "-", lw=1.4, color="tab:green", label="ours")
ax[3].axvline(zj, color="0.8", ls="--"); ax[3].set_ylabel("Σn per period (e)")
ax[3].legend(fontsize=9, loc="upper left"); ax[3].grid(alpha=0.3)
ax[3].set_title("total electrons per period (C+H)", fontsize=10, loc="left")

oC = np.argsort(z[C]); oH = np.argsort(z[Hm])
ax[4].plot(z[C][oC], errn[C][oC], ".-", ms=4, lw=0.6, color="tab:red", label="carbons")
ax[4].plot(z[Hm][oH], errn[Hm][oH], ".-", ms=4, lw=0.6, color="tab:blue", label="hydrogens")
ax[4].axhline(0, color="k", lw=0.5); ax[4].axvline(zj, color="0.8", ls="--")
ax[4].set_xlabel("z (Å)"); ax[4].set_ylabel("ours − QATK (me/atom)")
ax[4].legend(fontsize=9, loc="lower left"); ax[4].grid(alpha=0.3)
ax[4].set_title(f"residual  (interior n rms {n_rms_int:.3f} me, V rms {p_rms_int:.2f} mV)",
                fontsize=10, loc="left")

fig.tight_layout(rect=[0, 0, 1, 0.955])
out = OUT / "ch_gnr_abs_nz_Vz_vs_qatk.png"
fig.savefig(out, dpi=150)
print(f"saved -> {out}")
