"""Figures for the C-H GNR simulation: equilibrium V(z) & n(z) (ours vs QATK,
per-period averaged) and V(x,z) & n(x,z) transverse heat maps.

Post-processes the converged SCF potential into the 3D grid, then plots.
Run:  PYTHONPATH=src:src/negf:src/poisson python simulations/ch_gnr/make_figures.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulations.ch_gnr.ch_gnr_equilibrium import load_device, ArcDensity, DeviationPoisson

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
DATA = SRC / "data" / "TB_ch_gnr_pn_0.004"
res = np.load(HERE / "ch_gnr_scf_result.npz")
meta = json.loads((DATA / "metadata.json").read_text())
dev = load_device(DATA)
T = float(meta["armchair_period_angstrom"]); zj = float(meta["junction_z_angstrom"])
dop = float(meta["doping_per_atom"])

z, n, nq = res["z"], res["n"], res["n_qatk"]
phi, phiq = res["phi"], res["phi_qatk"]
Z = res["Z"]; coords = res["coords"]
C = Z == 6; Hm = ~C
nC, nH = int(C.sum()), int(Hm.sum())

# --- converged 3D grid (ours): recompute density at converged phi -> Poisson ---
dens = ArcDensity(dev, sigma="qatk")
pois = DeviationPoisson(dev["phi_grid"], dev["dsp"], dev["coords"])
n_atom = dens.n_atom(phi)
_, dphi_grid = pois.step(n_atom - dev["n_ref"])
phi_grid = dev["phi_grid"] + dphi_grid                 # ours (converged)
edd = np.load(DATA / "edd_qatk_grid_invA3.npy")        # QATK real-space Δn (1/Å³)
dsp = dev["dsp"]

# ================================================================= Figure 1
per = np.floor((z - z.min()) / T + 1e-6).astype(int)
per = np.clip(per, 0, int(round((z.max() - z.min()) / T)) - 1)
uper = np.unique(per)


def pavg(mask, arr):
    return (np.array([z[mask & (per == p)].mean() for p in uper]),
            np.array([arr[mask & (per == p)].mean() for p in uper]))


zc, nCq = pavg(C, nq); _, nCb = pavg(C, n)
zp = np.array([z[per == p].mean() for p in uper])
phiP_q = np.array([phiq[per == p].mean() for p in uper])
phiP_b = np.array([phi[per == p].mean() for p in uper])
sumq = np.array([nq[per == p].sum() for p in uper])
sumb = np.array([n[per == p].sum() for p in uper])
errn = (n - nq) * 1e3

fig, ax = plt.subplots(4, 1, figsize=(11, 11), sharex=True,
                       gridspec_kw={"height_ratios": [3, 3, 3, 2]})
Lz = z.max() - z.min() + T / 4
fig.suptitle(f"QATK vs ours — C–H GNR PN junction equilibrium — ±{dop:g} e/atom, "
             f"{len(z)} atoms ({nC} C + {nH} H), L = {Lz:.1f} Å", fontsize=13)

ax[0].plot(zp, phiP_q, "-o", ms=4, color="k", mfc="none", label="QATK")
ax[0].plot(zp, phiP_b, "-", lw=1.3, color="tab:purple", label="ours (NEGF+Poisson)")
ax[0].axvline(zj, color="0.8", ls="--"); ax[0].set_ylabel("V(z)  (V)")
ax[0].legend(fontsize=9, loc="upper left"); ax[0].grid(alpha=0.3)
ax[0].set_title("self-consistent potential (period average)", fontsize=10, loc="left")

ax[1].plot(zc, nCq, "-o", ms=4, color="k", mfc="none", label="QATK")
ax[1].plot(zc, nCb, "-", lw=1.3, color="tab:red", label="ours")
ax[1].axvline(zj, color="0.8", ls="--"); ax[1].set_ylabel("⟨n⟩ per C atom (e)")
ax[1].legend(fontsize=9, loc="upper left"); ax[1].grid(alpha=0.3)
ax[1].set_title("carbon density (period average)", fontsize=10, loc="left")

ax[2].plot(zp, sumq, "-o", ms=4, color="k", mfc="none", label="QATK")
ax[2].plot(zp, sumb, "-", lw=1.3, color="tab:green", label="ours")
ax[2].axvline(zj, color="0.8", ls="--"); ax[2].set_ylabel("Σn per period (e)")
ax[2].legend(fontsize=9, loc="upper left"); ax[2].grid(alpha=0.3)
ax[2].set_title("total electrons per period (C+H)", fontsize=10, loc="left")

oC = np.argsort(z[C]); oH = np.argsort(z[Hm])
ax[3].plot(z[C][oC], errn[C][oC], ".-", ms=4, lw=0.6, color="tab:red", label="carbons")
ax[3].plot(z[Hm][oH], errn[Hm][oH], ".-", ms=4, lw=0.6, color="tab:blue", label="hydrogens")
ax[3].axhline(0, color="k", lw=0.5); ax[3].axvline(zj, color="0.8", ls="--")
ax[3].set_xlabel("z (Å)"); ax[3].set_ylabel("ours − QATK (me/atom)")
ax[3].set_ylim(-0.8, 0.8); ax[3].legend(fontsize=9, loc="lower left"); ax[3].grid(alpha=0.3)
ax[3].set_title(f"residual  (n rms {np.sqrt((errn**2).mean()):.3f} me, "
                f"V rms {np.sqrt((((phi-phiq)*1e3)**2).mean()):.3f} mV)", fontsize=10, loc="left")
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(HERE / "ch_gnr_Vz_nz.png", dpi=150)
print("saved -> ch_gnr_Vz_nz.png")

# ================================================================= Figure 2
# ribbon plane = x-slice at the atoms' x; transverse = y (width), transport = z
nx, ny, nz = phi_grid.shape
ix = int(round(coords[:, 0].mean() / dsp[0]))          # ribbon x-plane index
gy = np.arange(ny) * dsp[1]; gz = np.arange(nz) * dsp[2]
# crop transverse to ribbon +/- a little
ylo, yhi = coords[:, 1].min() - 3, coords[:, 1].max() + 3
jy = (gy >= ylo) & (gy <= yhi)
Vslice = phi_grid[ix, :, :][jy, :]                     # (ny_c, nz)
Nslice = edd[ix, :, :][jy, :]
extent = [gz.min(), gz.max(), gy[jy].min(), gy[jy].max()]

fig2, ax2 = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
im0 = ax2[0].imshow(Vslice, origin="lower", aspect="auto", extent=extent,
                    cmap="RdBu_r")
ax2[0].axvline(zj, color="k", ls="--", lw=0.8)
ax2[0].set_ylabel("transverse y (Å)")
ax2[0].set_title("V(x,z) — self-consistent electrostatic potential (ribbon plane), ours",
                 fontsize=10, loc="left")
plt.colorbar(im0, ax=ax2[0], label="V (V)", pad=0.01)

vmax = np.nanpercentile(np.abs(Nslice), 99.5)
im1 = ax2[1].imshow(Nslice, origin="lower", aspect="auto", extent=extent,
                    cmap="seismic", vmin=-vmax, vmax=vmax)
ax2[1].axvline(zj, color="k", ls="--", lw=0.8)
ax2[1].set_xlabel("transport z (Å)"); ax2[1].set_ylabel("transverse y (Å)")
ax2[1].set_title("n(x,z) — electron difference density Δn = n − n_atomic (real-space, ribbon plane)",
                 fontsize=10, loc="left")
plt.colorbar(im1, ax=ax2[1], label="Δn (1/Å³)", pad=0.01)
fig2.suptitle("C–H GNR PN junction — transverse × transport maps (ribbon plane)", fontsize=12)
fig2.tight_layout(rect=[0, 0, 1, 0.97])
fig2.savefig(HERE / "ch_gnr_Vxz_nxz.png", dpi=150)
print("saved -> ch_gnr_Vxz_nxz.png")
