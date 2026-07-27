"""Plot n(z) Berkeley-Ozaki vs QATK Mulliken at converged phi."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
d = np.load(ROOT / "device_sims/diagnostics/probe_qatk_ozaki.npz")
z = d["z_atom"]
n_qatk = d["n_qatk_atom"]
phi = d["phi_abs_atom_V"]
labels = [k[2:] for k in d.keys() if k.startswith("n_") and k != "n_qatk_atom"]

fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                         gridspec_kw={"height_ratios": [2, 1]})
ax0, ax1 = axes
ax0.plot(z, n_qatk, "k-", lw=2.5, label="QATK Mulliken (target)")
colors = ["C0", "C1", "C2", "C3"]
for label, c in zip(labels, colors):
    ax0.plot(z, d[f"n_{label}"], "--", lw=1.2, alpha=0.85, color=c, label=label)
ax0.set_ylabel("n(z) [e/atom]")
ax0.set_title(
    "PN junction Mulliken: Berkeley Ozaki + QATK Sigma vs QATK at converged phi\n"
    "(no double-shift; H_device_kstack already has phi baked in)"
)
ax0.axhline(4.0, ls=":", color="gray", lw=0.7)
ax0.legend(loc="best", fontsize=9)
ax0.grid(alpha=0.3)

# error
for label, c in zip(labels, colors):
    ax1.plot(z, (d[f"n_{label}"] - n_qatk) * 1000,
             "-", lw=1.2, color=c, label=label)
ax1.axhline(0, color="k", lw=0.6)
ax1.set_xlabel("z (Angstrom)")
ax1.set_ylabel("error (me/atom)")
ax1.set_ylim(-10, 10)
ax1.grid(alpha=0.3)
ax1.legend(loc="best", fontsize=9)

# annotate phi on top
ax0r = ax0.twinx()
ax0r.plot(z, phi, color="lightgray", lw=1.0, zorder=0, alpha=0.6)
ax0r.set_ylabel("phi (V) - QATK", color="gray", fontsize=8)
ax0r.tick_params(axis="y", colors="gray")

plt.tight_layout()
out = ROOT / "device_sims/diagnostics/plot_qatk_ozaki.png"
plt.savefig(out, dpi=140)
print(f"saved {out}")

# Also plot full-range error (to see boundary spike)
fig2, ax = plt.subplots(figsize=(11, 4))
for label, c in zip(labels, colors):
    ax.plot(z, (d[f"n_{label}"] - n_qatk) * 1000,
            "-", lw=1.2, color=c, label=label)
ax.axhline(0, color="k", lw=0.6)
ax.set_xlabel("z (Angstrom)")
ax.set_ylabel("n_us - n_qatk  (me/atom)")
ax.set_title("Full-range error: boundary spike on R is localized to atoms 100-103")
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
out2 = ROOT / "device_sims/diagnostics/plot_qatk_ozaki_err.png"
plt.savefig(out2, dpi=140)
print(f"saved {out2}")
