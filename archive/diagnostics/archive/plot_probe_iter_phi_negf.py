"""Plot the closed-loop probe result alongside the iter_15 snapshot."""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
npz = np.load(ROOT / "device_sims/plots/iters/probe_iter_phi_negf.npz")

z = npz["z_atom"]
it = int(npz["iter"])
phi = npz["phi_atom_V"]
n_saved = npz["n_atom_saved"]
n_pin = npz["n_atom_renegf_pinned"]
n_raw = npz["n_atom_renegf_unpinned"]

fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                       gridspec_kw=dict(height_ratios=[1, 1.4]))
ax[0].plot(z, phi, "g-", lw=1.6, label=r"$\phi(z)$ saved (iter %d)" % it)
ax[0].axhline(0.0, color="k", lw=0.5)
ax[0].set_ylabel(r"$\phi$ (V)")
ax[0].grid(alpha=0.3)
ax[0].legend(loc="lower right")

ax[1].plot(z, n_saved - 2.0, "C0-", lw=2.0,
           label="saved $n_\\mathrm{atom}-2$ (iter %d)" % it)
ax[1].plot(z, n_pin - 2.0, "C1--", lw=1.4,
           label="re-NEGF pinned (closed-loop)")
ax[1].plot(z, n_raw - 2.0, "C3:", lw=1.6,
           label="re-NEGF raw (no extension pin)")
ax[1].axhline(-2.0e-4, color="0.4", lw=0.5,
              label="lead-bulk-SCF target (p-side, $-2\\!\\times\\!10^{-4}$)")
ax[1].axhline(+2.0e-4, color="0.4", lw=0.5)
ax[1].axhline(0.0, color="k", lw=0.4)
ax[1].set_xlabel("z (A)")
ax[1].set_ylabel(r"$n_\mathrm{atom}-2$ (e/spin/atom)")
ax[1].grid(alpha=0.3)
ax[1].legend(loc="best")

plt.suptitle("Probe: feed iter_15 phi(z) back into NEGF; check round-trip")
plt.tight_layout()
out = ROOT / "device_sims/plots/iters/probe_iter_phi_negf.png"
plt.savefig(out, dpi=140)
print(f"saved {out.relative_to(ROOT)}")
