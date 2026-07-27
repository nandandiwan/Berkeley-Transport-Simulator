"""Extract QATK's TRUE potential variable v from its bias H, and see how it
relates to the exported phi.

If  dH = 0.5 * S * (dv_i + dv_j)  exactly, then the diagonal gives
    dH_ii = 0.5 * S_ii * 2 dv_i = S_ii dv_i   =>   dv_i = dH_ii / S_ii
so v is recoverable in closed form.  Then check:
  (a) does that dv reproduce the FULL dH (all off-diagonals)?
  (b) is dv constant within an atom (i.e. genuinely per-atom)?
  (c) how does dv compare to -dphi (what our Poisson currently produces)?
"""
import sys
from pathlib import Path
import numpy as np

_SRC = Path("/home/nandan_diwan/Desktop/NEGF_project/Berkeley-Transport-Simulator/src")
_HERE = _SRC / "simulations" / "ch_gnr"
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from ch_gnr_equilibrium import load_device

DATA = _SRC / "data" / "TB_ch_gnr_pn_0.004"
dev = load_device(DATA)
H_eq = np.real(np.asarray(dev["H"])); S = np.real(np.asarray(dev["S"]))
opa, off, Z = dev["opa"], dev["off"], dev["Z"]
phi_eq = dev["phi_qatk_at"]; z = dev["coords"][:, 2]
nat = len(opa)

print(f"diag(S): min={np.diag(S).min():.6f} max={np.diag(S).max():.6f}")
print()

for Vq, tag in ((0.45, "p0p4500"), (-0.45, "m0p4500")):
    Hb = np.real(np.load(DATA / f"H_qatk_Vbias_{tag}.npy"))
    phi_b = np.load(DATA / f"phi_qatk_atom_Vbias_{tag}.npy")
    dH = Hb - H_eq
    dphi_at = phi_b - phi_eq

    # (a) closed-form v from the diagonal
    dv = np.diag(dH) / np.diag(S)                       # per ORBITAL
    rec = 0.5 * S * (dv[:, None] + dv[None, :])
    rel = np.linalg.norm(dH - rec) / np.linalg.norm(dH)
    print(f"--- V={Vq:+.3f} ({tag}) ---")
    print(f"  dv from diag: reproduce full dH -> rel resid = {rel:.6e}  "
          f"max|resid| = {np.abs(dH-rec).max():.3e} eV")

    # (b) is dv constant within each atom?
    spread = np.array([dv[off[a]:off[a+1]].max() - dv[off[a]:off[a+1]].min()
                       for a in range(nat)])
    dv_at = np.array([dv[off[a]:off[a+1]].mean() for a in range(nat)])
    print(f"  within-atom spread of dv: max={spread.max():.3e} eV "
          f"(mean={spread.mean():.3e})  -> {'per-atom' if spread.max()<1e-6 else 'ORBITAL-DEPENDENT'}")

    # per-atom version reproducing dH
    dv_at_orb = np.repeat(dv_at, opa)
    rec2 = 0.5 * S * (dv_at_orb[:, None] + dv_at_orb[None, :])
    print(f"  per-atom dv: rel resid = "
          f"{np.linalg.norm(dH-rec2)/np.linalg.norm(dH):.6e}")

    # (c) dv vs -dphi
    r = np.corrcoef(dv_at, -dphi_at)[0, 1]
    a = float(np.dot(dv_at, -dphi_at) / np.dot(dphi_at, dphi_at))
    print(f"  dv_atom vs -dphi: corr={r:.6f}  best scale={a:+.6f}  "
          f"rms(dv+dphi)={np.sqrt(((dv_at+dphi_at)**2).mean())*1e3:.2f} mV  "
          f"max={np.abs(dv_at+dphi_at).max()*1e3:.2f} mV")
    # split by species
    for sym, m in (("C", Z == 6), ("H", Z == 1)):
        d = (dv_at + dphi_at)[m]
        print(f"      {sym}: mean(dv+dphi)={d.mean()*1e3:+.2f} mV  "
              f"rms={np.sqrt((d**2).mean())*1e3:.2f} mV")
    print()

    np.save(Path(__file__).with_name(f"dv_atom_{tag}.npy"), dv_at)
