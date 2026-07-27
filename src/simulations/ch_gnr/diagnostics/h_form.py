"""Is QATK's bias H reachable from the equilibrium H by a potential shift, and in
what FORM?  Hoffmann Extended Huckel is SCC-DFTB-like:  H_ij = H0_ij + 0.5 S_ij (v_i+v_j)
so a potential change enters EVERY matrix element weighted by S, not just the diagonal.
Our SCF perturbs the diagonal only -- with max|S-I|=0.49 that is a real error.

Test:  H_qatk_bias  ?=  H_device_eq + 0.5 * S * (dv_i + dv_j),  dv = s*(phi_bias-phi_eq)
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
H_eq = np.asarray(dev["H"])
S = np.asarray(dev["S"])
opa = dev["opa"]
phi_eq = dev["phi_qatk_at"]

print(f"H_eq {H_eq.shape}  S {S.shape}  max|S-I|={np.abs(S-np.eye(len(S))).max():.4f}")
print(f"orbs/atom: C={opa[dev['Z']==6][0]} H={opa[dev['Z']==1][0]}  n_atom={len(opa)}")
print()

for Vq, tag in ((0.45, "p0p4500"), (-0.45, "m0p4500")):
    Hb = np.load(DATA / f"H_qatk_Vbias_{tag}.npy")
    Sb = np.load(DATA / f"S_qatk_Vbias_{tag}.npy")
    phi_b = np.load(DATA / f"phi_qatk_atom_Vbias_{tag}.npy")
    dphi_at = phi_b - phi_eq                       # per-atom potential change
    dH = Hb - H_eq
    print(f"--- V={Vq:+.3f} ({tag}) ---")
    print(f"  max|S_bias - S_eq| = {np.abs(Sb-S).max():.3e}   (S must be bias-independent)")
    print(f"  |dH|_fro = {np.linalg.norm(dH):.6f}   max|dH| = {np.abs(dH).max():.6f} eV")
    print(f"  dphi(z): min={dphi_at.min():+.4f} max={dphi_at.max():+.4f} "
          f"end-start={dphi_at[-1]-dphi_at[0]:+.4f} V")

    dv_orb_base = np.repeat(dphi_at, opa)          # per-orbital potential change

    # candidate A: diagonal only (what our SCF does now)
    for s in (+1.0, -1.0):
        dv = s * dv_orb_base
        A = np.zeros_like(dH); A[np.diag_indices_from(A)] = dv
        r = np.linalg.norm(dH - A) / np.linalg.norm(dH)
        print(f"    diagonal-only   dv={s:+.0f}*dphi : rel resid = {r:.6e}")

    # candidate B: SCC-DFTB / Huckel form  0.5 * S * (v_i + v_j)
    for s in (+1.0, -1.0):
        dv = s * dv_orb_base
        B = 0.5 * S * (dv[:, None] + dv[None, :])
        r = np.linalg.norm(dH - B) / np.linalg.norm(dH)
        print(f"    0.5*S*(vi+vj)   dv={s:+.0f}*dphi : rel resid = {r:.6e}  "
              f"max|resid|={np.abs(dH-B).max():.3e} eV")

    # least-squares scale on the DFTB form, to see if only a prefactor is off
    B1 = 0.5 * S * (dv_orb_base[:, None] + dv_orb_base[None, :])
    a = float(np.vdot(B1.ravel(), dH.ravel()).real / np.vdot(B1.ravel(), B1.ravel()).real)
    r = np.linalg.norm(dH - a * B1) / np.linalg.norm(dH)
    print(f"    best-fit scale on 0.5*S*(vi+vj): a={a:+.6f}  rel resid = {r:.6e}")
    print()
