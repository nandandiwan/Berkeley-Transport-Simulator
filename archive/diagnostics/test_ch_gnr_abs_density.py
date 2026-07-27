"""Unit test for the from-scratch (absolute) CH-GNR density machinery.

Feeds the EXACT onsite potential phi_exact = v_neutral - v_doped into
ArcDensity.n_atom_abs, with:
  - device H built by full SCC-DFTB perturbation of the NEUTRAL bare H, and
  - leads built from a RIGID-shifted neutral H (0 left block, Vbi right block)
    via Berkeley's own Sancho-Rubio surface GF.
It must reproduce QATK's DOPED Mulliken to the ~0.1-0.35 me arc/surface-GF floor
(memory ch-gnr-terminal-error-is-surface-gf-floor).  This isolates the density
machinery from the Poisson/Vbi prediction: if this fails, the loop can't work; if
it passes, any residual in the full loop is electrostatics, not density.
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from pathlib import Path
import numpy as np

_SRC = Path(__file__).resolve().parents[2]
for p in ("", "negf", "poisson"):
    sys.path.insert(0, str(_SRC / p))
from simulations.ch_gnr.ch_gnr_equilibrium import (
    load_device, ArcDensity, dftb_perturb)

D0 = _SRC / "data" / "TB_ch_gnr_pn_0"
Dd = _SRC / "data" / "TB_ch_gnr_pn_0.004"

dev = load_device(str(Dd))                       # doped: Ef, n_ref, coords, dir
S = dev["S"]; opa = dev["opa"]; off = dev["off"]; b = dev["block"]
N = dev["H"].shape[0]; nb = N // b
H_neutral = np.load(D0 / "H_device.npy").astype(np.complex128)
Vbi = float(dev["phi_grid"][:, :, -1].mean() - dev["phi_grid"][:, :, 0].mean())

# per-atom layer index (by orbital offset)
lay = np.array([off[a] // b for a in range(len(opa))])

# exact onsite potential phi_exact = v_neutral - v_doped
import json
J = json.load(open(D0 / "huckel_params.json"))
def ipl(el):
    o = []
    for x in J["elements"][el]["orbitals"]:
        o += [x["ionization_potential_eV"]] * (2 * x["l"] + 1)
    return o
Z = dev["Z"]; IPC = ipl("C"); IPH = ipl("H")
ip = np.concatenate([(IPC if Z[a] == 6 else IPH) for a in range(len(opa))])
v0 = np.diag(H_neutral.real) - ip
vd = np.diag(np.load(Dd / "H_device.npy").real) - ip
va = lambda v: np.array([v[off[a]:off[a + 1]].mean() for a in range(len(opa))])
phi_exact = va(v0) - va(vd)

# lead-reference potential: rigid 0 on the left principal layer(s), Vbi on the
# right; interior linear (irrelevant to lead/closure construction)
phi_lead = np.where(lay <= 1, 0.0, np.where(lay >= 8, Vbi, Vbi * (lay - 1) / 7.0))
dev["H"] = dftb_perturb(H_neutral, phi_lead, S, opa)   # leads see this

dens = ArcDensity(dev, sigma="sancho_rubio")
dens.H_baseline = H_neutral

# clamp phi_exact so boundary blocks match the lead reference exactly
phi_test = phi_exact.copy()
phi_test[lay == 0] = 0.0
phi_test[lay == nb - 1] = Vbi

n = dens.n_atom_abs(phi_test)
n_ref = dev["n_ref"]
dn = (n - n_ref) * 1e3                              # me
interior = (lay >= 1) & (lay <= nb - 2)

print("Vbi = %.4f V,  n_tot = %.4f (ref %.4f)" % (Vbi, n.sum(), n_ref.sum()))
print("ALL atoms:      rms=%.4f me  max=%.4f me" % (
    np.sqrt((dn**2).mean()), np.abs(dn).max()))
print("interior (L1-8): rms=%.4f me  max=%.4f me" % (
    np.sqrt((dn[interior]**2).mean()), np.abs(dn[interior]).max()))
for L in range(nb):
    m = dn[lay == L]
    print("  L%d: mean=%+.3f rms=%.3f max=%.3f me" % (
        L, m.mean(), np.sqrt((m**2).mean()), np.abs(m).max()))
