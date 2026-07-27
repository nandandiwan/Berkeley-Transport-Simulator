"""BOND-CENTERED Poisson source: stop splitting the overlap population onto nuclei.

The problem is NOT Poisson (that is exact given rho).  It is that we never have rho:
the NEGF gives a density MATRIX, we reduce it to one Mulliken number per atom, and then
we invent a rho by putting a sphere on each atom.  Mulliken builds that per-atom number
by taking the OVERLAP POPULATION (charge in the region shared by two atoms) and
splitting it 50/50 onto the two nuclei.  That conserves charge but moves off-center
charge onto the nuclei -- monopole right, DIPOLE wrong.  Over a 1.1 A C-H bond that is
exactly the scale the on-site potential is most sensitive to, and it is the 12.3 meV /
corr 0.87 residual left on the neutral baseline by the best spherical kernel.

Fix: decompose Tr(PS) properly and put each piece where it lives.

    q_net[a]   = Tr(P_aa S_aa)                     on-atom population   -> sphere on a
    q_ov[a,b]  = 2 Re Tr(P_ab S_ba)                overlap population   -> blob at the BOND
    Mulliken   = q_net[a] + 0.5 * sum_b q_ov[a,b]  (what we were using: the 50/50 split)

    rho(r) = sum_a (q_net[a] - valence[a]) g_a(r) + sum_{a<b} q_ov[a,b] g_ab(r)

Total charge is identical to the Mulliken source by construction, so this changes ONLY
the spatial distribution -- a clean test of the dipole hypothesis.

Everything here is raw: P from our own NEGF, S and the widths from huckel_params.json.
Scored against v_neutral (rms 66.3 meV); the number to beat is 12.3 meV (gaussU).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_SIM = _HERE.parent
_SRC = _SIM.parents[1]
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _SIM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ch_gnr_equilibrium import (load_device, ArcDensity, DeviationPoisson,
                                gauss_charge_widths)
from bare_huckel import (load_huckel_params, ip_per_orbital, wolfsberg_K,
                         build_bare_H)

WORKERS = 16
QE = 1.602176634e-19
EPS0 = 8.8541878128e-12
BOND_CUT = 2.2          # A: covers C-C 1.42 and C-H 1.10
D0 = _SRC / "data" / "TB_ch_gnr_pn_0"

dev = load_device(D0)
S = np.real(dev["S"]); opa = dev["opa"]; off = dev["off"]; Z = dev["Z"]
coords = dev["coords"]; dsp = dev["dsp"]
b = dev["block"]; nb = dev["H"].shape[0] // b
lay = np.array([off[a] // b for a in range(len(opa))])
interior = (lay >= 2) & (lay < nb - 2)
na = len(opa)
va = lambda v: np.array([v[off[a]:off[a + 1]].mean() for a in range(na)])

# ---- ground truth v_neutral ----
par = load_huckel_params(D0)
H0 = build_bare_H(S, ip_per_orbital(Z, opa, par), wolfsberg_K(par)).real
Hn = np.load(D0 / "H_device.npy").real
v_q = va(np.diag(Hn - H0) / np.maximum(np.diag(S), 1e-12))
print(f"target v_neutral rms {np.sqrt((v_q**2).mean())*1e3:.3f} meV   "
      f"(gaussU Mulliken-source result to beat: 12.3 meV)")

# ---- density matrix at QATK's neutral H (isolates the SOURCE MODEL) ----
dens = ArcDensity(dev, sigma="sancho_rubio")
P = np.real(dens.density_matrix(np.zeros(na), workers=WORKERS))
PS = P @ S
print(f"Tr(PS) = {np.trace(PS):.4f} e")

# ---- proper decomposition: on-atom vs overlap population ----
# EXACT decomposition, no distance cutoff.  Tr(PS) = sum_ij (P * S^T)_ij, so block
# sums of M = P*S^T give the on-atom and overlap populations with NO truncation:
#   q_net[a]  = sum of M over block (a,a)
#   q_ov[a,c] = 2 * sum of M over block (a,c),  a<c
# A distance cutoff is NOT allowed here: distant pairs carry NEGATIVE overlap
# population (a 2.2 A cutoff kept +434 e of the true +364 e cross-atom total, i.e. it
# broke charge conservation by +70 e and produced hundreds of volts of nonsense).
M = P * S.T
blk = np.add.reduceat(np.add.reduceat(M, off[:-1], axis=0), off[:-1], axis=1)
q_net = np.diag(blk).copy()
iu = np.triu_indices(na, k=1)
q_ov_full = (blk + blk.T)[iu]            # 2 * Re sum, since P,S real symmetric-paired
keep = np.abs(q_ov_full) > 1e-9
pairs = list(zip(iu[0][keep], iu[1][keep]))
q_ov = q_ov_full[keep]
dist = np.array([np.linalg.norm(coords[a] - coords[c]) for a, c in pairs])
print(f"pairs kept {len(pairs)} (all |q_ov|>1e-9, max sep {dist.max():.2f} A)")
print(f"  sum q_net = {q_net.sum():.4f} e   sum q_ov = {q_ov.sum():+.4f} e"
      f"   total = {q_net.sum()+q_ov.sum():.4f} e   vs Tr(PS) = {np.trace(PS):.4f} e")
print(f"  charge-conservation error = {q_net.sum()+q_ov.sum()-np.trace(PS):+.2e} e")

# Mulliken reconstruction check (the 50/50 split)
n_mull = q_net.copy()
for (a, c), q in zip(pairs, q_ov):
    n_mull[a] += 0.5 * q; n_mull[c] += 0.5 * q
print(f"Mulliken from decomposition: sum {n_mull.sum():.4f} e "
      f"(should equal Tr(PS) up to bonds beyond the cutoff)")

valence = np.where(Z == 6, 4.0, 1.0)
sig_at = gauss_charge_widths(dev)

pois = DeviationPoisson(dev["phi_grid"], dsp, coords, lam_TF=0.0,
                        widths=sig_at, smear="gauss", readback="point")
grid = dev["phi_grid"].shape
gx, gy, gz = pois.grids


def gauss_stamp(center, sigma):
    cut = 4.5 * sigma
    ix = np.where(np.abs(gx - center[0]) < cut)[0]
    iy = np.where(np.abs(gy - center[1]) < cut)[0]
    iz = np.where(np.abs(gz - center[2]) < cut)[0]
    X, Y, Zc = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
    g = np.exp(-0.5 * ((X - center[0]) ** 2 + (Y - center[1]) ** 2
                       + (Zc - center[2]) ** 2) / sigma ** 2)
    g /= g.sum() * pois.dvol
    return ix, iy, iz, g


def solve(rho):
    rhs = ((-QE) * rho * 1e30 / EPS0)[:, :, 1:-1].copy()
    phi = np.zeros(grid)
    phi[:, :, 1:-1] = pois._solve(rhs.reshape(-1)).reshape(pois.nx, pois.ny, pois.Kz)
    return phi


def report(lbl, phi):
    v = -pois.sample(phi)
    d = (v - v_q) * 1e3
    dd = d - d.mean()
    print(f"  {lbl:<44}raw {np.sqrt((d[interior]**2).mean()):7.2f}"
          f"  demeaned {np.sqrt((dd[interior]**2).mean()):7.2f}"
          f"  corr {np.corrcoef(v, v_q)[0,1]:.4f}")


print(f"\n{'source model':<46}{'raw rms':>11}{'demeaned':>11}{'corr':>13}")
# (1) baseline: Mulliken monopoles only (what the loop does today)
rho = pois.smear(n_mull - valence)
report("Mulliken 50/50 split (current)", solve(rho))

# (2) FULL bond-centering: every overlap population moved to its pair midpoint.
for fb in (0.7, 1.0, 1.25):
    rho = pois.smear(q_net - valence)
    for (a, c), q in zip(pairs, q_ov):
        sb = fb * 0.5 * (sig_at[a] + sig_at[c])
        ix, iy, iz, g = gauss_stamp(0.5 * (coords[a] + coords[c]), sb)
        rho[np.ix_(ix, iy, iz)] += q * g
    report(f"ALL bonds centered, sigma_bond={fb:.2f}x mean", solve(rho))

# (3) POLAR bonds only.  For a homopolar C-C bond the 50/50 split is already exact by
# symmetry (zero dipole either way); only HETERONUCLEAR pairs leave a net dipole.  So
# correct just those and leave the rest as Mulliken -- a much smaller perturbation than
# relocating all ~364 e of cross-atom charge.
polar = np.array([Z[a] != Z[c] for a, c in pairs])
print(f"\n  polar (C-H) pairs: {int(polar.sum())} of {len(pairs)}, "
      f"carrying {q_ov[polar].sum():+.4f} e")
for fb in (0.7, 1.0, 1.25):
    rho = pois.smear(n_mull - valence)
    for (a, c), q, isp in zip(pairs, q_ov, polar):
        if not isp:
            continue
        # undo the 50/50 split for this pair, put the charge at the bond instead
        for at, sgn in ((a, -0.5), (c, -0.5)):
            ix, iy, iz, g = gauss_stamp(coords[at], sig_at[at])
            rho[np.ix_(ix, iy, iz)] += sgn * q * g
        sb = fb * 0.5 * (sig_at[a] + sig_at[c])
        ix, iy, iz, g = gauss_stamp(0.5 * (coords[a] + coords[c]), sb)
        rho[np.ix_(ix, iy, iz)] += q * g
    report(f"POLAR bonds centered only, sigma_bond={fb:.2f}x mean", solve(rho))
print("\nIf bond-centering beats 12.3 meV, the residual really was the bond dipole.")
