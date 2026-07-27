"""With QATK's source model now known EXACTLY, where does the residual v error live?

Established: QATK's semi-empirical density is sum_a q_a * Gauss(r-R_a, sigma_a) with
sigma_a = sqrt(2/pi)/U_a (corr 0.9983 vs the DM-free atomic superposition, radial cut
exact to 0.1%).  So there is no bond charge, and the source is fully specified by the
per-atom charges.

Yet feeding QATK's OWN Mulliken through our Poisson leaves 1.35 mV (doping response) and
12.3 meV (neutral baseline).  If the source model is exact, that residual must be in one
of three places -- separated here by walking the chain one link at a time:

  L1  SOURCE:  is  sum_a dq_a Gauss  ==  edd_qatk (grid)?      [charge model + charges]
  L2  POISSON: is  Poisson[edd_qatk] ==  phi_qatk (grid)?      [our solver + BCs]
  L3  READBACK:is  reduce(phi_qatk)  ==  v_qatk (per atom)?    [the phi -> v reduction]

L3 is the interesting one: we assume v = phi at the nucleus (point sample).  QATK might
average over something.  Testing it needs no Poisson at all -- just QATK's own phi grid
against the v extracted from its own H -- so it is a clean, independent measurement.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "16")
import sys, json
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parent
_SIM = _HERE.parent
_SRC = _SIM.parents[1]
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _SIM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ch_gnr_equilibrium import load_device, DeviationPoisson, gauss_charge_widths
from bare_huckel import (load_huckel_params, ip_per_orbital, wolfsberg_K,
                         build_bare_H)

QE = 1.602176634e-19
EPS0 = 8.8541878128e-12
D0 = _SRC / "data" / "TB_ch_gnr_pn_0"
D = _SRC / "data" / "TB_ch_gnr_pn_0.004"

for TAG, DD in (("NEUTRAL", D0), ("DOPED", D)):
    dev = load_device(DD)
    S = np.real(dev["S"]); opa = dev["opa"]; off = dev["off"]; Z = dev["Z"]
    coords = dev["coords"]; dsp = dev["dsp"]
    b = dev["block"]; nb = dev["H"].shape[0] // b
    lay = np.array([off[a] // b for a in range(len(opa))])
    interior = (lay >= 2) & (lay < nb - 2)
    na = len(opa)
    va = lambda v: np.array([v[off[a]:off[a + 1]].mean() for a in range(na)])
    dvol = float(np.prod(dsp))

    edd = np.load(DD / "edd_qatk_grid_invA3.npy")
    phg = np.load(DD / "phi_qatk_grid_V.npy")
    n_q = np.load(DD / "mulliken_qatk_per_atom.npy").astype(float)
    valence = np.where(Z == 6, 4.0, 1.0)
    dq = n_q - valence

    # v from QATK's own H (ground truth for the reduction)
    par = load_huckel_params(DD)
    H0 = build_bare_H(S, ip_per_orbital(Z, opa, par), wolfsberg_K(par)).real
    Hq = np.load(DD / "H_device.npy").real
    v_q = va(np.diag(Hq - H0) / np.maximum(np.diag(S), 1e-12))

    sig = gauss_charge_widths(dev)
    pois = DeviationPoisson(dev["phi_grid"], dsp, coords, lam_TF=0.0,
                            widths=sig, smear="gauss", readback="point")
    print("=" * 92)
    print(f"### {TAG}   sum dq = {dq.sum():+.5f} e   v_q rms "
          f"{np.sqrt((v_q**2).mean())*1e3:.3f} meV")

    # ---- L1: source model vs QATK's edd grid ----
    rho = pois.smear(dq)
    c1 = np.corrcoef(rho.ravel(), edd.ravel())[0, 1]
    print(f"L1 SOURCE   sum_a dq_a Gauss  vs  edd_qatk:  corr {c1:.6f}   "
          f"int ours {rho.sum()*dvol:+.5f} e  QATK {edd.sum()*dvol:+.5f} e   "
          f"rms {np.sqrt(((rho-edd)**2).mean()):.3e}  max|edd| {np.abs(edd).max():.3e}")

    # ---- L2: our Poisson of QATK's OWN edd vs QATK's phi grid ----
    def solve(src):
        rhs = ((-QE) * src * 1e30 / EPS0)[:, :, 1:-1].copy()
        out = np.zeros(phg.shape)
        out[:, :, 1:-1] = pois._solve(rhs.reshape(-1)).reshape(pois.nx, pois.ny, pois.Kz)
        return out

    ph_from_edd = solve(edd)
    # QATK's phi grid carries its own BC/offset; compare shape after removing the mean
    a_, b_ = ph_from_edd.ravel(), phg.ravel()
    c2 = np.corrcoef(a_, b_)[0, 1]
    sl = float(np.dot(a_ - a_.mean(), b_ - b_.mean()) / np.dot(a_ - a_.mean(), a_ - a_.mean()))
    print(f"L2 POISSON  Poisson[edd_qatk]  vs  phi_qatk grid: corr {c2:.6f}   "
          f"slope(QATK/ours) {sl:.4f}   rms(demeaned) "
          f"{np.sqrt((((a_-a_.mean())-(b_-b_.mean()))**2).mean())*1e3:.2f} mV")

    # ---- L3: the reduction, using QATK's OWN phi grid (no Poisson involved) ----
    print("L3 READBACK reduce(phi_qatk_grid) vs v_q  (v = -phi):")
    for lbl, red in (("point sample at nucleus", pois.sample),
                     ("Gaussian shell average", pois.shell_average)):
        v_r = -red(phg)
        for tag2, vv in ((lbl, v_r), (lbl + " +offset", v_r - v_r.mean() + v_q.mean())):
            d = (vv - v_q) * 1e3
            print(f"    {tag2:<34} rms {np.sqrt((d[interior]**2).mean()):8.3f} meV"
                  f"   corr {np.corrcoef(vv, v_q)[0,1]:.5f}"
                  f"   slope {np.polyfit(vv, v_q, 1)[0]:.4f}")
    print()
