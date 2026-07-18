"""D1 — doped PN-junction equilibrium n(z) vs QATK, charge-contribution decomposition.

Step D1.1: compute Berkeley's electronic equilibrium ARC density on the converged
doped V=0 device H and classify the residual vs QATK Mulliken into the three
QATK charge contributions:
  (a) terminal-only (edge-lead Vbi-ramp artifact)  -> C1 clean-lead + extension graft
  (b) +/-NdNa antisymmetric at the flat contacts    -> rigid ionized dopant
  (c) junction-region                               -> arc contour/Sigma convention

Arc = Ozaki equilibrium contour (mu=Ef) + Berkeley Sancho-Rubio Sigma from the
device edges (correct orientation). Diagonal Mulliken, spin x2. NO Poisson.

Run (kwant env):
    ~/miniforge3/envs/kwant/bin/python tests/diagnostics/probe_doped_nz.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_THREADS = os.environ.get("THREADS", "8")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)

import numpy as np

_SRC = Path(__file__).resolve().parents[2]
for p in (_SRC, _SRC / "negf"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from energy_integration import OzakiContour                          # noqa: E402
from lead_self_energy import (SanchoRubioLead,                       # noqa: E402
                              sancho_rubio_leads_from_device_blocks)
from negf_si import upper_arc_equilibrium_population_recursive       # noqa: E402
from negf_functions import KT                                        # noqa: E402

CLEAN_LEADS = "--clean" in sys.argv
QATK_SIGMA = "--qatk-sigma" in sys.argv   # use QATK's own contour Sigma for the arc


class _LP:
    __slots__ = ("left", "right")


def _clean_doped_leads(Hk, Sk, norb):
    """Uniform doped-bulk lead per side: take a deep-interior PL block (p-bulk
    at PL index 2 for the left lead, n-bulk at the 3rd-from-last PL for the
    right), rigidly shifted so its onsite matches the terminal PL. Avoids the
    Sancho-Rubio surface artifact of the field-adjacent edge PL."""
    npl = norb // PL
    # deep-bulk source PLs (away from junction & contacts): 2nd PL (p), 3rd-last (n)
    Lsrc, Rsrc = 2, npl - 3
    def block(pl):
        a = pl * PL
        return (Hk[a:a + PL, a:a + PL], Hk[a + PL:a + 2 * PL, a:a + PL],
                Hk[a:a + PL, a + PL:a + 2 * PL],
                Sk[a:a + PL, a:a + PL], Sk[a + PL:a + 2 * PL, a:a + PL],
                Sk[a:a + PL, a + PL:a + 2 * PL])
    H00L, H01L, H10L, S00L, S01L, S10L = block(Lsrc)
    H00R, H01R, H10R, S00R, S01R, S10R = block(Rsrc)
    # shift each source block's onsite to the terminal PL onsite (per side)
    dL = np.real(np.diag(Hk[:PL, :PL])).mean() - np.real(np.diag(H00L)).mean()
    dR = np.real(np.diag(Hk[-PL:, -PL:])).mean() - np.real(np.diag(H00R)).mean()
    I = np.eye(PL)
    lp = _LP()
    lp.left = SanchoRubioLead(H00=H00L + dL * I, H01=H01L, H10=H10L,
                              S00=S00L, S01=S01L, S10=S10L, eta=1e-6)
    lp.right = SanchoRubioLead(H00=H00R + dR * I, H01=H01R, H10=H10R,
                               S00=S00R, S01=S01R, S10=S10R, eta=1e-6)
    return lp

DATA = _SRC / "data" / "TB_pn_junction_2e19_Vbias_p0p0000V"
PL = 80
ORB = 10
N_POLES = 64


def berkeley_arc_nz(d: Path):
    H = np.load(d / "H_bare_kstack.npy").astype(np.complex128)     # == H_DM here
    S = np.load(d / "S_bare_kstack.npy").astype(np.complex128) \
        if (d / "S_bare_kstack.npy").exists() \
        else np.load(d / "S_device_kstack.npy").astype(np.complex128)
    kw = np.load(d / "kweights_xy.npy").astype(float); kw /= kw.sum()
    Ef = float(json.loads((d / "metadata.json").read_text())["fermi_level_eV"])
    nk, norb, _ = H.shape
    oc = OzakiContour(mu=Ef, kT=KT, n_poles=N_POLES)
    cE, cw = oc.points_and_weights()
    base = float(oc.baseline_per_orbital)
    src = ("QATK own contour Sigma (qatk_sigma_L/R)" if QATK_SIGMA
           else "CLEAN doped-bulk (shifted)" if CLEAN_LEADS else "device-edge Sancho-Rubio")
    print(f"  arc Sigma source: {src}")
    if QATK_SIGMA:
        # QATK's own contour Sigma on QATK's Ozaki-M64 contour -- most faithful.
        qL = np.load(d / "qatk_sigma_L.npy").astype(np.complex128)   # (nk,64,80,80)
        qR = np.load(d / "qatk_sigma_R.npy").astype(np.complex128)
        cE_q = np.load(d / "ozaki_contour_E_M64.npy")
        assert np.abs(np.sort_complex(cE) - np.sort_complex(cE_q)).max() < 1e-6
    n_orb = np.zeros(norb)
    for ik in range(nk):
        if QATK_SIGMA:
            SL, SR = qL[ik], qR[ik]
        else:
            leads = (_clean_doped_leads(H[ik], S[ik], norb) if CLEAN_LEADS
                     else sancho_rubio_leads_from_device_blocks(cE, H[ik], S[ik], PL))
            SL = np.stack([leads.left.self_energy(z, side="right") for z in cE])
            SR = np.stack([leads.right.self_energy(z, side="right") for z in cE])
        nk_orb = upper_arc_equilibrium_population_recursive(
            H[ik], S[ik],
            sigma_fn=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("cache")),
            contour_E=cE, contour_weights=cw, eta=0.0, population_model="mulliken",
            SL_arc_cache=SL, SR_arc_cache=SR, hermitise=True,
            baseline_per_orbital=base)
        n_orb += kw[ik] * nk_orb
        print(f"  k {ik+1}/{nk}")
    return 2.0 * n_orb.reshape(norb // ORB, ORB).sum(axis=1), Ef


def main():
    d = DATA
    meta = json.loads((d / "metadata.json").read_text())
    z = np.load(d / "central_coords_angstrom.npy")[:, 2]
    o = np.argsort(z); z = z[o]
    mq = np.load(d / "mulliken_qatk_per_atom.npy")[o]
    zj = float(meta["junction_z_angstrom"])
    comp = meta["doping_compensation_per_atom"]
    NdNa = np.where(z < zj, comp["p_type"], comp["n_type"])   # signed per atom

    n_arc, Ef = berkeley_arc_nz(d)
    n_arc = n_arc[o]
    err = (n_arc - mq) * 1e3          # Berkeley arc - QATK, me/atom
    print("=" * 70)
    print(f"DOPED V=0 arc n(z) vs QATK   Ef={Ef:.4f}  junction z={zj:.1f} A  "
          f"|NdNa|={abs(comp['n_type'])*1e3:.3f} me")
    print(f"  arc total={n_arc.sum():.4f}  QATK total={mq.sum():.4f}")
    print(f"  rms(arc-QATK)={np.sqrt(np.mean(err**2)):.4f} me  "
          f"max={np.abs(err).max():.4f} me")
    print("-" * 70)
    print("  z-profile [ends + every 8th]:  arc-4 | QATK-4 | NdNa | (arc-QATK)  (me)")
    idx = list(range(0, 8)) + list(range(8, len(z) - 8, 8)) + list(range(len(z) - 8, len(z)))
    for i in sorted(set(idx)):
        print(f"    z={z[i]:7.2f}  arc-4={(n_arc[i]-4)*1e3:+7.3f}  "
              f"qatk-4={(mq[i]-4)*1e3:+7.3f}  NdNa={NdNa[i]*1e3:+6.3f}  "
              f"err={err[i]:+7.3f}")
    np.save(d / "berk_arc_nz_doped.npy", n_arc)

    # ---- D1.2: QATK-matching n(z) = electronic arc (junction) + rigid
    # ionized dopant +/-NdNa (contacts/bulk, QATK's AtomicCompensationCharge).
    from doping import device_nz_with_dopant_background
    JW = 8.0   # junction window (A); insensitive 6-10 A
    n_match = device_nz_with_dopant_background(
        n_arc, NdNa, z, zj, n_neutral=4.0, junction_window_ang=JW)
    err_m = (n_match - mq) * 1e3
    rms = lambda e: float(np.sqrt(np.mean(e ** 2)))
    print("=" * 70)
    print("D1.2  n(z) = arc (|z-zj|<%.0fA) + (4+NdNa) elsewhere  vs QATK:" % JW)
    print(f"  arc-only         : rms={rms(err):.4f} me  max={np.abs(err).max():.4f} me")
    print(f"  arc + rigid NdNa : rms={rms(err_m):.4f} me  max={np.abs(err_m).max():.4f} me")
    print("  (contributions: electronic arc -> junction depletion; rigid +/-NdNa "
          "-> contacts/bulk)")
    _make_figure(d, z, zj, JW, mq, n_arc, n_match, NdNa)


def _make_figure(d, z, zj, JW, mq, n_arc, n_match, NdNa):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    me = lambda x: (x - 4.0) * 1e3
    rms = lambda a, b: np.sqrt(np.mean(((a - b) * 1e3) ** 2))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ax[0].plot(z, me(mq), 'o-', ms=3, lw=1.3, color='k', label='QATK Mulliken')
    ax[0].plot(z, me(n_match), 's-', ms=3, lw=1.2, color='tab:red',
               label='Berkeley: arc + rigid NdNa')
    ax[0].plot(z, me(n_arc), '^--', ms=2, lw=0.8, color='tab:blue', alpha=0.6,
               label='arc only (electronic)')
    ax[0].plot(z, NdNa * 1e3, ':', lw=1.0, color='0.5', label='rigid ±NdNa')
    ax[0].axvline(zj, color='0.8', lw=0.8); ax[0].axhline(0, color='0.85', lw=0.6)
    ax[0].set_xlabel('z (Å)'); ax[0].set_ylabel('n(z) − 4  (me/atom)')
    ax[0].set_title('Doped PN junction V=0: n(z) vs QATK'); ax[0].legend(fontsize=8)
    ax[1].plot(z, (n_match - mq) * 1e3, 's-', ms=3, color='tab:red',
               label='arc+NdNa (rms %.3f me)' % rms(n_match, mq))
    ax[1].plot(z, (n_arc - mq) * 1e3, '^--', ms=2, color='tab:blue', alpha=0.5,
               label='arc only (rms %.3f me)' % rms(n_arc, mq))
    ax[1].axvline(zj, color='0.8', lw=0.8); ax[1].axhline(0, color='0.85', lw=0.6)
    ax[1].set_xlabel('z (Å)'); ax[1].set_ylabel('Berkeley − QATK  (me/atom)')
    ax[1].set_title('Error vs QATK'); ax[1].legend(fontsize=8)
    fig.suptitle('D1: doped equilibrium n(z), electronic arc + rigid ionized dopant',
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = Path(__file__).resolve().parent / "doped_eq_nz_compare.png"
    fig.savefig(out, dpi=140); print(f"figure -> {out}")


if __name__ == "__main__":
    main()
