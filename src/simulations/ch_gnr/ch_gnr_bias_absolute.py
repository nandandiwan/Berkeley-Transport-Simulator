"""FROM-SCRATCH finite-bias CH-GNR: no QATK frame.

Runs `solve_bias_absolute` (baseline = neutral BARE Huckel H, absolute Poisson with
Dirichlet 0..Vbi+V, ionized-dopant background) at one or more biases and reports
n(z) / phi(z) / T(E) / I against QATK -- using QATK ONLY as a yardstick, never as an
input to the loop.

What the loop consumes: geometry, S, the neutral bare H (reconstructible exactly from
the static Huckel parameters by bare_huckel.py), and the two SCALARS Vbi and Ef from
the isolated-electrode SCF.  QATK's converged n_ref / phi_qatk / H_device are loaded
for COMPARISON ONLY.

Interior metrics exclude `buffer_layers` principal layers per side (the
electrode/surface-GF floor) -- see memory ch-gnr-contact-layer-and-eta.

Run:
  PYTHONPATH=src ~/.conda/envs/negf_env/bin/python \
      simulations/ch_gnr/ch_gnr_bias_absolute.py [--Vs 0.225,-0.225] [--workers 32]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from negf_functions import KT
from ch_gnr_transmission import transmission_curve, landauer_current
import ch_gnr_bias as B


def _tag(v):
    return "{:+.4f}".format(v).replace(".", "p").replace("+", "p").replace("-", "m")



def _ramp_shape(_SRC, dop):
    """Normalised 0..1 ramp along z, used to carry the applied-bias increment when
    warm-starting a bias run from the V=0 from-scratch solution."""
    import numpy as _np
    dev = B.load_device(_SRC / "data" / f"TB_ch_gnr_pn_{dop}")
    z = dev["coords"][:, 2]
    return (z - z.min()) / (z.max() - z.min())


def phi_exact_at(data, data0, tag):
    """Ground-truth onsite potential from the QATK Hamiltonians (comparison only).

    phi_exact = va(diag(H_neutral) - IP) - va(diag(H(V)) - IP) is the potential that
    EXACTLY reproduces QATK's H via the SCC-DFTB form (verified 1e-14 eV at every
    bias).  It is the reference the loop's phi must match; `phi_qatk_atom*` is the
    point-sampled grid potential and sits ~49 mV away BY CONSTRUCTION, so scoring
    against it is misleading (that mistake is what disabled the orbital Hartree).
    """
    import json as _json
    J = _json.loads((data0 / "huckel_params.json").read_text())

    def _ipl(el):
        o = []
        for x in J["elements"][el]["orbitals"]:
            o += [x["ionization_potential_eV"]] * (2 * x["l"] + 1)
        return o

    # QATK only exported bias Hamiltonians at +-0.225 and +-0.45, so phi_exact does
    # not exist at every bias -- return None there rather than raising.
    hv_path = (data / "H_device.npy" if tag is None
               else data / f"H_qatk_Vbias_{tag}.npy")
    if not hv_path.exists():
        return None
    dev = B.load_device(data)
    off, opa, Z = dev["off"], dev["opa"], dev["Z"]
    IPC, IPH = _ipl("C"), _ipl("H")
    ip = np.concatenate([(IPC if Z[a] == 6 else IPH) for a in range(len(opa))])
    HV = np.load(hv_path).real
    H0 = np.load(data0 / "H_device.npy").real
    va = lambda v: np.array([v[off[a]:off[a + 1]].mean() for a in range(len(opa))])
    return va(np.diag(H0) - ip) - va(np.diag(HV) - ip)


def _warm(prev, V, phi0, ramp_sh):
    """Initial phi for bias V: continue from the nearest converged solve of the same
    sign, adding only the incremental ramp; fall back to the V=0 solution."""
    key = int(np.sign(V)) or 1
    if key in prev:
        Vp, phip = prev[key]
        return phip + (V - Vp) * ramp_sh
    return phi0 + V * ramp_sh


def run(dop="0.004", Vs=(0.225, -0.225), workers=32, iters=60, buffer_layers=2,
        lead_clamp=1, n_window=256, eta=1e-5, eta_T=1e-5, ne_T=601,
        orbital_hartree=True):
    data = _SRC / "data" / f"TB_ch_gnr_pn_{dop}"
    data0 = _SRC / "data" / f"TB_ch_gnr_pn_0"
    qiv = np.load(data / "qatk_iv.npz") if (data / "qatk_iv.npz").exists() else None
    rows = []
    # Solve V=0 FIRST from a cold ramp, then warm-start every bias from it.  The V=0
    # solution is itself from-scratch (neutral bare H + absolute Poisson), so this is
    # continuation, not a QATK crutch.  It also puts each bias run inside the trust
    # region from iteration 0.
    print(f"=== FROM-SCRATCH V=0 reference solve (cold ramp) ===", flush=True)
    r0 = B.solve_bias_absolute(_SRC / "data" / f"TB_ch_gnr_pn_{dop}",
                               _SRC / "data" / "TB_ch_gnr_pn_0", 0.0,
                               workers=workers, max_iter=iters,
                               buffer_layers=buffer_layers, lead_clamp=lead_clamp,
                               n_window=n_window, eta=eta, verbose=True,
                               orbital_hartree=orbital_hartree)
    pe0 = phi_exact_at(data, data0, None)
    d0 = (r0["phi"] - pe0)[r0["interior"]] * 1e3
    print(f"  V=0 phi vs phi_exact INTERIOR: raw rms={np.sqrt((d0**2).mean()):.2f} mV"
          f"  demeaned={np.sqrt(((d0-d0.mean())**2).mean()):.2f} mV", flush=True)
    print(f"  V=0: converged={r0['converged']} in {r0['iters']} iters "
          f"(|dphi|={r0['dmax']:.2e})", flush=True)
    phi0 = r0["phi"]
    zc0 = r0.get("lay")
    # SAVE V=0 too, so equilibrium appears in every plot alongside the biased points.
    _dev0 = B.load_device(data)
    _Eg0 = B._window_grid(r0["mu_L"], r0["mu_R"], ne_T)
    _T0 = transmission_curve(_Eg0, r0["H"].astype(np.complex128),
                             r0["S"].astype(np.complex128), r0["b"],
                             eta=eta_T, n_workers=workers)
    np.savez(_HERE / "ch_gnr_bias_ABS_result_p0p0000.npz",
             V=0.0, V_tot=r0["V_tot"], Vbi=r0["Vbi"], z=_dev0["coords"][:, 2],
             Z=_dev0["Z"], coords=_dev0["coords"], n=r0["n"], phi=r0["phi"],
             interior=r0["interior"], lay=r0["lay"], n_neutral=r0["n_neutral"],
             phi_exact=pe0, E=_Eg0, T=_T0, I=0.0, converged=r0["converged"],
             dmax=r0["dmax"])
    print(f"  V=0 saved (n interior rms vs QATK eq = "
          f"{np.sqrt((((r0['n']-_dev0['n_ref'])[r0['interior']]*1e3)**2).mean()):.3f} me)",
          flush=True)
    # BIAS CONTINUATION.  Warm-starting every bias from (V=0 solution + V*ramp) is a
    # poor guess once |V| is large -- at V=+0.675 that start diverges (|dphi| grew to
    # 1.4e-1 V by iteration 100).  Solve in order of increasing |V| instead and chain
    # each solve from the previous converged solution OF THE SAME SIGN, carrying only
    # the incremental ramp.  Standard continuation; keeps every step inside the trust
    # region.
    Vs = sorted(Vs, key=lambda v: abs(v))
    ramp_sh = _ramp_shape(_SRC, dop)
    prev = {}          # sign -> (V, phi) of the last converged solve
    for V in Vs:
        print(f"\n=== FROM-SCRATCH (no QATK frame)  V={V:+.3f}  workers={workers} ===",
              flush=True)
        # High bias needs gentler mixing: at |V| >= 0.675 the default mixp=0.3
        # oscillates (|dphi| climbed 1.1e-2 -> 6.1e-2 over ~50 iterations at +0.675)
        # even WITH continuation, because the fixed point stiffens as the current grows.
        mixp_V = 0.3 if abs(V) < 0.6 else 0.12
        r = B.solve_bias_absolute(data, data0, V, workers=workers, max_iter=iters,
                                  mixp=mixp_V,
                                  buffer_layers=buffer_layers, lead_clamp=lead_clamp,
                                  n_window=n_window, eta=eta, verbose=True,
                                  orbital_hartree=orbital_hartree,
                                  phi_init=_warm(prev, V, phi0, ramp_sh))
        dev = B.load_device(data)
        intr = r["interior"]
        tg = _tag(round(V, 4))

        # --- n(z), phi(z) vs QATK (comparison only) ---
        nqf = data / f"mulliken_qatk_Vbias_{tg}.npy"
        pqf = data / f"phi_qatk_atom_Vbias_{tg}.npy"
        msg = (f"  converged={r['converged']} in {r['iters']} iters "
               f"(|dphi|={r['dmax']:.2e})   n_tot={r['n'].sum():.4f}   "
               f"V_tot={r['V_tot']:.4f} V (Vbi {r['Vbi']:.4f} + V {V:+.3f})")
        n_rms = phi_rms = np.nan
        if nqf.exists():
            dn = (r["n"] - np.load(nqf)) * 1e3
            n_rms = float(np.sqrt((dn[intr] ** 2).mean()))
            msg += (f"\n  n(z)  INTERIOR rms={n_rms:.3f} me max={np.abs(dn[intr]).max():.3f}"
                    f"  | terminal {np.sqrt((dn[~intr] ** 2).mean()):.3f}"
                    f"  | all {np.sqrt((dn ** 2).mean()):.3f}")
        # PRIMARY phi reference: phi_exact (the SCC-DFTB onsite potential that exactly
        # reproduces QATK's H).  phi_qatk_atom is reported too, but it is offset ~49 mV
        # by construction and must not be used to judge the kernel.
        pe = phi_exact_at(data, data0, tg)
        if pe is not None:
            dpe = (r["phi"] - pe) * 1e3
            phi_rms = float(np.sqrt(((dpe[intr] - dpe[intr].mean()) ** 2).mean()))
            msg += (f"\n  phi vs phi_EXACT INTERIOR raw rms={np.sqrt((dpe[intr]**2).mean()):.2f}"
                    f" mV  demeaned={phi_rms:.2f} mV"
                    f"  max={np.abs(dpe[intr]-dpe[intr].mean()).max():.2f}")
        else:
            msg += "\n  phi vs phi_EXACT: no QATK bias H exported at this V (skipped)"
        if pqf.exists():
            dp = (r["phi"] - np.load(pqf)) * 1e3
            dp = dp - dp[intr].mean()
            msg += (f"\n  phi vs phi_qatk_grid INTERIOR rms={np.sqrt((dp[intr]**2).mean()):.2f}"
                    f" mV   (offset reference -- informational only)")
        print(msg, flush=True)

        # --- T(E) and I at the converged from-scratch H ---
        Eg = B._window_grid(r["mu_L"], r["mu_R"], ne_T)
        T = transmission_curve(Eg, r["H"].astype(np.complex128),
                               r["S"].astype(np.complex128), r["b"],
                               eta=eta_T, n_workers=workers)
        I = B.QATK_CURRENT_SIGN * landauer_current(Eg, T, r["mu_L"], r["mu_R"], KT)
        Iq = np.nan
        if qiv is not None:
            j = int(np.argmin(np.abs(qiv["V"] - V)))
            if abs(float(qiv["V"][j]) - V) < 1e-6:
                Iq = float(qiv["I"][j])
        ratio = abs(I) / abs(Iq) if np.isfinite(Iq) and Iq else np.nan
        print(f"  I = {I:+.4e} A   QATK = {Iq:+.4e} A   |ratio| = {ratio:.4f}",
              flush=True)

        np.savez(_HERE / f"ch_gnr_bias_ABS_result_{tg}.npz",
                 V=V, V_tot=r["V_tot"], Vbi=r["Vbi"], z=dev["coords"][:, 2],
                 Z=dev["Z"], coords=dev["coords"], n=r["n"], phi=r["phi"],
                 interior=intr, lay=r["lay"], n_neutral=r["n_neutral"],
                 E=Eg, T=T, I=I, converged=r["converged"], dmax=r["dmax"],
                 **({} if pe is None else {"phi_exact": pe}))
        if r["converged"]:
            prev[int(np.sign(V)) or 1] = (V, r["phi"].copy())
        rows.append((V, r["converged"], r["iters"], n_rms, phi_rms, I, Iq, ratio))

    print("\n=== FROM-SCRATCH summary (QATK used only as a yardstick) ===")
    print(f"{'V':>8} {'conv':>5} {'its':>4} {'n int (me)':>11} {'phi int (mV)':>13} "
          f"{'I (A)':>13} {'QATK (A)':>13} {'ratio':>8}")
    for V, c, it, nr, pr, I, Iq, rt in rows:
        print(f"{V:+8.3f} {str(bool(c)):>5} {it:4d} {nr:11.3f} {pr:13.2f} "
              f"{I:+13.4e} {Iq:+13.4e} {rt:8.4f}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dop", default="0.004")
    ap.add_argument("--Vs", default="0.225,-0.225")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--buffer", type=int, default=2)
    ap.add_argument("--lead-clamp", dest="lead_clamp", type=int, default=1)
    ap.add_argument("--monopole", action="store_true",
                    help="use the OLD a_orb=3.0 monopole kernel (~50 mV vs phi_exact)")
    a = ap.parse_args()
    run(dop=a.dop, Vs=[float(x) for x in a.Vs.split(",") if x.strip()],
        workers=a.workers, iters=a.iters, buffer_layers=a.buffer,
        lead_clamp=a.lead_clamp, orbital_hartree=not a.monopole)
