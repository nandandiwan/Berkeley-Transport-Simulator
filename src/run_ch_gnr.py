"""FROM-SCRATCH finite-bias CH-GNR PN junction: NEGF + 3D vacuum Poisson, no QATK
frame anywhere in the loop.

    PYTHONPATH=src ~/.conda/envs/negf_env/bin/python src/run_ch_gnr.py \
        [--Vs 0,0.225,-0.225] [--workers 32]

What the loop consumes: geometry, S, the neutral H (a bulk-level input -- see
`systems/ch_gnr.py`), huckel_params.json, and the two scalars Vbi and Ef from the
isolated-electrode SCF.  QATK's converged doped n / phi / H(V) and its I(V) are loaded
only to score the answer.

BIAS CONTINUATION is not optional.  V = 0 is solved first from a cold ramp (itself
from-scratch), then the biases are solved in order of INCREASING |V|, each warm-started
from the last converged solve OF THE SAME SIGN plus the incremental ramp.  Starting
every bias from (V=0 + V*ramp) diverges by |V| = 0.675.  Above |V| = 0.6 the fixed
point stiffens as the current grows, so mixing drops 0.3 -> 0.12.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")            # BLAS pinned: we parallelise over energy
import argparse
from pathlib import Path

import numpy as np

from core.constants import KT
from core.density import window_grid
from core.scf import solve_scf
from core.transport import landauer_current, transmission_curve
from systems.ch_gnr import CHGNR
from systems.ch_gnr_reference import (QATK_CURRENT_SIGN, CHGNRReference, bias_tag,
                                      format_score, score, summary_table)

SRC = Path(__file__).resolve().parent
RESULTS = SRC / "results"


def warm_start(prev, V, phi0, ramp_shape):
    """phi_init for bias V: continue from the nearest converged solve of the same sign,
    adding only the incremental ramp; fall back to the V=0 solution."""
    key = int(np.sign(V)) or 1
    if key in prev:
        Vp, phip = prev[key]
        return phip + (V - Vp) * ramp_shape
    return phi0 + V * ramp_shape


def run(dop="0.004", Vs=(0.0, 0.225, -0.225), workers=32, iters=60,
        buffer_layers=2, lead_clamp=1, n_window=256, eta=1e-5, eta_T=1e-5,
        ne_T=601, kernel="gaussU", lam_TF=2.0, tol=2e-4, save=True):
    system = CHGNR(SRC / "data" / f"TB_ch_gnr_pn_{dop}",
                   SRC / "data" / "TB_ch_gnr_pn_0",
                   kernel=kernel, lam_TF=lam_TF)
    ref = CHGNRReference(system)
    ramp_shape = system.ramp_shape()
    if save:
        RESULTS.mkdir(parents=True, exist_ok=True)

    def solve(V, phi_init, mixp):
        return solve_scf(system, V, phi_init=phi_init, mixp=mixp, tol=tol,
                         max_iter=iters, n_window=n_window, eta=eta,
                         workers=workers, lead_clamp=lead_clamp,
                         buffer_layers=buffer_layers, n_ref=ref.n(V)[0])

    def transport(r):
        E = window_grid(r.mu_L, r.mu_R, ne_T)
        T = transmission_curve(E, r.H.astype(np.complex128),
                               r.S.astype(np.complex128), r.block,
                               eta=eta_T, n_workers=workers)
        I = (0.0 if abs(r.V) < 1e-12
             else QATK_CURRENT_SIGN * landauer_current(E, T, r.mu_L, r.mu_R, KT))
        return E, T, I

    def store(r, s, E, T, I):
        if not save:
            return
        np.savez(RESULTS / f"ch_gnr_bias_ABS_result_{bias_tag(round(r.V, 4))}.npz",
                 V=r.V, V_tot=r.v_span, Vbi=r.Vbi, z=system.z, Z=system.Z,
                 coords=system.coords, n=r.n, phi=r.phi, interior=r.interior,
                 lay=r.layer_of_atom, n_neutral=r.n_neutral, E=E, T=T, I=I,
                 converged=r.converged, dmax=r.dmax, iters=r.iters,
                 # phi_n/phi_screen make the run exactly reproducible: n and T were
                 # evaluated at phi_n, and phi_screen is the loop's second state
                 # variable (see core/scf.solve_scf).
                 phi_n=r.phi_n, phi_screen=r.phi_screen,
                 **({} if s["phi_exact"] is None else {"phi_exact": s["phi_exact"]}))

    rows = []

    # --- V = 0 first, from a cold ramp: the continuation anchor -----------------
    print("=== FROM-SCRATCH V=0 reference solve (cold ramp) ===", flush=True)
    r0 = solve(0.0, None, 0.3)
    s0 = score(r0, ref)
    print(format_score(s0), flush=True)
    E0, T0, I0 = transport(r0)
    store(r0, s0, E0, T0, I0)
    s0.update(I=I0, I_qatk=ref.current(0.0), ratio=np.nan)
    phi0 = r0.phi

    # --- the biases, in order of increasing |V| ---------------------------------
    prev = {}                                   # sign -> (V, phi) last converged
    for V in sorted((v for v in Vs if abs(v) > 1e-12), key=abs):
        print(f"\n=== FROM-SCRATCH (no QATK frame)  V={V:+.3f}  workers={workers} ===",
              flush=True)
        mixp = 0.3 if abs(V) < 0.6 else 0.12
        r = solve(V, warm_start(prev, V, phi0, ramp_shape), mixp)
        s = score(r, ref)
        print(format_score(s), flush=True)
        E, T, I = transport(r)
        Iq = ref.current(V)
        ratio = abs(I) / abs(Iq) if np.isfinite(Iq) and Iq else np.nan
        print(f"  I = {I:+.4e} A   QATK = {Iq:+.4e} A   |ratio| = {ratio:.4f}",
              flush=True)
        store(r, s, E, T, I)
        if r.converged:
            prev[int(np.sign(V)) or 1] = (V, r.phi.copy())
        s.update(I=I, I_qatk=Iq, ratio=ratio)
        rows.append(s)

    if any(abs(v) < 1e-12 for v in Vs):
        rows.insert(0, s0)
    print()
    print(summary_table(rows))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dop", default="0.004")
    ap.add_argument("--Vs", default="0,0.225,-0.225")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--buffer", type=int, default=2)
    ap.add_argument("--lead-clamp", dest="lead_clamp", type=int, default=1)
    ap.add_argument("--kernel", default="gaussU",
                    choices=["gaussU", "shell3.2U", "monopole"])
    ap.add_argument("--lam-tf", dest="lam_TF", type=float, default=2.0)
    ap.add_argument("--tol", type=float, default=2e-4)
    ap.add_argument("--no-save", dest="save", action="store_false")
    a = ap.parse_args()
    run(dop=a.dop, Vs=[float(x) for x in a.Vs.split(",") if x.strip()],
        workers=a.workers, iters=a.iters, buffer_layers=a.buffer,
        lead_clamp=a.lead_clamp, kernel=a.kernel, lam_TF=a.lam_TF, tol=a.tol,
        save=a.save)
