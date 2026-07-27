"""Permanent CH-GNR regression gate.  Depends only on `core/`, `systems/`, the QATK
export in `data/` and the saved baselines in `results/` -- never on the pre-refactor
tree (that is `test_equivalence.py`, which is retired once `simulations/` is archived).

Four layers, cheapest first:

  1. import hygiene    `run_ch_gnr` must not drag in the compiled `negf/gf` subtree
  2. physics vs QATK   score every saved baseline: interior n(z), phi vs phi_exact,
                       and the forward I(V) ratio.  Pure file reads, instant.
  3. functional        rebuild n(z), T(E) and I from the SAVED phi and reproduce the
                       saved arrays -- catches any drift in the density/transport
                       evaluators without running an SCF
  4. fixed point       one SCF iteration started AT the saved phi must not move it by
                       more than the convergence tolerance -- catches drift in the
                       Poisson kernel, the clamp, the pin or the mixing

    PYTHONPATH=src ~/.conda/envs/negf_env/bin/python src/tests/test_ch_gnr.py \
        [--no-negf] [--workers 32]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.constants import KT
from core.density import ArcDensity, bias_window_atom
from core.scf import lead_ramp, solve_scf
from core.transport import landauer_current, transmission_curve
from systems.ch_gnr import CHGNR
from systems.ch_gnr_reference import (QATK_CURRENT_SIGN, CHGNRReference, bias_tag,
                                      score)

DATA = SRC / "data" / "TB_ch_gnr_pn_0.004"
DATA0 = SRC / "data" / "TB_ch_gnr_pn_0"
RESULTS = SRC / "results"
FAIL = []

# The validated envelope.  Fences with headroom over the measured values, not targets:
#   interior n rms   0.035 - 0.063 me   (only at +-0.225 / +-0.45, see below)
#   interior phi     0.60  - 1.96  mV   vs phi_exact, demeaned
#   forward I ratio  0.977 / 0.984 / 0.997 at V = 0.225 / 0.45 / 0.675, 0.822 at 0.9
#
# TWO exclusions, both because the reference does not exist rather than because the
# answer is bad:
#   * QATK exported a bias Mulliken and a bias H only at V = 0, +-0.225, +-0.45.  At
#     +-0.675 / +-0.9 `ref.n` falls back to the EQUILIBRIUM density, so an "n residual"
#     there is just the bias-induced change (1.5-2.3 me) and is not scored.
#   * REVERSE bias is a gapped, fully depleted junction: both currents are at the
#     numerical floor (ours 1e-16 A, QATK 1e-13..1e-18 A), so the ratio is noise.
#     Only forward bias is scored.
N_RMS_MAX = 0.15         # me, interior, where a QATK bias Mulliken exists
PHI_RMS_MAX = 2.5        # mV, interior, demeaned, vs phi_exact
I_RATIO = {0.225: (0.95, 1.05), 0.450: (0.95, 1.05), 0.675: (0.95, 1.05),
           0.900: (0.75, 1.05)}


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}",
          flush=True)
    if not ok:
        FAIL.append(name)


def baselines():
    return sorted(RESULTS.glob("ch_gnr_bias_ABS_result_*.npz"),
                  key=lambda f: abs(float(np.load(f)["V"])))


# ------------------------------------------------------------------ 1. hygiene
FORBIDDEN = ("negf.gf", "negf_gf", "negf.utils", "negf.self_energy", "negf_functions",
             "lead_self_energy", "recursion_self_energy", "energy_integration")


def test_import_hygiene():
    code = (
        "import sys, run_ch_gnr\n"
        "root = %r\n"
        "bad = [m for m in sys.modules if any(f in m for f in %r)]\n"
        "so = [m for m, v in sys.modules.items()\n"
        "      if getattr(v, '__file__', None) and str(v.__file__).endswith('.so')\n"
        "      and str(v.__file__).startswith(root)]\n"
        "print('BAD=' + repr(bad)); print('SO=' + repr(so))\n"
        "print('N=%%d' %% len(sys.modules))\n" % (str(SRC.parent), FORBIDDEN))
    p = subprocess.run([sys.executable, "-c", code], cwd=str(SRC), capture_output=True,
                       text=True, env={**os.environ, "PYTHONPATH": str(SRC)})
    if p.returncode != 0:
        check("run_ch_gnr imports cleanly", False, p.stderr.strip()[-400:])
        return
    out = dict(l.split("=", 1) for l in p.stdout.strip().splitlines())
    check("no legacy negf/* module imported", out["BAD"] == "[]", out["BAD"])
    check("no compiled project extension imported", out["SO"] == "[]", out["SO"])
    print(f"         ({out['N']} modules total)")


# -------------------------------------------------------------- 2. vs QATK
def test_physics_vs_qatk(system, ref):
    files = baselines()
    check("baselines present", len(files) >= 1, f"{len(files)} in {RESULTS}")
    print(f"    {'V':>7} {'conv':>5} {'its':>4} {'ref':>5} {'n int':>8} {'n term':>8} "
          f"{'phi int':>8} {'I (A)':>12} {'QATK (A)':>12} {'ratio':>8}")
    for f in files:
        d = np.load(f)
        V = float(d["V"])
        s = score(_Saved(d, system), ref)
        Iq = ref.current(V)
        I = float(d["I"])
        ratio = abs(I) / abs(Iq) if np.isfinite(Iq) and Iq else np.nan
        scored_n = abs(V) < 1e-12 or s["n_label"] == "bias"
        print(f"    {V:+7.3f} {str(bool(d['converged'])):>5} "
              f"{s['iters'] if s['iters'] else 0:4d} {s['n_label']:>5} "
              f"{s['n_rms_interior']:8.3f} {s['n_rms_terminal']:8.3f} "
              f"{s['phi_rms_interior']:8.2f} {I:+12.4e} {Iq:+12.4e} {ratio:8.4f}"
              f"{'' if scored_n else '   (n/phi not scored: eq reference only)'}")
        tag = f"V={V:+.3f}"
        check(f"{tag} converged", bool(d["converged"]))
        check(f"{tag} v_span == Vbi + V",
              abs(float(d["V_tot"]) - (float(d["Vbi"]) + V)) < 1e-12)
        if scored_n:
            check(f"{tag} interior n rms < {N_RMS_MAX} me",
                  s["n_rms_interior"] < N_RMS_MAX, f"{s['n_rms_interior']:.3f} me")
        if not np.isnan(s["phi_rms_interior"]):
            check(f"{tag} interior phi vs phi_exact < {PHI_RMS_MAX} mV",
                  s["phi_rms_interior"] < PHI_RMS_MAX,
                  f"{s['phi_rms_interior']:.2f} mV")
        fence = I_RATIO.get(round(V, 4))              # forward bias only
        if fence and np.isfinite(ratio):
            check(f"{tag} I ratio in {fence}", fence[0] < ratio < fence[1],
                  f"{ratio:.4f}")


class _Saved:
    """Minimal stand-in for core.scf.SCFResult, built from a saved npz."""

    def __init__(self, d, system):
        self.V = float(d["V"]); self.v_span = float(d["V_tot"])
        self.Vbi = float(d["Vbi"]); self.phi = d["phi"]; self.n = d["n"]
        self.interior = d["interior"]; self.converged = bool(d["converged"])
        self.dmax = float(d["dmax"])
        self.iters = int(d["iters"]) if "iters" in d.files else 0
        self.mu_L = system.Ef; self.mu_R = system.Ef - self.V


# ------------------------------------------------------- 3/4. NEGF functional
def _rebuild(system, d, workers, ne_T=21):
    """Recompute n(z), T(E) and I from the saved potential -- the same functional the
    SCF evaluates, driven by a frozen input so the check is deterministic.

    It must be `phi_n`, not `phi`: the loop reports the potential AFTER the last mixing
    step but the density from BEFORE it, so H(phi) is one step stale relative to n and
    rebuilding from `phi` disagrees by ~1e-2 me / 1e-5 in T (exactly the size of dmax).
    """
    V = float(d["V"])
    phi = d["phi_n"] if "phi_n" in d.files else d["phi"]
    v_span = float(d["V_tot"])
    mu_L, mu_R = system.Ef, system.Ef - V
    mu_lo, mu_hi = min(mu_L, mu_R), max(mu_L, mu_R)
    H_leads = system.H(lead_ramp(system.layer_of_atom, system.n_layers, v_span, 1))
    dens = ArcDensity(H_leads, system.S, system.block, system.opa, mu_lo,
                      ef=system.Ef, kT=KT, n_poles=64)
    H = system.H(phi)
    n = dens.mulliken(H, workers)
    n = n + bias_window_atom(dens, H, mu_lo, mu_hi, "L" if mu_L >= mu_R else "R",
                             n_pts=256, eta=1e-5, workers=workers, kT=KT)
    idx = np.linspace(0, len(d["E"]) - 1, ne_T).astype(int)
    E = d["E"][idx]
    T = transmission_curve(E, H, np.asarray(system.S, np.complex128), system.block,
                           eta=1e-5, n_workers=min(workers, ne_T))
    I = (0.0 if abs(V) < 1e-12 else
         QATK_CURRENT_SIGN * landauer_current(d["E"], d["T"], mu_L, mu_R, KT))
    return n, (idx, T), I


def test_negf_functional(system, Vs, workers):
    for V in Vs:
        f = RESULTS / f"ch_gnr_bias_ABS_result_{bias_tag(round(V, 4))}.npz"
        if not f.exists():
            check(f"V={V:+.3f} baseline exists", False, str(f))
            continue
        d = np.load(f)
        exact = "phi_n" in d.files
        n, (idx, T), I = _rebuild(system, d, workers)
        # Without phi_n the baseline can only be reproduced to the size of the last
        # mixing step; with it, bit-exactly.
        tn, tt = (1e-9, 1e-12) if exact else (1e-1, 1e-3)
        e_n = float(np.abs(n - d["n"]).max()) * 1e3
        check(f"V={V:+.3f} n(z) reproduces baseline", e_n < tn,
              f"max |dn| = {e_n:.2e} me{'' if exact else '  (no phi_n: loose tol)'}")
        e_T = float(np.abs(T - d["T"][idx]).max())
        check(f"V={V:+.3f} T(E) reproduces baseline", e_T < tt,
              f"max |dT| = {e_T:.2e}")
        e_I = abs(I - float(d["I"]))
        check(f"V={V:+.3f} I reproduces baseline", e_I < 1e-24,
              f"|dI| = {e_I:.2e} A")


def test_fixed_point(system, ref, Vs, workers, tol=2e-4):
    """Two independent fixed-point checks on the converged solution.

    (a) EXACT RESTART.  The loop has two state variables -- phi and the kappa2
        preconditioner iterate phi_screen -- so restarting from phi alone is not a
        fixed point (it moves ~0.1 V, and that is correct behaviour, not a bug).
        Restarting from BOTH must leave phi where it is.
    (b) PRECONDITIONER-FREE.  With lam_TF = 0 there is no phi_screen state at all and
        the map is raw vacuum Poisson.  The converged phi must be a fixed point of
        THAT too -- this is the physics statement (kappa2 cancels at convergence,
        memory `gnr-poisson-kernel-is-vacuum-3d`) and needs no saved state.
    """
    from systems.ch_gnr import CHGNR as _CHGNR
    raw = _CHGNR(DATA, DATA0, lam_TF=0.0)
    for V in Vs:
        f = RESULTS / f"ch_gnr_bias_ABS_result_{bias_tag(round(V, 4))}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        tag = f"V={V:+.3f}"
        if "phi_screen" in d.files:
            r = solve_scf(system, V, phi_init=d["phi"], phi_screen_init=d["phi_screen"],
                          max_iter=1, workers=workers, tol=tol, verbose=False)
            check(f"{tag} exact restart is a fixed point", r.dmax < 1.5 * tol,
                  f"one-iteration |dphi| = {r.dmax:.2e} V (converged at "
                  f"{float(d['dmax']):.2e})")
        phin = d["phi_n"] if "phi_n" in d.files else d["phi"]
        r0 = solve_scf(raw, V, phi_init=phin, max_iter=1, workers=workers, tol=tol,
                       verbose=False)
        # mixp=0.3 damps the move, so compare the RAW Poisson residual.
        rawres = r0.history[0]["raw"]
        check(f"{tag} converged phi solves vacuum Poisson (lam_TF=0)", rawres < 5e-3,
              f"raw |phi_poisson - phi| = {rawres:.2e} V")
        dn = float(np.abs(r0.n - d["n"]).max()) * 1e3
        check(f"{tag} loop n(phi_n) matches baseline",
              dn < (1e-9 if "phi_n" in d.files else 1e-1), f"max |dn| = {dn:.2e} me")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--no-negf", dest="negf", action="store_false",
                    help="skip layers 3 and 4 (the ~2 min/bias NEGF evaluations)")
    ap.add_argument("--Vs", default="0,0.225",
                    help="biases for the NEGF layers")
    a = ap.parse_args()

    print("CH-GNR regression gate")
    print("\n1. import hygiene")
    test_import_hygiene()

    system = CHGNR(DATA, DATA0)
    ref = CHGNRReference(system)
    print("\n2. saved baselines vs QATK")
    test_physics_vs_qatk(system, ref)

    if a.negf:
        Vs = [float(x) for x in a.Vs.split(",") if x.strip()]
        print("\n3. NEGF/transport functional at the saved phi")
        test_negf_functional(system, Vs, a.workers)
        print("\n4. fixed point")
        test_fixed_point(system, ref, Vs, a.workers)

    print(f"\n{'ALL PASS' if not FAIL else str(len(FAIL)) + ' FAILURES: ' + ', '.join(FAIL)}")
    raise SystemExit(1 if FAIL else 0)
