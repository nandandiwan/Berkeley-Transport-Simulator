"""Bit-exact equivalence gate: new core/ + systems/ vs the PRE-REFACTOR tree.

This is the only file that imports both, and it is the gate that had to pass before
anything was archived.  It depends on `simulations/ch_gnr/*` still being importable,
so it is expected to stop working (and be retired) once that tree moves to archive/.
`tests/test_ch_gnr.py` is the permanent regression test -- it scores against saved
result files instead and has no dependency on the old code.

    PYTHONPATH=src ~/.conda/envs/negf_env/bin/python src/tests/test_equivalence.py \
        [--quick] [--workers 32]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
_OLD = SRC / "simulations" / "ch_gnr"
for _p in (SRC, SRC / "negf", SRC / "negf" / "self_energy", SRC / "poisson", _OLD):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# --- new tree ---------------------------------------------------------------
from core.constants import KT
from core.density import ArcDensity, bias_window_orbital, window_grid
from core.leads import leads_from_device
from core.poisson import RealSpacePoisson
from core.scf import lead_ramp, solve_scf
from core.transport import transmission_at, transmission_at_dense, transmission_curve
from systems.ch_gnr import CHGNR, dopant_ion_per_atom, gauss_charge_widths
from systems.qatk_export import load_device

# --- old tree ---------------------------------------------------------------
import ch_gnr_bias as B                       # noqa: E402
import ch_gnr_equilibrium as EQ               # noqa: E402
import ch_gnr_transmission as TR              # noqa: E402
from negf_functions import KT as KT_OLD       # noqa: E402

DATA = SRC / "data" / "TB_ch_gnr_pn_0.004"
DATA0 = SRC / "data" / "TB_ch_gnr_pn_0"
FAIL = []


def check(name, err, tol, unit=""):
    ok = bool(err <= tol)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:52s} {err:.3e}{unit} (tol {tol:.0e})",
          flush=True)
    if not ok:
        FAIL.append(name)


def main(workers=32, quick=False):
    V = 0.225
    print(f"equivalence fingerprint at V={V:+.3f}  workers={workers}")
    check("KT identical", abs(KT - KT_OLD), 0.0)

    # ---------------------------------------------------------------- setup
    system = CHGNR(DATA, DATA0)
    dev = load_device(DATA)
    dev_old = EQ.load_device(DATA)
    S, opa, off, b = dev["S"], dev["opa"], dev["off"], dev["block"]
    nb = S.shape[0] // b
    H_neutral = np.load(DATA0 / "H_device.npy").astype(np.complex128)
    n_neutral = np.load(DATA0 / "mulliken_qatk_per_atom.npy").astype(float)
    lay = np.array([off[a] // b for a in range(len(opa))])

    Vbi = float(dev_old["phi_grid"][:, :, -1].mean() - dev_old["phi_grid"][:, :, 0].mean())
    check("Vbi identical", abs(system.Vbi - Vbi), 0.0, " V")
    check("Ef identical", abs(system.Ef - dev_old["Ef"]), 0.0, " eV")
    v_span = Vbi + V
    Ef = dev_old["Ef"]
    mu_L, mu_R = Ef, Ef - V
    mu_lo, mu_hi = min(mu_L, mu_R), max(mu_L, mu_R)
    in_lead = "L" if mu_L >= mu_R else "R"

    # a physically meaningful phi: the saved converged from-scratch solution
    saved = _load_saved(V)
    phi = saved["phi"] if saved is not None else \
        v_span * (dev["coords"][:, 2] - dev["coords"][:, 2].min()) / \
        np.ptp(dev["coords"][:, 2])

    # ------------------------------------------------------------- H(phi)
    H_new = system.H(phi)
    H_old = EQ.dftb_perturb(H_neutral, phi, S, opa)
    check("H(phi) frobenius", float(np.linalg.norm(H_new - H_old)), 0.0, " eV")
    check("bare Huckel H0 vs old bare_huckel",
          float(np.linalg.norm(system.bare_H() - _old_bare_H(dev_old))), 0.0, " eV")

    # -------------------------------------------------------------- doping
    check("dopant_ion_per_atom",
          float(np.abs(system.dopant_ions - EQ.dopant_ion_per_atom(dev_old)).max()), 0.0)
    check("gauss_charge_widths",
          float(np.abs(gauss_charge_widths(system.Z, system.params)
                       - EQ.gauss_charge_widths(dev_old)).max()), 0.0, " A")

    # --------------------------------------------------------------- leads
    phi_lead_old = np.where(lay <= 0, 0.0,
                            np.where(lay >= nb - 1, v_span,
                                     v_span * lay / max(nb - 1, 1)))
    phi_lead_new = lead_ramp(lay, nb, v_span, 1)
    check("lead ramp", float(np.abs(phi_lead_new - phi_lead_old).max()), 0.0, " V")

    H_leads = EQ.dftb_perturb(H_neutral, phi_lead_old, S, opa)
    lL_new, lR_new = leads_from_device(H_leads, S, b, eta=0.0)
    dev_leads = dict(dev_old)
    dev_leads["H"] = H_leads
    dens_old = EQ.ArcDensity(dev_leads, sigma="sancho_rubio", mu=mu_lo)
    dens_old.H_baseline = H_neutral
    lL_tr, lR_tr = TR.build_leads(H_leads, S, b)          # the OTHER old convention
    for label, zE in (("complex", mu_lo + 0.031j), ("real", Ef + 0.12 + 1e-5j)):
        for side, ln, lo, lt in (("L", lL_new, dens_old.leadL, lL_tr),
                                 ("R", lR_new, dens_old.leadR, lR_tr)):
            s_new = ln.self_energy(zE, side="right")
            check(f"Sigma_{side}({label}) vs ArcDensity lead",
                  float(np.abs(s_new - lo.self_energy(zE, side="right")).max()),
                  0.0, " eV")
            check(f"Sigma_{side}({label}) vs transmission lead",
                  float(np.abs(s_new - lt.self_energy(zE, side="right")).max()),
                  0.0, " eV")

    dens_new = ArcDensity(H_leads, S, b, opa, mu_lo, ef=Ef, kT=KT, n_poles=64)
    for nm, a, c in (("contour E", dens_new.cE, dens_old.cE),
                     ("contour w", dens_new.cw, dens_old.cw),
                     ("Sigma_L stack", dens_new.SL, dens_old.SL),
                     ("Sigma_R stack", dens_new.SR, dens_old.SR),
                     ("Cinf", dens_new.Cinf, dens_old.Cinf),
                     ("CblL", dens_new.CblL, dens_old.CblL),
                     ("CblR", dens_new.CblR, dens_old.CblR)):
        check(nm, float(np.abs(np.asarray(a) - np.asarray(c)).max()), 0.0)

    # ------------------------------------------------------------- density
    n_new = dens_new.mulliken(H_new, workers)
    n_old = dens_old._n_from_P(*dens_old._accumulate(H_old, workers))
    check("equilibrium n per atom", float(np.abs(n_new - n_old).max()), 1e-13, " e")

    npts = 33 if quick else 256
    w_new = bias_window_orbital(dens_new, H_new, mu_lo, mu_hi, in_lead,
                                n_pts=npts, eta=1e-5, workers=workers)
    w_old = B.neq_window_orbital(dens_old, H_old, mu_lo, mu_hi, in_lead,
                                 n_pts=npts, eta=1e-5, workers=workers)
    check(f"bias window per orbital (n_pts={npts})",
          float(np.abs(w_new - w_old).max()), 1e-16, " e")

    # ------------------------------------------------------------- Poisson
    widths = EQ.gauss_charge_widths(dev_old)
    p_old = EQ.DeviationPoisson(dev_old["phi_grid"], dev_old["dsp"], dev_old["coords"],
                                a_orb=3.0, lam_TF=2.0, widths=widths, smear="gauss",
                                readback="point")
    p_new = RealSpacePoisson(dev_old["phi_grid"].shape, dev_old["dsp"],
                             dev_old["coords"], widths=widths, a_orb=3.0, lam_TF=2.0,
                             smear="gauss", readback="point")
    src = (n_old - n_neutral) - EQ.dopant_ion_per_atom(dev_old)
    src[lay < 1] = 0.0
    src[lay >= nb - 1] = 0.0
    # TWO steps: the old solver hides phi_prev in self.prev, so a single call cannot
    # distinguish a stateless port from a broken one.
    prev = None
    for step in (1, 2):
        pa_old, pg_old = p_old.step_abs(src, v_span)
        r = p_new.solve(src, v_span, phi_prev=prev)
        prev = r.phi_screen
        check(f"poisson phi_atom (step {step})",
              float(np.abs(r.phi_atom - pa_old).max()), 0.0, " V")
        check(f"poisson phi_grid (step {step})",
              float(np.abs(r.phi_grid - pg_old).max()), 0.0, " V")

    # ------------------------------------------------------------ transport
    ne = 21
    Eg = window_grid(mu_L, mu_R, ne)
    check("window grid", float(np.abs(Eg - B._window_grid(mu_L, mu_R, ne)).max()),
          0.0, " eV")
    T_new = transmission_curve(Eg, H_new, S, b, eta=1e-5, n_workers=min(workers, ne))
    T_old = TR.transmission_curve(Eg, H_old, S, b, eta=1e-5,
                                  n_workers=min(workers, ne))
    check(f"T(E) on {ne} points", float(np.abs(T_new - T_old).max()), 0.0)
    # RGF vs dense, inside the new module
    E1 = Eg[ne // 2]
    Sc = np.asarray(S, dtype=np.complex128)
    t_rgf = transmission_at(E1, H_new, Sc, lL_new, lR_new, b, 1e-5)
    t_dense = transmission_at_dense(E1, H_new, Sc, lL_new, lR_new, b, 1e-5)
    check("RGF T(E) == dense T(E)", abs(t_rgf - t_dense) / max(t_dense, 1e-30), 1e-9)

    # ------------------------------------------------------- the whole loop
    if not quick:
        print("\n  two SCF iterations at V=0 from the cold ramp (loop wiring):",
              flush=True)
        r_old = B.solve_bias_absolute(DATA, DATA0, 0.0, workers=workers, max_iter=2,
                                      verbose=False)
        r_new = solve_scf(system, 0.0, max_iter=2, workers=workers, verbose=False)
        check("loop phi after 2 iters", float(np.abs(r_new.phi - r_old["phi"]).max()),
              1e-14, " V")
        check("loop n after 2 iters", float(np.abs(r_new.n - r_old["n"]).max()),
              1e-12, " e")
        check("loop dmax after 2 iters", abs(r_new.dmax - r_old["dmax"]), 1e-14, " V")

    print(f"\n{'ALL PASS' if not FAIL else 'FAILURES: ' + ', '.join(FAIL)}")
    return 1 if FAIL else 0


def _load_saved(V):
    from systems.ch_gnr_reference import bias_tag
    for d in (SRC / "results", _OLD):
        f = d / f"ch_gnr_bias_ABS_result_{bias_tag(round(V, 4))}.npz"
        if f.exists():
            return np.load(f)
    return None


def _old_bare_H(dev_old):
    import bare_huckel as BH
    params = BH.load_huckel_params(dev_old["dir"])
    ip = BH.ip_per_orbital(dev_old["Z"], dev_old["opa"], params)
    return BH.build_bare_H(dev_old["S"], ip, BH.wolfsberg_K(params))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--quick", action="store_true",
                    help="skip the 2-iteration full-loop comparison")
    a = ap.parse_args()
    raise SystemExit(main(workers=a.workers, quick=a.quick))
