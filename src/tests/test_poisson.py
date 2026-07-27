"""Analytic checks on core/poisson.py -- no QATK data, no NEGF, runs in a few seconds.

    PYTHONPATH=src ~/.conda/envs/negf_env/bin/python src/tests/test_poisson.py
"""
import math

import numpy as np

from core.constants import ANG, EPS0, QE
from core.poisson import RealSpacePoisson, SeparableSolver, laplacian_1d

FAIL = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not ok:
        FAIL.append(name)


def _box(nz=24, n=10, spacing=0.6, lam_TF=2.0, **kw):
    """A small box with one atom in the middle."""
    shape = (n, n, nz)
    dsp = np.array([spacing, spacing, spacing])
    c = np.array([[(n - 1) * spacing / 2, (n - 1) * spacing / 2,
                   (nz - 1) * spacing / 2]])
    return RealSpacePoisson(shape, dsp, c, lam_TF=lam_TF, **kw)


def test_empty_box_is_exact_ramp():
    """No charge -> phi must be EXACTLY the linear ramp: validates the BC split and
    the z-eigenbasis (a wrong Dirichlet diagonal shows up here immediately)."""
    p = _box()
    r = p.solve(np.zeros(1), 1.25)
    gz = p.grids[2]
    want = 1.25 * gz / gz[-1]
    err = np.abs(r.phi_grid - want[None, None, :]).max()
    check("empty box == linear ramp", err < 1e-13, f"max err {err:.2e} V")
    # the two z faces must be exactly the Dirichlet data
    check("z faces are 0 and v_span",
          abs(r.phi_grid[:, :, 0].max()) < 1e-14
          and abs(r.phi_grid[:, :, -1].min() - 1.25) < 1e-13)


def test_charge_normalisation():
    """smear(q).sum()*dvol == q: catches a stamp cut-off that clips the tail."""
    for smear, widths in (("gauss", np.array([1.1256])), ("slater", None)):
        p = _box(nz=40, n=24, spacing=0.4, smear=smear, widths=widths)
        tot = p.smear(np.array([1.0])).sum() * p.charge.dvol
        check(f"charge normalisation ({smear})", abs(tot - 1.0) < 2e-3,
              f"sum={tot:.6f}")


def _width_difference_error(h, L=16.0, s1=0.8, s2=1.6, rmax=6.0):
    """Radial deviation of phi_{sigma1} - phi_{sigma2} from the exact free-space form

        -q_e/(4 pi eps0 r) [erf(r/sqrt2 sigma1) - erf(r/sqrt2 sigma2)]

    Taking the DIFFERENCE of two equal-charge clouds is what makes this an exact
    free-space test in a finite box: the transverse Neumann walls image the charge, but
    the two images are identical (same total charge, same spherical symmetry) so the
    boundary contribution cancels and only the near field survives.  Comparing a single
    cloud against 1/r instead is dominated by those images and converges only as 1/L.
    """
    n = int(round(L / h))
    dsp = np.array([h, h, h])
    c = np.array([[(n - 1) * h / 2] * 3])
    phis = []
    for s in (s1, s2):
        p = RealSpacePoisson((n, n, n), dsp, c, lam_TF=0.0, smear="gauss",
                             widths=np.array([s]))
        phis.append((p, p.solve(np.array([1.0]), 0.0)))   # src=+1 e -> charge -e
    p = phis[0][0]
    gx = p.grids[0]
    ic = n // 2
    got, want = [], []
    for i in range(ic + 1, n - 1):
        rr = abs(gx[i] - c[0][0])
        if rr > rmax:
            break
        got.append(phis[0][1].phi_screen[i, ic, ic]
                   - phis[1][1].phi_screen[i, ic, ic])
        want.append((-QE) / (4 * np.pi * EPS0 * rr * ANG)
                    * (math.erf(rr / (np.sqrt(2) * s1))
                       - math.erf(rr / (np.sqrt(2) * s2))))
    got, want = np.array(got), np.array(want)
    return np.abs(got - want).max() / np.abs(want).max()


def test_gaussian_charge_vs_analytic():
    e_coarse = _width_difference_error(0.5)
    e_fine = _width_difference_error(0.25)
    check("gaussian charge vs analytic erf potential", e_fine < 0.01,
          f"h=0.25: {e_fine:.3%} of peak")
    check("second-order convergence in h", e_coarse / e_fine > 3.0,
          f"h=0.5 {e_coarse:.3%} -> h=0.25 {e_fine:.3%} (ratio "
          f"{e_coarse / e_fine:.1f}x, h^2 => 4x)")


def test_separable_vs_sparse():
    """Kronecker fast diagonalisation vs an explicit sparse 7-point assembly."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    nx, ny, nz, k2 = 6, 5, 9, 3.0
    hx, hy, hz = 1.0, 1.3, 0.7
    S = SeparableSolver((nx, ny, nz), (hx, hy, hz), k2)
    Kz = nz - 2
    A = (sp.kron(sp.kron(sp.csr_matrix(laplacian_1d(nx, hx, False)), sp.eye(ny)),
                 sp.eye(Kz))
         + sp.kron(sp.kron(sp.eye(nx), sp.csr_matrix(laplacian_1d(ny, hy, False))),
                   sp.eye(Kz))
         + sp.kron(sp.kron(sp.eye(nx), sp.eye(ny)),
                   sp.csr_matrix(laplacian_1d(Kz, hz, True)))
         + k2 * sp.eye(nx * ny * Kz))
    rng = np.random.default_rng(0)
    b = rng.standard_normal((nx, ny, Kz))
    u_fast = S.solve_interior(b)
    u_ref = spl.spsolve(A.tocsc(), b.reshape(-1)).reshape(nx, ny, Kz)
    err = np.abs(u_fast - u_ref).max() / np.abs(u_ref).max()
    check("Kronecker solve == sparse spsolve", err < 1e-10, f"rel {err:.2e}")
    res = np.abs(S.apply_interior(u_fast) - b).max() / np.abs(b).max()
    check("apply_interior inverts solve_interior", res < 1e-10, f"rel {res:.2e}")


def test_preconditioner_is_a_noop_at_the_fixed_point():
    """kappa2 must cancel: for the SAME source, iterating phi_prev to convergence with
    lam_TF=2 must land on the lam_TF=0 (raw vacuum Poisson) solution."""
    src = np.array([0.03])
    raw = _box(nz=30, n=16, spacing=0.5, lam_TF=0.0).solve(src, 0.4)
    p = _box(nz=30, n=16, spacing=0.5, lam_TF=2.0)
    prev, phi = None, None
    for _ in range(400):
        r = p.solve(src, 0.4, phi_prev=prev)
        prev, phi = r.phi_screen, r.phi_grid
    err = np.abs(phi - raw.phi_grid).max()
    check("lam_TF=2 fixed point == lam_TF=0 vacuum Poisson", err < 1e-9,
          f"max err {err:.2e} V")
    # and the fixed point reproduces itself exactly
    again = p.solve(src, 0.4, phi_prev=prev)
    check("fixed point is stationary",
          np.abs(again.phi_screen - prev).max() < 1e-11)


def test_reported_invariants():
    p = _box()
    r = p.solve(np.array([0.05]), 0.9)
    check("net_charge reported", abs(r.net_charge - 0.05) < 1e-15)
    scale = np.abs((-QE) * r.rho * 1e30 / EPS0).max()
    check("poisson residual small", r.residual / scale < 1e-10,
          f"{r.residual:.2e} / {scale:.2e} = {r.residual / scale:.1e}")


if __name__ == "__main__":
    print("core/poisson.py analytic tests")
    test_empty_box_is_exact_ramp()
    test_charge_normalisation()
    test_gaussian_charge_vs_analytic()
    test_separable_vs_sparse()
    test_preconditioner_is_a_noop_at_the_fixed_point()
    test_reported_invariants()
    print(f"\n{'ALL PASS' if not FAIL else 'FAILURES: ' + ', '.join(FAIL)}")
    raise SystemExit(1 if FAIL else 0)
