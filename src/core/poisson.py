"""Real-space 3D VACUUM Poisson on a regular grid, in three independently testable
pieces:

    laplacian_1d / SeparableSolver   pure linear algebra: solve (-lap + kappa2) u = b
                                     with Neumann transverse and Dirichlet z-faces.
                                     Knows nothing about atoms or charge.
    AtomicCharge                     per-atom normalised charge clouds: smear a
                                     per-atom population onto the grid and read a
                                     grid potential back at each atom.  Knows
                                     nothing about the solver.
    RealSpacePoisson                 composes the two and owns only the boundary
                                     condition split.

How the boundary condition is handled -- the part that is easy to misread:

    phi(r) = ramp(z)  +  phi_screen(r)

`ramp = v_span * z / L` is NOT a linear approximation or an initial guess.  Since
-lap(a z) = 0, it is the EXACT harmonic solution of the inhomogeneous Dirichlet
problem (0 at the left z-face, v_span at the right) carrying no interior charge, so
superposition leaves phi_screen with HOMOGENEOUS Dirichlet faces.  For the CH-GNR PN
junction v_span = Vbi + V.

`kappa2 = 1/(lam_TF*Angstrom)^2` is NOT physics either.  It is added to the operator
AND `kappa2 * phi_prev` to the right-hand side, so at the fixed point the two cancel
exactly and the converged potential satisfies pure vacuum Poisson (eps_r = 1 -- see
memory `gnr-poisson-kernel-is-vacuum-3d`).  It only damps the very large
vacuum-Poisson gain during iteration; the physical screening comes from the NEGF
density response.  `lam_TF <= 0` gives raw vacuum Poisson, which is the reference the
preconditioned path must agree with at convergence.

The solver is stateless on purpose: `phi_prev` is an explicit argument rather than
hidden mutable state, so a single solve can be reproduced from a REPL and the
preconditioner stops being action at a distance.
"""
from dataclasses import dataclass

import numpy as np

from core.constants import ANG, EPS0, QE


def laplacian_1d(n, h, dirichlet):
    """1D negative second-difference matrix, h in metres.

    dirichlet=True  -> 2 on the whole diagonal (zero-value boundary, interior nodes)
    dirichlet=False -> 1 at the two ends (zero-flux / Neumann boundary)
    """
    dd = np.full(n, 2.0)
    if not dirichlet:
        dd[0] = 1.0
        dd[-1] = 1.0
    M = np.zeros((n, n))
    np.fill_diagonal(M, dd)
    idx = np.arange(n - 1)
    M[idx, idx + 1] = -1.0
    M[idx + 1, idx] = -1.0
    return M / h ** 2


class SeparableSolver:
    """(-lap + kappa2) u = b by Kronecker fast diagonalisation.

    Neumann in x and y, Dirichlet on the two z-faces.  The unknowns are the
    interior z-planes only (Kz = nz - 2); the faces are boundary data, handled by
    the caller's BC split.  Direct, not iterative: eigendecompose the three 1D
    matrices once, then 3 tensordots -> divide by (lx+ly+lz+kappa2) -> 3 tensordots.
    """

    def __init__(self, shape, spacing_m, kappa2=0.0):
        nx, ny, nz = (int(s) for s in shape)
        dx, dy, dz = (float(s) for s in spacing_m)
        self.shape = (nx, ny, nz)
        self.Kz = nz - 2
        self.kappa2 = float(kappa2)
        self.Ax = laplacian_1d(nx, dx, False)
        self.Ay = laplacian_1d(ny, dy, False)
        self.Az = laplacian_1d(self.Kz, dz, True)
        lx, self.Vx = np.linalg.eigh(self.Ax)
        ly, self.Vy = np.linalg.eigh(self.Ay)
        lz, self.Vz = np.linalg.eigh(self.Az)
        self.denom = (lx[:, None, None] + ly[None, :, None]
                      + lz[None, None, :] + self.kappa2)

    @staticmethod
    def _ax(Mm, X, ax):
        return np.moveaxis(np.tensordot(Mm, X, axes=([1], [ax])), 0, ax)

    def solve_interior(self, b):
        """b, u on the interior slab (nx, ny, Kz)."""
        B = b.reshape(self.shape[0], self.shape[1], self.Kz)
        B = self._ax(self.Vx.T, B, 0)
        B = self._ax(self.Vy.T, B, 1)
        B = self._ax(self.Vz.T, B, 2)
        B = B / self.denom
        B = self._ax(self.Vx, B, 0)
        B = self._ax(self.Vy, B, 1)
        B = self._ax(self.Vz, B, 2)
        return B

    def apply_interior(self, u):
        """(-lap + kappa2) u on the interior slab, for residual checks."""
        return (self._ax(self.Ax, u, 0) + self._ax(self.Ay, u, 1)
                + self._ax(self.Az, u, 2) + self.kappa2 * u)


class AtomicCharge:
    """Per-atom normalised charge clouds on the grid, and the reduction of a grid
    potential back to one number per atom.

    THE CHARGE WIDTH FOLLOWS FROM THE HUBBARD U -- but which condition depends on
    the readback, and getting that wrong costs a factor ~15 in accuracy:
      * shell-averaged Slater  -> tau = 3.2 U  (the DFTB2 gamma condition), w = 1/tau
      * POINT-sampled Gaussian -> phi(0) = sqrt(2/pi)/sigma = U  =>  sigma = sqrt(2/pi)/U
    Measured demeaned rms of phi vs phi_exact / of the neutral baseline vs v_neutral:
        monopole a_orb=3.0        / point      53.6 mV  /    --
        slater tau=3.2U           / shell-avg   2.91 mV /  27.0 meV
        gauss  sigma=sqrt(2/pi)/U / point       1.35 mV /  12.3 meV   <== default
    The last needs nothing but U, i.e. no QATK grid input at all.
    """

    def __init__(self, coords, shape, spacing_A, widths=None, *, a_orb=3.0,
                 shape_fn="gauss", readback=None):
        self.coords = np.asarray(coords, float)
        self.nx, self.ny, self.nz = (int(s) for s in shape)
        self.dsp = np.asarray(spacing_A, float)
        self.a_orb = float(a_orb)
        self.smear_shape = shape_fn
        self.orbital_resolved = widths is not None
        self.readback = readback or ("avg" if widths is not None else "point")
        gx = np.arange(self.nx) * self.dsp[0]
        gy = np.arange(self.ny) * self.dsp[1]
        gz = np.arange(self.nz) * self.dsp[2]
        self.grids = (gx, gy, gz)
        self.dvol = float(np.prod(self.dsp))
        self.stamps = []
        for a, (x, y, zc) in enumerate(self.coords):
            w = float(widths[a]) if self.orbital_resolved else self.a_orb
            cut = ((4.5 * w if shape_fn == "gauss" else 6.0 * w)
                   if self.orbital_resolved else 5.0 * self.a_orb)
            ix = np.where(np.abs(gx - x) < cut)[0]
            iy = np.where(np.abs(gy - y) < cut)[0]
            iz = np.where(np.abs(gz - zc) < cut)[0]
            X, Y, Zc = np.meshgrid(gx[ix], gy[iy], gz[iz], indexing="ij")
            r = np.sqrt((X - x) ** 2 + (Y - y) ** 2 + (Zc - zc) ** 2)
            g = (np.exp(-0.5 * (r / w) ** 2) if shape_fn == "gauss"
                 else np.exp(-r / w))
            g /= g.sum() * self.dvol
            self.stamps.append((ix, iy, iz, g))

    def smear(self, q):
        """Per-atom charge -> grid density (units of q per A^3)."""
        rho = np.zeros((self.nx, self.ny, self.nz))
        for (ix, iy, iz, g), qa in zip(self.stamps, q):
            rho[np.ix_(ix, iy, iz)] += qa * g
        return rho

    def sample(self, phi):
        """Trilinear point sample of a grid field at each atom."""
        out = np.empty(len(self.coords))
        for a, (x, y, zc) in enumerate(self.coords):
            fi = np.clip(x / self.dsp[0], 0, self.nx - 1.001)
            fj = np.clip(y / self.dsp[1], 0, self.ny - 1.001)
            fk = np.clip(zc / self.dsp[2], 0, self.nz - 1.001)
            i0, j0, k0 = int(fi), int(fj), int(fk)
            dx, dy, dz = fi - i0, fj - j0, fk - k0
            v = 0.0
            for u in (0, 1):
                for w in (0, 1):
                    for t in (0, 1):
                        wt = ((1 - dx if u == 0 else dx)
                              * (1 - dy if w == 0 else dy)
                              * (1 - dz if t == 0 else dz))
                        v += wt * phi[i0 + u, j0 + w, k0 + t]
            out[a] = v
        return out

    def shell_average(self, phi):
        """<g_a phi> = int g_a phi dV over each atom's own charge shell (g_a
        normalised to 1): captures near-field curvature the point value misses."""
        out = np.empty(len(self.coords))
        for a, (ix, iy, iz, g) in enumerate(self.stamps):
            out[a] = float((g * phi[np.ix_(ix, iy, iz)]).sum() * self.dvol)
        return out

    def onsite(self, phi):
        return self.shell_average(phi) if self.readback == "avg" else self.sample(phi)


@dataclass
class PoissonResult:
    phi_atom: np.ndarray      # per-atom onsite potential (V), total = ramp + screen
    phi_grid: np.ndarray      # total potential on the grid (V)
    phi_screen: np.ndarray    # the charge response alone; feed back as phi_prev
    ramp: np.ndarray          # 1D harmonic BC solution along z (V)
    rho: np.ndarray           # smeared source on the grid
    residual: float           # max|(-lap + kappa2) phi_screen - b| on the interior
    net_charge: float         # sum of the per-atom source (-> 0 at neutrality)


class RealSpacePoisson:
    """Vacuum Poisson for a per-atom charge source with a z-directed bias drop."""

    def __init__(self, grid_shape, spacing_A, coords, *, widths=None, a_orb=3.0,
                 lam_TF=2.0, smear="gauss", readback=None):
        self.shape = tuple(int(s) for s in grid_shape)
        self.dsp = np.asarray(spacing_A, float)
        self.kappa2 = 0.0 if lam_TF <= 0 else 1.0 / (lam_TF * ANG) ** 2
        self.solver = SeparableSolver(self.shape, self.dsp * ANG, self.kappa2)
        self.charge = AtomicCharge(coords, self.shape, self.dsp, widths,
                                   a_orb=a_orb, shape_fn=smear, readback=readback)
        self.grids = self.charge.grids

    # convenience passthroughs
    def smear(self, q):
        return self.charge.smear(q)

    def onsite(self, phi):
        return self.charge.onsite(phi)

    def ramp(self, v_span):
        gz = self.grids[2]
        return v_span * gz / gz[-1]

    def solve(self, src, v_span, phi_prev=None):
        """Total potential for per-atom source `src` and end-to-end drop `v_span`.

        src      : per-atom net ELECTRON-equivalent charge, e.g.
                   (n - n_neutral) - dopant_ions.
        v_span   : Dirichlet drop across the z faces (Vbi + V for a biased junction).
        phi_prev : previous iterate of phi_SCREEN (not the total) for the kappa2
                   preconditioner.  None -> zeros, i.e. an unpreconditioned solve.
        """
        nx, ny, nz = self.shape
        rho = self.charge.smear(src)
        b = ((-QE) * rho * 1e30 / EPS0)[:, :, 1:-1].copy()   # 1e30: A^-3 -> m^-3
        if self.kappa2:
            prev = np.zeros(self.shape) if phi_prev is None \
                else np.asarray(phi_prev, float)
            b += self.kappa2 * prev[:, :, 1:-1]
        u = self.solver.solve_interior(b)
        phi_s = np.zeros(self.shape)
        phi_s[:, :, 1:-1] = u
        ramp = self.ramp(v_span)
        phi = phi_s + ramp[None, None, :]
        res = float(np.abs(self.solver.apply_interior(u) - b).max())
        return PoissonResult(phi_atom=self.charge.onsite(phi), phi_grid=phi,
                             phi_screen=phi_s, ramp=ramp, rho=rho, residual=res,
                             net_charge=float(np.sum(src)))
