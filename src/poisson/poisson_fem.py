"""Dimension-independent FEM Poisson helpers for NEGF-Poisson coupling."""
from __future__ import annotations

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem.petsc import LinearProblem
from petsc4py import PETSc

from negf_functions import E_CHARGE, EPS_0, V0


def poisson_alpha(length_unit_m=1.0e-10, density_scale_m3=1.0e24):
    """Return the dimensionless Poisson coefficient.

    Mesh coordinates are measured in ``length_unit_m`` and charge source terms
    are normalized by ``density_scale_m3``.
    """
    return E_CHARGE * density_scale_m3 * length_unit_m**2 / (EPS_0 * V0)


class PoissonFEM:
    """Linearized Gummel/Newton Poisson solve with optional Anderson mixing.

    ``eps_r`` may be a scalar, a DG0 cell array, or an existing dolfinx
    ``Function``. The source convention is

        -div(eps_r grad(phi)) + alpha J phi
            = alpha * (rho_fixed - n + p + J phi_old)

    where ``phi`` is normalized by V0 = kT/q, and ``n``, ``p``, ``J``, and
    ``rho_fixed`` are normalized volumetric DG0 densities.
    """

    def __init__(self, domain, V_space, Q_space, left_selector, right_selector,
                 anderson_depth=10):
        self.domain = domain
        self.V = V_space
        self.Q = Q_space
        self.anderson_depth = anderson_depth

        self.phi = fem.Function(V_space)
        self.phi_cand = fem.Function(V_space)
        self.n_fn = fem.Function(Q_space)
        self.p_fn = fem.Function(Q_space)
        # ``J_fn`` is the per-cell Newton-linearization Jacobian of the
        # carrier density wrt phi (electrons/V0 per cell). It appears on
        # both the LHS mass term and the RHS ``J*phi_old`` correction
        # so that ``alpha*J*phi`` cancels at the SCF fixed point and
        # only the nonlinear ``-div(eps grad phi) = alpha*rho(phi)``
        # remains.  Setting ``J_fn = 0`` (e.g. in zero-phi NEGF mode
        # where dn/dphi == 0) reduces the equation to the bare linear
        # Poisson, which converges in one Picard step.
        self.J_fn = fem.Function(Q_space)
        self.rho_fixed_fn = fem.Function(Q_space)
        self.eps_r = None

        self.left_dofs = fem.locate_dofs_geometrical(V_space, left_selector)
        self.right_dofs = fem.locate_dofs_geometrical(V_space, right_selector)
        self._dirichlet_dof_values = []
        self._anderson_hist = []

    @classmethod
    def with_x_contacts(cls, domain, V_space, Q_space, x_lo=None, x_hi=None,
                        eps_face=1e-6, anderson_depth=10):
        coords = V_space.tabulate_dof_coordinates()
        if x_lo is None:
            x_lo = float(coords[:, 0].min())
        if x_hi is None:
            x_hi = float(coords[:, 0].max())

        def left_face(x):
            return np.isclose(x[0], x_lo, atol=eps_face)

        def right_face(x):
            return np.isclose(x[0], x_hi, atol=eps_face)

        return cls(domain, V_space, Q_space, left_face, right_face,
                   anderson_depth=anderson_depth)

    def _coerce_permittivity(self, eps_r):
        """Convert scalar/array/function permittivity to a UFL coefficient."""
        if hasattr(eps_r, "ufl_function_space") or (
            hasattr(eps_r, "x") and hasattr(eps_r, "function_space")
        ):
            self.eps_r = eps_r
            return eps_r

        arr = np.asarray(eps_r, dtype=np.float64)
        if arr.ndim == 0:
            self.eps_r = fem.Constant(
                self.domain, PETSc.ScalarType(float(arr)))
            return self.eps_r

        arr = arr.reshape(-1)
        expected_shape = self.rho_fixed_fn.x.array.shape
        if arr.shape != expected_shape:
            raise ValueError(
                "eps_r array must match the DG0 source-space dof count "
                f"{expected_shape}, got {arr.shape}")

        eps_fn = fem.Function(self.Q)
        eps_fn.x.array[:] = arr
        self.eps_r = eps_fn
        return eps_fn

    def make_problem(self, alpha, eps_r, BC_L, BC_R, prefix="poisson_fem_",
                     extra_dirichlet_bcs=None,
                     robin_left=None, robin_right=None,
                     contact_axis: int | None = None):
        eps_coeff = self._coerce_permittivity(eps_r)
        u, v = ufl.TrialFunction(self.V), ufl.TestFunction(self.V)
        a = (eps_coeff * ufl.inner(ufl.grad(u), ufl.grad(v))
             + alpha * self.J_fn * u * v) * ufl.dx
        L = (alpha * (self.rho_fixed_fn - self.n_fn + self.p_fn
                      + self.J_fn * self.phi)
             * v) * ufl.dx
        self.bcs = []
        self._dirichlet_dof_values = []
        use_robin = robin_left is not None or robin_right is not None
        if use_robin:
            if contact_axis is None:
                raise ValueError("contact_axis required for Robin contacts")
            from poisson_open_bc import transport_facet_tags
            facet_tags, tag_L, tag_R = transport_facet_tags(
                self.domain, int(contact_axis))
            ds = ufl.Measure("ds", domain=self.domain, subdomain_data=facet_tags)
            if robin_left is not None:
                gL = float(robin_left.conductance)
                a = a + gL * u * v * ds(tag_L)
                L = L + gL * float(robin_left.phi_ref_V0) * v * ds(tag_L)
            if robin_right is not None:
                gR = float(robin_right.conductance)
                a = a + gR * u * v * ds(tag_R)
                L = L + gR * float(robin_right.phi_ref_V0) * v * ds(tag_R)
        if BC_L is not None:
            self.bcs.append(
                fem.dirichletbc(PETSc.ScalarType(BC_L), self.left_dofs, self.V))
            self._dirichlet_dof_values.append(
                (np.asarray(self.left_dofs, dtype=np.int32), float(BC_L)))
        if BC_R is not None:
            self.bcs.append(
                fem.dirichletbc(PETSc.ScalarType(BC_R), self.right_dofs, self.V))
            self._dirichlet_dof_values.append(
                (np.asarray(self.right_dofs, dtype=np.int32), float(BC_R)))
        if not self.bcs:
            has_both_robin = (
                use_robin and robin_left is not None and robin_right is not None)
            if not has_both_robin:
                coords = self.V.tabulate_dof_coordinates()
                mid_dof = np.array([int(coords.shape[0] // 2)], dtype=np.int32)
                self.bcs.append(
                    fem.dirichletbc(PETSc.ScalarType(0.0), mid_dof, self.V))
                self._dirichlet_dof_values.append((mid_dof, 0.0))
        for selector, value in extra_dirichlet_bcs or ():
            dofs = fem.locate_dofs_geometrical(self.V, selector)
            self.bcs.append(
                fem.dirichletbc(PETSc.ScalarType(value), dofs, self.V))
            self._dirichlet_dof_values.append(
                (np.asarray(dofs, dtype=np.int32), float(value)))
        self.problem = LinearProblem(
            a, L, u=self.phi_cand, bcs=self.bcs,
            petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
            petsc_options_prefix=prefix)

    def enforce_dirichlet_values(self, fn=None):
        """Strongly write Dirichlet values into a scalar Function vector.

        ``dolfinx.fem.set_bc`` is intended mostly for assembled vectors.  The
        mixed SCF iterate is a raw Function vector, so write the constrained
        dofs explicitly to prevent linear mixing from relaxing contact values.
        """
        if fn is None:
            fn = self.phi
        arr = fn.x.array
        for dofs, value in self._dirichlet_dof_values:
            arr[dofs] = value
        if hasattr(fn.x, "scatter_forward"):
            fn.x.scatter_forward()

    def set_density_inputs(self, n_cells, p_cells, J_cells, rho_fixed_cells):
        self.n_fn.x.array[:] = np.asarray(n_cells, dtype=np.float64)
        self.p_fn.x.array[:] = np.asarray(p_cells, dtype=np.float64)
        self.J_fn.x.array[:] = np.asarray(J_cells, dtype=np.float64)
        self.rho_fixed_fn.x.array[:] = np.asarray(rho_fixed_cells, dtype=np.float64)

    def reset_anderson(self):
        self._anderson_hist.clear()

    def solve_mixed_step(self, mix, max_step=None):
        """One Gummel-Newton + Anderson step on the FEM potential.

        Anderson mixing extrapolates a quasi-Newton step from a short
        history of (phi, F) pairs.  The previous implementation capped the
        Anderson step at ``mix * |F|_inf`` which throttled convergence to
        the Picard rate. We instead cap the *total* iterate change at
        ``max_step`` (a trust radius in eV/V0 units) and reject Anderson
        when its predicted residual magnitude grows relative to the
        current ``|F|_inf`` (a sign that the linear extrapolation has
        wandered outside its validity domain).  In that case we fall
        back to Picard at ``mix`` and reset the Anderson history.
        """
        self.problem.solve()
        phi_newton = self.phi_cand.x.array.copy()
        phi_in = self.phi.x.array.copy()
        F = phi_newton - phi_in
        F_norm = float(np.max(np.abs(F))) if F.size else 0.0

        phi_linear = phi_in + mix * F
        hist = self._anderson_hist
        used_anderson = False
        if len(hist) >= 2 and F_norm > 0.0:
            phis = np.array([h[0] for h in hist])
            ress = np.array([h[1] for h in hist])
            dF = ress[1:] - ress[:-1]
            dphi = phis[1:] - phis[:-1]
            try:
                gamma, *_ = np.linalg.lstsq(dF.T, F, rcond=None)
                phi_anderson = phi_linear - (dphi.T + dF.T) @ gamma * mix
                # Estimated residual after the Anderson step (linear model)
                F_pred = F - dF.T @ gamma
                F_pred_norm = float(np.max(np.abs(F_pred)))
                if (np.all(np.isfinite(phi_anderson))
                        and F_pred_norm < F_norm):
                    phi_new = phi_anderson
                    used_anderson = True
                else:
                    phi_new = phi_linear
            except np.linalg.LinAlgError:
                phi_new = phi_linear
        else:
            phi_new = phi_linear

        if max_step is not None and max_step > 0.0:
            delta = phi_new - phi_in
            max_abs = float(np.max(np.abs(delta)))
            if max_abs > max_step:
                phi_new = phi_in + delta * (max_step / max_abs)

        if used_anderson:
            hist.append((phi_in.copy(), F.copy()))
            if len(hist) > self.anderson_depth:
                hist.pop(0)
        else:
            # Anderson fallback to Picard usually means the linear-response
            # extrapolation is breaking down.  Reset history so the next
            # iteration starts from a fresh, locally-linear estimate.
            hist.clear()
            hist.append((phi_in.copy(), F.copy()))

        self.phi.x.array[:] = phi_new
        self.enforce_dirichlet_values(self.phi)
        # ``F_norm`` is the *undamped* fixed-point residual |phi_newton - phi_in|:
        # how far the current potential is from the full Poisson solution of the
        # current density. Unlike the returned damped step (~mix*|F|) it does not
        # shrink when ``mix`` shrinks, so it is the honest convergence metric.
        self.last_F_norm = F_norm
        self.last_used_anderson = bool(used_anderson)
        return float(np.max(np.abs(self.phi.x.array - phi_in)))

    def set_phi_uniform_ramp(self, BC_L, BC_R, axis=0):
        coords = self.V.tabulate_dof_coordinates()
        axis = int(axis)
        if axis < 0 or axis >= coords.shape[1]:
            raise ValueError("axis is out of bounds for FEM coordinates")
        if BC_L is None or BC_R is None:
            self.phi.x.array[:] = 0.0
        else:
            xx = coords[:, axis]
            x0, x1 = xx.min(), xx.max()
            self.phi.x.array[:] = (
                BC_L + (BC_R - BC_L) * (xx - x0) / (x1 - x0 + 1e-30))
        self.enforce_dirichlet_values(self.phi)

    def set_phi_from_atom(self, phi_atom_V, atom_coords, axis=0,
                          BC_L=None, BC_R=None):
        """Initialize phi by 1-D linear interpolation of a per-atom profile.

        The mesh DOF z-coordinate (``coords[:, axis]``) is interpolated
        against ``atom_coords[:, axis] -> phi_atom_V`` (after sorting the
        atoms along the contact axis). For atoms on top of each other in
        z (different x/y), their phi values are averaged before the 1-D
        interpolation is built. This is the right initialiser when warm-
        starting from a previous SCF result whose phi(z) is what we
        actually want to copy into the mesh.

        ``BC_L``/``BC_R`` (when given) override the interpolated values
        at the left/right transport faces so the Dirichlet condition
        is satisfied exactly even if the saved ``phi_atom_V`` did not
        reach the bulk values at the slab edges.
        """
        coords = self.V.tabulate_dof_coordinates()
        axis = int(axis)
        if axis < 0 or axis >= coords.shape[1]:
            raise ValueError("axis is out of bounds for FEM coordinates")
        atom_coords = np.asarray(atom_coords, dtype=float)
        if atom_coords.shape[0] != phi_atom_V.shape[0]:
            raise ValueError(
                f"atom_coords ({atom_coords.shape}) and phi_atom_V "
                f"({phi_atom_V.shape}) length mismatch")
        z_atom = atom_coords[:, axis]
        # Collapse atoms that share the same z (different x,y) to their mean.
        order = np.argsort(z_atom)
        z_sorted = z_atom[order]
        phi_sorted = np.asarray(phi_atom_V, dtype=float)[order]
        # bin by unique z (within 1e-3 A tolerance)
        z_unique, inv = np.unique(np.round(z_sorted, 3), return_inverse=True)
        phi_unique = np.bincount(inv, weights=phi_sorted) / np.bincount(inv)
        z_mesh = coords[:, axis]
        self.phi.x.array[:] = np.interp(z_mesh, z_unique, phi_unique)
        if BC_L is not None and BC_R is not None:
            self.enforce_dirichlet_values(self.phi)

    def set_phi_pn_step(self, BC_L, BC_R, junction_pos, width, axis=0):
        """Initialize phi as a sigmoid centered at ``junction_pos``.

        For heavily doped PN junctions the depletion width is small (often
        sub-atomic at ~1e22 cm^-3). A linear ramp between the two bulk
        contact potentials is therefore a very poor initial guess that
        forces the SCF to walk a large distance through a non-linear
        density-vs-phi mapping. A sigmoid initial guess that drops most of
        the built-in voltage within a small width around the metallurgical
        junction is dramatically closer to the converged SCF answer and
        cuts iteration counts roughly in half.

        Parameters
        ----------
        BC_L, BC_R: float
            Bulk-lead contact potentials at the two transport faces (V0 units
            internally).
        junction_pos: float
            Coordinate of the metallurgical junction along ``axis`` (in
            FEM length units).
        width: float
            Sigmoid width (1/e-fold) along ``axis`` (in FEM length units).
            Choose ~1-2 atomic spacings for heavily doped junctions.
        axis: int
            Transport axis (FEM coordinate component).
        """
        coords = self.V.tabulate_dof_coordinates()
        axis = int(axis)
        if axis < 0 or axis >= coords.shape[1]:
            raise ValueError("axis is out of bounds for FEM coordinates")
        if BC_L is None or BC_R is None:
            self.phi.x.array[:] = 0.0
        else:
            width = float(width)
            if width <= 0.0:
                raise ValueError("width must be positive")
            xx = coords[:, axis]
            # Renormalize the sigmoid so it lands *exactly* on BC_L at
            # the left transport face and BC_R at the right face. The raw
            # sigmoid only asymptotes towards 0 / 1 and leaves a finite
            # jump at the Dirichlet endpoints (e.g. for width=30 A on a
            # 140 A device the sigmoid only reaches ~0.09 at z=0 rather
            # than 0.0, so Dirichlet enforcement created a visible kink).
            # Linear renormalization eliminates that kink and produces a
            # boundary-flat initial guess that matches QATK's electrode-
            # region behaviour without distorting the central PN-step
            # shape.
            x_min = float(xx.min())
            x_max = float(xx.max())
            sig_raw = 1.0 / (1.0 + np.exp(-(xx - float(junction_pos)) / width))
            sig_lo = 1.0 / (1.0 + np.exp(-(x_min - float(junction_pos))/width))
            sig_hi = 1.0 / (1.0 + np.exp(-(x_max - float(junction_pos))/width))
            denom = sig_hi - sig_lo
            if abs(denom) < 1.0e-12:
                sig = np.linspace(0.0, 1.0, xx.size)
            else:
                sig = (sig_raw - sig_lo) / denom
            self.phi.x.array[:] = float(BC_L) + (
                float(BC_R) - float(BC_L)) * sig
        self.enforce_dirichlet_values(self.phi)
