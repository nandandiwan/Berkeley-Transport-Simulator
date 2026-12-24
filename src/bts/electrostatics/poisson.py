"""Three-dimensional Poisson FEM with matching periodic faces."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import product
from typing import Callable

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from scipy.constants import angstrom as ANG, elementary_charge as QE, epsilon_0 as EPS0


@dataclass(frozen=True)
class PoissonResult:
    phi_atom: np.ndarray      # potential at each site (V), boundary solution + charge response
    phi_grid: np.ndarray      # total potential on the regular output grid (V)
    phi_screen: np.ndarray    # the charge response alone, at the FEM degrees of freedom
    ramp: np.ndarray          # source-free boundary solution, at the FEM degrees of freedom
    rho: np.ndarray           # smeared source
    residual: float
    net_charge: float         # sum of the site sources (zero at neutrality)


@dataclass(frozen=True)
class DirichletBoundary:
    """Named boundary: selector takes coordinates (3, n); value is in volts."""

    name: str
    selector: Callable[[np.ndarray], np.ndarray]
    value: float | Callable[[np.ndarray], np.ndarray] = 0.0
    interior: bool = False    # True: a metal region; its interior nodes are fixed as well


class FEMPoisson:
    """Volume FEM with periodic DOF identification and optional contact faces.

    Coordinates and spacing are in angstroms. A periodic axis has ``n`` cells
    and excludes its duplicate endpoint from ``phi_grid``; a nonperiodic axis
    has ``n-1`` cells, matching the FD grid convention. ``phi_screen`` contains
    FEM DOFs, including constrained endpoints. Other exterior faces have zero
    normal flux. ``epsilon_r`` is a positive scalar or a callable on cell centers.

    The initial implementation supports scalar first-order elements on a serial
    DOLFINx mesh with matching opposite faces. Supply ``mesh`` for a refined box
    mesh; its extent must match the requested grid. For a structured mesh,
    transverse_axes can instead supply the x and y nodes including endpoints.
    spacing_A then specifies mean spacing. MPI-distributed meshes and
    nonmatching periodic faces are rejected explicitly.
    """

    def __init__(self, grid_shape, spacing_A, coords, *, periodic_axes=(1,),
                 contact_axis=2, boundaries=(), epsilon_r=1.0, widths=None,
                 a_orb=3.0, smear="gauss", readback="point", lam_TF=0.0,
                 neutralizing_background=False, neutrality_tolerance=1e-10,
                 mesh=None, petsc_options=None, transverse_axes=None, warm_start=False):
        from dolfinx import fem, mesh as dmesh
        from mpi4py import MPI

        shape = np.asarray(grid_shape)
        if (shape.shape != (3,) or np.any(shape < 2)
                or np.any(shape != shape.astype(int))):
            raise ValueError("grid_shape must contain three integers >= 2")
        self.shape = tuple(shape.astype(int))
        self.dsp = np.asarray(spacing_A, float)
        if self.dsp.shape != (3,) or not np.all(np.isfinite(self.dsp) & (self.dsp > 0)):
            raise ValueError("spacing_A must contain three finite positive spacings")
        self.periodic_axes = tuple(sorted(set(periodic_axes)))
        if any(a not in (0, 1, 2) for a in self.periodic_axes):
            raise ValueError("periodic axes must be 0, 1, or 2")
        if contact_axis is not None and (contact_axis not in (0, 1, 2)
                                         or contact_axis in self.periodic_axes):
            raise ValueError("contact_axis must be nonperiodic, or None for bulk")
        if smear not in ("gauss", "slater") or readback not in ("point", "avg"):
            raise ValueError("use gauss|slater clouds and point|avg readback")
        if not np.isfinite(lam_TF) or lam_TF < 0:
            raise ValueError("lam_TF must be finite and nonnegative")
        self.contact_axis = contact_axis
        self.periodic_y = 1 in self.periodic_axes
        cells = shape.astype(int) - 1
        cells[list(self.periodic_axes)] += 1
        self.L = cells * self.dsp
        self._tol = 1e-9 * min(self.dsp)
        self.coords = np.array(coords, dtype=float, copy=True).reshape(-1, 3)
        if not np.all(np.isfinite(self.coords)):
            raise ValueError("coordinates must be finite")
        for axis in self.periodic_axes:
            self.coords[:, axis] %= self.L[axis]
        if np.any(self.coords < -self._tol) or np.any(self.coords > self.L + self._tol):
            raise ValueError("sites must lie inside nonperiodic mesh boundaries")
        self.widths = np.broadcast_to(
            float(a_orb) if widths is None else np.asarray(widths, float),
            (len(self.coords),)).copy()
        if not np.all(np.isfinite(self.widths) & (self.widths > 0)):
            raise ValueError("charge widths must be finite and positive")
        self.smear_shape, self.readback = smear, readback
        self.kappa2_A = 1 / lam_TF**2 if lam_TF else 0.0
        self.kappa2 = self.kappa2_A / ANG**2
        self.neutralizing_background = bool(neutralizing_background)
        self.neutrality_tolerance = float(neutrality_tolerance)
        if not np.isfinite(self.neutrality_tolerance) or self.neutrality_tolerance < 0:
            raise ValueError("neutrality_tolerance must be finite and nonnegative")
        self.petsc_options = dict(petsc_options or {
            "ksp_type": "cg", "pc_type": "gamg", "ksp_rtol": 1e-11,
            "ksp_atol": 1e-13, "ksp_max_it": 2000})
        self._structured_mesh = mesh is None
        self.axes = [np.linspace(0., length, n+1) for length, n in zip(self.L, cells)]
        if transverse_axes is not None:
            if mesh is not None or len(transverse_axes) != 2:
                raise ValueError("transverse_axes require a structured grid with x and y nodes")
            for i, axis in enumerate(transverse_axes):
                x = np.array(axis, float, copy=True)
                if (x.shape != self.axes[i].shape or not np.isfinite(x).all()
                        or abs(x[0]) > self._tol or abs(x[-1]-self.L[i]) > self._tol
                        or np.any(np.diff(x) <= self._tol)):
                    raise ValueError("transverse axes must increase from zero to the grid extent")
                x[0], x[-1] = 0., self.L[i]
                self.axes[i] = x
        if mesh is None:
            mesh = dmesh.create_box(MPI.COMM_SELF, [np.zeros(3), self.L], cells,
                                    cell_type=dmesh.CellType.hexahedron)
            if transverse_axes is not None:
                for i in range(2):
                    grid = mesh.geometry.x[:, i]
                    grid[:] = self.axes[i][np.rint(grid/self.dsp[i]).astype(int)]
        if mesh.comm.size != 1:
            raise NotImplementedError("periodic FEM currently requires a serial mesh")
        if mesh.topology.dim != 3 or mesh.geometry.dim != 3:
            raise ValueError("periodic FEM requires a three-dimensional volume mesh")
        if (not np.allclose(mesh.geometry.x.min(axis=0), 0, rtol=0, atol=self._tol)
                or not np.allclose(mesh.geometry.x.max(axis=0), self.L,
                                   rtol=0, atol=self._tol)):
            raise ValueError("mesh bounding box must match grid_shape and spacing_A")
        self.mesh = mesh
        self.V = fem.functionspace(mesh, ("Lagrange", 1))
        self.dofX = self.V.tabulate_dof_coordinates()
        self.ndof = len(self.dofX)
        self._build_constraints()
        self._build_operators(epsilon_r)
        self._build_boundaries(boundaries)
        self._solvers = {}
        self._background_cache = None
        self._screen_guess = {} if warm_start else None
        self._ghost_rho = None
        self._atom_cells = self._locate(self.coords)
        self._grid_dofs = None
        if self._structured_mesh:
            # The requested grid is a subset of the Q1 nodes, including periodic faces.
            indices = np.column_stack([np.searchsorted(axis, x-self._tol)
                                       for axis, x in zip(self.axes, self.dofX.T)])
            self._node_indices = indices
            keep = np.all((indices >= 0) & (indices < np.asarray(self.shape)), axis=1)
            linear = np.ravel_multi_index(indices[keep].T, self.shape)
            if (any(np.max(abs(axis[j]-x)) > self._tol
                    for axis, j, x in zip(self.axes, indices.T, self.dofX.T))
                    or len(linear) != np.prod(self.shape)
                    or len(np.unique(linear)) != np.prod(self.shape)):
                raise ValueError("structured FEM nodes do not match the output grid")
            self._grid_dofs = np.empty(np.prod(self.shape), dtype=np.intp)
            self._grid_dofs[linear] = np.flatnonzero(keep)
        else:
            grid = np.meshgrid(*(np.arange(n) * h for n, h in zip(self.shape, self.dsp)),
                               indexing="ij")
            self._grid_points = np.column_stack([g.ravel() for g in grid])
            self._grid_cells = self._locate(self._grid_points)
        self._field = fem.Function(self.V)

    def _build_constraints(self):
        if not self.periodic_axes:
            self._group = np.arange(self.ndof)
            self.n_reduced = self.ndof
            self._P = sparse.eye(self.ndof, format="csr")
            return
        canonical = self.dofX.copy()
        for axis in self.periodic_axes:
            high = np.isclose(canonical[:, axis], self.L[axis], rtol=0, atol=self._tol)
            canonical[high, axis] = 0.0
        distance, masters = cKDTree(self.dofX).query(canonical)
        if np.any(distance > self._tol):
            raise ValueError("opposite periodic mesh faces must have matching DOFs")
        _, self._group = np.unique(masters, return_inverse=True)
        self.n_reduced = int(self._group.max()) + 1
        self._P = sparse.csr_matrix((np.ones(self.ndof),
                                    (np.arange(self.ndof), self._group)),
                                   shape=(self.ndof, self.n_reduced))

    @staticmethod
    def _csr(matrix):
        indptr, indices, values = matrix.getValuesCSR()
        result = sparse.csr_matrix((values.copy(), indices.copy(), indptr.copy()),
                                   shape=matrix.getSize())
        matrix.destroy()
        return result

    def _build_operators(self, epsilon_r):
        import ufl
        from dolfinx import fem
        import dolfinx.fem.petsc as fp

        eps = fem.Function(fem.functionspace(self.mesh, ("DG", 0)))
        if callable(epsilon_r):
            eps.interpolate(epsilon_r)
        else:
            eps.x.array[:] = float(epsilon_r)
        if not np.all(np.isfinite(eps.x.array) & (eps.x.array > 0)):
            raise ValueError("epsilon_r must be finite and positive in every cell")
        self.epsilon_r = eps
        u, v = ufl.TrialFunction(self.V), ufl.TestFunction(self.V)
        matrices = []
        for form in (eps * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx,
                     u * v * ufl.dx):
            matrix = fp.assemble_matrix(fem.form(form))
            matrix.assemble()
            matrices.append(self._csr(matrix))
        stiffness, self._mass = matrices
        if self.periodic_axes:
            self._K = (self._P.T @ stiffness @ self._P).tocsr()
            self._M = (self._P.T @ self._mass @ self._P).tocsr()
        else:
            self._K, self._M = stiffness, self._mass
        self.volume_weights = np.asarray(self._mass.sum(axis=1)).ravel()
        self.volume = float(self.volume_weights.sum())
        self._reduced_weights = np.asarray(self._P.T @ self.volume_weights).ravel()

    def _build_boundaries(self, boundaries):
        from dolfinx import fem, mesh as dmesh

        boundaries = list(boundaries)
        if self.contact_axis is not None:
            a = self.contact_axis
            for name, end in (("source", 0.0), ("drain", self.L[a])):
                boundaries.append(DirichletBoundary(
                    name, lambda x, a=a, end=end: np.isclose(
                        x[a], end, rtol=0, atol=self._tol)))
        if not self._structured_mesh:
            self.mesh.topology.create_connectivity(2, 3)
            exterior = dmesh.exterior_facet_indices(self.mesh.topology)
            exterior_dofs = fem.locate_dofs_topological(self.V, 2, exterior)
        self._boundaries = {}
        for bc in boundaries:
            if bc.name in self._boundaries:
                raise ValueError(f"duplicate boundary name {bc.name!r}")
            dofs = fem.locate_dofs_geometrical(self.V, bc.selector)
            if not len(dofs):
                raise ValueError(f"boundary {bc.name!r} selects no mesh DOFs")
            if not bc.interior:
                if self._structured_mesh:
                    x = self.dofX[dofs]
                    on_face = np.any((x <= self._tol) | (x >= self.L - self._tol), axis=1)
                else:
                    on_face = np.isin(dofs, exterior_dofs)
                if not on_face.all():
                    raise ValueError(f"boundary {bc.name!r} selects interior DOFs")
            self._boundaries[bc.name] = (dofs, bc.value)
        self._fixed = np.unique(np.concatenate([
            self._group[dofs] for dofs, _ in self._boundaries.values()
        ])).astype(np.int32) if self._boundaries else np.empty(0, dtype=np.int32)

    def _boundary_vector(self, v_span, boundary_values):
        values = dict(boundary_values or {})
        if not np.isfinite(v_span):
            raise ValueError("v_span must be finite")
        if self.contact_axis is None and v_span != 0:
            raise ValueError("a bulk periodic cell cannot have a source/drain bias")
        unknown = values.keys() - self._boundaries.keys()
        if unknown:
            raise ValueError(f"unknown boundaries: {sorted(unknown)}")
        lower = np.full(self.n_reduced, np.inf)
        upper = np.full(self.n_reduced, -np.inf)
        for name, (dofs, default) in self._boundaries.items():
            value = values.get(name, default)
            value = value(self.dofX[dofs].T) if callable(value) else value
            value = np.broadcast_to(np.asarray(value, float), (len(dofs),)).copy()
            if name == "drain":
                value += v_span
            if not np.all(np.isfinite(value)):
                raise ValueError("Dirichlet values must be finite")
            np.minimum.at(lower, self._group[dofs], value)
            np.maximum.at(upper, self._group[dofs], value)
        if np.any(upper[self._fixed] - lower[self._fixed] > 1e-10):
            raise ValueError("conflicting Dirichlet values at a shared or periodic DOF")
        result = np.zeros(self.n_reduced)
        result[self._fixed] = lower[self._fixed]
        return result

    def _cloud_values(self, centers, widths, points):
        tree = cKDTree(points)
        rows, cols, data = [], [], []
        for atom, (center, width) in enumerate(zip(centers, widths)):
            cutoff = (4.5 if self.smear_shape == "gauss" else 6.0) * width
            ranges = [range(-int(np.ceil(cutoff / self.L[a])) - 1,
                            int(np.ceil(cutoff / self.L[a])) + 2)
                      if a in self.periodic_axes else (0,) for a in range(3)]
            for image in product(*ranges):
                c = center + np.asarray(image) * self.L
                indices = np.asarray(tree.query_ball_point(c, cutoff + self._tol), dtype=int)
                if not len(indices):
                    continue
                r = np.linalg.norm(points[indices] - c, axis=1) / width
                g = np.exp(-0.5 * r*r) if self.smear_shape == "gauss" else np.exp(-r)
                rows.extend([atom] * len(indices))
                cols.extend(indices)
                data.extend(g)
        return sparse.csr_matrix((data, (rows, cols)), shape=(len(centers), len(points)))

    def _normalized_clouds(self, coords, widths):
        clouds = self._cloud_values(coords, widths, self.dofX)
        # Identified endpoints must carry identical source values, including cutoffs.
        if self.periodic_axes:
            counts = np.asarray(self._P.sum(axis=0)).ravel()
            clouds = clouds @ self._P @ sparse.diags(1 / counts) @ self._P.T
        norms = np.asarray(clouds @ self.volume_weights).ravel()
        if np.any(norms <= 0):
            raise ValueError("mesh is too coarse to resolve a charge cloud")
        return (sparse.diags(1 / norms) @ clouds).tocsr()

    @cached_property
    def _cloud(self):
        # Extended contacts supply the padded clouds directly, before the first solve.
        return self._normalized_clouds(self.coords, self.widths)

    def fixed_charge_density(self, positions, charge_e, widths):
        """Electron-equivalent density to add to smear(), for off-site fixed charges.

        Positions and widths are in angstroms. A positive physical charge in
        units of e contributes negative electron-equivalent density.
        """
        points = np.array(positions, float, copy=True)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("expected finite (N,3) fixed-charge positions")
        for axis in self.periodic_axes:
            points[:, axis] %= self.L[axis]
        if np.any(points < 0) or np.any(points > self.L):
            raise ValueError("fixed charge lies outside the mesh")
        w = np.broadcast_to(np.asarray(widths, float), (len(points),))
        q = np.broadcast_to(np.asarray(charge_e, float), (len(points),))
        if not np.isfinite([w, q]).all() or np.any(w <= 0):
            raise ValueError("expected finite charges and positive widths")
        return -(self._normalized_clouds(points, w).T @ q)

    def set_contact_profiles(self, left, right):
        """Harmonic extension of bulk face profiles; v_span is added to the drain."""
        from scipy.interpolate import RegularGridInterpolator

        if self.contact_axis is None:
            raise ValueError("bulk cells have no source/drain faces")
        axes = [a for a in range(3) if a != self.contact_axis]
        shape = tuple(self.shape[a] for a in axes)
        for name, profile in (("source", left), ("drain", right)):
            data = np.asarray(profile, float)
            if data.shape != shape or not np.all(np.isfinite(data)):
                raise ValueError(f"contact profiles must be finite with shape {shape}")
            grids = []
            for dim, axis in enumerate(axes):
                grid = self.axes[axis][:self.shape[axis]]
                if axis in self.periodic_axes:
                    grid = np.r_[grid, self.L[axis]]
                    data = np.concatenate([data, np.take(data, [0], axis=dim)], axis=dim)
                grids.append(grid)
            interpolator = RegularGridInterpolator(grids, data)
            dofs, _ = self._boundaries[name]
            self._boundaries[name] = (dofs, lambda x, interp=interpolator:
                                     interp(np.clip(x[axes].T, 0, self.L[axes])))
        self._background_cache = None

    def extend_contact_charge(self, ghost_coords, ghost_sources, padding_planes, ghost_widths=None,
                              *, repeat_sites=None):
        """Include reservoir tails with clouds normalized before domain restriction.

        The default structured mesh and point readback are required. Quadrature
        on the padded Q1 mesh preserves the normalization used in periodic leads.
        With repeat_sites each ghost carries its associated device site's charge.
        """
        if (not self._structured_mesh or self.contact_axis not in (None, 2)
                or 2 in self.periodic_axes or self.readback != "point"):
            raise NotImplementedError("reservoir tails require a structured z-contact mesh and point readback")
        ghosts = np.asarray(ghost_coords, float)
        source = np.asarray(ghost_sources, float)
        widths = np.asarray(ghost_widths, float)
        if (source.ndim != 1 or ghosts.shape != (source.size, 3)
                or widths.shape != source.shape or np.any(widths <= 0)
                or not np.all(np.isfinite(ghosts)) or not np.all(np.isfinite(source))
                or not np.all(np.isfinite(widths)) or padding_planes < 1
                or int(padding_planes) != padding_planes):
            raise ValueError("finite ghost coordinates, sources, widths and positive padding are required")
        widths = np.r_[self.widths, widths]
        cutoff = (4.5 if self.smear_shape == "gauss" else 6.0)*widths.max()
        pad = max(int(padding_planes), int(np.ceil(2*cutoff/self.dsp[2]))+2)
        axes = self.axes.copy()
        axes[2] = np.arange(-pad, self.shape[2]+pad)*self.dsp[2]
        grid = np.meshgrid(*axes, indexing="ij")
        points = np.column_stack([g.ravel() for g in grid])
        weights = []
        for values in axes:
            widths_cell = np.diff(values)
            w = .5*(np.r_[0., widths_cell] + np.r_[widths_cell, 0.])
            weights.append(w)
        volume_weights = np.einsum("i,j,k->ijk", *weights).ravel()
        cloud = self._cloud_values(np.concatenate([self.coords, ghosts]), widths, points)
        norms = np.asarray(cloud @ volume_weights).ravel()
        if np.any(norms <= 0):
            raise ValueError("padded mesh does not resolve every reservoir cloud")
        indices = self._node_indices.copy()
        indices[:, 2] += pad
        columns = np.ravel_multi_index(indices.T, tuple(len(a) for a in axes))
        restricted = (sparse.diags(1/norms) @ cloud[:, columns]).tocsr()
        self._cloud = restricted[:len(self.coords)]
        tails = restricted[len(self.coords):]
        if repeat_sites is None:
            self._ghost_rho = np.asarray(tails.T @ source).ravel()
        else:
            sites = np.asarray(repeat_sites)
            if (sites.shape != source.shape or sites.dtype.kind not in "iu"
                    or np.any(sites < 0) or np.any(sites >= len(self.coords))):
                raise ValueError("repeat_sites needs one device site index per ghost")
            repeat = sparse.csr_matrix((np.ones(len(sites)), (sites, np.arange(len(sites)))),
                                       shape=(len(self.coords), len(sites)))
            self._cloud += repeat @ tails
            self._ghost_rho = None

    def _locate(self, points):
        from dolfinx.geometry import bb_tree, compute_collisions_points, compute_colliding_cells

        if not hasattr(self, "_tree"):
            self._tree = bb_tree(self.mesh, 3)
        candidates = compute_collisions_points(self._tree, points)
        cells = compute_colliding_cells(self.mesh, candidates, points)
        if any(not len(cells.links(i)) for i in range(len(points))):
            raise ValueError("sampling point lies outside the FEM mesh")
        return np.array([cells.links(i)[0] for i in range(len(points))], dtype=np.int32)

    def _evaluate(self, field, points, cells):
        self._field.x.array[:] = self._array(field, self.ndof, "FEM field")
        return self._field.eval(points, cells).ravel().copy()

    @staticmethod
    def _array(values, size, name):
        a = np.asarray(values, float)
        if a.shape != (size,) or not np.all(np.isfinite(a)):
            raise ValueError(f"{name} must have shape ({size},) and finite values")
        return a

    def smear(self, source):
        rho = np.asarray(self._cloud.T @ self._array(source, len(self.coords), "source"))
        return rho if self._ghost_rho is None else rho + self._ghost_rho

    def onsite(self, potential):
        if self.readback == "avg":
            return np.asarray(self._cloud @ (self._mass @ self._array(
                potential, self.ndof, "FEM field"))).ravel()
        return self._evaluate(potential, self.coords, self._atom_cells)

    def to_grid(self, field):
        if self._grid_dofs is not None:
            return self._array(field, self.ndof, "FEM field")[self._grid_dofs].reshape(self.shape)
        return self._evaluate(field, self._grid_points, self._grid_cells).reshape(self.shape)

    def _get_solver(self, kappa):
        from petsc4py import PETSc

        if kappa not in self._solvers:
            a = (self._K + kappa * self._M).tocsr() if kappa else self._K.copy()
            a.sort_indices()
            matrix = PETSc.Mat().createAIJ(size=a.shape, csr=(
                a.indptr.astype(PETSc.IntType), a.indices.astype(PETSc.IntType), a.data),
                comm=self.mesh.comm)
            matrix.assemble()
            if len(self._fixed):
                matrix.zeroRowsColumns(self._fixed, diag=1.0)
            null = None
            if not len(self._fixed) and kappa == 0:
                null = PETSc.NullSpace().create(constant=True, comm=self.mesh.comm)
                matrix.setNullSpace(null)
            ksp = PETSc.KSP().create(self.mesh.comm)
            ksp.setOperators(matrix)
            prefix = f"bts_periodic_{id(self)}_{len(self._solvers)}_"
            opts = PETSc.Options()
            ksp.setOptionsPrefix(prefix)
            for key, value in self.petsc_options.items():
                opts[prefix + key] = value
            try:
                ksp.setFromOptions()
            finally:
                for key in self.petsc_options:
                    del opts[prefix + key]
            self._solvers[kappa] = (matrix, ksp, null)
        return self._solvers[kappa]

    def _linear_solve(self, load, kappa, boundary=None, *, warm=True):
        matrix, ksp, null = self._get_solver(kappa)
        if boundary is None:
            rhs = load.copy()
            rhs[self._fixed] = 0.
        else:
            rhs = load - self._K @ boundary
            if kappa:
                rhs -= kappa * (self._M @ boundary)
            rhs[self._fixed] = boundary[self._fixed]
        b, x = matrix.createVecRight(), matrix.createVecRight()
        try:
            b.array[:] = rhs
            if null is not None:
                null.remove(b)  # Only roundoff remains after the compatibility check.
            if self._screen_guess is not None:
                guess = self._screen_guess.get(kappa) if warm and boundary is None else None
                ksp.setInitialGuessNonzero(guess is not None)
                if guess is not None:
                    x.array[:] = guess
            ksp.solve(b, x)
            if ksp.getConvergedReason() <= 0:
                raise RuntimeError(f"periodic FEM linear solve failed: {ksp.getConvergedReason()}")
            values = x.array_r.copy()
            self.linear_iterations = ksp.getIterationNumber()
            self.linear_residual = ksp.getResidualNorm()
        finally:
            b.destroy()
            x.destroy()
        if not len(self._fixed):
            values -= self._reduced_weights @ values / self.volume
        if warm and self._screen_guess is not None and boundary is None:
            self._screen_guess[kappa] = values
        return values

    def _background(self, v_span, boundary_values):
        g = self._boundary_vector(v_span, boundary_values)
        if self._background_cache is None or not np.array_equal(g, self._background_cache[0]):
            background = self._linear_solve(np.zeros(self.n_reduced), 0.0, g)
            self._background_cache = (g.copy(), background)
        return self._background_cache[1]

    @property
    def supports_physical_residual(self):
        return True

    def solve(self, src, v_span=0.0, phi_prev=None, *, boundary_values=None):
        """Solve for net electron-equivalent site charges; positive means electrons."""
        return self.solve_density(self.smear(src), v_span, phi_prev,
                                  boundary_values=boundary_values)

    def solve_unpreconditioned(self, src, v_span=0.0, *, boundary_values=None):
        return self.solve_density(self.smear(src), v_span, boundary_values=boundary_values,
                                  precondition=False)

    @cached_property
    def _point_sampler(self):
        """Q1 interpolation on the physical, possibly nonuniform structured mesh."""
        if self._grid_dofs is None:
            raise NotImplementedError("point adjoint needs the structured hexahedral mesh")
        lo = [np.clip(np.searchsorted(axis, x)-1, 0, len(axis)-2)
              for axis, x in zip(self.axes, self.coords.T)]
        t = [(x-axis[i])/(axis[i+1]-axis[i]) for x, axis, i in zip(self.coords.T, self.axes, lo)]
        # The interpolation cell can end on the periodic image, absent from phi_grid.
        nodes = np.empty(tuple(map(len, self.axes)), dtype=np.intp)
        nodes[tuple(self._node_indices.T)] = np.arange(self.ndof)
        cols, values = [], []
        for corner in product((0, 1), repeat=3):
            cols.append(nodes[tuple(i+b for i, b in zip(lo, corner))])
            values.append(np.prod([u if b else 1-u for u, b in zip(t, corner)], axis=0))
        rows = np.tile(np.arange(len(self.coords)), 8)
        return sparse.csr_matrix((np.concatenate(values), (rows, np.concatenate(cols))),
                                 shape=(len(self.coords), self.ndof))

    def screening_matrices(self, max_nodes=12000):
        """Project the FEM stiffness and site map for potential prediction only.

        Zero increments at fixed nodes, including interior gates, preserve the
        electrostatic constraints. Periodic faces share the same coarse unknowns.
        """
        if self._grid_dofs is None or not len(self._fixed):
            raise ValueError("screening needs a structured mesh with a Dirichlet reference")
        if max_nodes < 27:
            raise ValueError("at least 27 nodes are needed for a 3D predictor")
        shape = np.array(self.shape)
        while np.prod(shape) > max_nodes:
            i = shape.argmax()
            shape[i] = max(3, (shape[i]+1)//2)

        # Linear hat functions on a subset of the original physical nodes.
        coarse, factors = [], []
        for i, (axis, n) in enumerate(zip(self.axes, shape)):
            periodic = i in self.periodic_axes
            indices = np.rint(np.linspace(0, len(axis)-1, n+periodic)).astype(int)
            knots = axis[indices]
            x = axis[:self.shape[i]]
            j = np.searchsorted(knots, x).clip(1, len(knots)-1)
            t = (x-knots[j-1])/(knots[j]-knots[j-1])
            mat = sparse.csr_matrix((np.r_[1-t, t], (np.tile(np.arange(len(x)), 2),
                                                       np.r_[j-1, j % n])), shape=(len(x), n))
            mat.eliminate_zeros()
            factors.append(mat)
            coarse.append(indices[:n])
        lift = sparse.kron(sparse.kron(*factors[:2], format="csr"), factors[2], format="csr")
        order = self._group[self._grid_dofs]
        active = np.ones(self.n_reduced, bool)
        active[self._fixed] = False
        keep = active[order.reshape(self.shape)[np.ix_(*coarse)]].ravel()
        lift = lift[np.argsort(order)][:, keep].multiply(active[:, None]).tocsr()
        lift.eliminate_zeros()
        stiffness = (EPS0*ANG/QE) * (lift.T @ (self._K @ lift))
        projection = self._P @ lift
        # The source is smeared even when readback samples a point at each site.
        deposition = (self._cloud @ (self._mass.T @ projection)).T
        interpolation = (self._point_sampler @ projection if self.readback == "point"
                         else deposition.T)
        return stiffness.tocsr(), interpolation.tocsr(), deposition.tocsr()

    def site_response(self, vector, *, adjoint=False):
        """Apply d(phi_atom)/d(electron count) or its transpose at fixed boundaries."""
        if not len(self._fixed):
            raise NotImplementedError("site response needs a Dirichlet reference")
        x = self._array(vector, len(self.coords), "site direction")
        # Deposition and readback are different operators for point sampling.
        if adjoint and self.readback == "point":
            load = self._point_sampler.T @ x
        else:
            load = self._mass @ (self._cloud.T @ x)
        solution = self._linear_solve(self._P.T @ load, 0., warm=False)
        field = (-QE / (EPS0 * ANG)) * (self._P @ solution)
        if adjoint:
            return self._cloud @ (self._mass.T @ field)
        return self.onsite(field)

    def solve_density(self, density, v_span=0.0, phi_prev=None, *,
                      boundary_values=None, precondition=True):
        """Solve from electron-equivalent density (A^-3) at full FEM DOFs.

        This entry point also supports grid/k·p charge mappers. ``phi_prev`` is
        the previous screening field, excluding the harmonic boundary solution.
        ``boundary_values`` overrides named Dirichlet values; ``v_span`` is added
        to the drain value. Bulk cells require neutrality unless an explicit
        uniform compensating background was enabled at construction.
        """
        rho = self._array(density, self.ndof, "density").copy()
        net = float(self.volume_weights @ rho)
        if not len(self._fixed):
            scale = float(self.volume_weights @ np.abs(rho))
            if (abs(net) > self.neutrality_tolerance + 1e-10 * scale
                    and not self.neutralizing_background):
                raise ValueError("periodic/Neumann Poisson requires neutral total charge; "
                                 "request neutralizing_background explicitly if intended")
            rho -= net / self.volume
        kappa = self.kappa2_A if precondition else 0.0
        load = (-QE / (EPS0 * ANG)) * np.asarray(self._P.T @ (self._mass @ rho))
        if kappa and phi_prev is not None:
            prev = self._array(phi_prev, self.ndof, "phi_prev").copy()
            if not len(self._fixed):
                prev -= self.volume_weights @ prev / self.volume
            load += kappa * np.asarray(self._P.T @ (self._mass @ prev))
        background = self._background(v_span, boundary_values)
        screen = self._linear_solve(load, kappa)
        full_screen = np.asarray(self._P @ screen)
        total = np.asarray(self._P @ (screen + background))
        return PoissonResult(
            phi_atom=self.onsite(total), phi_grid=self.to_grid(total),
            phi_screen=full_screen, ramp=np.asarray(self._P @ background),
            rho=self.to_grid(rho), residual=float(self.linear_residual), net_charge=net)
