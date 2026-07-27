"""dolfinx FEM 3D vacuum Poisson for the GNR QATK-frame deviation potential.

Solves the screened Poisson for the deviation delta_phi (V) on a box mesh (in
METRES, so everything is SI):

    -eps0 eps_r lap(delta_phi) + eps0 eps_r kappa2 delta_phi
        = rho_C + eps0 eps_r kappa2 delta_phi_prev

weak form  int eps0 eps_r grad(u).grad(v) + eps0 eps_r kappa2 u v dx
         =  int (rho_C + eps0 eps_r kappa2 delta_phi_prev) v dx ,

with HOMOGENEOUS Dirichlet on the z-end (transport) faces and natural (Neumann)
on the transverse faces -- the same operator as the fast-diagonalization solver,
so the QATK-frame fixed point (n = n_ref => rho_C = 0 => delta_phi = 0 =>
phi = phi_qatk) is unchanged; only the discretization differs.

Charge is smeared onto the CG1 nodes with a normalized Slater/Gaussian blob
(int blob dV = 1); the solved potential is sampled back at the atom positions.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree

import ufl
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, mesh, geometry
from dolfinx.fem.petsc import LinearProblem

EPS0 = 8.8541878128e-12; QE = 1.602176634e-19; ANG = 1e-10


class DolfinxDeviationPoisson:
    """FEM solver for the QATK-frame deviation Poisson. Coordinates in Angstrom
    on input (atoms, extent); the mesh is built in metres internally."""

    def __init__(self, extent_A, resolution, atom_coords_A, a_orb_A,
                 *, eps_r=1.0, kappa2=0.0, smear="slater"):
        self.comm = MPI.COMM_WORLD
        ext_m = np.asarray(extent_A, float) * ANG
        self.Lz = float(ext_m[2])
        self.domain = mesh.create_box(
            self.comm, [[0.0, 0.0, 0.0], ext_m.tolist()], list(resolution),
            cell_type=mesh.CellType.tetrahedron)
        self.V = fem.functionspace(self.domain, ("Lagrange", 1))

        # homogeneous Dirichlet on the two z-faces (transport ends)
        def zfaces(x):
            return np.isclose(x[2], 0.0) | np.isclose(x[2], self.Lz)
        zdofs = fem.locate_dofs_geometrical(self.V, zfaces)
        self.bc = fem.dirichletbc(PETSc.ScalarType(0.0), zdofs, self.V)

        # forms (a is constant across SCF iters; only L's source changes)
        u, v = ufl.TrialFunction(self.V), ufl.TestFunction(self.V)
        ee = EPS0 * float(eps_r)
        self.kappa2 = float(kappa2)
        a = ee * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
        if self.kappa2:
            a = a + ee * self.kappa2 * u * v * ufl.dx
        self.ee = ee
        self.rho = fem.Function(self.V)       # RHS coefficient (C/m^3 units)
        self.phi = fem.Function(self.V)
        L = self.rho * v * ufl.dx
        self.problem = LinearProblem(
            a, L, u=self.phi, bcs=[self.bc],
            petsc_options={"ksp_type": "cg", "pc_type": "hypre",
                           "ksp_rtol": 1e-12, "ksp_atol": 1e-16},
            petsc_options_prefix="gnr_dev_poisson_")

        # CG1 node coords (metres) for the source smear and delta_phi_prev term
        self.node_xyz = self.V.tabulate_dof_coordinates()[:, :3]
        self.coords_m = np.asarray(atom_coords_A, float) * ANG
        self._build_smear(a_orb_A * ANG, smear)
        self._build_sampler()

    # ---- atom charge -> CG1 nodal density (normalized blob, int=1) ----
    def _build_smear(self, a_m, smear):
        cut = 6.0 * a_m
        tree = cKDTree(self.node_xyz)
        # per-atom: node indices within cut, and normalized blob weights
        self._smear = []
        if smear == "gauss":
            norm = (2 * np.pi * a_m**2) ** 1.5           # int exp(-r^2/2a^2) dV
            kern = lambda r: np.exp(-0.5 * (r / a_m) ** 2) / norm
        else:                                            # Slater exp(-r/a)
            norm = 8.0 * np.pi * a_m**3                  # int exp(-r/a) dV
            kern = lambda r: np.exp(-r / a_m) / norm
        for R in self.coords_m:
            idx = np.asarray(tree.query_ball_point(R, cut), dtype=int)
            r = np.linalg.norm(self.node_xyz[idx] - R, axis=1)
            self._smear.append((idx, kern(r)))

    def _build_sampler(self):
        self._bb = geometry.bb_tree(self.domain, self.domain.topology.dim)
        pts = self.coords_m
        cands = geometry.compute_collisions_points(self._bb, pts)
        colliding = geometry.compute_colliding_cells(self.domain, cands, pts)
        cells = np.array([colliding.links(i)[0] for i in range(len(pts))], dtype=np.int32)
        self._sample_pts = pts
        self._sample_cells = cells

    def solve(self, dn_atom, dphi_prev_nodes=None):
        """dn_atom: per-atom electron-number excess (n - n_ref). Returns
        (phi_at_atoms [V], phi_nodes [V]) for the semi-implicit prev term."""
        rho_e = np.zeros(self.node_xyz.shape[0])         # electron number density (1/m^3)
        for (idx, w), q in zip(self._smear, dn_atom):
            rho_e[idx] += q * w
        rho_C = (-QE) * rho_e                             # C/m^3
        if self.kappa2 and dphi_prev_nodes is not None:
            self.rho.x.array[:] = rho_C + self.ee * self.kappa2 * dphi_prev_nodes
        else:
            self.rho.x.array[:] = rho_C
        self.problem.solve()
        phi_nodes = self.phi.x.array.copy()
        phi_at = self.phi.eval(self._sample_pts, self._sample_cells).reshape(-1)
        return phi_at, phi_nodes
