"""Bi-directional translator between atomistic (NEGF orbital/atom) and FEM
(dolfinx) grids for the Si nanowire.

Atom -> FEM:  Gaussian smearing of per-atom scalar values onto DG0 cells.
FEM  -> Atom: point evaluation of a dolfinx Function at atom positions.
orbital <-> atom: bincount sum / broadcast via the orbital->atom index map.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from dolfinx import mesh as dmesh
from dolfinx import geometry as dfx_geom


def _simplex_volumes(domain, cells, tdim):
    """Return local simplex measures in mesh coordinate units."""
    domain.topology.create_connectivity(tdim, 0)
    c_to_v = domain.topology.connectivity(tdim, 0)
    x = domain.geometry.x
    vols = np.zeros(len(cells), dtype=np.float64)
    for j, cell in enumerate(cells):
        verts = x[c_to_v.links(int(cell))]
        if tdim == 3:
            a, b, c, d = verts[:4]
            vols[j] = abs(np.linalg.det(np.vstack((b - a, c - a, d - a)))) / 6.0
        elif tdim == 2:
            a, b, c = verts[:3]
            vols[j] = abs(np.cross(b[:2] - a[:2], c[:2] - a[:2])) / 2.0
        elif tdim == 1:
            a, b = verts[:2]
            vols[j] = np.linalg.norm(b - a)
        else:
            vols[j] = 1.0
    return vols


class AtomFEMTranslator:
    def __init__(self, atom_coords_mesh, domain, n_orbitals,
                 orbs_per_atom=None, sigma=None, length_unit_m=1.0e-10,
                 density_scale_m3=1.0e24, verbose=True,
                 physical_atom_volume_m3=None):
        """``physical_atom_volume_m3``: optional override for the *physical*
        volume per atom (e.g. the crystallographic Si volume of 20 A^3/atom).
        When the FEM mesh covers only a sub-region of the periodic unit cell
        (e.g. our QATK PN-junction export has a 1.92x1.92 A^2 transverse
        bounding box but the physical cross-section associated with the 4x4
        transverse k-grid is ~3.86x3.86 A^2 = 14.86 A^2), the mesh-derived
        ``atom_volume_m3 = mesh_volume / n_atoms`` underestimates the
        per-atom volume by a factor of ~4 and the projected FEM volumetric
        charge density comes out ~4x too large, blowing up the Poisson
        phi swing by the same factor. Passing the true physical atom
        volume here renormalises ``atom_to_fem_density`` so the projected
        volumetric density matches the physical reality regardless of the
        mesh transverse aspect ratio.
        """
        self.coords = np.asarray(atom_coords_mesh, dtype=np.float64)
        self.n_atoms = len(self.coords)
        self.n_orbitals = n_orbitals
        self.length_unit_m = float(length_unit_m)
        self.density_scale_m3 = float(density_scale_m3)
        self.physical_atom_volume_m3 = (
            None if physical_atom_volume_m3 is None
            else float(physical_atom_volume_m3))

        # orbital <-> atom map
        if orbs_per_atom is None:
            orbs_per_atom = n_orbitals // self.n_atoms
        if np.isscalar(orbs_per_atom):
            orbs_per_atom = np.full(self.n_atoms, int(orbs_per_atom), dtype=int)
        self._orbs_per_atom = np.asarray(orbs_per_atom, dtype=int)
        assert self._orbs_per_atom.sum() == n_orbitals, \
            f"sum(orbs_per_atom)={self._orbs_per_atom.sum()} != {n_orbitals}"

        self.offsets = np.concatenate(([0], np.cumsum(self._orbs_per_atom)))
        self.orbital_to_atom = np.zeros(n_orbitals, dtype=int)
        for j in range(self.n_atoms):
            self.orbital_to_atom[self.offsets[j]:self.offsets[j+1]] = j

        # Gaussian sigma: median nearest-neighbour distance if unset
        if sigma is None:
            tree = cKDTree(self.coords)
            dd, _ = tree.query(self.coords, k=2)
            sigma = float(np.median(dd[:, 1]))
        self.sigma = sigma

        # cell midpoints (atom -> FEM)
        tdim = domain.topology.dim
        n_cells = domain.topology.index_map(tdim).size_local
        cells = np.arange(n_cells, dtype=np.int32)
        self.cell_mids = dmesh.compute_midpoints(domain, tdim, cells)
        self.n_cells = n_cells
        self.cell_volumes_mesh = _simplex_volumes(domain, cells, tdim)
        self.cell_volumes_m3 = (
            self.cell_volumes_mesh * self.length_unit_m**tdim
        )
        self.mesh_volume_m3 = float(np.sum(self.cell_volumes_m3))
        self.mesh_atom_volume_m3 = self.mesh_volume_m3 / max(self.n_atoms, 1)
        # Effective per-atom volume: physical override if provided, otherwise
        # the mesh-derived value. The atom_to_fem_density projection multiplies
        # its smeared output by mesh_atom_vol/phys_atom_vol so that the
        # projected volumetric charge density matches the physical reality
        # (charge per *physical* atomic volume) rather than the mesh density
        # (charge per *mesh* volume per atom). The two coincide when the FEM
        # mesh exactly tiles the periodic unit cell of the atomic lattice.
        self.atom_volume_m3 = (
            self.physical_atom_volume_m3
            if self.physical_atom_volume_m3 is not None
            else self.mesh_atom_volume_m3)
        self._volumetric_correction = (
            self.mesh_atom_volume_m3 / self.atom_volume_m3)
        self.atom_density_norm = self.atom_volume_m3 * self.density_scale_m3

        # locate atom-containing cells (FEM -> atom)
        bb = dfx_geom.bb_tree(domain, tdim)
        cand = dfx_geom.compute_collisions_points(bb, self.coords)
        coll = dfx_geom.compute_colliding_cells(domain, cand, self.coords)
        self._atom_cells = np.zeros(self.n_atoms, dtype=np.int32)
        nfb = 0
        for i in range(self.n_atoms):
            links = coll.links(i)
            if len(links) > 0:
                self._atom_cells[i] = links[0]
            else:
                d = np.linalg.norm(self.cell_mids - self.coords[i], axis=1)
                self._atom_cells[i] = int(np.argmin(d)); nfb += 1

        if verbose:
            print(f"AtomFEMTranslator: {self.n_atoms} atoms, {self.n_cells} cells, "
                  f"{self.n_orbitals} orb ({self._orbs_per_atom[0]}/atom), "
                  f"sigma={self.sigma:.3f}, atom_norm={self.atom_density_norm:.3e}"
                  + (f" ({nfb} fallback)" if nfb else ""))

    # orbital <-> atom
    def orbitals_to_atoms(self, orbital_vals):
        return np.bincount(self.orbital_to_atom,
                           weights=np.real(orbital_vals),
                           minlength=self.n_atoms)

    def atoms_to_orbitals(self, atom_vals):
        return np.asarray(atom_vals, dtype=np.float64)[self.orbital_to_atom]

    # atom -> FEM (Gaussian smear onto DG0 cells)
    def atom_to_fem(self, atom_values):
        v = np.asarray(atom_values, dtype=np.float64)
        result = np.zeros(self.n_cells); norm = np.zeros(self.n_cells)
        inv_2s2 = 1.0 / (2.0 * self.sigma**2)
        for i in range(self.n_atoms):
            d = self.cell_mids - self.coords[i]
            w = np.exp(-np.sum(d*d, axis=1) * inv_2s2)
            result += w * v[i]; norm += w
        norm[norm == 0] = 1.0
        return result / norm

    def atom_to_fem_density(self, atom_values, signed=True):
        """Conservatively smear per-atom counts to normalized DG0 density.

        ``atom_values`` are counts per atom. The returned cell values are
        normalized volumetric densities, i.e. physical density divided by
        ``density_scale_m3``. The Gaussian smear preserves total charge
        under the DG0 cell-volume integral; the result is then rescaled
        by ``mesh_atom_vol / physical_atom_vol`` so the *volumetric*
        density matches the physical reality even when the FEM mesh
        covers only a sub-region of the periodic atomic unit cell. With
        ``physical_atom_volume_m3=None`` (the default) this correction is
        unity and the legacy behaviour is preserved.
        """
        v = np.asarray(atom_values, dtype=np.float64)
        if len(v) != self.n_atoms:
            raise ValueError(f"expected {self.n_atoms} atom values, got {len(v)}")
        result_m3 = np.zeros(self.n_cells, dtype=np.float64)
        inv_2s2 = 1.0 / (2.0 * self.sigma**2)
        for i in range(self.n_atoms):
            d = self.cell_mids - self.coords[i]
            w = np.exp(-np.sum(d*d, axis=1) * inv_2s2)
            denom = float(np.sum(w * self.cell_volumes_m3))
            if denom <= 0.0:
                continue
            result_m3 += v[i] * w / denom
        if not signed:
            result_m3 = np.maximum(result_m3, 0.0)
        return (result_m3 * self._volumetric_correction
                / self.density_scale_m3)

    def atom_to_fem_density_slater(self, atom_values, signed=True,
                                   zeta_per_A=0.8, n_quantum=3):
        """Same as ``atom_to_fem_density`` but uses a Slater-orbital squared
        radial profile instead of a Gaussian.

        For per-atom EDD-like values (counts of excess electrons), the spatial
        distribution should resemble the radial squared modulus of the
        valence orbitals, not a Gaussian. For Si valence (3s, 3p), the
        radial squared modulus is

            |R_n(r)|^2 ~ r^(2n-2) exp(-2 zeta r)   (normalized so int 4 pi r^2 |R|^2 dr = 1)

        with ``zeta_per_A`` an effective Slater exponent in 1/Angstrom and
        ``n_quantum`` the principal quantum number. Default values
        (zeta=0.8/A ~ 1.5/Bohr, n=3) approximate a sphericalized Si valence
        density (Clementi-Roetti style). The integrated charge per atom is
        preserved exactly under the cell-volume integral.

        Compared to the Gaussian smear, the Slater profile has:
          - no compact support cutoff (decays exponentially for large r)
          - a finite r->0 value (cusp), absent in Gaussian
          - a longer tail at moderate r (3-5 A)

        This better matches the bond-charge / off-site EDD that QATK's
        basis-function expansion produces, eliminating the boundary
        spike that arises from Gaussian's r^(-3) tail truncation against
        cell volumes.
        """
        v = np.asarray(atom_values, dtype=np.float64)
        if len(v) != self.n_atoms:
            raise ValueError(
                f"expected {self.n_atoms} atom values, got {len(v)}")
        result_m3 = np.zeros(self.n_cells, dtype=np.float64)
        two_zeta = 2.0 * float(zeta_per_A)
        n = int(n_quantum)
        # Pre-compute |r| for each cell relative to each atom in a vectorized
        # sweep. n_atoms*n_cells*3 floats; ok for n_atoms <= a few thousand.
        for i in range(self.n_atoms):
            d = self.cell_mids - self.coords[i]
            r = np.linalg.norm(d, axis=1)
            # Radial squared modulus (unnormalized)
            w = (r ** (2 * n - 2)) * np.exp(-two_zeta * r)
            # Avoid pathological zero at r=0 for n>1 (limit -> 0); ok.
            denom = float(np.sum(w * self.cell_volumes_m3))
            if denom <= 0.0:
                continue
            result_m3 += v[i] * w / denom
        if not signed:
            result_m3 = np.maximum(result_m3, 0.0)
        return (result_m3 * self._volumetric_correction
                / self.density_scale_m3)

    def atom_to_fem_density_per_orbital(self, orbital_values,
                                        zetas_per_A=None,
                                        n_quantum_per_shell=None,
                                        signed=True):
        """Smear per-ORBITAL counts using shell-dependent Slater radial
        profiles, then sum.

        For Bassani sp3d5s* (10 orbitals/atom), this is a sphericalized
        spatial density expansion: for each orbital ``i`` we smear its
        population ``n_i`` with the Slater radial squared modulus of its
        shell (s/p/d/s*), preserving the integrated charge.

        Parameters
        ----------
        orbital_values : (N_orbital,) array
            Per-orbital populations (or population deviations from neutral).
        zetas_per_A : sequence of 4 floats
            Slater exponents (1/Ang) for the four Si shells: (s, p, d, s*).
            Default: Clementi-Roetti style (1.6345, 1.4284, 1.0, 0.8) / Bohr,
            converted to /Ang.
        n_quantum_per_shell : sequence of 4 ints
            Principal quantum numbers (s, p, d, s*).
            Default: (3, 3, 3, 4).

        The orbital-to-shell mapping assumes the conventional Bassani
        ordering (s, px, py, pz, dxy, dyz, dxz, dx2-y2, dz2, s*) within
        each atom. If your basis uses a different ordering, pass an
        explicit shell index per orbital via ``shell_per_orbital``.
        """
        v = np.asarray(orbital_values, dtype=np.float64)
        if len(v) != self.n_orbitals:
            raise ValueError(
                f"expected {self.n_orbitals} orbital values, got {len(v)}")
        # Defaults: Clementi-Roetti (1/Bohr -> 1/A divides by 0.529177)
        if zetas_per_A is None:
            zetas_per_A = (1.6345 / 0.529177, 1.4284 / 0.529177,
                           1.0 / 0.529177, 0.8 / 0.529177)
        if n_quantum_per_shell is None:
            n_quantum_per_shell = (3, 3, 3, 4)
        # Default Bassani 10-orbital ordering (s, p*3, d*5, s*)
        shell_index = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2, 3], dtype=int)

        result_m3 = np.zeros(self.n_cells, dtype=np.float64)
        # Pre-compute per-atom r vectors once; we sum over orbitals on each.
        for i in range(self.n_atoms):
            d = self.cell_mids - self.coords[i]
            r = np.linalg.norm(d, axis=1)
            for k_orb_local in range(self._orbs_per_atom[i]):
                k_orb_global = self.offsets[i] + k_orb_local
                shell = shell_index[k_orb_local % len(shell_index)]
                two_zeta = 2.0 * float(zetas_per_A[shell])
                n = int(n_quantum_per_shell[shell])
                w = (r ** (2 * n - 2)) * np.exp(-two_zeta * r)
                denom = float(np.sum(w * self.cell_volumes_m3))
                if denom <= 0.0:
                    continue
                result_m3 += float(v[k_orb_global]) * w / denom
        if not signed:
            result_m3 = np.maximum(result_m3, 0.0)
        return (result_m3 * self._volumetric_correction
                / self.density_scale_m3)

    # FEM -> atom (point eval)
    def fem_to_atom(self, fem_func):
        vals = fem_func.eval(self.coords, self._atom_cells)
        return np.asarray(vals, dtype=np.float64).flatten()

    def fem_to_cells(self, fem_func):
        cells = np.arange(self.n_cells, dtype=np.int32)
        vals = fem_func.eval(self.cell_mids, cells)
        return np.asarray(vals, dtype=np.float64).flatten()

    # compound
    def orbital_to_fem(self, orbital_vals):
        return self.atom_to_fem(self.orbitals_to_atoms(orbital_vals))

    def fem_to_orbital(self, fem_func):
        return self.atoms_to_orbitals(self.fem_to_atom(fem_func))
