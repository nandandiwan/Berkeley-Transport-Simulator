"""Si nanowire adapter around the generic FEM Poisson solver."""
from __future__ import annotations

import numpy as np

from poisson_fem import PoissonFEM, poisson_alpha


def alpha_from_density_scale(length_unit_m=1.0e-10, density_scale_m3=1.0e24):
    return poisson_alpha(length_unit_m, density_scale_m3)


class PoissonFE3D(PoissonFEM):
    """Compatibility wrapper used by the Si nanowire SCF path.

    The FEM solver itself is dimension-independent and lives in
    ``poisson_fem.PoissonFEM``. This class only translates per-atom NEGF
    quantities into normalized DG0 cell densities and exposes Si notebook
    helper names.
    """

    def __init__(self, domain, V_space, Q_space, translator,
                 x_lo=None, x_hi=None, eps_face=1e-6, anderson_depth=10,
                 contact_axis=0):
        coords = V_space.tabulate_dof_coordinates()
        contact_axis = int(contact_axis)
        if contact_axis < 0 or contact_axis >= coords.shape[1]:
            raise ValueError("contact_axis is out of bounds for FEM coordinates")
        if x_lo is None:
            x_lo = float(coords[:, contact_axis].min())
        if x_hi is None:
            x_hi = float(coords[:, contact_axis].max())

        def left_face(x):
            return np.isclose(x[contact_axis], x_lo, atol=eps_face)

        def right_face(x):
            return np.isclose(x[contact_axis], x_hi, atol=eps_face)

        super().__init__(
            domain, V_space, Q_space, left_face, right_face,
            anderson_depth=anderson_depth)
        self.tr = translator
        self.NdNa_fn = self.rho_fixed_fn
        self.contact_axis = contact_axis

    def set_inputs_from_atoms(self, n_atom, p_atom, J_atom, NdNa_atom,
                               smear="gaussian", slater_zeta_per_A=0.8,
                               slater_n_quantum=3, ndna_mode="atoms",
                               rho_fixed_cells=None):
        """Conservatively smear per-atom counts onto DG0 density cells.

        ``smear`` selects the spatial kernel:
          - ``"gaussian"``  (default; legacy behaviour)
          - ``"slater"``    Slater-orbital squared radial profile, isotropic
                            (better physical match to atomic valence density)

        ``ndna_mode``:
          - ``"atoms"`` (default): Gaussian-smear per-atom ``NdNa_atom``
          - ``"cells"``: pass pre-built ``rho_fixed_cells`` (sharp step on
            FEM centres via ``doping_profile_to_cells``)

        Slater parameters default to a sphericalized Si valence
        (``zeta=0.8/A`` ~ 1.5/Bohr, ``n=3``); override for other elements.
        """
        if smear == "gaussian":
            smear_fn = lambda v, signed=True: \
                self.tr.atom_to_fem_density(v, signed=signed)
        elif smear == "slater":
            smear_fn = lambda v, signed=True: \
                self.tr.atom_to_fem_density_slater(
                    v, signed=signed,
                    zeta_per_A=slater_zeta_per_A,
                    n_quantum=slater_n_quantum)
        else:
            raise ValueError(f"unknown smear kernel {smear!r}")

        if ndna_mode == "atoms":
            rho_fixed = smear_fn(NdNa_atom)
        elif ndna_mode == "cells":
            if rho_fixed_cells is None:
                raise ValueError(
                    "ndna_mode='cells' requires rho_fixed_cells")
            rho_fixed = np.asarray(rho_fixed_cells, dtype=np.float64)
            if rho_fixed.size != self.tr.n_cells:
                raise ValueError(
                    f"rho_fixed_cells must have {self.tr.n_cells} entries")
        else:
            raise ValueError(f"unknown ndna_mode {ndna_mode!r}")

        self.set_density_inputs(
            smear_fn(n_atom),
            smear_fn(p_atom),
            smear_fn(J_atom, signed=False),
            rho_fixed,
        )

    def set_inputs_with_external_edd(self, edd_cells_normalized,
                                      NdNa_atom, J_atom=None,
                                      smear="gaussian"):
        """Use an EXTERNALLY computed EDD on FEM cells as the electron source.

        This is the bond-charge-aware path: bypass the per-atom Mulliken
        Gaussian/Slater smearing for the electron density and feed the
        full spatial EDD directly (e.g. interpolated from QATK or computed
        from a basis-function spatial expansion of the density matrix).

        Parameters
        ----------
        edd_cells_normalized : (n_cells,) float
            Electron-difference-density on each DG0 cell, in normalized
            units (physical density / ``density_scale_m3``). Positive
            means excess electrons (subtracted from the source by
            ``- n_fn``).
        NdNa_atom : (n_atoms,) float
            Per-atom doping ions (positive donor, negative acceptor).
            Smeared to FEM cells via the chosen ``smear`` kernel.
        J_atom : optional (n_atoms,) float
            Newton Jacobian dn/dphi per atom (for full-Newton SCF).
        smear : {"gaussian", "slater"}
            Kernel for ``NdNa_atom`` (and ``J_atom``) smearing.

        Returns
        -------
        Updated DG0 functions on the Poisson solver.
        """
        if smear == "gaussian":
            smear_fn = lambda v, signed=True: \
                self.tr.atom_to_fem_density(v, signed=signed)
        elif smear == "slater":
            smear_fn = lambda v, signed=True: \
                self.tr.atom_to_fem_density_slater(v, signed=signed)
        else:
            raise ValueError(f"unknown smear kernel {smear!r}")

        n_cells_arr = np.asarray(edd_cells_normalized, dtype=np.float64)
        if n_cells_arr.size != self.tr.n_cells:
            raise ValueError(
                f"edd_cells must have shape ({self.tr.n_cells},), "
                f"got {n_cells_arr.shape}")
        zero_cells = np.zeros(self.tr.n_cells, dtype=np.float64)
        if J_atom is None:
            J_cells = zero_cells
        else:
            J_cells = smear_fn(J_atom, signed=False)
        self.set_density_inputs(
            n_cells=n_cells_arr,
            p_cells=zero_cells,
            J_cells=J_cells,
            rho_fixed_cells=smear_fn(NdNa_atom),
        )

    def anderson_step(self, mix, max_step=None):
        return self.solve_mixed_step(mix, max_step=max_step), False

    def get_phi_orb(self):
        return self.tr.fem_to_orbital(self.phi)

    def get_phi_atom(self):
        return self.tr.fem_to_atom(self.phi)
