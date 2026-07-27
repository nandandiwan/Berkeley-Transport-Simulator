"""Regional volumetric doping for NEGF-Poisson device simulations."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class DopingBox:
    """Axis-aligned 3D box with a uniform doping concentration.

    Coordinates are in the same units as the device mesh (typically Angstrom).
    Concentration is in cm^-3: positive = n-type (donors), negative = p-type
    (acceptors).
    """

    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    concentration: float  # cm^-3

    def __post_init__(self):
        for i in range(3):
            if self.bounds_min[i] > self.bounds_max[i]:
                raise ValueError(
                    f"bounds_min[{i}]={self.bounds_min[i]} > "
                    f"bounds_max[{i}]={self.bounds_max[i]}")

    @classmethod
    def slab(cls, axis: int, start: float, end: float,
             concentration: float, device_extent: Sequence[float]):
        """Full-cross-section slab along one axis.

        Fills the entire device cross-section in the other two dimensions.
        """
        bmin = [0.0, 0.0, 0.0]
        bmax = list(device_extent)
        bmin[axis] = start
        bmax[axis] = end
        return cls(tuple(bmin), tuple(bmax), concentration)


@dataclass(frozen=True)
class DopingProfile:
    """Collection of doping boxes defining the spatial doping profile.

    Overlapping boxes are additive (e.g. background + implant).
    """

    boxes: list[DopingBox] = field(default_factory=list)

    def __post_init__(self):
        if not isinstance(self.boxes, list):
            object.__setattr__(self, "boxes", list(self.boxes))


def doping_profile_to_atoms(
    profile: DopingProfile,
    atom_coords: np.ndarray,
    atom_volume_m3: float,
) -> np.ndarray:
    """Convert 3D doping boxes to a per-atom NdNa array.

    Parameters
    ----------
    profile : DopingProfile
        Spatial doping specification with axis-aligned boxes.
    atom_coords : ndarray, shape (n_atoms, 3)
        Atom positions in mesh coordinates (Angstrom).
    atom_volume_m3 : float
        Volume assigned to each atom in m^3.

    Returns
    -------
    NdNa_atom : ndarray, shape (n_atoms,)
        Net donor minus acceptor electron count per atom.
        Positive = n-type, negative = p-type.
    """
    atom_coords = np.asarray(atom_coords, dtype=float)
    if atom_coords.ndim == 1:
        atom_coords = atom_coords[:, np.newaxis]
    n_atoms = atom_coords.shape[0]
    ndim = atom_coords.shape[1]

    NdNa = np.zeros(n_atoms, dtype=float)
    for box in profile.boxes:
        bmin = np.asarray(box.bounds_min[:ndim], dtype=float)
        bmax = np.asarray(box.bounds_max[:ndim], dtype=float)
        inside = np.all(
            (atom_coords >= bmin) & (atom_coords <= bmax), axis=1)
        # cm^-3 -> m^-3 is *1e6, then multiply by volume to get count
        NdNa[inside] += box.concentration * 1e6 * atom_volume_m3
    return NdNa


def device_nz_with_dopant_background(
    n_arc_atom: np.ndarray,
    NdNa_atom: np.ndarray,
    z_atom: np.ndarray,
    z_junction: float,
    *,
    n_neutral: float = 4.0,
    junction_window_ang: float = 6.0,
) -> np.ndarray:
    """QATK-matching per-atom n(z) from the electronic arc + ionized dopant.

    For a mid-gap (fully depleted) junction E_F sits in the gap, so there are no
    free carriers and the charge QATK reports is the rigid ionized-dopant
    background:

        n(z) = n_neutral + NdNa(z)          (flat +/- NdNa ends, sign flip at the
                                             metallurgical junction).

    Berkeley's pure electronic contour ("arc"), given QATK's converged H, gives
    ``n_neutral`` at the flat contacts (it MISSES the rigid dopant there, since
    the gap density is phi-invariant) but reproduces QATK across the depletion
    region -- within ~a nm of the junction the built-in potential bends the bands
    and the arc's electronic depletion matches QATK to <0.01 me. So:

      * OUTSIDE the junction window: use ``n_neutral + NdNa`` (rigid dopant; the
        naive arc is screened/neutral here and misses it).
      * INSIDE the junction window: use ``n_arc`` (supplies the smooth p->n
        depletion transition; ``n_neutral + NdNa`` alone is a too-sharp step).

    Validated on ``TB_pn_junction_2e19_ozakiM64`` vs QATK Mulliken:
    max|Δn| = 0.051 me/atom (baseline arc 0.344, "4+NdNa" sharp-step 0.240,
    naive arc+NdNa double-count 0.398). Insensitive to ``junction_window_ang``
    over 4-10 A. The residual 0.05 me is the interface screening of the very
    contact atom (QATK -0.35 me vs bulk -0.40 me), not the junction. No Poisson.

    Parameters
    ----------
    n_arc_atom : ndarray, shape (n_atoms,)
        Per-atom electronic Mulliken from the equilibrium contour (arc).
    NdNa_atom : ndarray, shape (n_atoms,)
        Signed ionized-dopant background per atom (n-type > 0, p-type < 0), e.g.
        from :func:`doping_profile_to_atoms`.
    z_atom : ndarray, shape (n_atoms,)
        Per-atom transport-axis coordinate (Angstrom).
    z_junction : float
        Metallurgical p/n junction coordinate (Angstrom).
    n_neutral : float
        Neutral per-atom electron count (4.0 for Si sp3 valence).
    junction_window_ang : float
        Half-width of the junction blend window (Angstrom); atoms within this of
        ``z_junction`` take the arc value.
    """
    n_arc = np.asarray(n_arc_atom, dtype=float)
    NdNa = np.asarray(NdNa_atom, dtype=float)
    z = np.asarray(z_atom, dtype=float)
    if not (n_arc.shape == NdNa.shape == z.shape):
        raise ValueError(
            f"n_arc_atom {n_arc.shape}, NdNa_atom {NdNa.shape}, z_atom "
            f"{z.shape} must all match")
    n = float(n_neutral) + NdNa
    in_junction = np.abs(z - float(z_junction)) < float(junction_window_ang)
    n[in_junction] = n_arc[in_junction]
    return n


def doping_profile_to_cells(
    profile: DopingProfile,
    cell_coords: np.ndarray,
    *,
    density_scale_m3: float = 1.0e24,
) -> np.ndarray:
    """Evaluate the doping profile *directly* on FEM cell centres.

    Returns Berkeley FEM-normalized volumetric net dopant density (e/cell,
    rescaled by ``density_scale_m3``) sampled at the supplied cell-centre
    coordinates (in mesh units, Angstrom). This is the QATK-style
    representation: a sharp step-function NdNa(r) defined on the FEM grid,
    instead of a per-atom Mulliken count smeared by a Gaussian.

    Empirically this reduces the bulk single-shot Poisson error vs QATK
    from ~26 mV to ~18 mV (the residual ~18 mV is depletion-approximation
    physics, not a translation issue) and removes the per-atom Gaussian
    smearing of the doping step at the metallurgical junction.

    Parameters
    ----------
    profile : DopingProfile
        Spatial doping specification.
    cell_coords : ndarray, shape (n_cells, 3)
        FEM cell-centre coordinates in mesh units (Angstrom).
    density_scale_m3 : float, default 1e24
        Scale used to convert physical e/m^3 to the FEM solver's stored
        volumetric units (matching ``alpha_from_density_scale``).
    """
    cell_coords = np.asarray(cell_coords, dtype=float)
    if cell_coords.ndim != 2 or cell_coords.shape[1] != 3:
        raise ValueError("cell_coords must have shape (n_cells, 3)")
    NdNa = np.zeros(cell_coords.shape[0], dtype=float)
    for box in profile.boxes:
        bmin = np.asarray(box.bounds_min, dtype=float)
        bmax = np.asarray(box.bounds_max, dtype=float)
        inside = np.all(
            (cell_coords >= bmin) & (cell_coords <= bmax), axis=1)
        # cm^-3 -> m^-3 is *1e6, then divide by density_scale to match the
        # FEM solver's stored convention (alpha * NdNa_stored has units
        # consistent with the existing bulk per-atom Gaussian path).
        NdNa[inside] += box.concentration * 1e6 / density_scale_m3
    return NdNa


def doping_profile_to_sites_2d(
    profile: DopingProfile,
    site_coords: np.ndarray,
    a_lat_nm: float,
) -> np.ndarray:
    """Convert doping boxes to per-site NdNa for a 2D lattice model.

    For 2D models the effective volume per site is a_lat^3 (cubic voxel
    with unit depth = a_lat).

    Parameters
    ----------
    profile : DopingProfile
        Spatial doping specification.
    site_coords : ndarray, shape (n_sites, 2) or (n_sites, 3)
        Site positions in nm (same units as a_lat_nm).
    a_lat_nm : float
        Lattice constant in nm.

    Returns
    -------
    NdNa : ndarray, shape (n_sites,)
    """
    site_coords = np.asarray(site_coords, dtype=float)
    if site_coords.ndim == 1:
        site_coords = site_coords[:, np.newaxis]
    n_sites = site_coords.shape[0]
    ndim = site_coords.shape[1]

    # Volume per site: a^3 in m^3 (cubic voxel approximation)
    a_m = a_lat_nm * 1e-9
    site_volume_m3 = a_m ** 3

    NdNa = np.zeros(n_sites, dtype=float)
    for box in profile.boxes:
        bmin = np.asarray(box.bounds_min[:ndim], dtype=float)
        bmax = np.asarray(box.bounds_max[:ndim], dtype=float)
        inside = np.all(
            (site_coords >= bmin) & (site_coords <= bmax), axis=1)
        NdNa[inside] += box.concentration * 1e6 * site_volume_m3
    return NdNa
