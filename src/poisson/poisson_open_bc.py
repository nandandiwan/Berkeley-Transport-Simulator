"""Σ-inspired open (Robin) Poisson contacts at the transport faces.

QATK attaches semi-infinite leads via ``Σ`` at the CR outer principal layer;
Berkeley's default FEM uses hard Dirichlet on the mesh faces, which forces
φ to jump at the surface and produces spurious slopes in the extension zones.

Robin contacts mimic a bulk lead response::

    ε ∂φ/∂n + g (φ - φ_bulk) = 0

with ``g = ε_r / L_eff``.  ``L_eff`` is taken from either:

* ``debye`` — classical Debye length in the doped lead (default fallback);
* ``sigma`` — ``2π ℏ v / Tr(Γ(E_F))`` from a Sancho/Recursion lead ``Σ`` at
  the device Fermi level (QATK-aligned open boundary scale).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from recursion_self_energy import RecursionSelfEnergyLead


@dataclass(frozen=True)
class RobinContact:
    """Robin data for one transport face (φ in V/V0 units)."""

    phi_ref_V0: float
    conductance: float
    """``g`` in weak-form units: added as ``g * u * v`` on the face integral."""


def debye_length_angstrom(
    n_cm3: float,
    *,
    eps_r: float = 11.7,
    kT_eV: float = 0.025852,
) -> float:
    """Debye length (Å) for ``|n_cm3|`` carrier concentration."""
    eps0 = 8.8541878128e-12
    n_m3 = abs(float(n_cm3)) * 1.0e6
    if n_m3 <= 0.0:
        return 1.0e6
    kT_J = float(kT_eV) * 1.602176634e-19
    q = 1.602176634e-19
    L_m = np.sqrt(eps0 * float(eps_r) * kT_J / (q * q * n_m3))
    return float(L_m / 1.0e-10)


def robin_conductance(eps_r: float, length_angstrom: float) -> float:
    """``g = ε_r / L`` for the normalized FEM weak form."""
    L = max(float(length_angstrom), 1.0e-6)
    return float(eps_r) / L


def _promote_lead_blocks(blocks):
    H00_k, H01_raw, H10_raw, S00_k, S01_raw, S10_raw = blocks
    return (
        np.asarray(H00_k, dtype=np.complex128),
        np.asarray(H10_raw, dtype=np.complex128),
        np.asarray(H01_raw, dtype=np.complex128),
        np.asarray(S00_k, dtype=np.complex128),
        np.asarray(S10_raw, dtype=np.complex128),
        np.asarray(S01_raw, dtype=np.complex128),
    )


def gamma_trace_at_ef(
    blocks,
    *,
    phi_bulk_V: float,
    Ef_eV: float,
    kweights: np.ndarray | None = None,
    eta_eV: float = 1.0e-4,
) -> float:
    """``Tr(Γ)`` averaged over k at ``E = E_F + i η`` (eV)."""
    H00_k, H01_k, H10_k, S00_k, S01_k, S10_k = _promote_lead_blocks(blocks)
    n_k = H00_k.shape[0]
    kw = np.ones(n_k, dtype=float) / n_k if kweights is None else np.asarray(
        kweights, dtype=float)
    kw = kw / np.sum(kw)
    phi = float(phi_bulk_V)
    z = complex(float(Ef_eV), float(eta_eV))
    total = 0.0
    for ik in range(n_k):
        lead = RecursionSelfEnergyLead(
            H00=H00_k[ik] - phi * S00_k[ik],
            H01=H01_k[ik] - phi * S01_k[ik],
            H10=H10_k[ik] - phi * S10_k[ik],
            S00=S00_k[ik], S01=S01_k[ik], S10=S10_k[ik],
            eta=0.0, max_iter=400, tol=1.0e-12,
        )
        sigma = lead.self_energy(z, side="right")
        gamma = 1.0j * (sigma - sigma.conj().T)
        total += float(kw[ik]) * float(np.real(np.trace(gamma)))
    return max(total, 1.0e-12)


def sigma_screening_length_angstrom(gamma_trace_eV: float) -> float:
    """Map ``Tr(Γ(E_F))`` (eV) to an effective screening length (Å)."""
    hbar_eV_s = 6.582119569e-16
    v_ang_s = 1.0e10
    return float(2.0 * np.pi * hbar_eV_s * v_ang_s / max(float(gamma_trace_eV), 1.0e-12))


def robin_contacts_from_data(
    data,
    *,
    phi_L_V: float,
    phi_R_V: float,
    eps_r: float = 11.7,
    concentration_cm3: float = 2.0e19,
    mode: str = "sigma",
) -> tuple[RobinContact, RobinContact]:
    """Build L/R Robin contacts for a ``QuantumATKTBData`` PN export."""
    from negf_functions import V0
    from si_data import lead_principal_layer_blocks_kresolved

    phi_L_V0 = float(phi_L_V) / V0
    phi_R_V0 = float(phi_R_V) / V0
    Ef = float(data.fermi_level_eV or 0.0)

    if mode == "debye":
        L_L = debye_length_angstrom(-concentration_cm3, eps_r=eps_r)
        L_R = debye_length_angstrom(concentration_cm3, eps_r=eps_r)
        return (
            RobinContact(phi_L_V0, robin_conductance(eps_r, L_L)),
            RobinContact(phi_R_V0, robin_conductance(eps_r, L_R)),
        )

    if mode != "sigma":
        raise ValueError(f"unknown robin mode {mode!r}")

    kres = lead_principal_layer_blocks_kresolved(data)
    if kres is None:
        raise ValueError("sigma Robin requires k-resolved lead blocks")
    blocks, kweights = kres
    gL = gamma_trace_at_ef(
        blocks["L"], phi_bulk_V=phi_L_V, Ef_eV=Ef, kweights=kweights)
    gR = gamma_trace_at_ef(
        blocks["R"], phi_bulk_V=phi_R_V, Ef_eV=Ef, kweights=kweights)
    L_sig_L = sigma_screening_length_angstrom(gL)
    L_sig_R = sigma_screening_length_angstrom(gR)
    pl = float(data.metadata.get("equivalent_electrode_lengths_angstrom", [10.0])[0])
    n_pl = max(1, int(data.metadata.get("n_lead_orbitals", 10))
               // int(data.orbs_per_atom or 10))
    pl_A = pl / n_pl
    L_L = max(L_sig_L, pl_A)
    L_R = max(L_sig_R, pl_A)
    return (
        RobinContact(phi_L_V0, robin_conductance(eps_r, L_L)),
        RobinContact(phi_R_V0, robin_conductance(eps_r, L_R)),
    )


def transport_facet_tags(domain, contact_axis: int, *, eps_face: float = 1.0e-6):
    """Return ``(facet_tags, left_tag, right_tag)`` for transport Robin integrals."""
    from dolfinx import mesh

    tdim = domain.topology.dim
    fdim = tdim - 1
    coords = domain.geometry.x
    ca = int(contact_axis)
    z_lo = float(np.min(coords[:, ca]))
    z_hi = float(np.max(coords[:, ca]))

    def left(x):
        return np.isclose(x[ca], z_lo, atol=eps_face)

    def right(x):
        return np.isclose(x[ca], z_hi, atol=eps_face)

    left_facets = mesh.locate_entities_boundary(domain, fdim, left)
    right_facets = mesh.locate_entities_boundary(domain, fdim, right)
    left_tag, right_tag = 1, 2
    if left_facets.size == 0 or right_facets.size == 0:
        raise RuntimeError("could not locate transport boundary facets")
    facet_indices = np.concatenate([left_facets, right_facets])
    facet_values = np.concatenate([
        np.full(left_facets.size, left_tag, dtype=np.int32),
        np.full(right_facets.size, right_tag, dtype=np.int32),
    ])
    tags = mesh.meshtags(domain, fdim, facet_indices, facet_values)
    return tags, left_tag, right_tag
