"""QuantumATK tight-binding dataset loading helpers."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from doping import DopingBox, DopingProfile
from lead_self_energy import (
    LeadSelfEnergyData,
    load_lead_model_npz,
    sancho_rubio_leads_from_device_blocks,
)

_CONTACT_AXIS = {"x": 0, "y": 1, "z": 2}
HARTREE_TO_EV = 27.211386245988


@dataclass
class QuantumATKTBData:
    """Hamiltonian/geometry bundle exported from QuantumATK TB scripts."""

    H_device: np.ndarray
    S_device: np.ndarray
    coords_all: np.ndarray
    elements: np.ndarray
    atom_offsets: np.ndarray | None = None
    energy_relative: np.ndarray | None = None
    energy_absolute: np.ndarray | None = None
    dos_energy_relative: np.ndarray | None = None
    dos_total: np.ndarray | None = None
    H_left: np.ndarray | None = None
    S_left: np.ndarray | None = None
    H_right: np.ndarray | None = None
    S_right: np.ndarray | None = None
    H_left_kstack: np.ndarray | None = None
    S_left_kstack: np.ndarray | None = None
    H_right_kstack: np.ndarray | None = None
    S_right_kstack: np.ndarray | None = None
    sigma_L_kstack: np.ndarray | None = None
    sigma_R_kstack: np.ndarray | None = None
    kpoints_xy: np.ndarray | None = None
    kweights_xy: np.ndarray | None = None
    p_type_atom_indices: np.ndarray | None = None
    n_type_atom_indices: np.ndarray | None = None
    metadata: dict | None = None

    @property
    def has_transverse_kgrid(self) -> bool:
        return (
            self.kpoints_xy is not None
            and self.kweights_xy is not None
            and self.H_left_kstack is not None
            and self.H_right_kstack is not None
        )

    @property
    def coords_mesh(self):
        return self.coords_all - self.coords_all.min(axis=0)

    @property
    def span(self):
        return self.coords_all.max(axis=0) - self.coords_all.min(axis=0)

    @property
    def fermi_level_eV(self) -> float | None:
        if self.metadata and "fermi_level_eV" in self.metadata:
            return float(self.metadata["fermi_level_eV"])
        if (
            self.energy_absolute is not None
            and self.energy_relative is not None
            and len(self.energy_absolute) == len(self.energy_relative)
            and len(self.energy_absolute) > 0
        ):
            return float(self.energy_absolute[0] - self.energy_relative[0])
        return None

    @property
    def contact_axis(self) -> int:
        if self.metadata and "contact_axis" in self.metadata:
            return _CONTACT_AXIS[str(self.metadata["contact_axis"]).lower()]
        return 2

    @property
    def n_orbitals(self) -> int:
        return int(self.H_device.shape[0])

    @property
    def n_atoms(self) -> int:
        return int(self.coords_all.shape[0])

    @property
    def orbs_per_atom(self) -> int | None:
        if self.atom_offsets is None or len(self.atom_offsets) < 2:
            if self.metadata and "orbs_per_atom" in self.metadata:
                return int(self.metadata["orbs_per_atom"])
            return None
        return int(self.atom_offsets[1] - self.atom_offsets[0])

    @property
    def is_pn_junction(self) -> bool:
        return (
            self.p_type_atom_indices is not None
            and self.n_type_atom_indices is not None
        )


# Backward-compatible alias used by existing Si nanowire notebooks/scripts.
SiliconNanowireData = QuantumATKTBData


def _load_optional(path: Path):
    return np.load(path) if path.exists() else None


def _load_optional_json(path: Path):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _first_existing(data_dir: Path, names: tuple[str, ...]):
    for name in names:
        path = data_dir / name
        if path.exists():
            return np.load(path)
    return None


def load_bare_hs_kstack(data_dir) -> tuple[np.ndarray, np.ndarray]:
    """Load bare TB ``H(k)``, ``S(k)`` stacks (falls back to device export)."""
    data_dir = Path(data_dir)
    h_path = data_dir / "H_bare_kstack.npy"
    s_path = data_dir / "S_bare_kstack.npy"
    if h_path.is_file():
        H = np.load(h_path)
        if s_path.is_file():
            S = np.load(s_path)
        else:
            S = np.load(data_dir / "S_device_kstack.npy")
        return H, S
    return (
        np.load(data_dir / "H_device_kstack.npy"),
        np.load(data_dir / "S_device_kstack.npy"),
    )


def load_equilibrium_h_kstack(
    data_dir,
    *,
    vbi_V: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load the k-resolved Hamiltonian used in equilibrium SCF / frozen NEGF.

  Returns ``(H_k, S_k, info)`` where ``info['source']`` is one of:

  * ``bare_tb`` — ``H_bare_kstack.npy`` (SemiCircle-era export)
  * ``ozaki_dm`` — ``H_device_kstack_DM.npy`` (Hartree -> eV) with the
    +0.5·Vbi diagonal offset required by the centered-Σ gauge
    (same convention as ``probe_frozen_ozaki_consistent.py``).
    """
    data_dir = Path(data_dir)
    meta = _load_optional_json(data_dir / "metadata.json") or {}
    prefer_dm = str(meta.get("hamiltonian_file", "")).startswith(
        "H_device_kstack_DM")
    dm_h = data_dir / "H_device_kstack_DM.npy"
    dm_s = data_dir / "S_device_kstack_DM.npy"
    if prefer_dm and dm_h.is_file() and dm_s.is_file():
        H = np.load(dm_h).astype(np.complex128) * HARTREE_TO_EV
        S = np.load(dm_s).astype(np.complex128)
        Vbi = float(vbi_V if vbi_V is not None else meta.get("Vbi_V", 0.0))
        offset = 0.5 * Vbi
        n_orb = H.shape[1]
        diag = np.arange(n_orb)
        for ik in range(H.shape[0]):
            H[ik, diag, diag] += offset
        return H, S, {
            "source": "ozaki_dm",
            "vbi_offset_V": offset,
            "sigma_gauge": meta.get(
                "sigma_gauge", "centered (qE = cE - 0.5*Vbi)"),
        }
    H, S = load_bare_hs_kstack(data_dir)
    return (
        np.asarray(H, dtype=np.complex128),
        np.asarray(S, dtype=np.complex128),
        {"source": "bare_tb"},
    )


def load_quantumatk_tb_data(
    data_dir,
    *,
    geometry_fallback: Path | str | None = None,
) -> QuantumATKTBData:
    """Load a QuantumATK TB export directory (Si nanowire or PN junction).

    If ``geometry_fallback`` is set, missing geometry / tag files are read
    from that directory (used for the slim Ozaki M64 reference bundle).
    """
    data_dir = Path(data_dir).resolve()
    fallback = (Path(geometry_fallback).resolve()
                if geometry_fallback is not None else None)

    def _resolve_path(name: str) -> Path:
        p = data_dir / name
        if p.is_file():
            return p
        if fallback is not None and (fallback / name).is_file():
            return fallback / name
        return p

    meta_local = _load_optional_json(data_dir / "metadata.json") or {}
    meta_fb = (_load_optional_json(fallback / "metadata.json")
               if fallback is not None else None) or {}
    metadata = {**meta_fb, **meta_local}

    H_device = _load_optional(_resolve_path("H_device.npy"))
    if H_device is None:
        dm_stack = _load_optional(_resolve_path("H_device_kstack_DM.npy"))
        if dm_stack is not None:
            H_device = dm_stack[0].astype(np.complex128) * HARTREE_TO_EV
        else:
            hk = _load_optional(_resolve_path("H_device_kstack.npy"))
            if hk is not None:
                H_device = hk[0]

    S_device = _load_optional(_resolve_path("S_device.npy"))
    if S_device is None:
        sm_stack = _load_optional(_resolve_path("S_device_kstack_DM.npy"))
        if sm_stack is not None:
            S_device = sm_stack[0]
        else:
            sk = _load_optional(_resolve_path("S_device_kstack.npy"))
            if sk is not None:
                S_device = sk[0]

    if H_device is None or S_device is None:
        raise FileNotFoundError(
            f"Could not resolve H_device/S_device in {data_dir}"
            + (f" (fallback {fallback})" if fallback else ""))

    p_type = _load_optional(data_dir / "p_type_atom_indices.npy")
    n_type = _load_optional(data_dir / "n_type_atom_indices.npy")
    if p_type is None and metadata is not None:
        p_type = np.asarray(metadata.get("p_type_atom_indices", []), dtype=int)
        if p_type.size == 0:
            p_type = None
    if n_type is None and metadata is not None:
        n_type = np.asarray(metadata.get("n_type_atom_indices", []), dtype=int)
        if n_type.size == 0:
            n_type = None

    return QuantumATKTBData(
        H_device=np.asarray(H_device),
        S_device=np.asarray(S_device),
        coords_all=np.load(_resolve_path("central_coords_angstrom.npy")),
        elements=np.load(
            _resolve_path("central_elements.npy"), allow_pickle=True),
        atom_offsets=_load_optional(_resolve_path("atom_offsets.npy")),
        energy_relative=_first_existing(
            data_dir,
            ("Energy_grid_relative.npy", "Energy_grid.npy"),
        ),
        energy_absolute=_load_optional(data_dir / "Energy_grid_absolute.npy"),
        dos_energy_relative=_first_existing(
            data_dir,
            ("DOS_energies_relative.npy", "DOS_energies_absolute.npy"),
        ),
        dos_total=_load_optional(data_dir / "DOS_total.npy"),
        H_left=_load_optional(_resolve_path("H_left.npy")),
        S_left=_load_optional(_resolve_path("S_left.npy")),
        H_right=_load_optional(_resolve_path("H_right.npy")),
        S_right=_load_optional(_resolve_path("S_right.npy")),
        H_left_kstack=_load_optional(_resolve_path("H_left_kstack.npy")),
        S_left_kstack=_load_optional(_resolve_path("S_left_kstack.npy")),
        H_right_kstack=_load_optional(_resolve_path("H_right_kstack.npy")),
        S_right_kstack=_load_optional(_resolve_path("S_right_kstack.npy")),
        sigma_L_kstack=_load_optional(_resolve_path("Sigma_L_kstack.npy")),
        sigma_R_kstack=_load_optional(_resolve_path("Sigma_R_kstack.npy")),
        kpoints_xy=_load_optional(_resolve_path("kpoints_xy.npy")),
        kweights_xy=_load_optional(_resolve_path("kweights_xy.npy")),
        p_type_atom_indices=p_type,
        n_type_atom_indices=n_type,
        metadata=metadata,
    )


def load_silicon_nanowire_data(data_dir) -> QuantumATKTBData:
    """Load the core QuantumATK Si nanowire Hamiltonian/geometry arrays."""
    return load_quantumatk_tb_data(data_dir)


def load_pn_junction_data(
    data_dir,
    *,
    geometry_fallback: Path | str | None = None,
) -> QuantumATKTBData:
    """Load the QuantumATK Si [100] PN junction TB export."""
    return load_quantumatk_tb_data(
        data_dir, geometry_fallback=geometry_fallback)


def ndna_atom_from_pn_tags(
    data: QuantumATKTBData,
    *,
    charge_per_atom: float | None = None,
) -> np.ndarray | None:
    """Per-atom NdNa from ATK p/n atom tags and compensation metadata."""
    if not data.is_pn_junction:
        return None
    if charge_per_atom is None and data.metadata is not None:
        comp = data.metadata.get("doping_compensation", {})
        charge_per_atom = abs(float(comp.get("doping_1", 0.0)))
    if charge_per_atom is None or charge_per_atom <= 0.0:
        return None
    ndna = np.zeros(data.n_atoms, dtype=float)
    ndna[np.asarray(data.p_type_atom_indices, dtype=int)] = -float(charge_per_atom)
    ndna[np.asarray(data.n_type_atom_indices, dtype=int)] = float(charge_per_atom)
    return ndna


def extension_atom_indices_from_metadata(
    data: QuantumATKTBData,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (left_idx, right_idx) for the lead-extension atoms.

    Strategy:
      1. If ``metadata['n_lead_orbitals']`` is present, use ``orbs_per_atom`` to
         determine the principal-layer atom count; the first/last ``n_atoms``
         atoms (sorted along the contact axis) are the left/right extensions.
      2. Otherwise, if ``metadata['equivalent_electrode_lengths_angstrom']``
         is present, select atoms by coordinate within those slab thicknesses.
    """
    if data.metadata is None:
        return None

    coords = np.asarray(data.coords_all, dtype=float)
    axis = data.contact_axis
    sort_idx = np.argsort(coords[:, axis])

    n_lead_orbitals = data.metadata.get("n_lead_orbitals")
    orbs_per_atom = data.orbs_per_atom or data.metadata.get("orbs_per_atom")
    if n_lead_orbitals is not None and orbs_per_atom:
        n_lead_atoms = int(n_lead_orbitals) // int(orbs_per_atom)
        if n_lead_atoms <= 0 or 2 * n_lead_atoms > coords.shape[0]:
            raise ValueError(
                f"n_lead_orbitals={n_lead_orbitals} / orbs_per_atom="
                f"{orbs_per_atom} produces invalid extension count "
                f"{n_lead_atoms} for {coords.shape[0]} atoms")
        left_idx = sort_idx[:n_lead_atoms]
        right_idx = sort_idx[-n_lead_atoms:]
        return np.asarray(np.sort(left_idx), dtype=int), np.asarray(
            np.sort(right_idx), dtype=int)

    lengths = data.metadata.get("equivalent_electrode_lengths_angstrom")
    if lengths is not None:
        z = coords[:, axis]
        z_min, z_max = float(z.min()), float(z.max())
        L_left = float(lengths[0])
        L_right = float(lengths[1]) if len(lengths) > 1 else float(lengths[0])
        left_idx = np.where(z <= z_min + L_left + 1e-6)[0]
        right_idx = np.where(z >= z_max - L_right - 1e-6)[0]
        return np.asarray(np.sort(left_idx), dtype=int), np.asarray(
            np.sort(right_idx), dtype=int)

    return None


@dataclass
class DeviceCentralRegionPartitions:
    """QATK-style split of the exported central-region device.

    The semi-infinite electrodes are *not* included; they enter through Σ
    attached at the outer principal layers (``sigma_L_orb``, ``sigma_R_orb``).

    ``left_extension_atoms`` / ``right_extension_atoms`` are the electrode-
    extension slabs inside the central region (QATK
    ``equivalent_electrode_lengths_angstrom`` when available).
    ``scattering_atoms`` is everything between them (bulk + junction).
    """

    left_extension_atoms: np.ndarray
    scattering_atoms: np.ndarray
    right_extension_atoms: np.ndarray
    left_extension_orb: np.ndarray
    scattering_orb: np.ndarray
    right_extension_orb: np.ndarray
    sigma_L_orb: np.ndarray
    sigma_R_orb: np.ndarray
    method: str
    L_left_A: float
    L_right_A: float

    @property
    def n_atoms(self) -> tuple[int, int, int]:
        return (
            int(self.left_extension_atoms.size),
            int(self.scattering_atoms.size),
            int(self.right_extension_atoms.size),
        )

    @property
    def n_orbitals(self) -> tuple[int, int, int]:
        return (
            int(self.left_extension_orb.size),
            int(self.scattering_orb.size),
            int(self.right_extension_orb.size),
        )


def _orbital_indices_for_atoms(
    atom_idx: np.ndarray,
    *,
    orbs_per_atom: int,
    atom_offsets: np.ndarray | None,
) -> np.ndarray:
    atom_idx = np.asarray(atom_idx, dtype=int)
    if atom_offsets is not None and atom_offsets.size >= atom_idx.max() + 2:
        out = []
        for ia in atom_idx:
            out.append(np.arange(int(atom_offsets[ia]), int(atom_offsets[ia + 1])))
        return np.concatenate(out) if out else np.zeros(0, dtype=int)
    opa = int(orbs_per_atom)
    return np.concatenate([np.arange(ia * opa, (ia + 1) * opa) for ia in atom_idx])


def device_central_region_partitions(
    data: QuantumATKTBData,
    *,
    method: str = "electrode_length",
) -> DeviceCentralRegionPartitions:
    """Partition the exported device into L-ext | scattering | R-ext.

    Parameters
    ----------
    method
        ``electrode_length`` (default): use QATK
        ``metadata['equivalent_electrode_lengths_angstrom']`` slab thicknesses.
        ``lead_pl``: use ``n_lead_orbitals // orbs_per_atom`` atoms from each
        face (principal-layer count; slightly shorter extensions on our Si PN).
    """
    if data.metadata is None:
        raise ValueError("device metadata required for central-region partitions")

    coords = np.asarray(data.coords_all, dtype=float)
    axis = int(data.contact_axis)
    z = coords[:, axis]
    z_min, z_max = float(z.min()), float(z.max())
    n_atoms = int(coords.shape[0])
    opa = int(data.orbs_per_atom or data.metadata.get("orbs_per_atom") or 0)
    if opa <= 0:
        raise ValueError("orbs_per_atom required")
    offsets = (
        np.asarray(data.atom_offsets, dtype=int)
        if data.atom_offsets is not None else None
    )

    lengths = data.metadata.get("equivalent_electrode_lengths_angstrom")
    n_lead_orb = data.metadata.get("n_lead_orbitals")

    if method == "electrode_length":
        if lengths is None:
            raise ValueError(
                "equivalent_electrode_lengths_angstrom missing; "
                "try method='lead_pl'")
        L_left = float(lengths[0])
        L_right = float(lengths[1]) if len(lengths) > 1 else float(lengths[0])
        left_atoms = np.sort(np.where(z <= z_min + L_left + 1.0e-6)[0])
        right_atoms = np.sort(np.where(z >= z_max - L_right - 1.0e-6)[0])
        used = "electrode_length"
    elif method == "lead_pl":
        ext = extension_atom_indices_from_metadata(data)
        if ext is None:
            raise ValueError("cannot infer lead-PL extension atoms")
        left_atoms, right_atoms = ext
        L_left = float(z[left_atoms].max() - z_min) if left_atoms.size else 0.0
        L_right = float(z_max - z[right_atoms].min()) if right_atoms.size else 0.0
        used = "lead_pl"
    else:
        raise ValueError(f"unknown partition method: {method!r}")

    ext_set = set(map(int, left_atoms)) | set(map(int, right_atoms))
    scatter_atoms = np.sort(
        [ia for ia in range(n_atoms) if ia not in ext_set])

    n_lead_orb_int = int(n_lead_orb or opa)
    # outer principal layer where Σ attaches (semi-infinite lead interface)
    sigma_L_orb = np.arange(0, n_lead_orb_int, dtype=int)
    sigma_R_orb = np.arange(
        data.n_orbitals - n_lead_orb_int, data.n_orbitals, dtype=int)

    return DeviceCentralRegionPartitions(
        left_extension_atoms=np.asarray(left_atoms, dtype=int),
        scattering_atoms=np.asarray(scatter_atoms, dtype=int),
        right_extension_atoms=np.asarray(right_atoms, dtype=int),
        left_extension_orb=_orbital_indices_for_atoms(
            left_atoms, orbs_per_atom=opa, atom_offsets=offsets),
        scattering_orb=_orbital_indices_for_atoms(
            scatter_atoms, orbs_per_atom=opa, atom_offsets=offsets),
        right_extension_orb=_orbital_indices_for_atoms(
            right_atoms, orbs_per_atom=opa, atom_offsets=offsets),
        sigma_L_orb=sigma_L_orb,
        sigma_R_orb=sigma_R_orb,
        method=used,
        L_left_A=L_left,
        L_right_A=L_right,
    )


def permute_matrix_to_central_blocks(
    M: np.ndarray,
    parts: DeviceCentralRegionPartitions,
) -> tuple[np.ndarray, np.ndarray]:
    """Reorder rows/cols as [L-ext | scattering | R-ext] orbital blocks."""
    perm = np.concatenate([
        parts.left_extension_orb,
        parts.scattering_orb,
        parts.right_extension_orb,
    ])
    if perm.size != M.shape[0]:
        raise ValueError(
            f"partition covers {perm.size} orbitals but M is {M.shape[0]}")
    return M[np.ix_(perm, perm)], perm


def lead_doping_per_atom_from_profile(
    data: QuantumATKTBData,
    NdNa_per_atom: np.ndarray,
) -> tuple[float, float] | None:
    """Average per-atom NdNa over the left and right extension regions.

    ``NdNa_per_atom`` is the per-atom doping array used for the device Poisson
    problem (electrons/atom).  The lead-bulk SCF needs a single doping value
    per electrode, taken as the mean over the extension atoms.
    """
    ext = extension_atom_indices_from_metadata(data)
    if ext is None:
        return None
    left_idx, right_idx = ext
    NdNa = np.asarray(NdNa_per_atom, dtype=float)
    NdNa_L = float(np.mean(NdNa[left_idx]))
    NdNa_R = float(np.mean(NdNa[right_idx]))
    return NdNa_L, NdNa_R


def lead_principal_layer_blocks(data: QuantumATKTBData):
    """Return the (H00, H01, H10, S00, S01, S10) blocks for each lead.

    The QuantumATK export ships ``Sigma_L_stack`` whose orbital dimension is
    the lead-coupling block at the contact (typically 2 principal layers for
    Sancho-Rubio). We slice the same-sized blocks out of the device endpoints
    so the lead-bulk SCF uses the identical principal-layer convention as the
    device self-energies.
    """
    n_lead = None
    if data.metadata is not None and "n_lead_orbitals" in data.metadata:
        n_lead = int(data.metadata["n_lead_orbitals"])
    if n_lead is None:
        raise ValueError(
            "Cannot infer lead block size: metadata['n_lead_orbitals'] is "
            "missing")
    from lead_bulk_scf import lead_blocks_from_device_endpoints
    return lead_blocks_from_device_endpoints(
        data.H_device, data.S_device, n_lead)


def lead_principal_layer_blocks_kresolved(data: QuantumATKTBData):
    """k-resolved variant of :func:`lead_principal_layer_blocks`.

    Returns ``(blocks, kweights)`` where ``blocks[side]`` is a tuple of
    (n_k, n_lead, n_lead) complex stacks for ``side in ("L", "R")``.

    The QATK export ships ``H_left_kstack``/``H_right_kstack`` of shape
    ``(n_k, 2*n_lead, 2*n_lead)`` (the device endpoints sampled at each
    transverse k_xy). We slice the same principal-layer blocks the
    Gamma-only path uses.

    Returns ``None`` if the dataset has no k-grid data attached.
    """
    if not data.has_transverse_kgrid:
        return None
    n_lead = None
    if data.metadata is not None and "n_lead_orbitals" in data.metadata:
        n_lead = int(data.metadata["n_lead_orbitals"])
    if n_lead is None:
        raise ValueError(
            "Cannot infer lead block size: metadata['n_lead_orbitals'] is "
            "missing")
    HL_k = np.asarray(data.H_left_kstack, dtype=np.complex128)
    SL_k = np.asarray(data.S_left_kstack, dtype=np.complex128)
    HR_k = np.asarray(data.H_right_kstack, dtype=np.complex128)
    SR_k = np.asarray(data.S_right_kstack, dtype=np.complex128)
    if HL_k.ndim != 3 or HR_k.ndim != 3:
        raise ValueError(
            "H_left_kstack and H_right_kstack must be 3D (n_k, n, n) arrays")
    n = int(n_lead)
    if HL_k.shape[-1] < 2 * n:
        raise ValueError(
            f"k-stack endpoint width {HL_k.shape[-1]} < 2*n_lead={2*n}")

    def _slice_left(M_k):
        return (
            M_k[:, :n, :n],
            M_k[:, :n, n:2 * n],
            M_k[:, n:2 * n, :n],
        )

    def _slice_right(M_k):
        return (
            M_k[:, -n:, -n:],
            M_k[:, -n:, -2 * n:-n],
            M_k[:, -2 * n:-n, -n:],
        )

    H00_Lk, H01_Lk, H10_Lk = _slice_left(HL_k)
    S00_Lk, S01_Lk, S10_Lk = _slice_left(SL_k)
    H00_Rk, H01_Rk, H10_Rk = _slice_right(HR_k)
    S00_Rk, S01_Rk, S10_Rk = _slice_right(SR_k)
    blocks = {
        "L": (H00_Lk, H01_Lk, H10_Lk, S00_Lk, S01_Lk, S10_Lk),
        "R": (H00_Rk, H01_Rk, H10_Rk, S00_Rk, S01_Rk, S10_Rk),
    }
    kweights = np.asarray(data.kweights_xy, dtype=float)
    return blocks, kweights


def doping_profile_from_tb_data(
    data: QuantumATKTBData,
    *,
    concentration_cm3: float = 2e19,
) -> DopingProfile | None:
    """Build a Berkeley ``DopingProfile`` from ATK PN-junction slab metadata."""
    if data.metadata is None:
        return None
    slabs = data.metadata.get("doping_slabs_angstrom")
    if not slabs:
        return None

    axis = data.contact_axis
    extent = np.asarray(data.coords_all, dtype=float).max(axis=0)
    boxes = []
    p_bounds = slabs.get("p_type")
    n_bounds = slabs.get("n_type")
    if p_bounds is not None:
        boxes.append(
            DopingBox.slab(
                axis,
                float(p_bounds[0]),
                float(p_bounds[1]),
                -float(concentration_cm3),
                extent,
            ))
    if n_bounds is not None:
        boxes.append(
            DopingBox.slab(
                axis,
                float(n_bounds[0]),
                float(n_bounds[1]),
                float(concentration_cm3),
                extent,
            ))
    if not boxes:
        return None
    return DopingProfile(boxes)


def load_lead_self_energy_cache(cache_path):
    """Load a compact lead model or ``sigma_lead_cache_*.npz`` file."""
    return load_lead_model_npz(cache_path)


def load_raw_lead_self_energy_stacks(data_dir):
    """Load raw QuantumATK lead self-energy stacks from the TB data directory."""
    data_dir = Path(data_dir).resolve()
    energy = np.load(data_dir / "Energy_grid_absolute.npy")
    sigma_L = np.asarray(np.load(data_dir / "Sigma_L_stack.npy"), dtype=np.complex128)
    sigma_R = np.asarray(np.load(data_dir / "Sigma_R_stack.npy"), dtype=np.complex128)
    if sigma_L.ndim == 4:
        # Some exports store (k, E, n, n); Berkeley path uses Gamma only.
        sigma_L = sigma_L[0]
        sigma_R = sigma_R[0]
    return LeadSelfEnergyData(
        E_grid=np.asarray(energy, dtype=float),
        sigma_L=sigma_L,
        sigma_R=sigma_R,
    )


def load_sancho_rubio_leads_from_silicon_data(data_dir):
    """Derive complex-energy Sancho-Rubio leads from a TB dataset.

    The notebook ``device.ipynb`` builds principal-layer blocks by slicing the
    first and last lead-sized blocks from ``H_device`` and ``S_device``.  The
    lead block size is inferred from ``Sigma_L_stack.npy``.
    """
    data_dir = Path(data_dir).resolve()
    H_device = np.load(data_dir / "H_device.npy")
    S_device = np.load(data_dir / "S_device.npy")
    sigma_L = np.load(data_dir / "Sigma_L_stack.npy")
    energy = np.load(data_dir / "Energy_grid_absolute.npy")
    if sigma_L.ndim == 4:
        sigma_L = sigma_L[0]
    n_lead = int(sigma_L.shape[1])
    return sancho_rubio_leads_from_device_blocks(
        energy, H_device, S_device, n_lead)


def try_load_qatk_electrode_extension_phi(
    electrode_dir: str | Path = "/tmp/qatk_electrode_reference/electrode",
) -> dict | None:
    """Load QATK extension-averaged phi if ``qatk_extract_electrode_reference`` ran."""
    electrode_dir = Path(electrode_dir)
    phi_l_path = electrode_dir / "phi_ext_L_atom_V.npy"
    phi_r_path = electrode_dir / "phi_ext_R_atom_V.npy"
    if not phi_l_path.is_file() or not phi_r_path.is_file():
        return None
    phi_L = float(np.mean(np.load(phi_l_path)))
    phi_R = float(np.mean(np.load(phi_r_path)))
    return {
        "phi_bulk_L_extension_V": phi_L,
        "phi_bulk_R_extension_V": phi_R,
        "Vbi_extension_V": phi_R - phi_L,
        "electrode_dir": str(electrode_dir.resolve()),
    }


def load_qatk_electrode_extension_phi(
    electrode_dir: str | Path = "/tmp/qatk_electrode_reference/electrode",
) -> dict:
    """Load QATK extension phi; raise if the dump is missing."""
    out = try_load_qatk_electrode_extension_phi(electrode_dir)
    if out is None:
        raise FileNotFoundError(
            f"QATK electrode phi not found under {electrode_dir}. "
            "Run qatk_scripts/qatk_extract_electrode_reference.py first.")
    return out
