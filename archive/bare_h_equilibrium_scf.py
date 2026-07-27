"""Self-consistent equilibrium from bare TB ``H_bare(k)`` only.

Production workflow (matches ``silicon_pn_equilibrium.py``):

    H_eff(k) = H_bare(k) - (phi_orb - phi_ref_orb)   [on-site, electron-energy gauge]

Each SCF iteration:

    1. NEGF on ``H_eff`` with cached lead ``Sigma`` (Ozaki + spill-in Mulliken)
    2. Poisson with ``rho = NdNa - (n - n_neutral)``  (QATK doped reference)
    3. Mix / trust-radius on ``phi`` until ``|dphi|`` and bulk ``|rho|`` are small

``reference_dir`` (optional) supplies ``phi_qatk_atom_V.npy`` and
``mulliken_qatk_per_atom.npy`` for **post-run diagnostics only** — it is never
mixed into ``H_eff``.

For undoped intrinsic devices (``NdNa = 0``, ``Vbi = 0``), use
``poisson_mode='flat'`` to skip the 3-D FEM solve.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
import numpy as np

from atomistic_device import atomistic_device_from_tb_data
from doping import doping_profile_to_atoms
from energy_integration import OzakiContour
from negf_functions import KT, V0
from scf import SCFConfig, bulk_rho_mask_atoms, run_negf_poisson_scf
from si_data import (
    QuantumATKTBData,
    doping_profile_from_tb_data,
    load_pn_junction_data,
)
from spill_in_density import negf_kstack_density_with_spill_in


@dataclass
class BareHEquilibriumSCFConfig:
    """Inputs for bare-H equilibrium SCF."""

    data_dir: Path
    geometry_dir: Path | None = None
    reference_dir: Path | None = None
    """Optional QATK bundle for post-run ``n`` / ``phi`` comparison only."""

    sigma_dir: Path | None = None
    concentration_cm3: float = 0.0
    fermi_level_eV: float | None = None
    poisson_mode: str = "auto"
    poisson_formulation: str = "auto"
    """``'berkeley'`` | ``'qatk'`` | ``'qatk_edd_injection'`` | ``'auto'``.

    ``'qatk'`` uses QATK's 3.84 A transverse box, volumetric alpha NdNa(z),
    and EDD-aware source layout. ``'qatk_edd_injection'`` adds the static
    bond-charge correction so Poisson matches QATK's grid EDD when NEGF
    reproduces the reference Mulliken.
    """
    mesh_resolution: tuple[int, int, int] = (4, 4, 280)
    vbi_V: float | None = None
    phi_ref_mode: str = "auto"
    """``'auto'`` | ``'zero'`` | ``'centered'`` | ``'left_bulk'``.

    ``centered`` uses ``phi_ref = Vbi/2`` so ``H_eff`` matches the QATK
    cached ``Sigma`` frame (``qE = cE - Vbi/2``). ``auto`` picks
    ``centered`` when a QATK sigma contour cache is present.
    """

    max_iter: int = 25
    tol: float = 1.0e-5
    charge_tol: float = 1.0e-4
    mix: float = 0.25
    density_mix: float = 0.35
    max_phi_step: float = 0.5
    use_spill_in: bool = True
    extension_bc_width: int = 0
    """Interior Dirichlet in CR extensions (legacy; 0 = off)."""
    poisson_contact_mode: str = "dirichlet"
    """``dirichlet`` | ``robin_sigma`` | ``robin_debye`` | ``dirichlet_neumann``.

    Default ``dirichlet`` pins ``phi_L=0``, ``phi_R=Vbi``. ``dirichlet_neumann``
    keeps the left Dirichlet face and applies homogeneous Neumann on the right.
    """
    n_workers: int = 1
    verbose: bool = True
    iter_callback: Callable[[dict], None] | None = None
    """Optional per-iteration diagnostic hook forwarded to ``run_negf_poisson_scf``."""

    equivalent_bulk_graft: bool = False
    """QATK equivalent-bulk boundary condition on the SCF density.

    The finite-device arc contour misses the rigid ionized-dopant carriers
    ``±NdNa`` that QATK injects at the electrode extensions (E_F is mid-gap, so
    the open Green's function relaxes toward neutral there). Left in the loop,
    those non-neutral contact atoms feed a spurious charge into Poisson that the
    SCF amplifies (contact atom → ~1.1 me vs QATK 0.4). When enabled, each
    iteration overwrites the density OUTSIDE the junction window with
    ``4 + NdNa`` (QATK's tiled bulk-electrode DM diagonal) and keeps the arc's
    self-consistent depletion INSIDE the window — mirroring QATK's
    ``calculateDensityMatrix`` construction, not a clamp. See
    :func:`doping.device_nz_with_dopant_background` (validated 0.05 me static)."""
    junction_window_ang: float = 8.0
    """Half-width (Å) of the junction blend window for ``equivalent_bulk_graft``;
    atoms within this of the metallurgical junction keep the arc value. Insensitive
    over 4–10 Å (see [[pn-nz-offset-is-equivalent-bulk-carriers]])."""


@dataclass
class BareHEquilibriumSCFResult:
    n_atom: np.ndarray
    phi_atom_V: np.ndarray
    phi_orb_V: np.ndarray
    history: dict[str, list]
    phi_ref_orb_V: np.ndarray
    elapsed_s: float
    config: BareHEquilibriumSCFConfig


def _load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def discover_reference_dir(data_dir: Path) -> Path | None:
    candidates = [
        data_dir,
        data_dir / "qatk_reference",
        Path(__file__).resolve().parent / "diagnostics" / "pn_2e19_qatk",
        Path(__file__).resolve().parent / "diagnostics" / "intrinsic_qatk",
    ]
    for cand in candidates:
        if (cand / "mulliken_qatk_per_atom.npy").is_file():
            return cand
    return None


class BareHEquilibriumSCF:
    """Poisson + Ozaki NEGF SCF starting from bare ``H_bare(k)`` only."""

    def __init__(self, config: BareHEquilibriumSCFConfig):
        self.cfg = config
        self.data_dir = Path(config.data_dir)
        self.reference_dir = (
            Path(config.reference_dir)
            if config.reference_dir is not None
            else discover_reference_dir(self.data_dir)
        )
        self.sigma_dir = Path(
            config.sigma_dir or self.reference_dir or self.data_dir)

    def _load_arrays(self) -> None:
        cfg = self.cfg
        d = self.data_dir
        self.H_bare_k = np.load(d / "H_bare_kstack.npy")
        self.S_k = np.load(d / "S_bare_kstack.npy")
        kw_path = d / "kweights_xy.npy"
        if not kw_path.is_file() and self.reference_dir is not None:
            kw_path = self.reference_dir / "kweights_xy.npy"
        self.kweights = np.load(kw_path).astype(float)
        self.n_k, self.n_orb, _ = self.H_bare_k.shape
        # orbitals/atom + neutral electron count from metadata (Si sp3d5s*: 10
        # orbitals, 4 electrons; GNR pi-model: 1 orbital, 1 electron). Load
        # metadata early so both are available before the doping/neutral block.
        _meta_early = _load_json(self.data_dir / "metadata.json") \
            if (self.data_dir / "metadata.json").is_file() else {}
        self.opa = int(_meta_early.get("orbs_per_atom", 10))
        self.n_neutral_base = float(_meta_early.get("neutral_electrons_per_atom",
                                                    4.0))
        self.n_atoms = self.n_orb // self.opa

        geom_dir = Path(
            cfg.geometry_dir
            if cfg.geometry_dir is not None
            else self.data_dir.parent / "TB_pn_junction_2e19")
        self.data: QuantumATKTBData = load_pn_junction_data(geom_dir)
        if (self.data_dir / "metadata.json").is_file():
            meta_local = _load_json(self.data_dir / "metadata.json")
            merged = dict(self.data.metadata or {})
            merged.update(meta_local)
            self.data.metadata = merged
        self.device = atomistic_device_from_tb_data(self.data)
        self.contact_axis = int(self.data.contact_axis)

        if cfg.fermi_level_eV is not None:
            self.Ef = float(cfg.fermi_level_eV)
        elif self.data.metadata and "fermi_level_eV" in self.data.metadata:
            self.Ef = float(self.data.metadata["fermi_level_eV"])
        else:
            from scipy.linalg import eigh
            ev = np.sort(
                eigh(self.H_bare_k[0], self.S_k[0], eigvals_only=True).real)
            occ = ev[ev <= 0.0]
            unocc = ev[ev > 0.0]
            self.Ef = 0.5 * (occ[-1] + unocc[0]) if occ.size and unocc.size \
                else float(ev[ev.size // 2])

        if self.reference_dir is not None:
            n_path = self.reference_dir / "mulliken_qatk_per_atom.npy"
            self.n_qatk_ref = np.load(n_path).astype(float) if n_path.is_file() \
                else None
        else:
            self.n_qatk_ref = None

        ext_w = min(8, self.n_atoms // 4)
        phi_ext = None
        if self.reference_dir is not None:
            phi_path = self.reference_dir / "phi_qatk_atom_V.npy"
            if phi_path.is_file():
                phi_ext = np.load(phi_path).astype(float)

        if cfg.vbi_V is not None:
            self.Vbi = float(cfg.vbi_V)
        elif phi_ext is not None:
            self.Vbi = float(phi_ext[-ext_w:].mean() - phi_ext[:ext_w].mean())
        elif self.data.metadata and "Vbi_qatk_V" in self.data.metadata:
            self.Vbi = float(self.data.metadata["Vbi_qatk_V"])
        else:
            self.Vbi = 0.0

        self.qsigL = np.load(self.sigma_dir / "qatk_sigma_L.npy")
        self.qsigR = np.load(self.sigma_dir / "qatk_sigma_R.npy")
        qsigE_path = self.sigma_dir / "qatk_sigma_contour_E.npy"
        self.qsigE = (
            np.load(qsigE_path) if qsigE_path.is_file() else None)

        phi_ref_mode = str(cfg.phi_ref_mode).lower()
        if phi_ref_mode == "auto":
            phi_ref_mode = "centered" if self.qsigE is not None else "zero"
        self.phi_ref_mode_resolved = phi_ref_mode
        if phi_ref_mode == "profile" and phi_ext is not None:
            # Full per-atom QATK Hartree profile as the reference (QATK-frame SCF).
            # H_bare (=H_DM) already carries onsite = base - phi_qatk, so
            #   H_eff = H_bare - (phi - phi_qatk) = base - phi
            # (no double-count). At the fixed point phi=phi_qatk -> H_eff=H_DM
            # and delta_phi = phi - phi_qatk = 0 at every atom incl. the
            # terminals, so the doped lead Sigma stays in-frame and the
            # edge-lead runaway cannot occur. The loop develops only the
            # DEVIATION from QATK's self-consistent field, not Vbi from flat.
            if phi_ext.shape[0] != self.n_atoms:
                raise ValueError(
                    "phi_ref_mode='profile' needs phi_qatk_atom_V of length "
                    f"n_atoms={self.n_atoms}, got {phi_ext.shape[0]}")
            self.phi_ref_atom_V = phi_ext.astype(float).copy()
        else:
            if phi_ref_mode == "centered":
                phi_ref_val = 0.5 * float(self.Vbi)
            elif phi_ref_mode == "left_bulk" and phi_ext is not None:
                phi_ref_val = float(phi_ext[:ext_w].mean())
            else:
                phi_ref_val = 0.0
            self.phi_ref_atom_V = np.full(self.n_atoms, phi_ref_val)
        self.phi_ref_orb_V = np.repeat(self.phi_ref_atom_V, self.opa)

        mu_contour = self.Ef
        if self.qsigE is not None:
            mu_contour = float(np.real(self.qsigE[0]))
        self.oc = OzakiContour(
            mu=mu_contour, kT=KT, n_poles=self.qsigL.shape[1])
        self.cE, self.cw = self.oc.points_and_weights()

        if self.qsigE is not None and cfg.verbose:
            dc = float(np.max(np.abs(self.cE - self.qsigE)))
            if dc > 1e-5:
                print(f"  WARNING: |cE - sigma cache| max = {dc:.3e} eV")

        profile = doping_profile_from_tb_data(
            self.data, concentration_cm3=cfg.concentration_cm3)
        meta_vol = self.data.metadata.get("atom_volume_angstrom3")
        if meta_vol is None:
            raise ValueError("metadata missing atom_volume_angstrom3")
        self.atom_volume_m3 = float(meta_vol) * 1.0e-30
        # Per-atom ionized-dopant background NdNa. Prefer the explicit per-atom
        # compensation from the p/n tags (GNR: doping specified directly as
        # e/atom); fall back to the volumetric concentration profile (Si).
        from si_data import ndna_atom_from_pn_tags
        ndna_tags = ndna_atom_from_pn_tags(self.data)
        if ndna_tags is not None and np.any(ndna_tags != 0.0):
            self.NdNa_atom = ndna_tags.astype(float)
        else:
            self.NdNa_atom = doping_profile_to_atoms(
                profile,
                np.asarray(self.device.coords_mesh) + self.device.origin,
                self.atom_volume_m3,
            )
        self.n_neutral_atom = self.n_neutral_base + self.NdNa_atom.astype(float)
        self._doping_profile = profile

        if cfg.poisson_mode == "auto":
            self.poisson_mode = (
                "flat" if cfg.concentration_cm3 == 0.0 and abs(self.Vbi) < 1e-6
                else "fem3d")
        else:
            self.poisson_mode = cfg.poisson_mode

        pf = cfg.poisson_formulation
        if pf == "auto":
            pf = "berkeley"
        self.poisson_formulation = pf

        from si_data import device_central_region_partitions
        self.device_parts = device_central_region_partitions(
            self.data, method="electrode_length")

        # Per-atom transport-axis coord (H/Mulliken atom order) + junction, for
        # the optional equivalent-bulk graft. central_coords_angstrom.npy is in
        # the same atom order as ``n_atom`` from _negf_density.
        cc_path = self.data_dir / "central_coords_angstrom.npy"
        if cc_path.is_file():
            self.z_atom_axis = np.load(cc_path)[:, self.contact_axis].astype(float)
        else:
            self.z_atom_axis = (
                np.asarray(self.device.coords_mesh)[:, self.contact_axis]
                + self.device.origin[self.contact_axis]).astype(float)
        self.z_junction = float(
            (self.data.metadata or {}).get(
                "junction_z_angstrom", np.median(self.z_atom_axis)))

    def _build_poisson(self) -> None:
        if self.poisson_mode == "flat":
            self.poisson = None
            self.translator = None
            self.bulk_mask = np.ones(self.n_atoms, dtype=bool)
            self.phi_atom_V = np.zeros(self.n_atoms)
            self.qatk_ctx = None
            self.bond_charge_cells = None
            self.NdNa_cells = None
            self.poisson_bc_right_neumann = False
            return

        if self.poisson_formulation.startswith("qatk"):
            self._build_poisson_qatk()
        else:
            self._build_poisson_berkeley()

    def _build_poisson_berkeley(self) -> None:
        from atom_fem_translator import AtomFEMTranslator
        from fem_mesh import build_device_box_spaces
        from poisson_extension import extension_dirichlet_bcs
        from poisson_si import PoissonFE3D, alpha_from_density_scale
        from poisson_source import ndna_cells_from_profile

        # FEM box: for a planar / vacuum-embedded system (e.g. a nanoribbon) the
        # atom bounding box is degenerate in the transverse (vacuum) directions,
        # so use the explicit cell box from metadata (``fem_box_lengths_angstrom``,
        # the QATK cell) with atoms at their ABSOLUTE coordinates inside it. For a
        # 3D bulk device (Si) fall back to the atom bounding box + shifted coords.
        meta = self.data.metadata or {}
        box_lengths = meta.get("fem_box_lengths_angstrom")
        if box_lengths is not None:
            fem_extent = np.asarray(box_lengths, dtype=float)
            cc_path = self.data_dir / "central_coords_angstrom.npy"
            fem_coords = np.load(cc_path).astype(float)
            self._fem_origin = np.zeros(3, dtype=float)
        else:
            fem_extent = np.asarray(self.device.extent, dtype=float)
            fem_coords = np.asarray(self.device.coords_mesh, dtype=float)
            self._fem_origin = np.asarray(self.device.origin, dtype=float)

        fem_mesh = build_device_box_spaces(
            fem_extent, self.cfg.mesh_resolution)
        # When the FEM box IS the full physical cell (incl. vacuum, box-override),
        # the Gaussian smear already conserves total charge over the mesh, so the
        # volumetric correction must be unity (physical_atom_volume_m3=None). The
        # Si sub-cell-slab mesh needs the mesh/physical volume ratio instead.
        phys_vol = None if box_lengths is not None else self.atom_volume_m3
        self.translator = AtomFEMTranslator(
            fem_coords,
            fem_mesh.domain,
            self.device.n_orbitals,
            orbs_per_atom=self.opa,
            physical_atom_volume_m3=phys_vol,
            verbose=self.cfg.verbose,
        )
        if box_lengths is not None:
            # per-atom NdNa Gaussian-smeared (ndna_mode='atoms'); no sharp profile
            self.NdNa_cells = None
        else:
            self.NdNa_cells = ndna_cells_from_profile(
                self._doping_profile,
                self.translator,
                np.asarray(self.device.origin),
            )
        self.qatk_ctx = None
        self.bond_charge_cells = None
        mode = str(self.cfg.poisson_contact_mode).lower()
        robin_L = robin_R = None
        bc_L, bc_R = 0.0, self.Vbi / V0
        extra_bcs: tuple = ()
        if mode in ("dirichlet_neumann", "neumann_right", "dn"):
            bc_R = None
        elif mode.startswith("robin"):
            from poisson_open_bc import robin_contacts_from_data
            bc_L, bc_R = None, None
            robin_mode = "sigma" if "sigma" in mode else "debye"
            conc = float(self.cfg.concentration_cm3 or 2.0e19)
            robin_L, robin_R = robin_contacts_from_data(
                self.data, phi_L_V=0.0, phi_R_V=self.Vbi,
                mode=robin_mode, concentration_cm3=conc)
        elif mode != "dirichlet":
            raise ValueError(
                f"unknown poisson_contact_mode {self.cfg.poisson_contact_mode!r}")
        if self.cfg.extension_bc_width > 0:
            extra_bcs = extension_dirichlet_bcs(
                self.translator, self.contact_axis,
                width_atoms=self.cfg.extension_bc_width,
                bc_left_V0=0.0,
                bc_right_V0=bc_R,
            )
        self.poisson_bc_right_neumann = bc_R is None and robin_R is None
        self.poisson = PoissonFE3D(
            fem_mesh.domain,
            fem_mesh.V,
            fem_mesh.Q,
            self.translator,
            eps_face=1e-6,
            anderson_depth=5,
            contact_axis=self.contact_axis,
        )
        alpha = alpha_from_density_scale(
            length_unit_m=1.0e-10, density_scale_m3=1.0e24)
        eps_r = float((self.data.metadata or {}).get("eps_r", 11.7))
        self.poisson.make_problem(
            alpha, eps_r, bc_L, bc_R, prefix="bare_h_scf_",
            extra_dirichlet_bcs=extra_bcs,
            robin_left=robin_L, robin_right=robin_R,
            contact_axis=self.contact_axis)
        self._poisson_bootstrap_ndna_only()

    def _build_poisson_qatk(self) -> None:
        from poisson_qatk import (
            build_bond_charge_cells,
            build_qatk_poisson,
            qatk_context_from_data,
            set_qatk_source_frozen,
        )

        res = self.cfg.mesh_resolution
        if res == (4, 4, 280):
            res = None  # use QATK-grid-aligned default (~10x10x380)
        self.qatk_ctx = qatk_context_from_data(
            self.data_dir, self.device, mesh_resolution=res)
        self.poisson, self.translator = build_qatk_poisson(
            self.device, self.qatk_ctx,
            atom_volume_m3=self.atom_volume_m3,
            orbs_per_atom=self.opa,
            vbi_V=self.Vbi,
        )
        if self.cfg.verbose:
            print(f"  QATK Poisson mesh : extent="
                  f"{tuple(round(v, 3) for v in self.qatk_ctx.extent_angstrom)} A"
                  f"  res={self.qatk_ctx.mesh_resolution}")

        self.NdNa_cells = None
        self.bond_charge_cells = None
        if self.poisson_formulation == "qatk_edd_injection":
            n_ref = self.n_qatk_ref
            if n_ref is None and (self.data_dir / "mulliken_qatk_per_atom.npy").is_file():
                n_ref = np.load(self.data_dir / "mulliken_qatk_per_atom.npy")
            if n_ref is not None:
                self.bond_charge_cells = build_bond_charge_cells(
                    self.translator, self.qatk_ctx,
                    n_ref, self.n_neutral_atom,
                )
                if self.cfg.verbose:
                    bc = self.bond_charge_cells
                    print(f"  bond-charge field : range "
                          f"[{bc.min():+.3e}, {bc.max():+.3e}]")

        set_qatk_source_frozen(self.poisson, self.qatk_ctx)
        self.poisson.phi.x.array[:] = 0.0
        self.poisson.enforce_dirichlet_values()
        self.poisson.reset_anderson()
        self.poisson.anderson_step(1.0, max_step=None)
        self.phi_atom_V = self.poisson.get_phi_atom() * V0
        self._poisson_set_bulk_mask()

    def _poisson_bootstrap_ndna_only(self) -> None:
        n_input = np.zeros_like(self.n_neutral_atom)
        ndna_mode = "cells" if self.NdNa_cells is not None else "atoms"
        self.poisson.set_inputs_from_atoms(
            n_input, np.zeros_like(n_input), np.zeros_like(n_input),
            self.NdNa_atom,
            ndna_mode=ndna_mode,
            rho_fixed_cells=self.NdNa_cells,
        )
        self.poisson.phi.x.array[:] = 0.0
        self.poisson.enforce_dirichlet_values()
        self.poisson.reset_anderson()
        self.poisson.anderson_step(1.0, max_step=None)
        self.phi_atom_V = self.poisson.get_phi_atom() * V0
        self._poisson_set_bulk_mask()

    def _poisson_set_bulk_mask(self) -> None:
        atom_z = self.translator.coords[:, self.contact_axis] + \
            self._fem_origin[self.contact_axis]
        z_junction = float(np.median(atom_z))
        self.bulk_mask = bulk_rho_mask_atoms(
            atom_z, z_junction, junction_half_width=8.0, contact_exclude_atoms=8)

    def _negf_density(self, phi_orb_V: np.ndarray) -> np.ndarray:
        delta_phi = (
            np.asarray(phi_orb_V, dtype=np.float64)
            - self.phi_ref_orb_V).astype(np.complex128)
        if self.cfg.use_spill_in:
            n_orb = negf_kstack_density_with_spill_in(
                self.H_bare_k, self.S_k, delta_phi,
                self.qsigL, self.qsigR, self.cE, self.cw, self.kweights,
                self.device_parts,
                orbs_per_atom=self.opa,
                baseline_per_orbital=self.oc.baseline_per_orbital,
                hermitise=True,
                n_workers=int(self.cfg.n_workers),
            )
        else:
            from negf_si import upper_arc_equilibrium_population_recursive
            n_orb_acc = np.zeros(self.n_orb, dtype=np.float64)
            diag = np.arange(self.n_orb)
            for ik in range(self.n_k):
                H = self.H_bare_k[ik].astype(np.complex128).copy()
                H[diag, diag] -= delta_phi
                n_orb_k = upper_arc_equilibrium_population_recursive(
                    H, self.S_k[ik],
                    sigma_fn=lambda *a, **kw: (_ for _ in ()).throw(
                        RuntimeError("cache only")),
                    contour_E=self.cE, contour_weights=self.cw,
                    eta=0.0, population_model="mulliken",
                    SL_arc_cache=self.qsigL[ik],
                    SR_arc_cache=self.qsigR[ik],
                    hermitise=True,
                    baseline_per_orbital=self.oc.baseline_per_orbital,
                )
                n_orb_acc += float(self.kweights[ik]) * n_orb_k
            n_orb = n_orb_acc
        n_atom = 2.0 * n_orb.reshape(self.n_atoms, self.opa).sum(axis=1)
        if self.cfg.equivalent_bulk_graft:
            # QATK equivalent-bulk BC: rigid 4+NdNa outside the junction window,
            # self-consistent arc depletion inside. Removes the arc's spurious
            # near-neutral contact charge before it reaches Poisson.
            from doping import device_nz_with_dopant_background
            n_atom = device_nz_with_dopant_background(
                n_atom, self.NdNa_atom, self.z_atom_axis, self.z_junction,
                n_neutral=4.0, junction_window_ang=self.cfg.junction_window_ang)
        return n_atom

    def _run_negf_poisson_inner(self) -> tuple[np.ndarray, np.ndarray, dict]:
        cfg = self.cfg

        def get_phi_orb() -> np.ndarray:
            if self.poisson_mode == "flat":
                return self.phi_atom_V.repeat(self.opa)
            phi_atom = self.poisson.get_phi_atom() * V0
            return self.translator.atoms_to_orbitals(phi_atom)

        def compute_density(phi_orb_V):
            n_atom = self._negf_density(phi_orb_V)
            return {
                "n_atom": n_atom,
                "p_atom": np.zeros_like(n_atom),
                "J_atom": np.zeros_like(n_atom),
            }

        def set_poisson_inputs(density_dict):
            n_atom = np.asarray(density_dict["n_atom"], dtype=float)
            if self.poisson_mode == "flat":
                rho = self.NdNa_atom - (n_atom - self.n_neutral_atom)
                return float(np.max(np.abs(rho[self.bulk_mask])))

            # Excess electron density (signed). Project out the net monopole:
            # the Poisson source rho = NdNa - n_input must integrate to zero
            # (sum NdNa = 0), else a spurious net charge in the finite box
            # distorts the profile and Vbi (see [[device-vbi-poisson-epsr]]).
            # NEGF returns n_total ~= 416 only approximately, so subtract the
            # per-atom mean; the per-atom shape (what drives the depletion
            # dipole) is untouched.
            n_input = n_atom - self.n_neutral_atom
            n_input = n_input - float(np.mean(n_input))

            # Debye / Thomas-Fermi screening Jacobian J = dn/d(phi/V0).  For the
            # doped bulk the majority-carrier density equals |NdNa|, so feeding
            # J = |NdNa| adds the linear screening term alpha*J*phi to the
            # Poisson operator (equivalent to -div(eps grad phi) + phi/L_Debye^2).
            # It is a pure convergence accelerator: the alpha*J*phi terms cancel
            # at the fixed point (phi == phi_old), so the solution is unchanged --
            # only the Gummel path is damped, killing the density<->phi limit cycle.
            J_atom = np.abs(self.NdNa_atom).astype(float)
            if self.poisson_formulation.startswith("qatk"):
                from poisson_qatk import set_qatk_source_scf
                set_qatk_source_scf(
                    self.poisson, self.qatk_ctx, n_atom, self.n_neutral_atom,
                    bond_charge_cells=self.bond_charge_cells,
                )
            else:
                ndna_mode = "cells" if self.NdNa_cells is not None else "atoms"
                self.poisson.set_inputs_from_atoms(
                    n_input,
                    np.zeros_like(n_atom),
                    J_atom,
                    self.NdNa_atom,
                    ndna_mode=ndna_mode,
                    rho_fixed_cells=self.NdNa_cells,
                )
            rho = self.NdNa_atom - n_input
            bulk = rho[self.bulk_mask]
            ndna_bulk = self.NdNa_atom[self.bulk_mask]
            return float(np.max(np.abs(bulk - ndna_bulk)))

        def solve_poisson_step(mix_poisson, max_step):
            if self.poisson_mode == "flat":
                return 0.0
            self.poisson.anderson_step(float(mix_poisson), max_step=max_step)
            self.phi_atom_V = self.poisson.get_phi_atom() * V0
            # Converge on the undamped fixed-point residual |phi_newton - phi_in|
            # (in V), NOT the damped step ~mix*|F| -- the latter shrinks with
            # ``mix`` and can report false convergence. ``last_F_norm`` is in
            # V0 units, so scale to volts.
            f_norm = getattr(self.poisson, "last_F_norm", None)
            if f_norm is None:
                return 0.0
            return float(f_norm) * V0

        # Clean, single-scheme Gummel loop: fixed potential ``mix`` + Anderson
        # acceleration (in the Poisson solver) + the Debye screening Jacobian
        # (set in ``set_poisson_inputs``).  The screening term is what tames the
        # stiff depletion response, so the historical adaptive-mix / adaptive
        # trust-radius / density-mix stabilisers are all OFF here -- they added
        # three interacting feedback loops on one noisy |rho| scalar and made the
        # iteration hard to reason about.  ``max_phi_step`` stays as a *constant*
        # safety cap (reject/grow churn disabled) so a stray step can't blow up.
        scf_cfg = SCFConfig(
            mix=cfg.mix,
            max_iter=cfg.max_iter,
            tol=cfg.tol,
            charge_tol=cfg.charge_tol,
            verbose=cfg.verbose,
            adaptive_mix=False,
            density_mix=cfg.density_mix,
            max_phi_step=cfg.max_phi_step,
            reject_grow_factor=0.0,
            trust_growth=1.0,
        )

        history = run_negf_poisson_scf(
            scf_cfg,
            get_phi_orb,
            compute_density,
            set_poisson_inputs,
            solve_poisson_step,
            iter_callback=cfg.iter_callback,
        )

        phi_orb_final = get_phi_orb()
        n_final = self._negf_density(phi_orb_final)
        return n_final, phi_orb_final, history

    def run(self) -> BareHEquilibriumSCFResult:
        t0 = time.time()
        cfg = self.cfg
        self._load_arrays()
        self._build_poisson()

        if cfg.verbose:
            print("=" * 72)
            print("Bare-H equilibrium SCF  (H_eff = H_bare - (phi - phi_ref))")
            print(f"  data_dir       : {self.data_dir}")
            print(f"  reference_dir  : {self.reference_dir}  (diagnostics only)")
            print(f"  sigma_dir      : {self.sigma_dir}")
            print(f"  Ef             : {self.Ef:+.6f} eV")
            print(f"  Vbi            : {self.Vbi:+.6f} V")
            print(f"  phi_ref mode   : {cfg.phi_ref_mode} "
                  f"(resolved: {getattr(self, 'phi_ref_mode_resolved', '?')}, "
                  f"ref={self.phi_ref_atom_V[0]:+.4f} V)")
            print(f"  poisson_mode   : {self.poisson_mode}")
            print(f"  poisson form.  : {self.poisson_formulation}")
            print(f"  Poisson contact: {cfg.poisson_contact_mode}")
            if getattr(self, "poisson_bc_right_neumann", False):
                print("  right face     : homogeneous Neumann (dphi/dn = 0)")
            if cfg.extension_bc_width > 0:
                print(f"  extension BC W : {cfg.extension_bc_width} atoms/side")
            print(f"  NdNa range     : [{self.NdNa_atom.min():+.3e}, "
                  f"{self.NdNa_atom.max():+.3e}] e/atom")

        n_final, phi_orb_final, history = self._run_negf_poisson_inner()
        if self.poisson_mode == "flat":
            phi_atom_final = self.phi_atom_V.copy()
        else:
            phi_atom_final = self.poisson.get_phi_atom() * V0

        elapsed = time.time() - t0
        if cfg.verbose:
            print(f"  SCF finished in {elapsed:.1f}s "
                  f"({len(history['residual'])} iterations)")
            if self.n_qatk_ref is not None:
                err = (n_final - self.n_qatk_ref) * 1e3
                print(f"  vs QATK n (diag): max|dn|={np.max(np.abs(err)):.4f} me/atom  "
                      f"rms={np.sqrt(np.mean(err**2)):.4f} me/atom")

        return BareHEquilibriumSCFResult(
            n_atom=n_final,
            phi_atom_V=phi_atom_final,
            phi_orb_V=phi_orb_final,
            history=history,
            phi_ref_orb_V=self.phi_ref_orb_V.copy(),
            elapsed_s=elapsed,
            config=cfg,
        )


def run_intrinsic_bare_h_scf(
    data_dir: Path | str,
    reference_dir: Path | str | None = None,
    **kwargs: Any,
) -> BareHEquilibriumSCFResult:
    cfg = BareHEquilibriumSCFConfig(
        data_dir=Path(data_dir),
        reference_dir=Path(reference_dir) if reference_dir else None,
        concentration_cm3=0.0,
        poisson_mode="flat",
        **kwargs,
    )
    return BareHEquilibriumSCF(cfg).run()
