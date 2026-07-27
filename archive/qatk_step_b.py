"""QATK workflow step B: assemble device from step-A electrode SCF.

QuantumATK step B attaches equivalent-bulk extensions (8 Si atoms per side)
to the central scattering region and seeds the device with converged electrode
``phi(z)``, ``n(z)``, and compensation charge from step A.

The TB Hamiltonian for all 104 atoms is already in the QATK export; this module
packages region masks, ``LeadBulkBC`` objects, initial ``phi(z)``, and doping
for step C (device Poisson + NEGF).

Cache layout (default ``/tmp/qatk_workflow/``):

  step_a.json   — electrode SCF output (from ``qatk_workflow.run_step_a``)
  step_b.json   — metadata + scalar BCs
  step_b.npz    — arrays for step C

Run standalone:
    PYTHONPATH=device_sims:. python -u device_sims/qatk_step_b.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from device_setup import LeadBulkBC
from isolated_electrode_scf import electrode_blocks_for_side, run_isolated_electrode_scf
from lead_bulk_scf import (
    _equilibrium_contour_for_method,
    _lead_negf_density_at_phi,
    _promote_lead_block_stacks,
)
from si_data import (
    extension_atom_indices_from_metadata,
    load_pn_junction_data,
    ndna_atom_from_pn_tags,
)

DATA_DIR = ROOT / "DFT_data" / "TB_pn_junction_2e19"
PURE = Path("/tmp/qatk_lead_principal")
CACHE_DIR = Path("/tmp/qatk_workflow")


@dataclass
class QatkDeviceBuild:
    """Device assembly ready for step-C SCF."""

    left_idx: np.ndarray
    right_idx: np.ndarray
    central_idx: np.ndarray
    BC_L_V: float
    BC_R_V: float
    Vbi_step_A_V: float
    phi_init_atom_V: np.ndarray
    NdNa_atom: np.ndarray
    n_neutral_atom: np.ndarray
    lead_bulk_bcs: tuple[LeadBulkBC, LeadBulkBC]
    coords_angstrom: np.ndarray
    contact_axis: int
    n_lead_orbitals: int
    orbs_per_atom: int
    metadata: dict = field(default_factory=dict)

    def as_json(self) -> dict:
        return {
            "BC_L_V": float(self.BC_L_V),
            "BC_R_V": float(self.BC_R_V),
            "Vbi_step_A_V": float(self.Vbi_step_A_V),
            "n_atoms": int(self.coords_angstrom.shape[0]),
            "n_left_ext": int(self.left_idx.size),
            "n_right_ext": int(self.right_idx.size),
            "n_central": int(self.central_idx.size),
            "contact_axis": int(self.contact_axis),
            "n_lead_orbitals": int(self.n_lead_orbitals),
            "orbs_per_atom": int(self.orbs_per_atom),
            "phi_init_range_V": [
                float(self.phi_init_atom_V.min()),
                float(self.phi_init_atom_V.max()),
            ],
            **self.metadata,
        }


def load_step_a_cache(path: Path | None = None) -> dict:
    path = Path(path or CACHE_DIR / "step_a.json")
    if not path.is_file():
        raise FileNotFoundError(
            f"step A cache not found at {path}. "
            "Run: python -u device_sims/qatk_workflow.py --step-a-only")
    return json.loads(path.read_text())


def compute_left_extension_n_bulk_orb(
    data,
    Ef: float,
    density_method: str = "negf_ozaki",
    *,
    exact_negf: bool = False,
) -> np.ndarray:
    """Spin-resolved n per orbital on the L extension at phi=0 (gauge pin).

    Default (``exact_negf=False``): uniform bulk target ``n_spin = (4+NdNa)/2``.
    At the pinned left contact ``phi=0`` this matches charge neutrality for the
    p-type extension without a costly Sancho-Rubio sweep (the pure-bulk and
    device L blocks both overflow on some Ozaki points at phi=0).

    Pass ``exact_negf=True`` to run the full contour NEGF on device-export L
    blocks (~minutes, may warn on overflow).
    """
    n_lead = int(data.metadata["n_lead_orbitals"])
    NdNa_L = float(data.metadata["doping_compensation_per_atom"]["p_type"])
    n_spin = 0.5 * (4.0 + NdNa_L)
    if not exact_negf:
        return np.full(n_lead, n_spin, dtype=float)

    from si_data import lead_principal_layer_blocks_kresolved

    kres = lead_principal_layer_blocks_kresolved(data)
    if kres is None:
        raise ValueError("k-resolved lead blocks required")
    blocks, kw = kres
    hb, kw_s = electrode_blocks_for_side("L", blocks, kw, pure_bulk_dir=None)
    H00_k, H01_k, H10_k, S00_k, S01_k, S10_k = _promote_lead_block_stacks(*hb)
    cE, cW, baseline, herm = _equilibrium_contour_for_method(
        density_method, mu_lead_eV=Ef, KT_eV=0.025852)
    n_2pl = _lead_negf_density_at_phi(
        0.0,
        H00_k=H00_k, H01_k=H01_k, H10_k=H10_k,
        S00_k=S00_k, S01_k=S01_k, S10_k=S10_k,
        kweights=kw_s,
        contour_E=cE, contour_W=cW,
        baseline_per_orbital=baseline,
        hermitise=herm,
    )
    n_orb = np.asarray(n_2pl[:n_lead], dtype=float)
    if not np.all(np.isfinite(n_orb)):
        print(f"  WARNING: L-extension NEGF returned non-finite n; "
              f"using uniform n_spin={n_spin:.6f}")
        n_orb = np.full(n_lead, n_spin, dtype=float)
    return n_orb


def _density_at_uniform_phi(
    *,
    side: str,
    phi_V: float,
    NdNa_per_atom: float,
    data,
    Ef: float,
    density_method: str,
    pure_bulk_dir: Path | None,
) -> np.ndarray:
    """Per-orbital spin density on the 8-atom extension at uniform phi."""
    from si_data import lead_principal_layer_blocks_kresolved

    kres = lead_principal_layer_blocks_kresolved(data)
    if kres is None:
        raise ValueError("k-resolved lead blocks required")
    blocks, kw = kres
    if str(side).upper().startswith("L") and float(phi_V) == 0.0:
        return compute_left_extension_n_bulk_orb(data, Ef, density_method)
    use_pure = pure_bulk_dir if str(side).upper().startswith("R") else None
    hb, kw_s = electrode_blocks_for_side(side, blocks, kw, use_pure)
    H00_k, H01_k, H10_k, S00_k, S01_k, S10_k = _promote_lead_block_stacks(*hb)
    n_lead = int(H00_k.shape[1])
    cE, cW, baseline, herm = _equilibrium_contour_for_method(
        density_method, mu_lead_eV=Ef, KT_eV=0.025852)
    n_2pl = _lead_negf_density_at_phi(
        float(phi_V),
        H00_k=H00_k, H01_k=H01_k, H10_k=H10_k,
        S00_k=S00_k, S01_k=S01_k, S10_k=S10_k,
        kweights=kw_s,
        contour_E=cE, contour_W=cW,
        baseline_per_orbital=baseline,
        hermitise=herm,
    )
    return np.asarray(n_2pl[:n_lead], dtype=float)


def _resolve_right_electrode(
    step_a: dict,
    *,
    data,
    Ef: float,
    density_method: str,
    pure_bulk_dir: Path | None,
    rerun_if_missing: bool,
):
    """Return (phi_bulk_R, phi_atom_R, n_bulk_orb_R) from step A cache or rerun."""
    phi_bulk_R = float(step_a["phi_bulk_R_V"])
    n_bulk_orb = step_a.get("n_bulk_orb_R")
    phi_atom = step_a.get("phi_atom_R_V")

    if n_bulk_orb is not None and phi_atom is not None:
        return phi_bulk_R, np.asarray(phi_atom, dtype=float), np.asarray(
            n_bulk_orb, dtype=float)

    if not rerun_if_missing:
        raise ValueError(
            "step_a.json is missing n_bulk_orb_R / phi_atom_R_V; "
            "re-run step A or pass rerun_electrode=True")

    from si_data import lead_principal_layer_blocks_kresolved

    print("  [step B] re-running R-electrode SCF (cache incomplete)...")
    sys.stdout.flush()
    blocks, kw = lead_principal_layer_blocks_kresolved(data)
    NdNa_R = float(data.metadata["doping_compensation_per_atom"]["n_type"])
    coords = np.asarray(data.coords_all, dtype=float)
    n_lead = int(data.metadata["n_lead_orbitals"])
    opa = int(data.orbs_per_atom or 10)
    z_ext_R = coords[-n_lead // opa:, data.contact_axis]
    hb, kw_R = electrode_blocks_for_side("R", blocks, kw, pure_bulk_dir)
    H00, H01, H10, S00, S01, S10 = hb
    res = run_isolated_electrode_scf(
        side="R",
        NdNa_per_atom=NdNa_R,
        mu_lead_eV=Ef,
        z_atom_angstrom=z_ext_R,
        H00_k=H00, H01_k=H01, H10_k=H10,
        S00_k=S00, S01_k=S01, S10_k=S10,
        kweights=kw_R,
        poisson_mode=str(step_a.get("poisson_mode", "equivalent_bulk")),
        density_method=density_method,
        verbose=True,
    )
    return float(res.phi_bulk_V), res.phi_atom_V, res.n_bulk_orb


def _build_phi_init(
    *,
    n_atoms: int,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    central_idx: np.ndarray,
    BC_L_V: float,
    BC_R_V: float,
    phi_atom_R: np.ndarray | None,
    z_all: np.ndarray,
    contact_axis: int,
) -> np.ndarray:
    """Seed device phi: L ext = BC_L, R ext from step-A spatial profile, central ramp."""
    phi = np.zeros(n_atoms, dtype=float)
    phi[left_idx] = float(BC_L_V)
    if phi_atom_R is not None and phi_atom_R.size == right_idx.size:
        order_r = np.argsort(z_all[right_idx, contact_axis])
        phi[right_idx] = np.asarray(phi_atom_R, dtype=float)[order_r]
    else:
        phi[right_idx] = float(BC_R_V)
    if central_idx.size:
        z_c = z_all[central_idx, contact_axis]
        phi_L_eff = float(np.mean(phi[left_idx]))
        phi_R_eff = float(np.mean(phi[right_idx]))
        phi[central_idx] = np.interp(
            z_c,
            [float(z_all[left_idx, contact_axis].max()),
             float(z_all[right_idx, contact_axis].min())],
            [phi_L_eff, phi_R_eff],
        )
    return phi


def build_qatk_device_step_b(
    data,
    step_a: dict,
    *,
    pure_bulk_dir: Path | None = PURE,
    density_method: str | None = None,
    rerun_electrode: bool = False,
    exact_L_negf: bool = False,
) -> QatkDeviceBuild:
    """Assemble QATK step-B device package from TB data + step-A cache."""
    density_method = density_method or str(
        step_a.get("density_method", "negf_ozaki"))
    Ef = float(data.fermi_level_eV)
    opa = int(data.orbs_per_atom or 10)
    n_lead = int(data.metadata["n_lead_orbitals"])
    contact_axis = int(data.contact_axis)
    coords = np.asarray(data.coords_all, dtype=float)

    ext = extension_atom_indices_from_metadata(data)
    if ext is None:
        raise ValueError("cannot infer extension atom indices from metadata")
    left_idx, right_idx = ext
    all_idx = np.arange(coords.shape[0], dtype=int)
    central_mask = np.ones(coords.shape[0], dtype=bool)
    central_mask[left_idx] = False
    central_mask[right_idx] = False
    central_idx = all_idx[central_mask]

    BC_L_V = float(step_a.get("phi_bulk_L_V", 0.0))
    phi_bulk_R, phi_atom_R, n_bulk_orb_R = _resolve_right_electrode(
        step_a, data=data, Ef=Ef, density_method=density_method,
        pure_bulk_dir=pure_bulk_dir, rerun_if_missing=rerun_electrode)
    BC_R_V = float(phi_bulk_R)
    Vbi_step_A = float(step_a.get("Vbi_step_A_V", BC_R_V - BC_L_V))

    NdNa_L = float(data.metadata["doping_compensation_per_atom"]["p_type"])
    n_bulk_orb_L = step_a.get("n_bulk_orb_L")
    if n_bulk_orb_L is not None:
        n_bulk_orb_L = np.asarray(n_bulk_orb_L, dtype=float)
        print("  [step B] L-extension n from step_a cache")
    else:
        print("  [step B] L-extension n at phi=0 "
              f"({'exact NEGF' if exact_L_negf else 'bulk target'})...")
        sys.stdout.flush()
        n_bulk_orb_L = compute_left_extension_n_bulk_orb(
            data, Ef, density_method, exact_negf=exact_L_negf)

    phi_init = _build_phi_init(
        n_atoms=coords.shape[0],
        left_idx=left_idx,
        right_idx=right_idx,
        central_idx=central_idx,
        BC_L_V=BC_L_V,
        BC_R_V=BC_R_V,
        phi_atom_R=phi_atom_R,
        z_all=coords,
        contact_axis=contact_axis,
    )

    NdNa_atom = ndna_atom_from_pn_tags(data)
    if NdNa_atom is None:
        raise ValueError("PN junction NdNa tags missing from dataset")
    n_neutral_atom = 4.0 + NdNa_atom.astype(np.float64)

    bc_L = LeadBulkBC(
        side="L",
        phi_V=BC_L_V,
        n_bulk_orb=n_bulk_orb_L,
        extension_atom_indices=left_idx,
        metadata={"source": "step_a_gauge_pin", "NdNa": NdNa_L},
    )
    bc_R = LeadBulkBC(
        side="R",
        phi_V=BC_R_V,
        n_bulk_orb=n_bulk_orb_R,
        extension_atom_indices=right_idx,
        metadata={"source": "step_a_electrode_scf", "NdNa": float(
            data.metadata["doping_compensation_per_atom"]["n_type"])},
    )

    meta = data.metadata or {}
    return QatkDeviceBuild(
        left_idx=np.asarray(left_idx, dtype=int),
        right_idx=np.asarray(right_idx, dtype=int),
        central_idx=np.asarray(central_idx, dtype=int),
        BC_L_V=BC_L_V,
        BC_R_V=BC_R_V,
        Vbi_step_A_V=Vbi_step_A,
        phi_init_atom_V=phi_init,
        NdNa_atom=NdNa_atom,
        n_neutral_atom=n_neutral_atom,
        lead_bulk_bcs=(bc_L, bc_R),
        coords_angstrom=coords,
        contact_axis=contact_axis,
        n_lead_orbitals=n_lead,
        orbs_per_atom=opa,
        metadata={
            "equivalent_electrode_lengths_A": meta.get(
                "equivalent_electrode_lengths_angstrom"),
            "density_method": density_method,
            "fermi_level_eV": Ef,
        },
    )


def save_step_b(build: QatkDeviceBuild, cache_dir: Path | None = None) -> tuple[Path, Path]:
    cache_dir = Path(cache_dir or CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    json_path = cache_dir / "step_b.json"
    npz_path = cache_dir / "step_b.npz"
    json_path.write_text(json.dumps(build.as_json(), indent=2))
    np.savez(
        npz_path,
        left_idx=build.left_idx,
        right_idx=build.right_idx,
        central_idx=build.central_idx,
        phi_init_atom_V=build.phi_init_atom_V,
        NdNa_atom=build.NdNa_atom,
        n_neutral_atom=build.n_neutral_atom,
        coords_angstrom=build.coords_angstrom,
        n_bulk_orb_L=build.lead_bulk_bcs[0].n_bulk_orb,
        n_bulk_orb_R=build.lead_bulk_bcs[1].n_bulk_orb,
        BC_L_V=np.array([build.BC_L_V]),
        BC_R_V=np.array([build.BC_R_V]),
    )
    return json_path, npz_path


def load_step_b(cache_dir: Path | None = None) -> tuple[dict, dict[str, np.ndarray]]:
    cache_dir = Path(cache_dir or CACHE_DIR)
    meta = json.loads((cache_dir / "step_b.json").read_text())
    npz = dict(np.load(cache_dir / "step_b.npz"))
    return meta, npz


def run_step_b(
    *,
    step_a_path: Path | None = None,
    data_dir: Path | None = None,
    cache_dir: Path | None = None,
    rerun_electrode: bool = False,
    exact_L_negf: bool = False,
) -> QatkDeviceBuild:
    """Load step A, build device, write step B cache."""
    t0 = time.time()
    step_a = load_step_a_cache(step_a_path)
    data = load_pn_junction_data(str(data_dir or DATA_DIR))
    print("  [step B] assembling device (extensions + electrode BCs)...")
    sys.stdout.flush()
    build = build_qatk_device_step_b(
        data, step_a, rerun_electrode=rerun_electrode,
        exact_L_negf=exact_L_negf)
    json_path, npz_path = save_step_b(build, cache_dir)
    elapsed = time.time() - t0
    print(f"  regions           : L ext={build.left_idx.size}, "
          f"central={build.central_idx.size}, "
          f"R ext={build.right_idx.size} atoms")
    print(f"  BCs (step A)      : phi_L={build.BC_L_V:+.5f} V, "
          f"phi_R={build.BC_R_V:+.5f} V, "
          f"Vbi_A={build.Vbi_step_A_V:+.5f} V")
    print(f"  phi_init range    : [{build.phi_init_atom_V.min():+.4f}, "
          f"{build.phi_init_atom_V.max():+.4f}] V")
    print(f"  step B cache      : {json_path}")
    print(f"                    : {npz_path}  ({elapsed:.1f} s)")
    return build


def main():
    p = argparse.ArgumentParser(description="QATK step B: build device from step A")
    p.add_argument("--step-a", type=Path, default=CACHE_DIR / "step_a.json")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    p.add_argument("--rerun-electrode", action="store_true",
                   help="Re-run R-electrode SCF if step_a cache lacks n_bulk_orb")
    p.add_argument("--exact-L-negf", action="store_true",
                   help="Full contour NEGF for L extension (slow; default is "
                        "uniform bulk target at phi=0).")
    args = p.parse_args()

    print("=" * 72)
    print("QATK step B: device assembly (central + equivalent extensions)")
    print("=" * 72)
    run_step_b(
        step_a_path=args.step_a,
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        rerun_electrode=args.rerun_electrode,
        exact_L_negf=args.exact_L_negf,
    )


if __name__ == "__main__":
    main()
