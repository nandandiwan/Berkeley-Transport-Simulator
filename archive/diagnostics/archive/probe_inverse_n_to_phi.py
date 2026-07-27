"""
Inverse-direction Poisson sanity test: given the QATK reference n(z),
do we recover QATK's phi(z)?

Uses the production-quality Poisson source path:
  * sharp NdNa(r) on FEM cell centres (``doping_profile_to_cells``)
  * electron deviation from QATK ``density_matrix_kstack.npy`` (Gaussian smear)

The irreducible residual vs QATK is ~17 mV even with exact QATK EDD on cells;
see ``probe_translator_perfection.py`` for the full audit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from atom_fem_translator import AtomFEMTranslator
from atomistic_device import atomistic_device_from_tb_data
from doping import doping_profile_to_atoms
from fem_mesh import build_device_box_spaces
from negf_functions import V0
from poisson_si import PoissonFE3D, alpha_from_density_scale
from poisson_extension import extension_dirichlet_bcs
from poisson_source import load_qatk_edd_on_cells, ndna_cells_from_profile
from qatk_density import compare_dm_to_api_mulliken, load_qatk_mulliken_from_dm
from region_errors import (
    device_partitions,
    phi_errors_by_region,
    phi_slope_mV_per_angstrom,
)
from si_data import (
    doping_profile_from_tb_data,
    load_pn_junction_data,
)

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_PATH = ROOT / "tests" / "diagnostics" / "probe_inverse_n_to_phi.png"


def _run_poisson_once(
    poisson,
    NdNa_atom,
    NdNa_cells,
    n_atom,
    *,
    neutral: float = 4.0,
    use_edd: bool = False,
    translator=None,
    data_dir: Path | None = None,
):
    n_input = n_atom - neutral
    p_input = np.zeros_like(n_input)
    J_input = np.zeros_like(n_input)
    if use_edd:
        edd = load_qatk_edd_on_cells(translator, data_dir)
        n_cells = edd
    else:
        n_cells = None
    poisson.set_inputs_from_atoms(
        n_input, p_input, J_input, NdNa_atom,
        ndna_mode="cells", rho_fixed_cells=NdNa_cells)
    if use_edd:
        z = np.zeros(poisson.tr.n_cells)
        poisson.set_density_inputs(
            n_cells=n_cells, p_cells=z, J_cells=z,
            rho_fixed_cells=NdNa_cells)
    poisson.phi.x.array[:] = 0.0
    poisson.enforce_dirichlet_values()
    poisson.reset_anderson()
    dphi = poisson.anderson_step(1.0, max_step=None)[0]
    phi_atom = poisson.get_phi_atom() * V0
    rho = NdNa_atom - n_input
    return phi_atom, rho, float(dphi)


def _report_case(label, phi, phi_qatk, parts, z_atom, *, ext_bc_w: int = 0):
    err = phi - phi_qatk
    e = phi_errors_by_region(phi, phi_qatk, parts)
    print(f"\n{label}" + (f"  (extension BC W={ext_bc_w})" if ext_bc_w else ""))
    print(f"  global max      : {e.global_max_mV:.2f} mV")
    print(f"  L ext   max/rms : {e.L_ext_max_mV:.2f} / {e.L_ext_rms_mV:.2f} mV  "
          f"slope={phi_slope_mV_per_angstrom(phi, z_atom, parts.left_extension_atoms):+.2f} mV/Å")
    print(f"  scatter max/rms : {e.scatter_max_mV:.2f} / {e.scatter_rms_mV:.2f} mV")
    print(f"  R ext   max/rms : {e.R_ext_max_mV:.2f} / {e.R_ext_rms_mV:.2f} mV  "
          f"slope={phi_slope_mV_per_angstrom(phi, z_atom, parts.right_extension_atoms):+.2f} mV/Å")
    return err


def main():
    print("=" * 72)
    print("Inverse Poisson test: given n(z), do we recover QATK phi(z)?")
    print("  (production path: sharp NdNa cells + QATK DM n)")
    print("=" * 72)

    data = load_pn_junction_data(str(DATA_DIR))
    contact_axis = int(data.contact_axis)
    opa = int(data.orbs_per_atom or 10)
    n_qatk_api = np.load(DATA_DIR / "mulliken_qatk_per_atom.npy")
    phi_qatk_atom_V = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    Vbi = float(phi_qatk_atom_V[-8:].mean() - phi_qatk_atom_V[:8].mean())

    n_qatk_dm = n_qatk_api.copy()
    dm_stats = None
    if (DATA_DIR / "density_matrix_kstack.npy").is_file():
        dm_stats = compare_dm_to_api_mulliken(DATA_DIR)
        n_qatk_dm, _ = load_qatk_mulliken_from_dm(DATA_DIR, orbs_per_atom=opa)
        print(f"\n  QATK DM vs API Mulliken: max={dm_stats['max_me']:.6f} me  "
              f"rms={dm_stats['rms_me']:.6f} me")
    else:
        print("\n  (no density_matrix_kstack.npy — using API Mulliken only)")

    print(f"  Vbi               : {Vbi:.4f} V")
    print(f"  QATK n range (DM) : [{n_qatk_dm.min():.6f}, {n_qatk_dm.max():.6f}]")

    device = atomistic_device_from_tb_data(data)
    profile = doping_profile_from_tb_data(data, concentration_cm3=2.0e19)
    atom_volume_m3 = float(data.metadata["atom_volume_angstrom3"]) * 1.0e-30

    parts = device_partitions(data)

    def _make_poisson(*, extension_bc_width: int = 0):
        fem_mesh = build_device_box_spaces(device.extent, (4, 4, 280))
        translator = AtomFEMTranslator(
            device.coords_mesh, fem_mesh.domain, device.n_orbitals,
            orbs_per_atom=opa,
            physical_atom_volume_m3=atom_volume_m3, verbose=False)
        NdNa_atom = doping_profile_to_atoms(
            profile, translator.coords + device.origin, atom_volume_m3)
        NdNa_cells = ndna_cells_from_profile(
            profile, translator, np.asarray(device.origin))
        extra = ()
        if extension_bc_width > 0:
            extra = extension_dirichlet_bcs(
                translator, contact_axis, width_atoms=extension_bc_width,
                bc_left_V0=0.0, bc_right_V0=Vbi / V0)
        poisson = PoissonFE3D(
            fem_mesh.domain, fem_mesh.V, fem_mesh.Q, translator,
            eps_face=1e-6, anderson_depth=0, contact_axis=contact_axis)
        alpha = alpha_from_density_scale(
            length_unit_m=1.0e-10, density_scale_m3=1.0e24)
        poisson.make_problem(
            alpha, 11.7, 0.0, Vbi / V0, prefix="probe_inv_",
            extra_dirichlet_bcs=extra)
        return poisson, translator, NdNa_atom, NdNa_cells

    poisson, translator, NdNa_atom, NdNa_cells = _make_poisson()
    print(f"AtomFEMTranslator: {translator.n_atoms} atoms, "
          f"{translator.n_cells} cells, sigma={translator.sigma:.3f}")

    z_atom = translator.coords[:, contact_axis] + device.origin[contact_axis]
    order = np.argsort(z_atom)

    poisson, _, NdNa_atom, NdNa_cells = _make_poisson()
    phi_A, _, _ = _run_poisson_once(
        poisson, NdNa_atom, NdNa_cells, n_qatk_api)
    err_A = _report_case(
        "Case A: API Mulliken n(z) [legacy diagnostic]", phi_A,
        phi_qatk_atom_V, parts, z_atom)

    poisson, translator, NdNa_atom, NdNa_cells = _make_poisson()
    phi_B, _, _ = _run_poisson_once(
        poisson, NdNa_atom, NdNa_cells, n_qatk_dm)
    err_B = _report_case(
        "Case B: DM n + sharp NdNa (no extension BC)", phi_B,
        phi_qatk_atom_V, parts, z_atom)

    poisson, translator, NdNa_atom, NdNa_cells = _make_poisson(
        extension_bc_width=8)
    phi_Bp, _, _ = _run_poisson_once(
        poisson, NdNa_atom, NdNa_cells, n_qatk_dm)
    err_Bp = _report_case(
        "Case B+: DM n + sharp NdNa + ext BC W=8 [production]", phi_Bp,
        phi_qatk_atom_V, parts, z_atom, ext_bc_w=8)

    poisson, translator, NdNa_atom, NdNa_cells = _make_poisson(
        extension_bc_width=8)
    phi_C, _, _ = _run_poisson_once(
        poisson, NdNa_atom, NdNa_cells, n_qatk_dm,
        use_edd=True, translator=translator, data_dir=DATA_DIR)
    err_C = _report_case(
        "Case C: QATK EDD + sharp NdNa + ext BC W=8", phi_C,
        phi_qatk_atom_V, parts, z_atom, ext_bc_w=8)

    from poisson_qatk import (
        build_qatk_poisson,
        qatk_context_from_data,
        set_qatk_source_frozen,
    )
    qctx = qatk_context_from_data(DATA_DIR, device, mesh_resolution=None)
    poisson_q, tr_q = build_qatk_poisson(
        device, qctx,
        atom_volume_m3=atom_volume_m3,
        orbs_per_atom=opa,
        vbi_V=Vbi,
    )
    set_qatk_source_frozen(poisson_q, qctx)
    poisson_q.phi.x.array[:] = 0.0
    poisson_q.enforce_dirichlet_values()
    poisson_q.reset_anderson()
    poisson_q.anderson_step(1.0, max_step=None)
    phi_D = poisson_q.get_phi_atom() * V0
    err_D = _report_case(
        "Case D: QATK formulation rho=NdNa(z)-EDD (3.84A mesh)", phi_D,
        phi_qatk_atom_V, parts, z_atom)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.4, 1]))
    ax = axes[0]
    ax.plot(z_atom[order], phi_qatk_atom_V[order], "k-", lw=2.0,
            alpha=0.85, label="QATK phi (reference)")
    ax.plot(z_atom[order], phi_Bp[order], "C0.-", ms=3, lw=1.0,
            label=fr"B+: prod  ($\max|\Delta\phi|$="
                  fr"{np.max(np.abs(err_Bp))*1000:.1f} mV)")
    ax.plot(z_atom[order], phi_D[order], "C3:", ms=3, lw=1.2,
            label=fr"D: QATK mesh  ($\max|\Delta\phi|$="
                  fr"{np.max(np.abs(err_D))*1000:.1f} mV)")
    ax.axhline(0.0, color="gray", ls=":", alpha=0.4)
    ax.axhline(Vbi, color="gray", ls=":", alpha=0.4)
    ax.set_ylabel(r"$\phi$ (V)")
    ax.set_title("Berkeley Poisson at frozen QATK n(z)")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)

    ax = axes[1]
    ax.plot(z_atom[order], err_B[order] * 1000, "C1--", ms=3, lw=1,
            label="Case B no ext BC (mV)")
    ax.plot(z_atom[order], err_Bp[order] * 1000, "C0.-", ms=3,
            label="Case B+ prod W=8 (mV)")
    ax.plot(z_atom[order], err_D[order] * 1000, "C3:", ms=3,
            label="Case D QATK mesh (mV)")
    ax.axhline(0.0, color="k", ls=":", alpha=0.5)
    ax.set_xlabel("z (Å)")
    ax.set_ylabel(r"$\phi - \phi_{\rm QATK}$ (mV)")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=120)
    plt.close(fig)
    print(f"\nSaved plot -> {OUT_PATH}")

    np.savez(
        OUT_PATH.with_suffix(".npz"),
        z_atom=z_atom,
        phi_qatk=phi_qatk_atom_V,
        n_qatk_api=n_qatk_api,
        n_qatk_dm=n_qatk_dm,
        NdNa_atom=NdNa_atom,
        phi_A=phi_A,
        phi_B=phi_B,
        phi_B_prod=phi_Bp,
        phi_C=phi_C,
        phi_D=phi_D,
        err_A_mV=err_A * 1e3,
        err_B_mV=err_B * 1e3,
        err_B_prod_mV=err_Bp * 1e3,
        err_C_mV=err_C * 1e3,
        err_D_mV=err_D * 1e3,
        dm_max_me=dm_stats["max_me"] if dm_stats else np.nan,
    )


if __name__ == "__main__":
    main()
