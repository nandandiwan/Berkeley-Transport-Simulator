#!/usr/bin/env python3
"""Before/after translator + Poisson comparison plots for the 2e19 pn junction.

Compares legacy vs improved source paths on frozen QATK n(z) -> phi(z).

Run (from ``src/``, requires ``negf_env``)::

    PYTHONPATH=device_sims negf_env/bin/python -u \\
        device_sims/diagnostics/plot_translator_improvement.py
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
from poisson_qatk import (
    build_qatk_poisson,
    qatk_context_from_data,
    set_qatk_source_frozen,
)
from qatk_density import load_qatk_mulliken_from_dm
from region_errors import device_partitions, phi_errors_by_region
from si_data import doping_profile_from_tb_data, load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR = ROOT / "tests" / "diagnostics" / "plots"
OUT_PNG = OUT_DIR / "translator_improvement_summary.png"


def _solve_berkeley(
    device, profile, atom_vol, opa, n_atom, *,
    ndna_cells=False,
    use_edd=False,
    extension_bc_width=0,
    label="",
):
    data = load_pn_junction_data(str(DATA_DIR))
    phi_q = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    Vbi = float(phi_q[-8:].mean() - phi_q[:8].mean())
    ca = int(data.contact_axis)
    parts = device_partitions(data)

    fem = build_device_box_spaces(device.extent, (4, 4, 280))
    tr = AtomFEMTranslator(
        device.coords_mesh, fem.domain, device.n_orbitals,
        orbs_per_atom=opa, physical_atom_volume_m3=atom_vol, verbose=False)
    NdNa_atom = doping_profile_to_atoms(
        profile, tr.coords + device.origin, atom_vol)
    n_input = n_atom - 4.0
    z = np.zeros_like(NdNa_atom)

    if ndna_cells:
        rho_fixed = ndna_cells_from_profile(
            profile, tr, np.asarray(device.origin))
    else:
        rho_fixed = None

    extra = ()
    if extension_bc_width > 0:
        extra = extension_dirichlet_bcs(
            tr, ca, width_atoms=extension_bc_width,
            bc_left_V0=0.0, bc_right_V0=Vbi / V0)

    poisson = PoissonFE3D(
        fem.domain, fem.V, fem.Q, tr,
        eps_face=1e-6, anderson_depth=0, contact_axis=ca)
    safe = "".join(c if c.isalnum() else "_" for c in label)[:24]
    poisson.make_problem(alpha_from_density_scale(), 11.7, 0.0, Vbi / V0,
                         prefix=f"plt_{safe}_", extra_dirichlet_bcs=extra)
    if use_edd:
        edd = load_qatk_edd_on_cells(tr, DATA_DIR)
        zc = np.zeros(tr.n_cells)
        poisson.set_density_inputs(
            n_cells=edd, p_cells=zc, J_cells=zc, rho_fixed_cells=rho_fixed)
    elif rho_fixed is not None:
        n_cells = tr.atom_to_fem_density(n_input)
        zc = np.zeros(tr.n_cells)
        poisson.set_density_inputs(
            n_cells=n_cells, p_cells=zc, J_cells=zc,
            rho_fixed_cells=rho_fixed)
    else:
        poisson.set_inputs_from_atoms(n_input, z, z, NdNa_atom)

    poisson.phi.x.array[:] = 0.0
    poisson.enforce_dirichlet_values()
    poisson.reset_anderson()
    poisson.anderson_step(1.0, max_step=None)
    phi = poisson.get_phi_atom() * V0
    z_atom = tr.coords[:, ca] + device.origin[ca]
    err = phi - phi_q
    regional = phi_errors_by_region(phi, phi_q, parts).as_dict()
    return dict(
        label=label, phi=phi, err=err, z_atom=z_atom, phi_q=phi_q,
        max_mV=float(np.max(np.abs(err)) * 1e3),
        rms_mV=float(np.sqrt(np.mean(err ** 2)) * 1e3),
        regional=regional,
    )


def _solve_qatk_mesh(device, atom_vol, opa):
    phi_q = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    Vbi = float(phi_q[-8:].mean() - phi_q[:8].mean())
    data = load_pn_junction_data(str(DATA_DIR))
    ca = int(data.contact_axis)
    parts = device_partitions(data)
    qctx = qatk_context_from_data(DATA_DIR, device, mesh_resolution=None)
    poisson, tr = build_qatk_poisson(
        device, qctx, atom_volume_m3=atom_vol,
        orbs_per_atom=opa, vbi_V=Vbi)
    set_qatk_source_frozen(poisson, qctx)
    poisson.phi.x.array[:] = 0.0
    poisson.enforce_dirichlet_values()
    poisson.reset_anderson()
    poisson.anderson_step(1.0, max_step=None)
    phi = poisson.get_phi_atom() * V0
    z_atom = tr.coords[:, ca] + device.origin[ca]
    err = phi - phi_q
    regional = phi_errors_by_region(phi, phi_q, parts).as_dict()
    return dict(
        label="QATK mesh\nNdNa−EDD", phi=phi, err=err, z_atom=z_atom,
        phi_q=phi_q,
        max_mV=float(np.max(np.abs(err)) * 1e3),
        rms_mV=float(np.sqrt(np.mean(err ** 2)) * 1e3),
        regional=regional,
    )


def main():
    print("=" * 72)
    print("Translator improvement plots")
    print("=" * 72)

    data = load_pn_junction_data(str(DATA_DIR))
    device = atomistic_device_from_tb_data(data)
    profile = doping_profile_from_tb_data(data, concentration_cm3=2.0e19)
    atom_vol = float(data.metadata["atom_volume_angstrom3"]) * 1e-30
    opa = int(data.orbs_per_atom or 10)

    n_api = np.load(DATA_DIR / "mulliken_qatk_per_atom.npy")
    n_dm, _ = load_qatk_mulliken_from_dm(DATA_DIR, orbs_per_atom=opa)

    cases = [
        _solve_berkeley(
            device, profile, atom_vol, opa, n_api,
            ndna_cells=False, label="legacy\nAPI Mulliken\nGauss NdNa"),
        _solve_berkeley(
            device, profile, atom_vol, opa, n_dm,
            ndna_cells=False, label="DM n\nGauss NdNa"),
        _solve_berkeley(
            device, profile, atom_vol, opa, n_dm,
            ndna_cells=True, extension_bc_width=8,
            label="DM n\nsharp NdNa\n+ ext BC W=8"),
        _solve_berkeley(
            device, profile, atom_vol, opa, n_dm,
            ndna_cells=True, use_edd=True, label="DM n\nsharp NdNa\n+ QATK EDD"),
        _solve_qatk_mesh(device, atom_vol, opa),
    ]

    print(f"\n{'case':40s}  global  L-ext  scatter  R-ext")
    print("-" * 72)
    for c in cases:
        r = c.get("regional", {})
        print(f"{c['label'].replace(chr(10), ' '):40s}  "
              f"{c['max_mV']:6.1f}  "
              f"{r.get('L_ext_max_mV', float('nan')):6.1f}  "
              f"{r.get('scatter_max_mV', float('nan')):6.1f}  "
              f"{r.get('R_ext_max_mV', float('nan')):6.1f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    order = np.argsort(cases[0]["z_atom"])
    z = cases[0]["z_atom"][order]
    phi_q = cases[0]["phi_q"][order]

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1], hspace=0.32, wspace=0.28)

    # Panel 1: phi(z) profiles
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(z, phi_q, "k-", lw=2.2, label="QATK φ (reference)")
    colors = ["C3", "C1", "C0", "C2", "C4"]
    for c, col in zip(cases, colors):
        phi_s = c["phi"][order]
        ax1.plot(z, phi_s, color=col, lw=1.2, ls="--", alpha=0.9,
                 label=f"{c['label'].replace(chr(10), ' ')}  "
                       f"(max err {c['max_mV']:.1f} mV)")
    ax1.set_xlabel("z (Å)")
    ax1.set_ylabel("φ (V)")
    ax1.set_title("Frozen n(z) → φ(z): legacy vs improved translator paths")
    ax1.legend(loc="best", fontsize=8, ncol=2)
    ax1.grid(alpha=0.3)

    # Panel 2: bar chart max error
    ax2 = fig.add_subplot(gs[1, 0])
    labels_short = [
        "API+\nGauss", "DM+\nGauss", "DM+\nsharp+BC", "DM+EDD", "QATK\nmesh"]
    maxes = [c["max_mV"] for c in cases]
    bars = ax2.bar(labels_short, maxes, color=colors, edgecolor="k", lw=0.5)
    ax2.axhline(17.5, color="gray", ls=":", lw=1, label="~17 mV floor")
    ax2.set_ylabel("max |φ − φ_QATK| (mV)")
    ax2.set_title("Max φ error by source path")
    ax2.set_yscale("log")
    ax2.grid(alpha=0.3, axis="y", which="both")
    for bar, val in zip(bars, maxes):
        ax2.text(bar.get_x() + bar.get_width() / 2, val * 1.08,
                 f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    # Panel 3: residual phi for best vs legacy
    ax3 = fig.add_subplot(gs[1, 1])
    err_legacy = cases[0]["err"][order] * 1e3
    err_best = cases[2]["err"][order] * 1e3
    ax3.plot(z, err_legacy, "C3.-", ms=3, lw=1,
             label=f"legacy ({cases[0]['max_mV']:.0f} mV max)")
    ax3.plot(z, err_best, "C0.-", ms=3, lw=1,
             label=f"prod B+ W=8 ({cases[2]['max_mV']:.1f} mV max)")
    ax3.axhline(0, color="k", lw=0.4)
    ax3.set_xlabel("z (Å)")
    ax3.set_ylabel("φ − φ_QATK (mV)")
    ax3.set_title("Residual: legacy vs production path")
    ax3.legend(fontsize=9)
    ax3.grid(alpha=0.3)

    fig.suptitle(
        "Translator / Poisson improvement (2e19 pn, frozen QATK n)\n"
        f"API→DM: {cases[0]['max_mV']:.0f} → {cases[2]['max_mV']:.1f} mV  "
        f"({cases[0]['max_mV']/cases[2]['max_mV']:.0f}× reduction)",
        fontsize=11, y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved -> {OUT_PNG}")

    np.savez(
        OUT_DIR / "translator_improvement_summary.npz",
        z=z,
        phi_qatk=phi_q,
        cases=np.array([(c["label"], c["max_mV"], c["rms_mV"])
                        for c in cases], dtype=object),
    )


if __name__ == "__main__":
    main()
