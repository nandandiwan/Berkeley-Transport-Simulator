#!/usr/bin/env python3
"""Bare-Poisson 1-shot test for the Si PN equilibrium SCF.

What this does
--------------
Runs the same NEGF + Poisson stack as ``silicon_pn_equilibrium.py``, but
freezes the NEGF density at ``phi_init`` and takes a *single* full
Poisson Newton step with ``J = 0`` (bare Poisson, no carrier-response
damping). The output ``phi`` is what the SCF would converge to if the
carriers were truly frozen at the initial guess. Comparing this to
``phi_init`` reveals the kick the Poisson solver wants to give on the
first iteration -- useful for sanity-checking the Newton direction
relative to the manual snapshots from longer SCF runs.

Outputs
-------
``device_sims/plots/bare_poisson_test.png`` -- 4-panel figure showing
``phi_init(z)``, ``phi_after_bare_poisson(z)``, ``delta_phi``, and the
atom-resolved fixed-charge plus electron count.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parents[2]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from atomistic_device import atomistic_device_from_tb_data
from device_config import (
    ChargeReferenceOptions,
    ContourIntegrationSpec,
    DensityIntegrationSpec,
    EnergyGridSpec,
    NEGFOptions,
)
from device_setup import DeviceSimulationSpec
from si_data import (
    doping_profile_from_tb_data,
    load_pn_junction_data,
    load_sancho_rubio_leads_from_silicon_data,
)
from si_device_runner import (
    SiliconNanowireSCFOptions,
    run_silicon_nanowire_device,
)
from silicon_pn_equilibrium import _compute_lead_bulk_bcs


def main():
    data_dir = (_HERE.parent / "DFT_data" / "TB_pn_junction").resolve()
    plot_dir = _HERE / "plots"
    plot_dir.mkdir(exist_ok=True)

    print("=" * 72)
    print("Bare-Poisson test: 1 NEGF call -> 1 Poisson solve (J=0)")
    print("=" * 72)
    data = load_pn_junction_data(data_dir)
    device = atomistic_device_from_tb_data(data)
    leads = load_sancho_rubio_leads_from_silicon_data(data_dir)
    profile = doping_profile_from_tb_data(data, concentration_cm3=5e20)

    contact_axis = data.contact_axis
    ef = float(data.fermi_level_eV)
    bcs, _bulk_results = _compute_lead_bulk_bcs(
        data, profile, contact_axis, ef, n_kz=64, verbose=True)

    contour_window = (ef - 15.0, ef + 1.0)
    energy_grid = np.linspace(contour_window[0], contour_window[1], 192)

    setup = DeviceSimulationSpec(
        device=device,
        mesh_resolution=(4, 4, 80),
        Ef=ef,
        V_bias=0.0,
        bias_convention="right_drop",
        contact_axis=contact_axis,
        eps_r=11.7,
        poisson_bc="lead_bulk",
        doping=profile,
        lead_bulk_bcs=bcs,
        negf=NEGFOptions(
            eta=1e-3,
            population_model="mulliken",
            density_mode="full",
            n_workers=8,
        ),
        charge=ChargeReferenceOptions(
            charge_model="electron_reference",
            neutralize_initial_charge=True,
        ),
        density_integration=DensityIntegrationSpec(
            strategy="equilibrium_contour",
            energy_grid=EnergyGridSpec(
                n_points=energy_grid.size,
                energy_window=(float(energy_grid[0]), float(energy_grid[-1])),
            ),
            contour=ContourIntegrationSpec(
                n_points=64,
                energy_window=contour_window,
            ),
        ),
        density_reference="equilibrium",
    )

    options = SiliconNanowireSCFOptions(
        orbs_per_atom=data.orbs_per_atom or 10,
        eta=1e-3,
        # 1 SCF iter, full Newton step (mix=1.0), no Anderson, no J floor.
        # This gives pure bare-Poisson with frozen n0 from phi_init.
        mix=1.0,
        max_iter=1,
        tol=1e-9,
        anderson_depth=0,
        max_phi_step=10.0,
        min_phi_step=1.0e-6,
        adaptive_mix=False,
        density_mix=1.0,
        j_floor_scale=0.0,
        phi_init_kind="ramp",
        phi_init_junction_pos=float(data.metadata["junction_z_angstrom"]),
        phi_init_step_width=8.0,
        snapshot_dir=str(plot_dir / "bare_poisson_iters"),
        snapshot_every=1,
        n_workers=8,
        verbose=True,
    )

    result, _ = run_silicon_nanowire_device(
        setup, leads, options, compute_transport=False)

    z = np.asarray(result["coords_orb"], dtype=float)[:, contact_axis]
    phi_atom_V = np.asarray(result["phi_atom_V"], dtype=float)
    n_atom_f = np.asarray(result["n_atom"], dtype=float)
    rho_atom = np.asarray(result["rho_atom"], dtype=float)
    # NdNa_atom = rho + n - p; for electron_reference p=0 so NdNa = rho + n.
    NdNa_atom_full = rho_atom + n_atom_f

    # phi_init = linear ramp between bulk-lead targets.
    phi_L = float(bcs[0].phi_V)
    phi_R = float(bcs[1].phi_V)
    z_min, z_max = float(z.min()), float(z.max())
    phi_init_V = phi_L + (phi_R - phi_L) * (z - z_min) / max(z_max - z_min, 1e-30)
    delta_phi_V = phi_atom_V - phi_init_V

    print()
    print("Bare-Poisson summary")
    print("-" * 60)
    print(f"  V_bi (bulk lead targets)   : {phi_R - phi_L:+.4f} V")
    print(f"  phi_after - phi_init  range: "
          f"{delta_phi_V.min()*1e3:+7.2f} .. {delta_phi_V.max()*1e3:+7.2f} mV")
    print(f"  |delta_phi| max            : "
          f"{np.max(np.abs(delta_phi_V)) * 1e3:.2f} mV")
    print(f"  phi(z=0) drift  vs phi_L   : "
          f"{(phi_atom_V[np.argmin(z)] - phi_L) * 1e3:+.2f} mV")
    print(f"  phi(z=L) drift  vs phi_R   : "
          f"{(phi_atom_V[np.argmax(z)] - phi_R) * 1e3:+.2f} mV")

    print(f"  rho_atom (NdNa - n_atom):"
          f" min={rho_atom.min():+.3f}  max={rho_atom.max():+.3f}"
          f"  sum={rho_atom.sum():+.3f}")
    z_order = np.argsort(z)

    fig, (ax_phi, ax_dphi, ax_n, ax_rho) = plt.subplots(
        4, 1, figsize=(8.5, 10.5), sharex=True, constrained_layout=True)

    ax_phi.plot(z[z_order], phi_init_V[z_order], "C0--", label="phi_init (ramp)")
    ax_phi.plot(z[z_order], phi_atom_V[z_order], "C3.-", ms=3,
                label="phi after 1 bare-Poisson step")
    ax_phi.axhline(phi_L, color="C0", ls=":", alpha=0.6, label=f"phi_L={phi_L:+.3f} V")
    ax_phi.axhline(phi_R, color="C3", ls=":", alpha=0.6, label=f"phi_R={phi_R:+.3f} V")
    ax_phi.set_ylabel("Potential (V)")
    ax_phi.set_title("Bare-Poisson 1-shot test (frozen n0 at phi_init, J=0)")
    ax_phi.grid(alpha=0.25)
    ax_phi.legend(loc="best", fontsize=8)

    ax_dphi.plot(z[z_order], delta_phi_V[z_order] * 1e3, "C2.-", ms=3,
                 label=r"$\Delta\phi = \phi_{\rm bare} - \phi_{\rm init}$")
    ax_dphi.axhline(0.0, color="k", lw=0.5, alpha=0.5)
    ax_dphi.set_ylabel("delta phi (mV)")
    ax_dphi.grid(alpha=0.25)
    ax_dphi.legend(loc="best", fontsize=8)

    ax_n.plot(z[z_order], n_atom_f[z_order], "C0.-", ms=3,
              label="n_atom (NEGF at phi_init)")
    ax_n.plot(z[z_order], NdNa_atom_full[z_order], "C4.--", ms=2,
              label="NdNa_atom (doping background)")
    ax_n.set_ylabel("e/atom")
    ax_n.grid(alpha=0.25)
    ax_n.legend(loc="best", fontsize=8)

    ax_rho.plot(z[z_order], rho_atom[z_order], "C1.-", ms=3,
                label=r"$\rho = N_d - N_a - n$")
    ax_rho.axhline(0.0, color="k", lw=0.5, alpha=0.5)
    ax_rho.set_xlabel("z (A)")
    ax_rho.set_ylabel("e/atom")
    ax_rho.grid(alpha=0.25)
    ax_rho.legend(loc="best", fontsize=8)

    out_path = plot_dir / "bare_poisson_test.png"
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"\n  saved figure to {out_path}")


if __name__ == "__main__":
    main()
