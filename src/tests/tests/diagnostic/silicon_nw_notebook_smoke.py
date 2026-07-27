"""Notebook-equivalent smoke for ``silicon_nw.ipynb``.

This intentionally mirrors the notebook's fast 50 mV bias setup so import paths,
data loading, mesh construction, and plotting hooks stay testable without
executing a Jupyter notebook.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from atomistic_device import atomistic_device_from_silicon_data
from device_config import (
    ChargeReferenceOptions,
    DensityIntegrationSpec,
    EnergyGridSpec,
    NEGFOptions,
    TransportIntegrationSpec,
)
from device_setup import DeviceSimulationSpec
from plotting import (
    potential_boundary_report,
    plot_charge_cross_section,
    plot_charge_transport_cross_section,
    plot_charge_transport_profile,
    plot_current_integrand,
    plot_potential_cross_section,
    plot_potential_mesh_3d,
    plot_potential_transport_cross_section,
    plot_potential_transport_profile,
    plot_transmission,
)
from si_data import load_lead_self_energy_cache, load_silicon_nanowire_data
from si_device_runner import (
    SiliconNanowireSCFOptions,
    run_silicon_nanowire_device,
)
from device_result import summarize_device_result


def run(plot_dir=None, quiet=True, compute_transport=False):
    here = Path(__file__).resolve().parents[2]
    data = load_silicon_nanowire_data(here.parent / "DFT_data" / "TB_silicon_nw")
    device = atomistic_device_from_silicon_data(data)
    cache_dir = Path(__file__).resolve().parent
    leads = load_lead_self_energy_cache(cache_dir / "sigma_lead_cache_1201.npz")

    EF = -4.321
    V_BIAS = 0.05
    transport_spec = None
    if compute_transport:
        transport_spec = TransportIntegrationSpec(
            energy_grid=EnergyGridSpec(n_points=21, fermi_window=0.30),
        )
    setup = DeviceSimulationSpec(
        device=device,
        mesh_resolution=(8, 4, 4),
        Ef=EF,
        V_bias=V_BIAS,
        bias_convention="right_drop",
        contact_axis=2,
        eps_r=11.7,
        negf=NEGFOptions(
            eta=1.0e-3,
            population_model="mulliken",
            density_mode="delta_reference",
            n_workers=4,
        ),
        charge=ChargeReferenceOptions(
            charge_model="electron_reference",
            neutralize_initial_charge=True,
        ),
        density_integration=DensityIntegrationSpec(
            energy_grid=EnergyGridSpec(n_points=81, fermi_window=0.30),
        ),
        density_reference="equilibrium",
        transport_integration=transport_spec,
    )
    result, _ = run_silicon_nanowire_device(
        setup,
        leads,
        SiliconNanowireSCFOptions(
            orbs_per_atom=10,
            eta=1.0e-3,
            mix=0.1,
            max_iter=200,
            tol=1.0e-3,
            max_phi_step=None,
            anderson_depth=0,
            adaptive_mix=True,
            n_workers=4,
            verbose=not quiet,
        ),
        compute_transport=compute_transport,
    )

    summary = summarize_device_result(result, tol=1.0e-3)
    print(f"summary={summary.as_dict()}")

    if plot_dir is not None:
        plot_dir = Path(plot_dir).resolve()
        plot_dir.mkdir(parents=True, exist_ok=True)
        plot_potential_mesh_3d(
            result, save_path=plot_dir / "potential_mesh_3d.png")
        boundary_report = potential_boundary_report(result)
        if boundary_report:
            print(f"potential_boundary_report={boundary_report}")
        plot_potential_cross_section(
            result, axis="x", save_path=plot_dir / "potential_cross_section.png")
        plot_charge_cross_section(
            result, axis="x", save_path=plot_dir / "charge_cross_section.png")
        plot_potential_transport_cross_section(
            result,
            transport_axis="z",
            fixed_axis="y",
            save_path=plot_dir / "potential_transport_cross_section.png")
        plot_charge_transport_cross_section(
            result,
            transport_axis="z",
            fixed_axis="y",
            save_path=plot_dir / "charge_transport_cross_section.png")
        plot_potential_transport_profile(
            result,
            transport_axis="z",
            save_path=plot_dir / "potential_transport_profile.png")
        plot_charge_transport_profile(
            result,
            transport_axis="z",
            save_path=plot_dir / "charge_transport_profile.png")
        if "current_A" in result:
            plot_transmission(
                result, save_path=plot_dir / "transmission.png")
            plot_current_integrand(
                result, save_path=plot_dir / "current_integrand.png")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-dir", default=None)
    parser.add_argument("--transport", action="store_true")
    parser.add_argument("--quiet", action="store_true", default=True)
    parser.add_argument(
        "--verbose", action="store_false", dest="quiet",
        help="Print per-iteration SCF diagnostics.")
    args = parser.parse_args()
    run(
        plot_dir=args.plot_dir,
        quiet=args.quiet,
        compute_transport=args.transport,
    )


if __name__ == "__main__":
    main()
