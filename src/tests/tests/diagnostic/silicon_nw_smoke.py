"""Command-line smoke runner for the QuantumATK Si nanowire SCF solve.

This keeps the basic nanowire regression out of the notebook. Defaults are
small enough for a quick check; pass ``--energy-points 1201 --mesh 50 15 15``
for the production-shaped zero-bias run used in ``silicon_nw.ipynb``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from atomistic_device import atomistic_device_from_silicon_data
from device_result import summarize_device_result
from device_config import (
    EnergyGridSpec,
    NEGFOptions,
    ChargeReferenceOptions,
    DensityIntegrationSpec,
    TransportIntegrationSpec,
)
from device_setup import DeviceSimulationSpec, parse_material_boxes
from device_setup import parse_dirichlet_planes
from si_device_runner import (
    SiliconNanowireSCFOptions,
    run_silicon_nanowire_device,
)
from si_data import (
    load_silicon_nanowire_data,
    load_lead_self_energy_cache,
    load_sancho_rubio_leads_from_silicon_data,
)


def run(args):
    data_dir = Path(args.data_dir).resolve()
    default_cache = Path(__file__).resolve().parent / "sigma_lead_cache_1201.npz"
    cache_path = (
        Path(args.sigma_cache).resolve()
        if args.sigma_cache
        else default_cache.resolve()
    )

    data = load_silicon_nanowire_data(data_dir)
    device = atomistic_device_from_silicon_data(data)
    if args.integration_strategy == "equilibrium_contour" and not args.sigma_cache:
        leads = load_sancho_rubio_leads_from_silicon_data(data_dir)
    else:
        leads = load_lead_self_energy_cache(cache_path)
    material_regions = parse_material_boxes(args.material_box, device.dim)
    electrostatic_boundaries = parse_dirichlet_planes(
        args.dirichlet_plane, device.dim)
    NEGFOptions(
        eta=args.eta,
        population_model=args.population_model,
        density_mode=args.density_mode,
        n_workers=args.workers,
    ).validate()
    ChargeReferenceOptions(
        charge_model=args.charge_model,
        neutralize_initial_charge=not args.no_neutral_background,
    ).validate(density_mode=args.density_mode)

    transport_spec = None
    if args.transport:
        transport_grid_spec = EnergyGridSpec(
            n_points=args.transport_energy_points,
            energy_window=(
                tuple(args.transport_energy_window)
                if args.transport_energy_window else None
            ),
            fermi_window=args.transport_fermi_window,
        )
        transport_spec = TransportIntegrationSpec(
            energy_grid=transport_grid_spec)

    setup = DeviceSimulationSpec(
        device=device,
        mesh_resolution=tuple(args.mesh),
        Ef=args.ef,
        V_bias=args.bias,
        bias_convention=args.bias_convention,
        contact_axis=args.contact_axis,
        eps_r=args.eps_r,
        material_regions=material_regions,
        electrostatic_boundaries=electrostatic_boundaries,
        negf=NEGFOptions(
            eta=args.eta,
            population_model=args.population_model,
            density_mode=args.density_mode,
            n_workers=args.workers,
        ),
        charge=ChargeReferenceOptions(
            charge_model=args.charge_model,
            neutralize_initial_charge=not args.no_neutral_background,
        ),
        density_integration=DensityIntegrationSpec(
            strategy=args.integration_strategy,
            energy_grid=EnergyGridSpec(
                n_points=args.energy_points,
                energy_window=tuple(args.energy_window) if args.energy_window else None,
                fermi_window=args.fermi_window,
            ),
        ),
        density_reference=args.density_reference,
        transport_integration=transport_spec,
    )
    resolved = setup.resolve(leads.E_grid, compute_transport=args.transport)
    integration = resolved.density_plan
    transport_plan = resolved.transport_plan

    result, _ = run_silicon_nanowire_device(
        setup,
        leads,
        SiliconNanowireSCFOptions(
            orbs_per_atom=args.orbs_per_atom,
            eta=args.eta,
            mix=args.mix,
            max_iter=args.max_iter,
            tol=args.tol,
            max_phi_step=args.max_phi_step,
            adaptive_mix=args.adaptive_mix,
            min_mix=args.min_mix,
            mix_shrink=args.mix_shrink,
            mix_growth=args.mix_growth,
            anderson_depth=args.anderson_depth,
            n_workers=args.workers,
            transport_method=args.transport_method,
            verbose=not args.quiet,
        ),
        compute_transport=args.transport,
    )
    return _finish_run(args, result, integration, transport_plan)


def _finish_run(args, result, integration, transport_plan):
    residuals = result["history"]["residual"]
    charges = result["history"]["charge_norm_max"]
    phi = result["phi_atom_V"]
    summary = summarize_device_result(result, tol=args.tol)
    print(f"residuals={residuals}")
    print(f"charge_norm_max={charges}")
    print(f"phi_atom_V_range=({float(phi.min()):.6e}, {float(phi.max()):.6e})")
    print(f"alpha={result['alpha']:.12e}")
    print(f"summary={summary.as_dict()}")
    print(f"integration={integration.as_metadata()}")
    if transport_plan is not None:
        print(f"transport_integration={transport_plan.as_metadata()}")
    if "current_A" in result:
        T_E = result["transmission_E"]
        print(
            f"transport_current_A={result['current_A']:.12e}")
        print(
            f"transmission_range=({float(np.min(T_E)):.6e}, "
            f"{float(np.max(T_E)):.6e})")

    if args.plot_dir is not None:
        from plotting import (
            potential_boundary_report,
            plot_potential_mesh_3d,
            plot_potential_cross_section,
            plot_potential_transport_cross_section,
            plot_potential_transport_profile,
            plot_charge_cross_section,
            plot_charge_transport_cross_section,
            plot_charge_transport_profile,
            plot_transmission,
            plot_current_integrand,
        )
        plot_dir = Path(args.plot_dir).resolve()
        plot_dir.mkdir(parents=True, exist_ok=True)
        plot_potential_mesh_3d(
            result, save_path=plot_dir / "potential_mesh_3d.png")
        boundary_report = potential_boundary_report(result)
        if boundary_report:
            print(f"potential_boundary_report={boundary_report}")
        plot_potential_cross_section(
            result,
            axis=args.plot_axis,
            value=args.plot_value,
            thickness=args.plot_thickness,
            save_path=plot_dir / "potential_cross_section.png")
        plot_charge_cross_section(
            result,
            axis=args.plot_axis,
            value=args.plot_value,
            thickness=args.plot_thickness,
            save_path=plot_dir / "charge_cross_section.png")
        plot_potential_transport_cross_section(
            result,
            transport_axis=args.plot_transport_axis,
            fixed_axis=args.plot_fixed_axis,
            value=args.plot_fixed_value,
            thickness=args.plot_fixed_thickness,
            save_path=plot_dir / "potential_transport_cross_section.png")
        plot_charge_transport_cross_section(
            result,
            transport_axis=args.plot_transport_axis,
            fixed_axis=args.plot_fixed_axis,
            value=args.plot_fixed_value,
            thickness=args.plot_fixed_thickness,
            save_path=plot_dir / "charge_transport_cross_section.png")
        plot_potential_transport_profile(
            result,
            transport_axis=args.plot_transport_axis,
            save_path=plot_dir / "potential_transport_profile.png")
        plot_charge_transport_profile(
            result,
            transport_axis=args.plot_transport_axis,
            save_path=plot_dir / "charge_transport_profile.png")
        if "current_A" in result:
            plot_transmission(
                result, save_path=plot_dir / "transmission.png")
            plot_current_integrand(
                result, save_path=plot_dir / "current_integrand.png")
        print(f"plots={plot_dir}")

    if not residuals:
        return 0
    return 0 if residuals[-1] < args.tol else 2


def main():
    here = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(here.parent / "DFT_data" / "TB_silicon_nw"))
    parser.add_argument(
        "--sigma-cache",
        default=None,
        help=(
            "Lead cache/model NPZ. Defaults to sigma_lead_cache_1201.npz for "
            "real_axis; equilibrium_contour derives Sancho-Rubio leads from "
            "--data-dir unless this is supplied."
        ))
    parser.add_argument("--energy-points", type=int, default=5)
    parser.add_argument("--energy-window", type=float, nargs=2, default=None)
    parser.add_argument(
        "--fermi-window", type=float, default=None,
        help="Use an energy window [Ef-W, Ef+W] in eV.")
    parser.add_argument(
        "--integration-strategy",
        choices=("real_axis", "equilibrium_contour"),
        default="real_axis")
    parser.add_argument("--mesh", type=int, nargs=3, default=(6, 4, 4))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-iter", type=int, default=1)
    parser.add_argument("--tol", type=float, default=1.0e-3)
    parser.add_argument("--mix", type=float, default=0.1)
    parser.add_argument("--max-phi-step", type=float, default=None)
    parser.add_argument("--adaptive-mix", action="store_true")
    parser.add_argument("--min-mix", type=float, default=1.0e-3)
    parser.add_argument("--mix-shrink", type=float, default=0.5)
    parser.add_argument("--mix-growth", type=float, default=1.1)
    parser.add_argument("--anderson-depth", type=int, default=3)
    parser.add_argument("--bias", type=float, default=0.0)
    parser.add_argument("--eps-r", type=float, default=11.7)
    parser.add_argument(
        "--material-box", nargs="+", action="append", default=None,
        metavar="VALUE",
        help=(
            "Piecewise permittivity box: NAME EPS xlo xhi ylo yhi [zlo zhi]. "
            "May be repeated; later boxes override earlier boxes."
        ))
    parser.add_argument(
        "--dirichlet-plane", nargs="+", action="append", default=None,
        metavar="VALUE",
        help=(
            "Extra electrostatic Dirichlet plane: NAME VOLTAGE AXIS COORD "
            "[ATOL]. Axis may be x/y/z or 0/1/2. May be repeated."
        ))
    parser.add_argument("--ef", type=float, default=-4.321)
    parser.add_argument("--eta", type=float, default=1.0e-3)
    parser.add_argument("--orbs-per-atom", type=int, default=10)
    parser.add_argument(
        "--charge-model", choices=("electron_reference", "electron_hole"),
        default="electron_reference")
    parser.add_argument(
        "--population-model", choices=("mulliken", "diagonal"),
        default="mulliken")
    parser.add_argument(
        "--density-mode", choices=("full", "delta_reference"),
        default="full")
    parser.add_argument(
        "--density-reference",
        choices=("equilibrium", "source", "drain", "lower", "upper"),
        default="equilibrium")
    parser.add_argument(
        "--bias-convention",
        choices=("right_drop", "right_raise", "symmetric_drop"),
        default="right_drop")
    parser.add_argument(
        "--contact-axis", type=int, default=2,
        help="Source/drain Poisson contact axis: 0=x, 1=y, 2=z.")
    parser.add_argument("--plot-dir", default=None)
    parser.add_argument("--plot-axis", choices=("x", "y", "z"), default="x")
    parser.add_argument("--plot-value", type=float, default=None)
    parser.add_argument("--plot-thickness", type=float, default=None)
    parser.add_argument(
        "--plot-transport-axis", choices=("x", "y", "z", "0", "1", "2"),
        default=None,
        help=(
            "Axis to place horizontally in longitudinal plots. Defaults to "
            "the simulation contact axis."
        ))
    parser.add_argument(
        "--plot-fixed-axis", choices=("x", "y", "z", "0", "1", "2"),
        default=None,
        help=(
            "Transverse coordinate fixed for longitudinal plots. Defaults to "
            "one of the non-transport mid-planes."
        ))
    parser.add_argument("--plot-fixed-value", type=float, default=None)
    parser.add_argument("--plot-fixed-thickness", type=float, default=None)
    parser.add_argument("--transport", action="store_true")
    parser.add_argument(
        "--transport-method",
        choices=("rgf", "full_inversion"),
        default="rgf")
    parser.add_argument("--transport-energy-points", type=int, default=None)
    parser.add_argument("--transport-energy-window", type=float, nargs=2, default=None)
    parser.add_argument(
        "--transport-fermi-window", type=float, default=None,
        help="Use a transport energy window [Ef-W, Ef+W] in eV.")
    parser.add_argument("--no-neutral-background", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    try:
        raise SystemExit(run(args))
    except NotImplementedError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
