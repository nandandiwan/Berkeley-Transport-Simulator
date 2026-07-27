from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose


DEVICE_SIM_DIR = Path(__file__).resolve().parents[1]
if str(DEVICE_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(DEVICE_SIM_DIR))

from contacts import setup_two_terminal_bias
from atomistic_device import (
    AtomisticDevice,
    atomistic_device_from_silicon_data,
    load_atomistic_device_npz,
    save_atomistic_device_npz,
)
from device_config import (
    EnergyGridSpec,
    ContourIntegrationSpec,
    DensityIntegrationSpec,
    TransportIntegrationSpec,
    NEGFOptions,
    ChargeReferenceOptions,
    resolve_density_reference,
)
from device_result import summarize_device_result, validate_device_result
from device_setup import (
    DeviceSimulationSpec,
    parse_dirichlet_planes,
    parse_material_boxes,
)
from dense_negf import (
    accumulate_complex_green,
    closed_contour_points_weights,
    dense_retarded_green,
    density_matrix_contour_equilibrium_plus_correction,
    embed_two_terminal_self_energies,
    equilibrium_density_real_axis,
    equilibrium_density_closed_contour_matrix,
    mulliken_population_from_density_matrix,
    nonequilibrium_correction_real_axis,
)
from lead_self_energy import (
    LeadSelfEnergyData,
    SanchoRubioLead,
    TwoTerminalSanchoRubioLeads,
    build_contour_sigma_cache,
    build_matrix_interpolator,
    build_sigma_cache,
    build_two_terminal_sigma_fn,
    load_lead_self_energy_npz,
    load_lead_model_npz,
    load_sancho_rubio_leads_npz,
    sancho_rubio_leads_from_device_blocks,
    save_lead_self_energy_npz,
    save_sancho_rubio_leads_npz,
    surface_greens_function_sancho_rubio,
)
from si_data import (
    SiliconNanowireData,
    doping_profile_from_tb_data,
    load_pn_junction_data,
    load_sancho_rubio_leads_from_silicon_data,
)
from si_device_runner import SiliconNanowireSCFOptions
from si_scf import contact_axis_extent
from pn_junction_band_demo import local_two_band_edges
from contour_density_smoke import main as contour_density_smoke_main
from inspect_lead_model import inspect_npz
from energy_integration import CircularContour, SemicircleContour, trapezoid_weights
from fem_mesh import extent_from_coords
from material_regions import BoxRegion, assign_piecewise_constant, permittivity_from_regions
from plotting import plot_transmission, plot_current_integrand
from negf_si import negf_transport_si_full_inversion
from negf_si import (
    contour_equilibrium_population_recursive,
    upper_arc_equilibrium_population_recursive,
)


def test_two_terminal_bias_conventions():
    right_drop = setup_two_terminal_bias(
        Ef=-4.321, V_bias=0.05, convention="right_drop",
        potential_scale_V=0.025)
    assert right_drop.contact_voltages == (0.0, 0.05)
    assert right_drop.self_energy_shifts == (0.0, 0.05)
    assert_allclose([right_drop.BC_L, right_drop.BC_R], [0.0, 2.0])
    assert_allclose([right_drop.mu_L, right_drop.mu_R], [-4.321, -4.371])

    symmetric = setup_two_terminal_bias(
        Ef=0.0, V_bias=0.2, convention="symmetric_drop",
        potential_scale_V=0.1)
    assert symmetric.contact_voltages == (-0.1, 0.1)
    assert_allclose([symmetric.BC_L, symmetric.BC_R], [-1.0, 1.0])
    assert_allclose([symmetric.mu_L, symmetric.mu_R], [0.1, -0.1])


def test_energy_grid_spec_absolute_and_fermi_windows():
    E = np.linspace(-10.0, 10.0, 101)
    abs_grid = EnergyGridSpec(
        n_points=5, energy_window=(-3.0, 3.0)).select(E, Ef=0.0)
    assert_allclose(abs_grid, [-3.0, -1.6, 0.0, 1.4, 3.0])

    fermi_grid = EnergyGridSpec(
        n_points=5, fermi_window=1.0).select(E, Ef=-4.0)
    assert_allclose(fermi_grid, [-5.0, -4.6, -4.0, -3.6, -3.0])


def test_semicircle_contour_points_weights_and_metadata():
    assert_allclose(trapezoid_weights([0.0, 0.5, 1.0]), [0.25, 0.5, 0.25])

    contour = SemicircleContour(E_min=-2.0, E_max=2.0, n_points=5)
    points, weights = contour.points_and_weights()
    assert points.dtype == np.complex128
    assert weights.dtype == np.complex128
    assert_allclose(points[0], -2.0 + 0.0j, atol=1.0e-15)
    assert_allclose(points[-1], 2.0 + 0.0j, atol=1.0e-15)
    assert np.all(np.imag(points[1:-1]) > 0.0)
    assert np.real(np.sum(weights)) > 0.0

    fine_points, fine_weights = SemicircleContour(
        E_min=-2.0, E_max=2.0, n_points=129).points_and_weights()
    assert fine_points.shape == fine_weights.shape

    closed = CircularContour(E_min=-2.0, E_max=0.0, n_points=8)
    closed_points, closed_weights = closed.points_and_weights()
    assert closed_points.shape == closed_weights.shape
    assert_allclose(np.mean(closed_points), -1.0 + 0.0j, atol=1.0e-15)
    assert closed.as_metadata()["contour_type"] == "closed_circle_occupied_projector"
    assert_allclose(np.sum(fine_weights), 4.0 + 0.0j, atol=1.0e-3)

    metadata = contour.as_metadata()
    assert metadata["contour_type"] == "upper_semicircle"
    assert metadata["contour_energy_points"] == 5


def test_config_validation_rejects_incompatible_delta_charge_mode():
    NEGFOptions(
        eta=1.0e-3, population_model="mulliken",
        density_mode="delta_reference", n_workers=2).validate()

    try:
        ChargeReferenceOptions(
            charge_model="electron_hole").validate(
                density_mode="delta_reference")
    except ValueError as exc:
        assert "delta_reference" in str(exc)
    else:
        raise AssertionError("expected delta_reference/electron_hole to fail")


def test_density_reference_resolution():
    Ef = -4.321
    mu_L = -4.321
    mu_R = -4.371
    assert_allclose(
        resolve_density_reference("equilibrium", Ef, mu_L, mu_R), Ef)
    assert_allclose(resolve_density_reference("source", Ef, mu_L, mu_R), mu_L)
    assert_allclose(resolve_density_reference("drain", Ef, mu_L, mu_R), mu_R)
    assert_allclose(resolve_density_reference("lower", Ef, mu_L, mu_R), mu_R)
    assert_allclose(resolve_density_reference("upper", Ef, mu_L, mu_R), mu_L)

    try:
        resolve_density_reference("bad", Ef, mu_L, mu_R)
    except ValueError as exc:
        assert "density_reference" in str(exc)
    else:
        raise AssertionError("expected invalid density_reference to fail")


def test_density_integration_plan_metadata():
    E = np.linspace(-5.0, -3.0, 21)
    plan = DensityIntegrationSpec(
        energy_grid=EnergyGridSpec(n_points=5, fermi_window=0.3),
    ).build(
        E,
        Ef=-4.0,
        mu_L=-4.0,
        mu_R=-4.05,
        density_mode="delta_reference",
        density_reference="equilibrium",
    )
    assert plan.strategy == "real_axis"
    assert_allclose(plan.mu_ref, -4.0)
    assert_allclose(plan.E_density, [-4.3, -4.2, -4.0, -3.9, -3.7])

    metadata = plan.as_metadata()
    assert metadata["integration_strategy"] == "real_axis"
    assert metadata["density_energy_points"] == 5
    assert_allclose(metadata["density_energy_range"], (-4.3, -3.7))
    assert "delta_density_added_to_neutral_background" in metadata["integration_notes"]


def test_equilibrium_contour_density_plan_metadata():
    E = np.linspace(-5.0, -3.0, 21)
    plan = DensityIntegrationSpec(
        strategy="equilibrium_contour",
        energy_grid=EnergyGridSpec(n_points=5),
        contour=ContourIntegrationSpec(n_points=8, fermi_window=2.0),
    ).build(
        E,
        Ef=-4.0,
        mu_L=-4.0,
        mu_R=-4.05,
        density_mode="delta_reference",
        density_reference="equilibrium",
    )
    assert plan.contour_E.shape == (8,)
    assert plan.contour_weights.shape == (8,)
    assert np.iscomplexobj(plan.contour_E)
    assert np.iscomplexobj(plan.contour_weights)
    metadata = plan.as_metadata()
    assert metadata["integration_strategy"] == "equilibrium_contour"
    assert metadata["contour_type"] == "upper_semicircle_occupied_arc"
    assert metadata["contour_energy_points"] == 8
    assert_allclose(metadata["contour_energy_range"], (-6.0, -4.0))
    assert "requires_complex_energy_self_energies" in metadata["integration_notes"]
    assert (
        "contour_returns_absolute_density_with_real_axis_delta"
        in metadata["integration_notes"])


def test_delta_density_defaults_to_contact_centered_window():
    E = np.linspace(-6.0, -3.0, 31)
    plan = DensityIntegrationSpec(
        energy_grid=EnergyGridSpec(n_points=5),
    ).build(
        E,
        Ef=-4.0,
        mu_L=-4.0,
        mu_R=-4.05,
        density_mode="delta_reference",
        density_reference="equilibrium",
    )
    assert_allclose(plan.E_density, [-5.0, -4.5, -4.0, -3.5, -3.0])
    assert "auto_delta_reference_bias_window" in plan.notes

    full_plan = DensityIntegrationSpec(
        energy_grid=EnergyGridSpec(n_points=5),
    ).build(
        E,
        Ef=-4.0,
        mu_L=-4.0,
        mu_R=-4.05,
        density_mode="full",
        density_reference="equilibrium",
    )
    assert_allclose(full_plan.E_density, [-6.0, -5.3, -4.5, -3.8, -3.0])
    assert "auto_delta_reference_bias_window" not in full_plan.notes


def test_transport_integration_plan_metadata():
    E = np.linspace(-5.0, -3.0, 21)
    plan = TransportIntegrationSpec(
        energy_grid=EnergyGridSpec(n_points=3, energy_window=(-4.2, -3.8)),
    ).build(E, Ef=-4.0, mu_L=-4.0, mu_R=-4.05)
    assert_allclose(plan.E_transport, [-4.2, -4.0, -3.8])
    metadata = plan.as_metadata()
    assert metadata["transport_energy_points"] == 3
    assert_allclose(metadata["transport_energy_range"], (-4.2, -3.8))
    assert metadata["transport_notes"] == ()


def test_transport_defaults_to_contact_centered_window():
    E = np.linspace(-6.0, -3.0, 31)
    plan = TransportIntegrationSpec(
        energy_grid=EnergyGridSpec(n_points=3),
    ).build(E, Ef=-4.0, mu_L=-4.0, mu_R=-4.05)
    assert_allclose(plan.E_transport, [-4.3, -4.1, -3.8])
    assert plan.notes == ("auto_contact_bias_window",)


def test_atomistic_device_validation_and_metadata():
    coords = np.array([[1.0, 2.0, 3.0], [4.0, 6.0, 9.0]])
    device = AtomisticDevice(
        H=np.eye(4),
        S=np.eye(4),
        coords=coords,
        elements=np.array(["Si", "H"]),
        metadata={"name": "toy"},
    )
    assert device.n_orbitals == 4
    assert device.n_atoms == 2
    assert device.dim == 3
    assert_allclose(device.origin, [1.0, 2.0, 3.0])
    assert_allclose(device.coords_mesh, [[0.0, 0.0, 0.0], [3.0, 4.0, 6.0]])
    assert_allclose(device.extent, [3.0, 4.0, 6.0])
    assert device.require_overlap().shape == (4, 4)
    metadata = device.as_metadata()
    assert metadata["name"] == "toy"
    assert metadata["n_atoms"] == 2
    assert metadata["n_orbitals"] == 4

    eps = device.material_permittivity(
        np.array([[0.5, 0.5, 0.5], [2.0, 0.5, 0.5]]),
        1.0,
        [BoxRegion("channel", ((1.0, 3.0), (0.0, 1.0), (0.0, 1.0)), 11.7)],
    )
    assert_allclose(eps, [1.0, 11.7])

    try:
        AtomisticDevice(
            H=np.eye(2),
            S=np.eye(3),
            coords=np.zeros((1, 3)),
        )
    except ValueError as exc:
        assert "S shape" in str(exc)
    else:
        raise AssertionError("expected overlap shape mismatch to fail")


def test_atomistic_device_from_silicon_data():
    data = SiliconNanowireData(
        H_device=np.eye(2),
        S_device=2.0 * np.eye(2),
        coords_all=np.array([[1.0, 0.0, 0.0], [3.0, 4.0, 5.0]]),
        elements=np.array(["Si", "Si"]),
    )
    device = atomistic_device_from_silicon_data(data)
    assert_allclose(device.H, data.H_device)
    assert_allclose(device.require_overlap(), data.S_device)
    assert_allclose(device.coords_mesh, data.coords_mesh)
    assert_allclose(device.extent, data.span)
    assert device.as_metadata()["source"] == "QuantumATK Si nanowire"


def test_atomistic_device_npz_load_and_save_roundtrip():
    device = AtomisticDevice(
        H=np.eye(3),
        S=2.0 * np.eye(3),
        coords=np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]]),
        elements=np.array(["Si", "H"]),
        coordinate_unit="angstrom",
        metadata={"name": "toy_device"},
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "device.npz"
        save_atomistic_device_npz(path, device)
        loaded = load_atomistic_device_npz(path)
        assert_allclose(loaded.H, device.H)
        assert_allclose(loaded.require_overlap(), device.S)
        assert_allclose(loaded.coords, device.coords)
        assert loaded.elements.tolist() == ["Si", "H"]
        assert loaded.coordinate_unit == "angstrom"
        assert loaded.metadata["name"] == "toy_device"


def test_atomistic_device_npz_accepts_quantumatk_style_keys():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "qatk_device.npz"
        np.savez(
            path,
            H_device=np.eye(2),
            S_device=np.eye(2),
            coords_all=np.array([[0.0, 0.0], [1.0, 2.0]]),
            coordinate_unit=np.asarray("bohr"),
        )
        loaded = load_atomistic_device_npz(path)
        assert_allclose(loaded.H, np.eye(2))
        assert_allclose(loaded.require_overlap(), np.eye(2))
        assert_allclose(loaded.coords_mesh, [[0.0, 0.0], [1.0, 2.0]])
        assert loaded.coordinate_unit == "bohr"
        assert "source" in loaded.metadata

        bad = Path(tmp) / "bad.npz"
        np.savez(bad, H=np.eye(2))
        try:
            load_atomistic_device_npz(bad)
        except KeyError as exc:
            assert "coords" in str(exc)
        else:
            raise AssertionError("expected missing coords to fail")


def test_device_simulation_spec_resolves_plans_and_materials():
    device = AtomisticDevice(
        H=np.eye(4),
        S=np.eye(4),
        coords=np.array([[0.0, 0.0, 0.0], [4.0, 2.0, 1.0]]),
        elements=np.array(["Si", "Si"]),
    )
    channel = BoxRegion(
        "channel",
        ((1.0, 3.0), (0.0, 2.0), (0.0, 1.0)),
        11.7,
    )
    spec = DeviceSimulationSpec(
        device=device,
        mesh_resolution=(4, 2, 1),
        Ef=-4.0,
        V_bias=0.05,
        bias_convention="right_drop",
        contact_axis=2,
        eps_r=3.9,
        material_regions=(channel,),
        electrostatic_boundaries=parse_dirichlet_planes(
            [["top_gate", "0.7", "z", "1.0"]], dim=3),
        negf=NEGFOptions(density_mode="delta_reference"),
        charge=ChargeReferenceOptions(charge_model="electron_reference"),
        density_integration=DensityIntegrationSpec(
            energy_grid=EnergyGridSpec(n_points=5, fermi_window=0.3),
        ),
        transport_integration=TransportIntegrationSpec(
            energy_grid=EnergyGridSpec(n_points=3, fermi_window=0.2),
        ),
    )
    E = np.linspace(-5.0, -3.0, 21)
    resolved = spec.resolve(E, compute_transport=True)
    assert_allclose(resolved.bias.contact_voltages, (0.0, 0.05))
    assert_allclose(resolved.density_plan.E_density, [-4.3, -4.2, -4.0, -3.9, -3.7])
    assert_allclose(resolved.transport_plan.E_transport, [-4.2, -4.0, -3.8])

    metadata = resolved.as_metadata()
    assert metadata["device_metadata"]["n_orbitals"] == 4
    assert metadata["density_energy_points"] == 5
    assert metadata["transport_energy_points"] == 3
    assert spec.as_metadata()["mesh_resolution"] == (4, 2, 1)
    assert spec.as_metadata()["contact_axis"] == 2
    assert spec.as_metadata()["material_regions"] == ("channel",)
    assert spec.as_metadata()["electrostatic_boundaries"] == ("top_gate",)
    extra_bcs = spec.extra_dirichlet_bcs(potential_scale_V=0.025)
    assert len(extra_bcs) == 1
    assert_allclose(extra_bcs[0][1], 28.0)

    default_transport_spec = DeviceSimulationSpec(
        device=device,
        mesh_resolution=(4, 2, 1),
        Ef=-4.0,
        V_bias=0.05,
        bias_convention="right_drop",
        negf=NEGFOptions(density_mode="delta_reference"),
        charge=ChargeReferenceOptions(charge_model="electron_reference"),
        density_integration=DensityIntegrationSpec(
            energy_grid=EnergyGridSpec(n_points=5, fermi_window=0.3),
        ),
    )
    default_resolved = default_transport_spec.resolve(
        E, compute_transport=True)
    assert_allclose(
        default_resolved.transport_plan.E_transport,
        [-4.3, -4.2, -4.1, -4.0, -3.8],
    )
    assert default_resolved.transport_plan.notes == ("auto_contact_bias_window",)

    eps = spec.eps_r_for_cells(
        np.array([[0.5, 0.5, 0.5], [2.0, 1.0, 0.5]]))
    assert_allclose(eps, [3.9, 11.7])

    try:
        DeviceSimulationSpec(
            device=device,
            mesh_resolution=(4, 2),
            Ef=-4.0,
        )
    except ValueError as exc:
        assert "mesh_resolution" in str(exc)
    else:
        raise AssertionError("expected mesh/device dimension mismatch to fail")


def test_contact_axis_extent_uses_selected_axis():
    coords = np.array([
        [0.0, 0.0, 0.0],
        [7.5, 1.0, 21.0],
        [3.0, 2.0, 10.5],
    ])
    assert_allclose(contact_axis_extent(coords, 0), (0.0, 7.5))
    assert_allclose(contact_axis_extent(coords, 2), (0.0, 21.0))
    assert_allclose(
        contact_axis_extent(coords, 2, x_lo=1.25, x_hi=19.75),
        (1.25, 19.75),
    )
    try:
        contact_axis_extent(coords, 3)
    except ValueError as exc:
        assert "contact_axis" in str(exc)
    else:
        raise AssertionError("expected invalid contact axis to fail")


def test_pn_local_two_band_edges_use_midgap_reference():
    phi = np.array([-0.1, 0.2])
    ev, ec = local_two_band_edges(phi, eg_eV=1.0, midgap_eV=0.0)
    assert_allclose(ec - ev, [1.0, 1.0])
    assert_allclose(ec, [0.6, 0.3])
    assert_allclose(ev, [-0.4, -0.7])


def test_silicon_nanowire_scf_options_validation():
    opts = SiliconNanowireSCFOptions(
        orbs_per_atom=10,
        eta=1.0e-3,
        mix=0.1,
        max_iter=3,
        tol=1.0e-2,
        n_workers=2,
        transport_method="full_inversion",
    ).validate()
    assert opts.max_iter == 3
    assert opts.n_workers == 2
    assert opts.transport_method == "full_inversion"

    for kwargs, msg in [
        ({"orbs_per_atom": 0}, "orbs_per_atom"),
        ({"eta": 0.0}, "eta"),
        ({"mix": 0.0}, "mix"),
        ({"max_iter": -1}, "max_iter"),
        ({"tol": 0.0}, "tol"),
        ({"n_workers": 0}, "n_workers"),
        ({"transport_method": "bad"}, "transport_method"),
    ]:
        try:
            SiliconNanowireSCFOptions(**kwargs).validate()
        except ValueError as exc:
            assert msg in str(exc)
        else:
            raise AssertionError(f"expected invalid {msg} to fail")


def test_silicon_runner_uses_contour_strategy_with_complex_leads():
    from si_device_runner import run_silicon_nanowire_device

    device = AtomisticDevice(
        H=np.eye(2),
        S=np.eye(2),
        coords=np.array([[0.0, 0.0, 0.0], [1.0, 0.8, 0.6]]),
        elements=np.array(["Si", "Si"]),
    )
    leads = LeadSelfEnergyData(
        E_grid=np.linspace(-2.0, 2.0, 5),
        sigma_L=np.zeros((5, 1, 1), dtype=np.complex128),
        sigma_R=np.zeros((5, 1, 1), dtype=np.complex128),
    )
    setup = DeviceSimulationSpec(
        device=device,
        mesh_resolution=(1, 1, 1),
        Ef=0.0,
        V_bias=0.1,
        density_integration=DensityIntegrationSpec(
            strategy="equilibrium_contour"),
    )

    try:
        run_silicon_nanowire_device(
            setup, leads, SiliconNanowireSCFOptions(max_iter=0))
    except NotImplementedError as exc:
        assert "complex-energy lead self-energies" in str(exc)
        assert "H00_L" in str(exc)
    else:
        raise AssertionError("expected contour strategy to be rejected")

    sancho_lead = SanchoRubioLead(
        H00=np.array([[0.0]], dtype=np.complex128),
        H01=np.array([[-1.0]], dtype=np.complex128),
    )
    sancho_leads = TwoTerminalSanchoRubioLeads(
        E_grid=np.linspace(-2.0, 2.0, 5),
        left=sancho_lead,
        right=sancho_lead,
    )
    result, resolved = run_silicon_nanowire_device(
        setup, sancho_leads,
        SiliconNanowireSCFOptions(
            orbs_per_atom=1, max_iter=0, verbose=False))
    assert resolved.density_plan.strategy == "equilibrium_contour"
    assert result["density_strategy"] == "equilibrium_contour"
    assert "rho_atom" in result
    assert np.all(np.isfinite(result["rho_atom"]))


def test_matrix_interpolator_and_shifted_sigma_cache():
    E = np.array([0.0, 1.0, 2.0])
    eye = np.eye(2, dtype=np.complex128)
    sigma_L = np.stack([1.0 * eye, 2.0 * eye, 3.0 * eye])
    sigma_R = np.stack([10.0 * eye, 20.0 * eye, 30.0 * eye])

    interp = build_matrix_interpolator(E, sigma_L)
    assert interp(0.5).shape == (2, 2)
    assert interp([0.0, 1.0]).shape == (2, 2, 2)
    assert_allclose(interp(0.5), 1.5 * eye)
    assert_allclose(interp(0.5 + 0.0j), 1.5 * eye)
    try:
        interp(0.5 + 0.1j)
    except ValueError as exc:
        assert "complex contour energies" in str(exc)
    else:
        raise AssertionError("expected real-axis interpolation to reject complex E")

    sigma_fn = build_two_terminal_sigma_fn(E, sigma_L, sigma_R)
    SL, SR = build_sigma_cache(
        sigma_fn, np.array([0.0, 1.0]), nL=2,
        energy_shift_L=0.0, energy_shift_R=0.5)
    assert_allclose(SL[1], 2.0 * eye)
    assert_allclose(SR[0], 15.0 * eye)
    assert_allclose(SR[1], 25.0 * eye)
    try:
        build_sigma_cache(sigma_fn, np.array([0.0 + 0.1j]), nL=2)
    except ValueError as exc:
        assert "complex contour energies" in str(exc)
    else:
        raise AssertionError("expected real-axis sigma cache to reject complex E")


def _analytic_1d_surface_gf(E, hopping=-1.0):
    z = complex(E)
    root = np.sqrt(z * z - 4.0 * hopping * hopping)
    g1 = (z - root) / (2.0 * hopping * hopping)
    g2 = (z + root) / (2.0 * hopping * hopping)
    return g1 if np.imag(g1) < 0.0 else g2


def test_sancho_rubio_lead_complex_energy_and_npz_roundtrip():
    H00 = np.array([[0.0]], dtype=np.complex128)
    H01 = np.array([[-1.0]], dtype=np.complex128)
    E = 0.25 + 0.1j
    expected_g = _analytic_1d_surface_gf(E)

    g = surface_greens_function_sancho_rubio(E, H00, H01)
    assert_allclose(g[0, 0], expected_g, rtol=1.0e-10, atol=1.0e-10)

    lead = SanchoRubioLead(H00=H00, H01=H01, eta=1.0e-9)
    assert_allclose(
        lead.surface_greens_function(E)[0, 0],
        expected_g,
        rtol=1.0e-10,
        atol=1.0e-10,
    )
    assert_allclose(
        lead.self_energy(E, side="right")[0, 0],
        expected_g,
        rtol=1.0e-10,
        atol=1.0e-10,
    )

    leads = TwoTerminalSanchoRubioLeads(
        E_grid=np.linspace(-2.0, 2.0, 5),
        left=lead,
        right=lead,
    )
    sigma_fn = leads.sigma_fn()
    assert_allclose(sigma_fn(E, "L"), [[expected_g]], rtol=1.0e-10)
    assert sigma_fn([E, E + 0.1j], "R").shape == (2, 1, 1)
    SL_complex, SR_complex = build_sigma_cache(
        sigma_fn, np.array([E, E + 0.1j]), nL=1)
    assert SL_complex.shape == (2, 1, 1)
    assert SR_complex.shape == (2, 1, 1)
    assert_allclose(SL_complex[0, 0, 0], expected_g, rtol=1.0e-10)
    SL_contour, SR_contour = build_contour_sigma_cache(
        leads, np.array([E, E + 0.1j]), nL=1)
    assert_allclose(SL_contour, SL_complex, rtol=1.0e-10)
    assert_allclose(SR_contour, SR_complex, rtol=1.0e-10)
    assert leads.as_metadata()["lead_supports_complex_energy"] is True

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sancho_leads.npz"
        save_sancho_rubio_leads_npz(path, leads)
        loaded = load_sancho_rubio_leads_npz(path)
        loaded_auto = load_lead_model_npz(path)
        assert_allclose(loaded.left.H00, H00)
        assert_allclose(loaded.right.H01, H01)
        assert loaded_auto.supports_complex_energy is True
        assert_allclose(
            loaded.sigma_fn()(E, "R"), [[expected_g]], rtol=1.0e-10)

        bad = Path(tmp) / "bad_sancho_leads.npz"
        np.savez(bad, E_grid=np.array([0.0]), H00_L=H00)
        try:
            load_sancho_rubio_leads_npz(bad)
        except KeyError as exc:
            assert "missing required keys" in str(exc)
        else:
            raise AssertionError("expected missing Sancho-Rubio keys to fail")


def test_sancho_rubio_leads_from_device_blocks_matches_notebook_slices():
    E = np.linspace(-1.0, 1.0, 3)
    H = np.arange(16, dtype=float).reshape(4, 4)
    H = H + H.T + 1j * (H - H.T)
    S = np.eye(4, dtype=np.complex128)
    S[0, 2] = 0.1
    S[2, 0] = 0.2
    leads = sancho_rubio_leads_from_device_blocks(E, H, S, n_lead=2)
    assert leads.supports_complex_energy is True
    assert_allclose(leads.left.H00, H[:2, :2])
    assert_allclose(leads.left.H01, H[:2, 2:4])
    assert_allclose(leads.left.H10, H[2:4, :2])
    assert_allclose(leads.right.H00, H[-2:, -2:])
    assert_allclose(leads.right.H01, H[-2:, -4:-2])
    assert_allclose(leads.right.H10, H[-4:-2, -2:])

    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp)
        np.save(data_dir / "H_device.npy", H)
        np.save(data_dir / "S_device.npy", S)
        np.save(data_dir / "Sigma_L_stack.npy", np.zeros((len(E), 2, 2)))
        np.save(data_dir / "Energy_grid_absolute.npy", E)
        loaded = load_sancho_rubio_leads_from_silicon_data(data_dir)
        assert loaded.supports_complex_energy is True
        assert_allclose(loaded.left.H01, H[:2, 2:4])


def test_dense_negf_real_axis_and_complex_accumulation():
    H = np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.complex128)
    S = np.eye(2, dtype=np.complex128)
    sigma_L = np.array([[-0.2j]], dtype=np.complex128)
    sigma_R = np.array([[-0.3j]], dtype=np.complex128)

    embedded = embed_two_terminal_self_energies(2, sigma_L, sigma_R)
    assert_allclose(embedded, [[-0.2j, 0.0], [0.0, -0.3j]])

    G = dense_retarded_green(
        0.1, H, S, sigma_L=sigma_L, sigma_R=sigma_R, eta=1.0e-6)
    direct = np.linalg.inv(
        (0.1 + 1.0e-6j) * S - H - embedded)
    assert_allclose(G, direct)

    def constant_sigma_fn(E, lead="L"):
        return sigma_L if str(lead).upper() == "L" else sigma_R

    density = equilibrium_density_real_axis(
        H,
        S,
        constant_sigma_fn,
        E_grid=np.array([-0.5, 0.0, 0.5]),
        weights=np.array([0.25, 0.5, 0.25]),
        mu=0.0,
        eta=1.0e-6,
    )
    assert density.shape == (2,)
    assert np.all(density >= 0.0)

    lead = SanchoRubioLead(
        H00=np.array([[0.0]], dtype=np.complex128),
        H01=np.array([[-1.0]], dtype=np.complex128),
    )
    leads = TwoTerminalSanchoRubioLeads(
        E_grid=np.linspace(-2.0, 2.0, 5),
        left=lead,
        right=lead,
    )
    contour_E = np.array([-1.0 + 0.2j, 0.0 + 0.5j, 1.0 + 0.2j])
    contour_w = np.array([0.1 + 0.1j, 0.2 + 0.0j, 0.1 - 0.1j])
    accum = accumulate_complex_green(
        H, S, leads.sigma_fn(), contour_E, contour_w)
    assert accum.shape == H.shape
    assert np.iscomplexobj(accum)

    try:
        accumulate_complex_green(
            H, S, constant_sigma_fn, contour_E, contour_w[:-1])
    except ValueError as exc:
        assert "same shape" in str(exc)
    else:
        raise AssertionError("expected contour grid/weight mismatch to fail")


def test_closed_contour_density_matches_exact_projector():
    H = np.diag([-1.0, 0.8]).astype(np.complex128)
    S = np.array([[1.0, 0.15], [0.15, 1.0]], dtype=np.complex128)
    points, weights = closed_contour_points_weights(
        center=-1.0, radius=0.35, n_points=64)
    assert points.shape == weights.shape
    assert np.iscomplexobj(points)

    D = equilibrium_density_closed_contour_matrix(
        H, S, center=-1.0, radius=0.35, n_points=256)

    evals, vecs = np.linalg.eig(np.linalg.solve(S, H))
    occ = int(np.argmin(np.real(evals)))
    c = vecs[:, occ]
    c = c / np.sqrt(c.conj().T @ S @ c)
    D_expected = np.outer(c, c.conj())
    assert_allclose(D, D_expected, atol=2.0e-10)

    q = mulliken_population_from_density_matrix(D, S)
    assert_allclose(q.sum(), 1.0, atol=2.0e-10)

    try:
        closed_contour_points_weights(center=0.0, radius=-1.0)
    except ValueError as exc:
        assert "radius" in str(exc)
    else:
        raise AssertionError("expected negative contour radius to fail")


def test_nonequilibrium_correction_real_axis_shape_and_zero_window():
    H = np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.complex128)
    S = np.eye(2, dtype=np.complex128)
    sigma_L = np.array([[-0.2j]], dtype=np.complex128)
    sigma_R = np.array([[-0.3j]], dtype=np.complex128)

    def sigma_fn(E, lead="L"):
        return sigma_L if str(lead).upper() == "L" else sigma_R

    E_grid = np.linspace(-0.5, 0.5, 11)
    weights = trapezoid_weights(E_grid)
    delta = nonequilibrium_correction_real_axis(
        H, S, sigma_fn, E_grid, weights, mu_from=0.0, mu_to=0.0, lead="R")
    assert_allclose(delta, np.zeros_like(H), atol=1.0e-14)

    delta_bias = nonequilibrium_correction_real_axis(
        H, S, sigma_fn, E_grid, weights, mu_from=0.0, mu_to=-0.1, lead="R")
    assert delta_bias.shape == H.shape
    assert np.iscomplexobj(delta_bias)
    assert np.linalg.norm(delta_bias) > 0.0


def test_contour_equilibrium_plus_correction_combined_api():
    H = np.diag([-1.0, 0.8]).astype(np.complex128)
    S = np.eye(2, dtype=np.complex128)

    def sigma_fn(E, lead="L"):
        return np.zeros((0, 0), dtype=np.complex128)

    D_eq = density_matrix_contour_equilibrium_plus_correction(
        H,
        S,
        sigma_fn,
        contour_center=-1.0,
        contour_radius=0.25,
        contour_points=128,
    )
    assert_allclose(D_eq, [[1.0, 0.0], [0.0, 0.0]], atol=1.0e-10)

    E_window = np.linspace(-0.1, 0.1, 5)
    D_same_mu = density_matrix_contour_equilibrium_plus_correction(
        H,
        S,
        sigma_fn,
        contour_center=-1.0,
        contour_radius=0.25,
        contour_points=128,
        E_window=E_window,
        mu_eq=0.0,
        mu_other=0.0,
    )
    assert_allclose(D_same_mu, D_eq, atol=1.0e-12)


def test_recursive_contour_population_matches_dense_blocks():
    H = np.array([
        [-1.2, 0.2, 0.0, 0.0],
        [0.2, -0.8, -0.15, 0.0],
        [0.0, -0.15, 0.7, 0.25],
        [0.0, 0.0, 0.25, 1.1],
    ], dtype=np.complex128)
    S = np.eye(4, dtype=np.complex128)
    S[1, 2] = S[2, 1] = 0.03

    def sigma_fn(E, lead="L"):
        return np.zeros((2, 2), dtype=np.complex128)

    center = -1.0
    radius = 0.55
    contour_E, contour_w = closed_contour_points_weights(
        center=center, radius=radius, n_points=128)
    D_dense = equilibrium_density_closed_contour_matrix(
        H,
        S,
        center=center,
        radius=radius,
        n_points=128,
        sigma_fn=sigma_fn,
    )
    q_dense = mulliken_population_from_density_matrix(D_dense, S)
    q_recursive = contour_equilibrium_population_recursive(
        H, S, sigma_fn, contour_E, contour_w, population_model="mulliken")
    assert_allclose(q_recursive, q_dense, atol=1.0e-10)


def test_upper_arc_contour_population_one_level():
    H = np.array([[-1.0]], dtype=np.complex128)
    S = np.eye(1, dtype=np.complex128)

    def sigma_fn(E, lead="L"):
        return np.zeros((1, 1), dtype=np.complex128)

    contour = SemicircleContour(E_min=-2.0, E_max=0.0, n_points=257)
    contour_E, contour_w = contour.points_and_weights()
    occupied = upper_arc_equilibrium_population_recursive(
        H, S, sigma_fn, contour_E, contour_w, population_model="mulliken")
    assert_allclose(occupied, [1.0], atol=1.0e-8)

    H_empty = np.array([[0.5]], dtype=np.complex128)
    empty = upper_arc_equilibrium_population_recursive(
        H_empty, S, sigma_fn, contour_E, contour_w, population_model="mulliken")
    assert_allclose(empty, [0.0], atol=1.0e-8)


def test_contour_density_smoke_script_main():
    status = contour_density_smoke_main([
        "--contour-points", "128",
        "--real-points", "51",
        "--tol", "1e-8",
    ])
    assert status == 0


def test_si_full_inversion_transport_on_toy_device():
    H = np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.complex128)
    S = np.eye(2, dtype=np.complex128)
    E_grid = np.array([-0.1, 0.0, 0.1])
    sigma_L = np.repeat(np.array([[[-0.2j]]], dtype=np.complex128), 3, axis=0)
    sigma_R = np.repeat(np.array([[[-0.3j]]], dtype=np.complex128), 3, axis=0)
    current, transmission, integrand = negf_transport_si_full_inversion(
        phi_orb=np.zeros(2),
        mu_L=0.05,
        mu_R=-0.05,
        SL_cache=sigma_L,
        SR_cache=sigma_R,
        H_dev=H,
        S_dev=S,
        E_grid=E_grid,
        eta=1.0e-6,
        n_workers=1,
        verbose=False,
    )
    assert np.isfinite(current)
    assert transmission.shape == E_grid.shape
    assert integrand.shape == E_grid.shape
    assert np.all(transmission >= 0.0)


def test_lead_self_energy_data_npz_roundtrip_and_validation():
    E = np.array([0.0, 1.0, 2.0])
    eye = np.eye(2, dtype=np.complex128)
    leads = LeadSelfEnergyData(
        E_grid=E,
        sigma_L=np.stack([eye, 2.0 * eye, 3.0 * eye]),
        sigma_R=np.stack([4.0 * eye, 5.0 * eye, 6.0 * eye]),
    )
    assert leads.n_energy == 3
    assert leads.n_lead == 2
    assert leads.as_metadata()["lead_matrix_size"] == 2
    assert_allclose(leads.sigma_fn()(0.5, "L"), 1.5 * eye)
    try:
        build_contour_sigma_cache(leads, np.array([0.5 + 0.1j]), nL=2)
    except ValueError as exc:
        assert "does not support complex contour" in str(exc)
    else:
        raise AssertionError("expected real-axis lead cache to reject contour cache")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "leads.npz"
        save_lead_self_energy_npz(path, leads)
        loaded = load_lead_self_energy_npz(path)
        loaded_auto = load_lead_model_npz(path)
        assert_allclose(loaded.E_grid, E)
        assert loaded_auto.supports_complex_energy is False
        assert_allclose(loaded.sigma_L, leads.sigma_L)
        assert_allclose(loaded.sigma_R, leads.sigma_R)

        fallback = Path(tmp) / "fallback.npz"
        np.savez(
            fallback,
            energy=E,
            sigma_L=leads.sigma_L,
            sigma_R=leads.sigma_R,
        )
        loaded = load_lead_self_energy_npz(fallback)
        assert_allclose(loaded.E_grid, E)

        bad = Path(tmp) / "bad.npz"
        np.savez(bad, E_grid=E, sigma_L=leads.sigma_L)
        try:
            load_lead_self_energy_npz(bad)
        except KeyError as exc:
            assert "sigma_L" in str(exc)
        else:
            raise AssertionError("expected missing sigma_R to fail")

    try:
        LeadSelfEnergyData(
            E_grid=E,
            sigma_L=leads.sigma_L[:-1],
            sigma_R=leads.sigma_R,
        )
    except ValueError as exc:
        assert "shapes must match" in str(exc)
    else:
        raise AssertionError("expected mismatched lead shapes to fail")


def test_inspect_lead_model_reports_contour_readiness():
    E = np.array([0.0, 1.0])
    eye = np.eye(1, dtype=np.complex128)
    real_axis = LeadSelfEnergyData(
        E_grid=E,
        sigma_L=np.stack([eye, 2.0 * eye]),
        sigma_R=np.stack([3.0 * eye, 4.0 * eye]),
    )
    sancho_lead = SanchoRubioLead(
        H00=np.array([[0.0]], dtype=np.complex128),
        H01=np.array([[-1.0]], dtype=np.complex128),
    )
    sancho = TwoTerminalSanchoRubioLeads(
        E_grid=np.linspace(-2.0, 2.0, 5),
        left=sancho_lead,
        right=sancho_lead,
    )

    with tempfile.TemporaryDirectory() as tmp:
        real_path = Path(tmp) / "real_axis.npz"
        sancho_path = Path(tmp) / "sancho.npz"
        save_lead_self_energy_npz(real_path, real_axis)
        save_sancho_rubio_leads_npz(sancho_path, sancho)

        real_report = inspect_npz(real_path)
        assert real_report["supports_complex_energy"] is False
        assert real_report["looks_like_real_axis_sigma_cache"] is True
        assert "H00_L" in real_report["missing_sancho_keys"]

        sancho_report = inspect_npz(sancho_path)
        assert sancho_report["supports_complex_energy"] is True
        assert sancho_report["missing_sancho_keys"] == ()
        assert "S00_L" in sancho_report["optional_overlap_keys_present"]


def test_device_result_summary_and_validation():
    result = {
        "history": {"residual": [0.1, 1.0e-4], "charge_norm_max": [2.0, 0.5]},
        "phi_atom_V": np.array([0.0, 0.05]),
        "cell_mids": np.zeros((2, 3)),
        "phi_cell_V": np.array([0.01, 0.02]),
        "rho_cell_norm": np.array([-1.0e-3, 2.0e-3]),
        "density_scale_m3": 1.0e24,
        "Ef": -4.321,
        "V_bias": 0.05,
        "density_mode": "delta_reference",
        "density_reference": "equilibrium",
        "mu_ref": -4.321,
        "mesh_resolution": (8, 4, 4),
        "default_eps_r": 11.7,
        "material_regions": ("oxide",),
        "electrostatic_boundaries": ("top_gate",),
        "integration_strategy": "real_axis",
        "density_energy_points": 81,
        "density_energy_range": (-4.621, -4.021),
        "transport_energy_points": 21,
        "transport_energy_range": (-4.6, -4.0),
        "current_A": 1.23e-9,
    }
    assert validate_device_result(result)
    summary = summarize_device_result(result, tol=1.0e-3)
    as_dict = summary.as_dict()
    assert as_dict["converged"] is True
    assert_allclose(as_dict["rho_min_m3"], -1.0e21)
    assert_allclose(as_dict["rho_max_m3"], 2.0e21)
    assert as_dict["metadata"]["density_mode"] == "delta_reference"
    assert as_dict["metadata"]["density_reference"] == "equilibrium"
    assert_allclose(as_dict["metadata"]["mu_ref"], -4.321)
    assert as_dict["metadata"]["mesh_resolution"] == (8, 4, 4)
    assert_allclose(as_dict["metadata"]["default_eps_r"], 11.7)
    assert as_dict["metadata"]["material_regions"] == ("oxide",)
    assert as_dict["metadata"]["electrostatic_boundaries"] == ("top_gate",)
    assert as_dict["metadata"]["integration_strategy"] == "real_axis"
    assert as_dict["metadata"]["density_energy_points"] == 81
    assert_allclose(
        as_dict["metadata"]["density_energy_range"], (-4.621, -4.021))
    assert as_dict["metadata"]["transport_energy_points"] == 21
    assert_allclose(
        as_dict["metadata"]["transport_energy_range"], (-4.6, -4.0))
    assert_allclose(as_dict["metadata"]["current_A"], 1.23e-9)


def test_si_data_dataclasses_geometry_and_sigma_fn():
    coords = np.array([[1.0, 2.0, 3.0], [3.0, 5.0, 7.0]])
    data = SiliconNanowireData(
        H_device=np.eye(2),
        S_device=np.eye(2),
        coords_all=coords,
        elements=np.array(["Si", "Si"]),
    )
    assert_allclose(data.coords_mesh, [[0.0, 0.0, 0.0], [2.0, 3.0, 4.0]])
    assert_allclose(data.span, [2.0, 3.0, 4.0])

    E = np.array([0.0, 1.0])
    eye = np.eye(2, dtype=np.complex128)
    leads = LeadSelfEnergyData(
        E_grid=E,
        sigma_L=np.stack([eye, 2.0 * eye]),
        sigma_R=np.stack([3.0 * eye, 5.0 * eye]),
    )
    assert_allclose(leads.sigma_fn()(0.5, "R"), 4.0 * eye)


def test_load_pn_junction_data_from_export():
    data_dir = Path(__file__).resolve().parents[2] / "DFT_data" / "TB_pn_junction"
    if not (data_dir / "H_device.npy").exists():
        return

    data = load_pn_junction_data(data_dir)
    assert data.H_device.shape == (1040, 1040)
    assert data.S_device.shape == (1040, 1040)
    assert data.coords_all.shape == (104, 3)
    assert data.atom_offsets is not None
    assert data.orbs_per_atom == 10
    assert data.is_pn_junction
    assert len(data.p_type_atom_indices) == 52
    assert len(data.n_type_atom_indices) == 52
    assert data.contact_axis == 2
    assert_allclose(data.fermi_level_eV, 0.5786711605941421, rtol=1e-6)
    # ATK exports a single principal-layer (40, 40) Hamiltonian; the lead
    # self-energy embedding block (Sigma_L_stack) is twice that size at 80x80.
    assert data.H_left.shape == data.H_right.shape == (40, 40)
    assert data.energy_absolute.shape == (401,)

    profile = doping_profile_from_tb_data(data)
    assert profile is not None
    assert len(profile.boxes) == 2
    assert profile.boxes[0].concentration < 0.0
    assert profile.boxes[1].concentration > 0.0

    from si_data import (
        extension_atom_indices_from_metadata,
        lead_doping_per_atom_from_profile,
        lead_principal_layer_blocks,
    )
    ext_pair = extension_atom_indices_from_metadata(data)
    assert ext_pair is not None
    left_idx, right_idx = ext_pair
    # 80 lead orbitals / 10 orbs per atom = 8 extension atoms each side.
    assert left_idx.size == 8
    assert right_idx.size == 8
    # The export atom ordering is sorted along z, so the first 8 indices are
    # the leftmost atoms and the last 8 are the rightmost.
    assert left_idx.tolist() == list(range(8))
    assert right_idx.tolist() == list(range(96, 104))

    # Per-atom NdNa derived from the profile must give p-doping on the left
    # extension and n-doping on the right.
    from doping import doping_profile_to_atoms
    coords = np.asarray(data.coords_all, dtype=float)
    extent = coords.max(axis=0) - coords.min(axis=0)
    atom_volume_m3 = float(np.prod(extent)) * 1.0e-30 / 104.0
    NdNa_atom = doping_profile_to_atoms(profile, coords, atom_volume_m3)
    NdNa_L, NdNa_R = lead_doping_per_atom_from_profile(data, NdNa_atom)
    assert NdNa_L < 0.0
    assert NdNa_R > 0.0

    # Principal-layer blocks have the same orbital size as the embedding
    # self-energy stack (n_lead_orbitals=80) so the lead-bulk SCF and the
    # device self-energies use a consistent principal-layer convention.
    blocks = lead_principal_layer_blocks(data)
    H00_L, H01_L, H10_L, S00_L, S01_L, S10_L = blocks["L"]
    assert H00_L.shape == (80, 80)
    assert H01_L.shape == (80, 80)
    assert S00_L.shape == (80, 80)
    H00_R, H01_R, H10_R, S00_R, S01_R, S10_R = blocks["R"]
    assert H00_R.shape == (80, 80)


def test_fem_mesh_extent_from_coords():
    coords = np.array([
        [1.0, -2.0, 3.0],
        [4.0, 3.0, 9.0],
        [2.0, 5.0, 7.0],
    ])
    assert_allclose(extent_from_coords(coords), [3.0, 7.0, 6.0])
    assert_allclose(extent_from_coords(coords, dim=2), [3.0, 7.0])


def test_material_region_piecewise_permittivity_assignment():
    points = np.array([
        [0.5, 0.5, 0.5],
        [1.5, 0.5, 0.5],
        [2.5, 0.5, 0.5],
        [1.5, 1.5, 0.5],
    ])
    channel = BoxRegion(
        name="channel",
        bounds=((1.0, 2.0), (0.0, 1.0), (0.0, 1.0)),
        value=11.7,
    )
    oxide = BoxRegion(
        name="oxide",
        bounds=((0.0, 3.0), (1.0, 2.0), (0.0, 1.0)),
        value=3.9,
    )

    values, labels = assign_piecewise_constant(
        points, default_value=1.0, regions=[channel, oxide])
    assert_allclose(values, [1.0, 11.7, 1.0, 3.9])
    assert labels.tolist() == ["default", "channel", "default", "oxide"]

    eps_r = permittivity_from_regions(points, 1.0, [channel, oxide])
    assert_allclose(eps_r, values)


def test_parse_material_boxes_for_cli():
    regions = parse_material_boxes(
        [["oxide", "3.9", "0.0", "2.0", "1.0", "3.0"]],
        dim=2,
    )
    assert len(regions) == 1
    assert regions[0].name == "oxide"
    assert regions[0].bounds == ((0.0, 2.0), (1.0, 3.0))
    assert_allclose(regions[0].value, 3.9)

    regions = parse_material_boxes(
        [["gate", "1.0", "0", "1", "0", "2", "0", "3"]],
        dim=3,
    )
    assert regions[0].bounds == ((0.0, 1.0), (0.0, 2.0), (0.0, 3.0))

    try:
        parse_material_boxes([["bad", "1.0", "0", "1"]], dim=2)
    except ValueError as exc:
        assert "--material-box" in str(exc)
    else:
        raise AssertionError("expected malformed material box to fail")


def test_parse_dirichlet_planes_for_cli():
    planes = parse_dirichlet_planes(
        [["top_gate", "0.7", "z", "4.0", "1e-5"]],
        dim=3,
    )
    assert len(planes) == 1
    assert planes[0].name == "top_gate"
    assert_allclose(planes[0].voltage, 0.7)
    assert planes[0].axis == 2
    assert_allclose(planes[0].coordinate, 4.0)
    assert_allclose(planes[0].atol, 1.0e-5)
    assert_allclose(planes[0].normalized_bc(0.025)[1], 28.0)

    planes = parse_dirichlet_planes(
        [["side_gate", "-0.1", "1", "2.0"]],
        dim=2,
    )
    assert planes[0].axis == 1

    try:
        parse_dirichlet_planes([["bad", "0.0", "z", "1.0"]], dim=2)
    except ValueError as exc:
        assert "invalid for dim" in str(exc)
    else:
        raise AssertionError("expected invalid plane axis to fail")


def test_transport_plots_save_with_synthetic_result():
    result = {
        "transport_E_grid": np.array([-0.1, 0.0, 0.1]),
        "transmission_E": np.array([0.0, 0.5, 1.0]),
        "current_integrand": np.array([0.0, 0.1, 0.0]),
        "mu_L": 0.02,
        "mu_R": -0.02,
        "current_A": 1.0e-9,
    }
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        plot_transmission(result, save_path=tmp / "transmission.png")
        plot_current_integrand(result, save_path=tmp / "current_integrand.png")
        assert (tmp / "transmission.png").stat().st_size > 0
        assert (tmp / "current_integrand.png").stat().st_size > 0


def _run_case(name, func):
    print(f"\n{name}")
    func()
    print("  PASSED")


def main():
    _run_case("Two-terminal bias conventions", test_two_terminal_bias_conventions)
    _run_case("Energy grid selection", test_energy_grid_spec_absolute_and_fermi_windows)
    _run_case("Semicircle contour quadrature", test_semicircle_contour_points_weights_and_metadata)
    _run_case("Config validation", test_config_validation_rejects_incompatible_delta_charge_mode)
    _run_case("Density reference resolution", test_density_reference_resolution)
    _run_case("Density integration plan", test_density_integration_plan_metadata)
    _run_case("Equilibrium contour plan", test_equilibrium_contour_density_plan_metadata)
    _run_case("Transport integration plan", test_transport_integration_plan_metadata)
    _run_case("Atomistic device container", test_atomistic_device_validation_and_metadata)
    _run_case("Atomistic device from Si data", test_atomistic_device_from_silicon_data)
    _run_case("Atomistic device NPZ roundtrip", test_atomistic_device_npz_load_and_save_roundtrip)
    _run_case("Atomistic device NPZ fallback keys", test_atomistic_device_npz_accepts_quantumatk_style_keys)
    _run_case("Device simulation setup", test_device_simulation_spec_resolves_plans_and_materials)
    _run_case("Contact-axis extent helper", test_contact_axis_extent_uses_selected_axis)
    _run_case("PN local two-band edges", test_pn_local_two_band_edges_use_midgap_reference)
    _run_case("Si nanowire SCF options", test_silicon_nanowire_scf_options_validation)
    _run_case("Si contour backend", test_silicon_runner_uses_contour_strategy_with_complex_leads)
    _run_case("Self-energy interpolation/cache", test_matrix_interpolator_and_shifted_sigma_cache)
    _run_case("Sancho-Rubio lead backend", test_sancho_rubio_lead_complex_energy_and_npz_roundtrip)
    _run_case("Sancho-Rubio device block extraction", test_sancho_rubio_leads_from_device_blocks_matches_notebook_slices)
    _run_case("Dense NEGF helpers", test_dense_negf_real_axis_and_complex_accumulation)
    _run_case("Closed contour density", test_closed_contour_density_matches_exact_projector)
    _run_case("Nonequilibrium correction", test_nonequilibrium_correction_real_axis_shape_and_zero_window)
    _run_case("Contour plus correction API", test_contour_equilibrium_plus_correction_combined_api)
    _run_case("Recursive contour population", test_recursive_contour_population_matches_dense_blocks)
    _run_case("Upper-arc contour population", test_upper_arc_contour_population_one_level)
    _run_case("Contour density smoke", test_contour_density_smoke_script_main)
    _run_case("Si full-inversion transport", test_si_full_inversion_transport_on_toy_device)
    _run_case("Lead self-energy data NPZ", test_lead_self_energy_data_npz_roundtrip_and_validation)
    _run_case("Lead contour readiness inspector", test_inspect_lead_model_reports_contour_readiness)
    _run_case("Device result summary", test_device_result_summary_and_validation)
    _run_case("Si data dataclasses", test_si_data_dataclasses_geometry_and_sigma_fn)
    _run_case("PN junction TB loader", test_load_pn_junction_data_from_export)
    _run_case("FEM mesh extent helper", test_fem_mesh_extent_from_coords)
    _run_case("Material region assignment", test_material_region_piecewise_permittivity_assignment)
    _run_case("Material box CLI parsing", test_parse_material_boxes_for_cli)
    _run_case("Dirichlet plane CLI parsing", test_parse_dirichlet_planes_for_cli)
    _run_case("Transport plots", test_transport_plots_save_with_synthetic_result)


if __name__ == "__main__":
    main()
