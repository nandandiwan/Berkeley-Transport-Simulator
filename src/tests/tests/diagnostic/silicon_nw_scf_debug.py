"""2-iteration SCF diagnostic mirroring silicon_nw.ipynb (contour + mix=8e-4)."""
from __future__ import annotations

from pathlib import Path

from atomistic_device import atomistic_device_from_silicon_data
from device_config import (
    ChargeReferenceOptions,
    ContourIntegrationSpec,
    DensityIntegrationSpec,
    EnergyGridSpec,
    NEGFOptions,
)
from device_setup import DeviceSimulationSpec
from si_data import load_sancho_rubio_leads_from_silicon_data, load_silicon_nanowire_data
from si_device_runner import SiliconNanowireSCFOptions, run_silicon_nanowire_device

here = Path(__file__).resolve().parents[2]
data = load_silicon_nanowire_data(here.parent / "DFT_data" / "TB_silicon_nw")
device = atomistic_device_from_silicon_data(data)
leads = load_sancho_rubio_leads_from_silicon_data(here.parent / "DFT_data" / "TB_silicon_nw")

EF = -4.321
V_BIAS = 0.05  # matches silicon_nw.ipynb main cell
setup = DeviceSimulationSpec(
    device=device,
    mesh_resolution=(4, 4, 12),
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
        strategy="equilibrium_contour",
        energy_grid=EnergyGridSpec(n_points=21),
        contour=ContourIntegrationSpec(
            n_points=32,
            energy_window=(-8.0, -3.8),
        ),
    ),
    density_reference="equilibrium",
)

run_silicon_nanowire_device(
    setup,
    leads,
    SiliconNanowireSCFOptions(
        orbs_per_atom=10,
        eta=1.0e-3,
        mix=0.05,
        max_iter=15,
        tol=1e-3,
        anderson_depth=5,
        n_workers=4,
        verbose=True,
    ),
)
