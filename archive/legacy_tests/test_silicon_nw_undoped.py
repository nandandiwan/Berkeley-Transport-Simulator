"""Undoped Si nanowire equilibrium SCF — sanity baseline.

Mirrors the silicon_nw.ipynb setup at V_bias=0 with no doping. The expected
behavior is:
  - phi(z) is uniform (no built-in voltage)
  - SCF converges in 1-2 iterations with |dphi| ~ 0, |rho| ~ 0
  - density matches the neutral background

This validates the lead Sancho-Rubio setup, the atomistic NEGF density
machinery, and the Poisson coupling without any of the doping/depletion
complications of the PN junction.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np


_HERE = Path(__file__).resolve().parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from atomistic_device import atomistic_device_from_silicon_data
from device_config import (
    ChargeReferenceOptions,
    ContourIntegrationSpec,
    DensityIntegrationSpec,
    EnergyGridSpec,
    NEGFOptions,
)
from device_setup import DeviceSimulationSpec
from si_data import (
    load_silicon_nanowire_data,
    load_sancho_rubio_leads_from_silicon_data,
)
from si_device_runner import (
    SiliconNanowireSCFOptions,
    run_silicon_nanowire_device,
)


def main():
    data_dir = (_HERE.parent / "DFT_data" / "TB_silicon_nw").resolve()
    print(f"  data_dir: {data_dir}")

    data = load_silicon_nanowire_data(data_dir)
    device = atomistic_device_from_silicon_data(data)
    leads = load_sancho_rubio_leads_from_silicon_data(data_dir)

    EF = -4.321
    V_BIAS = 0.0
    CONTACT_AXIS = 2
    mesh_resolution = (4, 4, 12)

    print(f"  n_atoms={data.n_atoms}, orbs/atom={data.orbs_per_atom}, "
          f"H={data.H_device.shape}")
    print(f"  Ef={EF:.4f} eV, V_bias={V_BIAS:+.4f} V")
    print(f"  mesh_resolution={mesh_resolution}")

    setup = DeviceSimulationSpec(
        device=device,
        mesh_resolution=mesh_resolution,
        Ef=EF,
        V_bias=V_BIAS,
        bias_convention="right_drop",
        contact_axis=CONTACT_AXIS,
        eps_r=11.7,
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
            energy_grid=EnergyGridSpec(n_points=64),
            contour=ContourIntegrationSpec(
                n_points=32,
                energy_window=(-8.0, -3.8),
            ),
        ),
        density_reference="equilibrium",
    )

    t0 = time.time()
    result, _ = run_silicon_nanowire_device(
        setup,
        leads,
        SiliconNanowireSCFOptions(
            orbs_per_atom=10,
            eta=1e-3,
            mix=0.3,
            max_iter=20,
            tol=1e-3,
            anderson_depth=5,
            max_phi_step=0.1,
            n_workers=8,
            verbose=True,
        ),
        compute_transport=False,
    )
    t_elapsed = time.time() - t0

    hist = result["history"]["residual"]
    charge = result["history"]["charge_norm_max"]
    print()
    print(f"  iterations    : {len(hist)}")
    print(f"  final |dphi|  : {hist[-1]:.3e}")
    print(f"  final |rho|   : {charge[-1] if charge else 'n/a':.3e}")
    print(f"  elapsed       : {t_elapsed:.1f}s")

    phi_atom_V = np.asarray(result["phi_atom_V"], dtype=float)
    print(f"  phi_atom range: [{phi_atom_V.min():+.4f}, "
          f"{phi_atom_V.max():+.4f}] V")
    print(f"  phi_atom std  : {phi_atom_V.std()*1e3:.3f} mV")
    return 0 if (hist[-1] < 1e-3) else 1


if __name__ == "__main__":
    raise SystemExit(main())
