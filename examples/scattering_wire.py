"""Electron-phonon scattering in the n-i-n wire: ballistic against scattered current.

  python -m examples.scattering_wire

Deformation-potential scattering (elastic acoustic plus one optical phonon) in the
self-consistent Born approximation, fed back into the Poisson equation.  This small wire
uses the full basis. Set ``basis="mode_space"`` for a larger uniform wire.
Figures go to outputs/examples/scattering_wire.
"""
from pathlib import Path

import bts
from bts import plotting
from examples._wire import SCF, n_i_n, two_band_wire

OUT = Path("outputs/examples/scattering_wire")


def simulate(bias=.05):
    wire = two_band_wire()
    device = bts.Device(wire, doping=n_i_n(wire), charge_model=bts.Gaussian(.8),
                        electrostatics=bts.Electrostatics(spacing=1., size=(4., 4.)))
    options = dict(basis="full", scf=SCF, nonlinear_screen=True,
                   workers=2, eta=1e-4, contour=dict(window_points=401))
    ballistic = device.solve(bias, solver=bts.Solver(**options))
    phonons = bts.DeformationPotential(elastic=2e-3, optical=4e-3, phonon_energy=.02, energy_step=.004)
    scattered = device.solve(bias, solver=bts.Solver(scattering=phonons, **options), initial=ballistic)
    return device, ballistic, scattered


def main():
    device, ballistic, scattered = simulate()
    print(f"ballistic current {ballistic.current:.3e} A")
    print(f"with scattering   {scattered.current:.3e} A "
          f"({100*(scattered.current/ballistic.current-1):+.1f}%), "
          f"{scattered.iterations} iterations, converged {scattered.converged}")
    axes = plotting.line(device, ballistic.potential, "z", label="ballistic", ylabel="potential (V)")
    plotting.save(plotting.line(device, scattered.potential, "z", label="with scattering", ax=axes),
                  OUT/"potential_z.png")
    print(f"figures in {OUT}")


if __name__ == "__main__":
    main()
