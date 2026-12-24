"""The workflow in three steps: a Structure, a Device, a Solver.

  python -m examples.quickstart

A one-orbital chain and a two-component k.p model at fixed potential, then a doped wire
solved self-consistently between its own bulk leads.  Figures go to outputs/examples/quickstart.
"""
from pathlib import Path

import numpy as np

import bts
from bts import plotting
from examples._wire import SCF, n_i_n, two_band_wire

OUT = Path("outputs/examples/quickstart")


def chain():
    device = bts.Device(bts.Structure.chain(31, hopping=-1.))
    return device.solve(bias=.1, fermi_level=0.)


def kp():
    sigma_x, sigma_z = np.array([[0, 1], [1, 0]], complex), np.diag([1., -1.])
    wire = bts.Structure.from_cell(.25*sigma_z, -.5*np.eye(2)-.4j*sigma_x, cells=41, rows_per_site=[2])
    energies = np.linspace(-1.8, 1.8, 301)
    return energies, bts.Device(wire).transmission(energies)


def doped_wire(biases=(0., .02, .04, .06)):
    wire = two_band_wire()
    device = bts.Device(wire, doping=n_i_n(wire), charge_model=bts.Gaussian(.8),
                        electrostatics=bts.Electrostatics(spacing=1., size=(4., 4.)))
    solver = bts.Solver(basis="full", scf=SCF, workers=2, eta=1e-4, contour=dict(window_points=401))
    return device, device.sweep(biases, solver=solver)


def main():
    print(f"chain: current {chain().current:.4e} A at 0.1 V")
    print(f"k.p: largest transmission {kp()[1].max():.3f}")
    device, results = doped_wire()
    for result in results:
        print(f"doped wire: bias {result.bias:.2f} V, {result.iterations} iterations, "
              f"current {result.current:.3e} A")
    last = results[-1]
    plotting.save(plotting.band_diagram(device, last), OUT/"band_diagram.png")
    plotting.save(plotting.carriers(device, last), OUT/"carriers.png")
    plotting.save(plotting.cut(device, "potential", "y"), OUT/"potential_xz.png")
    plotting.save(plotting.current_voltage(results), OUT/"current_voltage.png")
    print(f"figures in {OUT}")


if __name__ == "__main__":
    main()
