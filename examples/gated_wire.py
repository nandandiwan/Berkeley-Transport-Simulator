"""A gated n-i-n wire with double and wraparound gates.

  python -m examples.gated_wire

Two metal plates on opposite faces of the box cover the undoped part of the wire; an
oxide fills the space between plates and wire.  The same lines with other regions give
a wrap-around gate (see ``wrap_gate``), a single top gate or a back gate.
Figures go to outputs/examples/gated_wire.
"""
from pathlib import Path

import numpy as np

import bts
from bts import plotting
from examples._wire import SCF, n_i_n, two_band_wire

OUT = Path("outputs/examples/gated_wire")
INF = np.inf


def double_gate(z=(4., 8.), size=4.):
    """Plates on the faces x = 0 and x = size, between z[0] and z[1]."""
    plates = bts.Box([0., -INF, z[0]], [0., INF, z[1]]) | bts.Box([size, -INF, z[0]], [size, INF, z[1]])
    oxide = bts.Box([-INF, -INF, -INF], [INF, INF, INF])-bts.Cylinder((size/2, size/2), 1.)
    return [bts.Gate(plates, name="gate")], [bts.Dielectric(oxide, 3.9)]


def wrap_gate(z=(4., 8.), size=4., radius=1.9):
    """All mesh nodes farther than ``radius`` from the wire axis, between z[0] and z[1]:
    a gate-all-around geometry on the same box."""
    metal = bts.Slab(2, *z)-bts.Cylinder((size/2, size/2), radius)
    oxide = bts.Cylinder((size/2, size/2), radius)-bts.Cylinder((size/2, size/2), 1.)
    return [bts.Gate(metal, name="gate")], [bts.Dielectric(oxide, 3.9)]


def simulate(geometry=double_gate, gate_voltages=(-.3, -.15, 0., .15, .3), bias=.03):
    wire = two_band_wire()
    gates, dielectrics = geometry()
    device = bts.Device(wire, doping=n_i_n(wire), charge_model=bts.Gaussian(.8),
                        electrostatics=bts.Electrostatics(spacing=.5, size=(4., 4.), gates=gates,
                                                          dielectrics=dielectrics))
    # The wraparound gate needs a finer injection grid near the top of this sweep.
    solver = bts.Solver(basis="full", scf=SCF, nonlinear_screen=True, workers=1,
                        eta=1e-4, contour=dict(window_points=1601))
    results, previous = [], None
    for voltage in gate_voltages:
        previous = device.solve(bias, gate=voltage, solver=solver, initial=previous)
        if not previous.converged:
            raise RuntimeError(f"SCF failed at gate {voltage:g} V after {previous.iterations} iterations")
        results.append(previous)
    return device, results


def main():
    for geometry in (double_gate, wrap_gate):
        device, results = simulate(geometry)
        name = geometry.__name__
        for result in results:
            print(f"{name}: gate {result.gate:+.2f} V, current {result.current:.3e} A, "
                  f"barrier top {-result.potential.min():.3f} eV, {result.iterations} iterations")
        plotting.save(plotting.geometry(device, "y"), OUT/f"{name}_geometry_xz.png")
        plotting.save(plotting.geometry(device, "z", position=6.), OUT/f"{name}_geometry_xy.png")
        plotting.save(plotting.cut(device, "potential", "y"), OUT/f"{name}_potential_xz.png")
        plotting.save(plotting.cut(device, "charge", "y"), OUT/f"{name}_charge_xz.png")
        plotting.save(plotting.current_voltage(results, against="gate", log=True), OUT/f"{name}_transfer.png")
        axes = None
        for result in (results[0], results[-1]):
            axes = plotting.line(device, result.potential, "z", label=f"gate {result.gate:+.2f} V",
                                 ylabel="potential (V)", ax=axes)
        plotting.save(axes, OUT/f"{name}_potential_z.png")
    print(f"figures in {OUT}")


if __name__ == "__main__":
    main()
