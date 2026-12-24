# Berkeley Transport Simulator

BTS is a Python library for electronic and phonon transport using
nonequilibrium Green functions (NEGF). Supply a block Hamiltonian to compute
transmission and current, or add a device geometry and doping to solve
NEGF and Poisson self-consistently. This is currently a work in progress. 

## Install

From the repository root, with Python 3.11 or later, run

```sh
python -m pip install -e ".[test,plot]"
python -m pytest -q
```

Fixed-potential transport works with the base package. Self-consistent
electrostatics also needs DOLFINx with MPI and PETSc. To set up an environment
for all examples, use

```sh
conda create -n bts -c conda-forge python=3.12 fenics-dolfinx pip
conda activate bts
python -m pip install -e ".[test,plot]"
```

## First calculation

A uniform chain with one orbital per cell gives about 7.75 µA at 0.1 V.
This example holds the electrostatic potential fixed.

```python
import bts

chain = bts.Structure.chain(31, hopping=-1.0)
device = bts.Device(chain)
result = device.solve(bias=0.1, fermi_level=0.0)
print(f"{result.current * 1e6:.2f} µA")
```

For a custom Hamiltonian, use `Structure.from_cell` for repeated blocks,
`Structure.from_blocks` for position-dependent blocks, or
`Structure.from_matrix` for a block-tridiagonal matrix. The
[solver guide](docs/DESIGN.md) covers site mapping, charge, boundary
conditions, mode space and scattering.

## Nonlinear Poisson updates

For a self-consistent device, enable the local carrier predictor with

```python
solver = bts.Solver(
    nonlinear_screen=True,
    scf=bts.SCFOptions(mixing=bts.MixingOptions(fraction=0.15)),
)
result = device.solve(bias=0.03, gate=0.15, solver=solver)
```

The predictor estimates how the mobile charge will respond to the next
potential. Each outer iteration still evaluates NEGF and checks the raw
Poisson residual. The [gated wire](examples/gated_wire.py) runs a complete
sweep. The [solver guide](docs/DESIGN.md#nonlinear-poisson-updates) covers
the approximation and how to supply custom operators.

## Metal contact resistance

The simulated semiconductor already includes its modeled access regions and junctions.
Add only the source and drain resistances outside that domain. Use signed drain
current in A per device, positive into the drain.

```python
from bts.electrons import MetalContacts

contacts = MetalContacts(source_ohm=Rs, drain_ohm=Rd)
point = contacts.external_point(vgs_internal, vds_internal, current_A)
```

This returns the external voltages required for the same current. For a specified
external bias use `contacts.solve(vgs, vds, intrinsic_current)`, where the callback
returns the current at the requested internal voltages. For sampled pMOS data use
`contacts.pmos_current(vgs, vds, gates, drains, currents_A)` with increasing signed
axes and a monotone current table shaped `(len(gates), len(drains))`. The table
must span the internal bias after both contact drops.

## Examples

Run these modules from the repository root. They generate their own inputs
and save figures under `outputs/examples/`.

| Command | Calculation | DOLFINx |
| --- | --- | --- |
| [`python -m examples.quickstart`](examples/quickstart.py) | Chain current, k·p transmission and a self-consistent wire | For the wire |
| [`python -m examples.gated_wire`](examples/gated_wire.py) | Gate sweep with double and wraparound gates | Yes |
| [`python -m examples.scattering_wire`](examples/scattering_wire.py) | Ballistic and phonon-scattered current | Yes |
| [`python -m examples.phonon_chain`](examples/phonon_chain.py) | Heat transport through a chain with a mass defect | No |

## Repository

- [`src/bts/`](src/bts/) contains the installable package. Start with
  [Structure](src/bts/structure.py), [Device](src/bts/device.py) and
  [Solver](src/bts/solver.py).
- [`examples/`](examples/) contains runnable models built with the public API.
- [`tests/`](tests/) contains the package tests. FEM tests skip when DOLFINx
  is unavailable.
- [`docs/`](docs/) describes the model inputs and numerical checks.

Device-specific validation, external datasets, legacy code and generated
outputs stay local. The examples and tests run without QuantumATK.
