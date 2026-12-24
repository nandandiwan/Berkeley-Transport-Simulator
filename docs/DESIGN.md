# Solver guide

## Map a Hamiltonian to sites

Transport runs along z. Group consecutive basis functions at the same position
into a site. For a cell with two silicon atoms and one hydrogen atom in an
orthogonal ten-orbital silicon model, `rows_per_site=[10, 10, 1]` maps 21
Hamiltonian rows to three charge and potential values. A six-component k·p
mesh node would contribute six rows to one site.

| Input | Meaning |
| --- | --- |
| `onsite` | One square block per cell, in eV |
| `coupling` | Hopping from each cell to the next, in eV |
| `rows_per_site` | Positive row counts for each site in one cell, in basis order |
| `positions` | Cartesian coordinates of **all** sites in cell order, in Å |
| `cell_length` | Repeat length along transport, in Å |
| `neutral_population` | Neutral electrons per site of one cell |
| `doping` | Signed fixed charge per device site in units of elementary charge, positive for donors |
| `channels` | Optional transverse k points and weights, normalized by `bts.Channels` |

For C cells, K transverse channels and N orbitals per cell,
`Structure.from_blocks` accepts arrays of shape `(K, C, N, N)` and
`(K, C-1, N, N)`. Omit the leading axis for one channel. For a uniform
structure, pass one onsite block and one hopping block to
`Structure.from_cell`. The first and last cells define the periodic leads.
The public structure interface assumes a common site map across cells.

## Solve a doped wire

The following example uses two bands and one site per cell. The first and
last four cells contain donors. The wire interior is undoped.

```python
import numpy as np
import bts

cells = 12
xyz = np.column_stack((np.full(cells, 2.), np.full(cells, 2.), np.arange(cells) + .5))
wire = bts.Structure.from_cell(
    np.diag([0., 2.]), -.2 * np.eye(2), cells,
    rows_per_site=[2], positions=xyz, cell_length=1., neutral_population=[2.],
)
device = bts.Device(
    wire,
    doping=wire.sites(.05, range(4)) + wire.sites(.05, range(8, 12)),
    charge_model=bts.Gaussian(.8),
    electrostatics=bts.Electrostatics(spacing=1., size=(4., 4.)),
)
solver = bts.Solver(
    basis="full", workers=2, eta=1e-4, contour={"window_points": 401},
    scf=bts.SCFOptions(
        mixing=bts.MixingOptions(fraction=.1),
        convergence=bts.ConvergenceOptions(
            potential_tolerance=1e-5, poisson_tolerance=1e-5, max_iterations=100,
        ),
    ),
)
result = device.solve(bias=0., solver=solver)
if result.converged:
    print(result.current, result.potential)
```

The device solves the doped bulk leads self-consistently. Bias lowers
the right chemical potential by the applied voltage in electron-volts.
The electron onsite energy shift in eV is the negative of the site potential
in volts. Current is in amperes and temperature in kelvin.

Use `Device.sweep` for drain voltages. For a gate sweep, pass the previous
converged result as `initial` to `Device.solve`. Check `result.converged`
before interpreting a current or reusing a solution.

## Electrostatics

The FEM solver maps site populations to a regular three-dimensional mesh.
Use `Gaussian.from_hubbard` to obtain site widths from Hubbard parameters.
Relative permittivity defaults to one. Define dielectric regions and metal
gate boundaries using `Box`, `Slab`, `Cylinder` or coordinate functions.
The [gated wire example](../examples/gated_wire.py) demonstrates the geometry.
Gate work functions require a lead work function on `Electrostatics`.
For transverse periodicity, supply an explicit transverse `size` and select
axis 0 or 1 in `periodic_axes`. Refine the mesh to check interface accuracy.

## Nonlinear Poisson updates

Set `Solver(nonlinear_screen=True)` to screen the mixing direction in
full or mode space. Start with Anderson mixing at a fraction of 0.15.
Use a smaller fraction if the raw residual grows repeatedly. The option is
off by default and cannot be combined with `newton=True` or Krylov mixing.
It applies to the device iteration. The bulk leads keep their own SCF loop.

At each outer iteration, let $r$ be the raw Poisson residual in electron
onsite energy and $m_i$ the signed excess electrons at site $i$. Remove
the neutral reference and any separately modeled occupied-band population.
Fixed dopant charge stays in the outer Poisson equation. The inner solve
uses a local quasi-Fermi level inspired by
[QuaTrEx's density response](https://github.com/quatrex/quatrex/blob/95abf9869ba98af020c27a68f380dc1b53db8030/src/quatrex/electrostatics/density_response.py).
With $s_i=\\mathrm{sign}(m_i)$, $a=\\max(10^{-6},\\max_i |m_i|)$ and
$F_0(t)=\\log(1+e^t)$, the trial population is

$$
m_i(x_i)=s_i a F_0\\!\\left(F_0^{-1}(|m_i|/a)-s_i x_i/(k_B T)\\right).
$$

This reproduces the measured population at zero shift. Empty sites keep
zero response. With $L$ the constrained electrostatic stiffness, $P$ the
grid-to-site interpolation, $D$ the charge deposition and
$B=-D\\,\\partial n_{\\rm bound}/\\partial U$, the predictor solves

$$
x=r-Pw,\\qquad (L+BP)w=Br+D[m(0)-m(x)].
$$

The mixer receives $x$. The local response and the coarser FEM grid are
used only to propose the next potential. The raw NEGF charge, physical
dielectrics, Dirichlet values and convergence criteria stay unchanged.
For scattering, the outer iteration also requires the scattering solve
to converge. Check the final solution against a refined energy grid.

For a custom electrostatic backend, construct the predictor once per
geometry and reuse it as the mobile population changes. Supply $L$ in
electrons per eV, $P$ with one row per site, and $D$ and $B$ with one
column per site. The default deposition is $P^T$ and the default $B$ is zero.

```python
predictor = bts.NonlinearPredictor(L, P, thermal_energy, deposition=D, occupied=B)
direction = predictor.step(residual, mobile)
```

## Basis and scattering

The full basis is the starting point for comparisons. For uniform real wires
with an orthogonal basis and a single transverse channel, select
`Solver(basis="mode_space")`. The projected model resolves the chosen energy
window and uses a linear occupied-state response outside it. Check window
coverage at both contacts and through the device as bias changes. Compare
against a larger basis or a tractable full-space calculation.

The [scattering example](../examples/scattering_wire.py) uses elastic and
optical phonon coupling strengths in eV² per site. The phonon energy in
`DeformationPotential` is in eV. The separate `PhononDevice` API uses meV.
The public electron–phonon approximation keeps the broadening part of the
retarded self-energy. Require convergence of both the scattering and Poisson
updates and check current conservation.

For surface roughness, supply `SurfaceRoughness` with RMS height, correlation
length and slice coordinates in Å. Its `sensitivity` is a site-energy
derivative of shape `(cells, sites_per_cell)` or a Hermitian intralayer
Hamiltonian derivative of shape `(cells, orbitals_per_cell, orbitals_per_cell)`,
in eV/Å. Pass independent surfaces as a tuple to
`DeformationPotential(roughness=..., energy_step=...)`. This backend retains
the full inter-slice Green function and the real energy shift. Memory grows
quadratically with the total number of retained modes across the device.

## Numerical checks

- Vary energy spacing, thermal tails and broadening independently.
  `Solver(contour={"window_tolerance": 1e-7})` enables adaptive real-axis
  quadrature with a tolerance in electrons per site.
- For ballistic transport, `Solver(verify_charge=True)` checks Poisson using
  the opposite reservoir as the charge reference at the final field.
- Compare different source and drain extension lengths. Check the potential
  at the junction and the resulting current at matched bias and integration
  settings.
- With a Dirichlet gate, `LeadOptions(potential="reservoir")` keeps the
  semi-infinite electrodes at their biased bulk bands and permits band bending
  in the finite extensions. The model omits metal interface resistance.
- To solve the bulk leads with the device's reduced charge model, select
  `LeadOptions(charge_model="device")`. The default uses the full basis for
  the bulk charge.
