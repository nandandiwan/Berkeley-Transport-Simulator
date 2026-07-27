# Berkeley Transport Simulator

## Layout

| Directory | Contents |
|-----------|----------|
| `negf/` | NEGF solvers (C++ RGF, self-energy, Si Ozaki density, parallel workers, `hamiltonian/` helpers) |
| `poisson/` | 3D FEM Poisson (dolfinx), atom→cell translators, QATK source paths |
| `data/` | QuantumATK TB / DFT exports (`TB_pn_junction_2e19`, bias variants, …) |
| `tests/` | Pytest suite and one-off diagnostics |
| `simulations/` | Runnable drivers (see below) |
| `scripts/` | QATK export/compute scripts (`scripts/qatk/`) |
| `archive/` | Legacy code superseded by this layout |

## SCF coupling (src root)

- `scf.py` — generic NEGF–Poisson Gummel loop
- `lead_bulk_scf.py`, `isolated_electrode_scf.py` — electrode bulk solves
- `bare_h_equilibrium_scf.py` — bare-`H` charge test path
- `si_data.py`, `atomistic_device.py`, `doping.py` — device data glue

## Simulations

```bash
# PN equilibrium (QATK TB, 3D FEM) — needs ~/.conda/envs/negf_env
PYTHONPATH=src ~/.conda/envs/negf_env/bin/python simulations/pn_equilibrium/run.py --n-workers 16

# PN bias sweep point
PYTHONPATH=src ~/.conda/envs/negf_env/bin/python simulations/pn_bias/run.py --vbias 0.1 --n-workers 16

# 1D effective-mass reference
PYTHONPATH=src python simulations/em_1d/run.py

# 2D effective-mass FEM+NEGF
PYTHONPATH=src ~/.conda/envs/negf_env/bin/python simulations/em_2d/run.py --n-workers 8
```

Default equilibrium mode (`--vbi-source qatk`) expects the centered Sigma
cache at `/tmp/qatk_sigma_centered_shift/run/` built with the same `Vbi` as
the QATK phi export. Use `--vbi-source qatk_extension` to rebuild Σ via
Sancho-Rubio when the cache is missing or mismatched.

Plots default to `simulations/plots/`. Parallel worker count is capped at 32
(`--n-workers` or `NEGF_N_WORKERS`).

## Data

Primary dataset: `data/TB_pn_junction_2e19/`. Bias HDF5 exports live in
`data/TB_pn_junction_2e19_Vbias_*`.

## Scripts

QATK-side exports (Hamiltonian, sigma, Mulliken) live under `scripts/qatk/`.
Run with QuantumATK's `atkpython` / `mpiexec` as documented in each script.
