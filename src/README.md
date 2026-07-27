# Berkeley Transport Simulator — minimal CH-GNR NEGF + Poisson

A from-scratch, self-consistent NEGF + 3D-vacuum-Poisson solver for a C–H armchair
graphene-nanoribbon PN junction at finite bias, validated against QuantumATK.

*From scratch* means the loop is given the **bare neutral** tight-binding operator plus
two bulk scalars and nothing else. QATK's converged density, its `H(V)` and its `I(V)` are
loaded **only to score the answer**; no QATK quantity enters the fixed point.

```bash
PYTHONPATH=src ~/.conda/envs/negf_env/bin/python src/run_ch_gnr.py \
    --Vs 0,0.225,-0.225,0.45,-0.45,0.675,-0.675,0.9,-0.9 --workers 32
PYTHONPATH=src ~/.conda/envs/negf_env/bin/python src/figures/ch_gnr.py
PYTHONPATH=src ~/.conda/envs/negf_env/bin/python src/tests/test_ch_gnr.py --workers 32
PYTHONPATH=src ~/.conda/envs/negf_env/bin/python src/tests/test_poisson.py
```

Everything superseded by this layout lives in `archive/` (recoverable via `git log`).

## Layout

`core/` is material- and geometry-agnostic — nothing in it mentions carbon, Hückel,
doping or a junction. `systems/` holds everything that knows what CH-GNR is.

| file | contents |
|---|---|
| `core/constants.py` | `KT`, `EPS0`, `QE`, `ANG`, `G0_SIEMENS` |
| `core/contour.py` | Ozaki continued-fraction poles/weights (64 poles) |
| `core/leads.py` | López-Sancho-Rubio surface GF, non-orthogonal `Lead`, `leads_from_device(H,S,b)` |
| `core/density.py` | `ArcDensity`: Ozaki arc + `C_inf` closure + device↔lead Mulliken spill-in; `bias_window_atom` |
| `core/transport.py` | RGF Caroli `T(E)`, `transmission_curve` (process pool), `landauer_current` |
| `core/poisson.py` | `SeparableSolver` / `AtomicCharge` / `RealSpacePoisson` |
| `core/scf.py` | `solve_scf()` — the fixed point |
| `systems/qatk_export.py` | read a QATK TB export directory into a dict |
| `systems/ch_gnr.py` | `CHGNR`: `H(phi)` (SCC-DFTB), bare-Hückel `H0`/`S`, `U`→charge widths, dopant ions, PL map, `Vbi`/`Ef` |
| `systems/ch_gnr_reference.py` | QATK yardsticks + scoring/report tables |
| `run_ch_gnr.py` | bias sweep with continuation → `results/*.npz` |
| `figures/ch_gnr.py` | plots; reads only `results/*.npz`, never recomputes NEGF |
| `data/` | QATK TB exports (gitignored, ~410 MB) |
| `results/` | saved `ch_gnr_bias_ABS_result_*.npz` baselines |

The `core` → `systems` coupling is one duck-typed protocol (listed at the top of
`core/scf.py`): `system.H(phi_atom)`, `.S`, `.block`, `.opa`, `.layer_of_atom`,
`.n_layers`, `.z`, `.n_neutral`, `.dopant_ions`, `.Vbi`, `.Ef`, `.poisson`. Porting to
another material means writing one new `systems/*.py`; `core/` does not change.

`src` is a path root, not a package — run everything with `PYTHONPATH=src`.

## The loop

```
phi -> H(phi) -> n(H) -> src = (n - n_neutral) - dopant_ions -> Poisson -> phi
```

Electrostatics splits exactly, with no linearisation:

```
phi(r) = ramp(z)  +  phi_screen(r)
```

`ramp = v_span·z/L` is **not a guess** — `-∇²(az) = 0`, so it is the exact harmonic
solution of the inhomogeneous Dirichlet problem, which leaves `phi_screen` with
homogeneous faces. `phi_screen` solves `(-∇² + κ²)φ_s = (-e)·smear(src)/ε₀ + κ²·φ_prev`
by Kronecker fast diagonalisation (direct, Neumann transverse, Dirichlet z-faces) — also
not iterative. The only genuine guess is `phi_init`, and it is discarded after iteration 1.

**`κ² = 1/(λ_TF·Å)²` is not physics.** It is added to the operator *and* `κ²·φ_prev` to
the RHS, so the two cancel at the fixed point and the converged `φ` satisfies **pure
vacuum Poisson** (`eps_r = 1`). It only damps the large vacuum-Poisson gain while
iterating; screening comes from the NEGF density response. `lam_TF=0` gives raw vacuum
Poisson and is the reference the preconditioned path must agree with at convergence —
`test_ch_gnr.py` checks exactly that.

## Load-bearing settings

Each was established by measurement. Changing one silently degrades the result.

| setting | why |
|---|---|
| `mu_L = Ef`, `mu_R = Ef − V` | QATK's `[0, +V]` convention; backwards costs 13.9 → 2.9 me. `Vbi` is electrostatic and enters only `φ` (`v_span = Vbi + V`) |
| `lead_clamp = 1` | the bias ramp is flat over **exactly one** terminal PL; 2+ erases the depletion overshoot and bleeds ~14 me into the neighbours |
| `clamp_mode = "mean"` | pin only the terminal-PL *mean*; `"flat"` over-constrains real intra-cell structure (~5 mV) |
| `electrode_pin = True` | zero the source on the terminal PLs (QATK's electrode extension, 8.52 Å = 1 PL/side): compensated doped bulk is neutral at `φ=0`. max\|dn\| 8.04 → 2.14 me |
| `step_cap = 0.15` on the **accepted** move | the first raw residual from a cold ramp is ~40 V |
| `lam_TF = 2.0`, `mixp = 0.3` (→ `0.12` above \|V\|=0.6) | the fixed point stiffens as the current grows |
| `kernel = "gaussU"`, `σ = √(2/π)/U` | point-sampled Gaussian; needs only `U`, no QATK grid input. 1.35 mV vs 53.6 mV for a monopole |
| `eta = 1e-5` | already optimal for the current (`I` ratio 1.0003); QATK's gap floor is identically 0, so unmatchable |
| bias continuation, increasing \|V\|, warm-started from the last converged **same-sign** solve | starting every bias from `V=0 + V·ramp` diverges by \|V\|=0.675 |

`buffer_layers = 2` is a **reporting mask only** — it never constrains the solve.

**`phi_exact` (= `onsite(H_neutral) − onsite(H_qatk(V))`) is the only valid φ reference.**
Scoring against `phi_qatk_atom` is wrong by construction (~49 mV) and has cost this
project a ~50 mV kernel error more than once.

## Results (9-bias sweep, ±0.004 e/atom, 360 atoms / 1200 orbitals)

| quantity | vs QATK |
|---|---|
| interior `n(z)` | rms 0.035–0.063 me/atom |
| `φ(z)` vs `phi_exact` | 0.6–2.0 mV demeaned, interior |
| forward `I(V)` ratio | 0.98 / 0.98 / 1.00 / 0.82 at V = 0.225 / 0.45 / 0.675 / 0.9 |
| `T(E)` at frozen `H` | correlation 0.99967 (factor-2 spin only) |

Two things are deliberately **not** scored, because the reference does not exist rather
than because the answer is bad:

* QATK exported a bias Mulliken and a bias `H` only at `V = 0, ±0.225, ±0.45`. At
  `±0.675 / ±0.9` the reference silently falls back to the *equilibrium* density, so an
  "n residual" there would just be the bias-induced change.
* Reverse bias is a gapped, fully depleted junction: both currents sit at the numerical
  floor (ours 1e-16 A, QATK 1e-13…1e-18 A), so the ratio is noise.

## Reproducing a saved run

`results/*.npz` carries two fields that exist purely for bit-exact reproduction:

* **`phi_n`** — the iterate `H` and `n` were evaluated at. The loop reports `φ` *after*
  the last mixing step but `n`/`H` from *before* it, so rebuilding from `phi` disagrees by
  exactly the size of `dmax`. Rebuild from `phi_n`.
* **`phi_screen`** — the loop has **two** state variables, not one. Restarting from a
  converged `phi` with `phi_screen = 0` moves `φ` by ~0.1 V; that is correct behaviour of
  the κ² preconditioner, not a bug. Pass it back as `phi_screen_init` to restart exactly.

## Tests

* `tests/test_poisson.py` — analytic, no QATK data. Empty box → exact ramp; single
  Gaussian vs `q·erf(r/√2σ)/(4πε₀r)`; charge normalisation; κ² is a no-op at the fixed
  point; Kronecker solver vs an explicit `scipy.sparse` 7-point assembly.
* `tests/test_ch_gnr.py` — four layers, cheapest first: import hygiene (no legacy
  `negf/*`, no compiled project extension), saved baselines vs QATK, NEGF/transport
  rebuild at the saved `φ`, and the two fixed-point checks.
* `tests/test_equivalence.py` — *retired*. It proved this tree bit-exact against the
  pre-refactor `simulations/` tree (every component `0.0`, including two full SCF
  iterations) and stops working once that tree is archived. Kept for the record.
