# CH-GNR finite-bias diagnostics

Standalone scripts that found/validated the finite-bias physics. Run from `src/`
(the current env is `tsp`, which has numpy 2.x — note `np.trapz` is gone there):

```bash
~/miniforge3/envs/tsp/bin/python simulations/ch_gnr/diagnostics/<script>.py
```

## Session 17 — the charge model, the reference, and the error budget

These overturned two standing conclusions. Read `calib_bias_kernel.py` and
`audit_realspace_reference.py` before touching the Poisson or the density matrix.

| script | what it establishes |
|---|---|
| `audit_realspace_reference.py` | **DM-FREE proof that the density matrix was never the blocker.** `ne_qatk - edd_qatk` IS QATK's isolated-atom superposition (no DM in it), and our atomic projection already disagrees with it by corr 0.768 / peak 3.81x — identical to the "full density" numbers that had been blamed on the DM. |
| `fit_qatk_atomic_profile.py` | Recovers QATK's per-species radial charge profile by regularised least squares: atomic superposition fits `sum_a f_Z(r)` to **corr 0.9970** (`int f_C = 4.006 e`, `int f_H = 1.102 e`), and the DIFFERENCE density fits `sum_a dq_a g_Z(r)` to **corr 0.95 from Mulliken alone**. So QATK's Poisson source is per-atom SPHERICAL — no bond charge in its electrostatics. |
| `calib_bias_kernel.py` | **The reference fix.** Verifies the SCC-DFTB identity `H(V) == H_neutral - dftb_perturb(H_neutral, phi_exact(V))` to 3e-15..2e-14 eV at V=0,±0.225,±0.45, then scores every kernel against `phi_exact` with QATK's own charge: monopole a_orb=3.0 **53.6 mV**, DFTB shell tau=3.2U + shell-avg **2.9 mV**. The old default was ~15x worse; it had been chosen by scoring against `phi_qatk`, which is offset ~49 mV BY CONSTRUCTION. |
| `scan_kernel_width.py` | Blind width scan: the slater/shell-average optimum sits **exactly at f=1.00 × w(3.2U)** — the DFTB2 prescription is derived, not tuned. Best analytic family is a Gaussian σ=1.10 Å / point readback (1.82 mV). |
| `scan_grid_refine.py`, `scan_width_vs_grid.py` | **Honest caveat:** refining the Poisson grid makes EVERY kernel monotonically worse, plateauing ~4.8 mV, with the optimal σ drifting 1.1→1.3 Å. The sub-2 mV agreement is partly tied to QATK's own 0.366 Å discretisation (defensible — `phi_exact` IS QATK's discretised result) but the per-atom spherical model has a ~5 mV continuum floor. |
| `decompose_density_error.py` | **The error budget.** At V=0, interior rms: `n(phi_exact) - n_qatk` = **0.0079 me** (the NEGF/arc/contour side is essentially exact) vs total 0.4520 me, so **100% of the residual is phi**, at an empirical gain **0.219 me/mV** ⇒ n<0.1 me needs phi within 0.46 mV. Also localises it: terminals 3.9/3.3 mV, junction PL4/5 3.4/2.4 mV, best interior PL7 **0.53 mV**. |
| `audit_baseline_provenance.py` | `H_neutral_qatk == H0_bare + 0.5 S (v_i+v_j)` EXACTLY (8.5e-14 eV) with v of rms **66 meV**; and v is a pure BULK property (tiling one PL reproduces the device to rms 0.85 meV) — so it ranks with Vbi/Ef, not as a device crutch. |
| `compare_TE_from_scratch.py` | T(E) of our OWN self-consistent from-scratch H vs QATK (rebuilds H from the saved phi). Stronger than the window integral, which can hide compensating errors. |
| `check_reverse_current_numerics.py` | Settles whether the reverse-bias gap at −0.675 V (~1000x low) is the energy integral or the barrier, by refining `ne_T`/`eta` at fixed potential. |

## Session 15 scripts

| script | what it establishes |
|---|---|
| `frozen_iv.py` | T(E)+I from QATK's **frozen** bias H. Current ratio 1.0003 @ +0.45 (eta_T=1e-5). Proves the transport engine + mu-convention + sign. |
| `compare_TE.py` | Point-by-point T(E) vs QATK. Pins the two QATK conventions: **T is spin-summed (2x ours)** and **energies are relative to the AVERAGE electrode Fermi level** (`E_abs = E_qatk + (Ef - V/2)`), verified by re-integrating QATK's own T to recover its current. |
| `h_form.py` | The potential enters the non-orthogonal Huckel H as `-0.5*S*(v_i+v_j)`, **not** on the diagonal (rel. residual 0.037 vs 0.605). |
| `extract_v.py` | Closed-form extraction of QATK's true per-atom potential `dv = diag(dH)/diag(S)`; reproduces the full dH to **1.8e-14**. Shows `v != -phi_exported` (corr 0.9995, scale 1.015, **11-14 mV rms**). |
| `h_form2.py` | End-to-end check of the corrected H build from QATK's own dphi, plus the shape of QATK's bias dphi(z) (a **sigmoid**, 15-20% of V away from linear). |
| `test_lead_fix.py` | **The big one.** Leads built from the equilibrium H leave both contacts at V=0: n(z) rms 18.54 me (+0.45) / 9.46 me (-0.45); building them from the ramped H gives 1.49 / 2.04 me (ideal ceiling 1.16 / 1.59). |
| `probe_damping.py`, `probe_mix.py`, `probe_semiimplicit.py` | SCF convergence probes (UNFINISHED — see below). |

## ~~Open problem: the SCF fixed-point iteration~~ — RESOLVED

**This section is historical.** The from-scratch loop converges: `lam_TF=2.0,
mixp=0.3, anderson=0, ldos_precond=False` reaches |dphi| ~2e-4 V in 39-55 iterations
at every bias from V=0 to ±0.9. The realisation below (that `kappa2*prev` IS the
semi-implicit linearisation point, so extra mixing on top breaks it) was correct and
is what fixed it. One later addition: at |V| >= 0.675 the loop must be **bias
continued** — warm-starting from (V=0 solution + V*ramp) diverges at +0.675
(|dphi| grew to 1.4e-1 V by iteration 100), so `ch_gnr_bias_absolute.run` now solves
in order of increasing |V| and chains each solve from the previous one.

Original text follows.

The operator is now right (1.5 me vs QATK at QATK's own phi) but the loop does not
converge. Confirmed diverging: `lam_TF=2.0, Anderson(depth 6, beta 0.3)` plateaus
~7e-2 V for ten iterations then blows up (3.1e-1 -> 1.3 V).

Key realisation, **not yet tested to completion**: `DeviationPoisson.step()`'s
`b += kappa2*self.prev` is not a damping hack — it is the standard semi-implicit
(Newton) linearisation `n(phi) ~ n_old + D(phi-phi_old)`, `kappa2 = e*D/eps0`, giving
`(-lap + kappa2) phi = rho(n_old)/eps0 + kappa2*phi_old`. So **`prev` is the
linearisation point and must equal the deviation of the phi at which the density was
evaluated** — which linear/Anderson mixing on top destroys. The consistent scheme is
to iterate `dphi_{k+1} = step(n(phi_k))` with **no extra mixing** (kappa2 supplies the
damping), scanning `lam_TF`. That is what `probe_semiimplicit.py` tests; it had not
finished when the session ended (logs: `../logs/probe_semiimplicit.log`,
`../logs/probe_mix.log` — both may contain results now).

CLI support is already wired: `--anderson 0 --mix 1.0 --lam-tf <L>`.

Probe results so far (V=+0.225, 16 iters, leads on ramp), |dphi| trajectories:

```
lam_TF=2.0 Anderson(6,0.3): 3.0e-2 4.0e-2 1.0e-1 6.8e-2 ... 6.6e-2 3.1e-1 4.5e-1 1.3e+0   -> DIVERGES
lam_TF=0.0 Anderson(8,0.3): 6.2e-1 2.0e+1 8.7e+0 5.7e-1 ... 1.2e-1 1.1e-1 1.3e-1 1.4e-1   -> stalls ~1.2e-1
```

So the stateful kappa2 makes the map non-stationary and Anderson eventually blows up;
stateless never diverges (down 150x from a 20 V vacuum-gain spike) but stalls two
orders above the 2e-4 tolerance. **Removing the state is necessary but not
sufficient** — the stall is the un-preconditioned vacuum gain. Best untested idea:
a *stateless* Kerker precondition on the residual, `dphi = (-lap+kappa2)^-1 (-lap) r`,
which is diagonal in the same Kronecker eigenbasis `DeviationPoisson` already
builds (multiply by `lam/(lam+kappa2)` in the transformed space) — damping without
the history term that breaks Anderson.

If no `lam_TF` converges, measure the true compressibility `D = dn/dphi` directly
(two density evaluations at a uniformly shifted phi) and set `kappa2 = e*D/eps0` from
it instead of guessing the screening length.
