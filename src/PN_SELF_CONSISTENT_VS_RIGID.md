# PN junction n(z): self-consistent screening, vacuum Poisson (not rigid, not a dielectric)

**Dataset:** `data/TB_pn_junction_2e19_ozakiM64` (+ 3-D `phi_qatk_grid_V` in
`data/TB_pn_junction_2e19`). **Verify:** `tests/diagnostics/probe_pn_self_consistent_vs_rigid.py`
(kwant numpy env).

## What was wrong

Earlier the QATK-minus-Berkeley `n(z)` gap was framed two ways, **both wrong**:

1. *"Rigid ionized-dopant background the open-device arc omits"* — implied `n(z)` is
   `4 + NdNa` with the electronic part inert.
2. *"Device Poisson = effective dielectric `eps_r ≈ 10.6` (or 16.9)"* — implied a
   permittivity screens the dopant.

## What is actually true

**QATK's `n(z)` is the fixed point of a self-consistent Poisson↔NEGF loop with VACUUM
(`eps_r = 1`) electrostatics and *explicit* electronic screening.**

- **Self-consistent, not rigid.** The *same* junction atom (idx 51, z≈70 Å) reads
  `n−4 = +0.000 me` in the intrinsic device (φ=0) and `−0.161 me` in the doped device
  (φ bent). Only φ differs ⇒ the electronic density responds to the potential. The arc's
  electronic space charge `n_arc−4` swings ±0.37 me and tracks the Poisson source
  `−∂²φ/∂z²` at corr **0.995**. (`−0.161` is neither neutral `0` nor the rigid dopant
  `−0.40 me`: it is dopant + ~0.24 me of self-consistent screening.)

- **Vacuum, not a dielectric.** Re-integrating `−ε₀∇²φ_qatk` (from the 3-D grid) at
  `eps_r = 1` recovers QATK's own Vbi (1.14 vs grid 1.11) ⇒ QATK's φ *is* the vacuum
  Poisson solution of its explicit charge (φ is 1-D: transverse variation ~1.6 µV).
  Feeding QATK's screened charge `(4+NdNa)−n_qatk` through 1-D Poisson gives Vbi = 1.085 V
  at `eps_r = 1` ≈ QATK 1.046. A **rigid** dopant needs `eps_r = 16.9` to fake the same
  Vbi — and `16.9 = 1 × (rigid dipole / screened dipole) = 1 × 16.3`. The `10.6`
  laplacian-fit was the same fiction with grid noise (and is self-inconsistent:
  `17.7/10.6 = 1.67 ≠ 1.046`).

## Consequences for the Berkeley code

- Use `eps_r = 1` (vacuum), **not** 11.7 / 16.9 / 10.6.
- The Poisson source convention `rho = NdNa − (n − (4+NdNa))`
  (`silicon_pn_equilibrium.py:1167-1169`) **double-counts the dopant** (it appears in
  `rho_fixed = NdNa` *and* in `n_neutral = 4+NdNa`), forcing the bulk to rigid `rho = NdNa`
  instead of screened `≈0`. Correct: `n_neutral = 4`, keep `rho_fixed = NdNa` ⇒
  `rho = (4+NdNa) − n` (dopant counted once; bulk → 0 when `n` is screened to `4+NdNa`).
- Project the **net** charge `(4+NdNa) − n` as a single array (not `rho_fixed` and `n`
  through separate sharp-step / Gaussian-smear paths) to avoid near-cancellation error in
  the screened bulk.

## The 3-D FEM undershoot was NOT real-space charge (corrected)

An earlier draft blamed the 3-D-FEM undershoot (Vbi 0.96 vs 1.046) on missing real-space
bonding charge. **Wrong.** In clean 1-D Poisson the per-atom Mulliken screened charge at
`eps_r = 1` already reproduces QATK's φ to **~38 mV (Vbi 1.085 vs 1.046, 4%)**, and matches
the ground-truth `−ε₀∇²φ_qatk` charge (1.142 vs grid 1.113). Real-space charge is not the
bottleneck. The 3-D-FEM undershoot came from two mundane setup issues:

1. **Charge non-neutrality.** The net charge `(4+NdNa)−n_qatk` sums to ~`−9.5e-5 e`, not 0.
   The device is globally neutral, so this residual monopole must be projected out
   (`net -= net.mean()`) before the Poisson solve.
2. **Asymmetric BC.** The FEM used Dirichlet-left + Neumann-right; with a residual monopole
   this shifts Vbi ~9% and produces a φ-difference that grows monotonically along z (the
   apparent "antisymmetric residual"). QATK's φ is flat at *both* contacts.

With neutralized charge + symmetric handling, 1-D Vbi is 1.00–1.08 (brackets QATK 1.046) at
`eps_r = 1`. The genuine last-mile residual is only ~40 mV (Mulliken vs real-space / contour).

## Why the from-scratch closed-loop Vbi is ILL-CONDITIONED (the real crux)

Feeding a *known* screened charge at eps_r=1 reproduces QATK's φ (Vbi within a few %, ~15 mV
in 3-D once the charge is neutralized). But closing the loop from Berkeley's *own* NEGF density
is **fundamentally ill-conditioned**, and this — not a bug — is why the residual has resisted
so many sessions:

- The physical net space charge is tiny and roughly uniform, `|net_qatk| ≈ 0.04-0.05 me/atom`
  (total 3.6 me). The open-device **arc** leaves the *full* uncompensated dopant at the flat
  contacts (`net_arc ≈ -0.4 me`, total 14.7 me), because the arc's electronic density is neutral
  there (mid-gap E_F cannot band-fill the dopant electron). So `net_arc` is **10× too large** at
  the contacts and Vbi(arc) = 8.4 V.
- The Poisson double-integral amplifies the near-contact error (max lever arm from the device
  centre). Measured sensitivity (`test_6`): a **0.007 me/atom** density error → **+17 % Vbi**;
  0.034 me → +73 %. To land Vbi within ~5 % the electronic density must be correct to
  **~0.002-0.005 me/atom at the contacts** — an order of magnitude below the ~0.05 me floor of
  the best independent reconstruction (`negf_si.equivalent_bulk_device_dm`, validated to 0.051 me).

**Conclusion.** QATK's own Mulliken charge closes the loop (Vbi 1.04-1.08 V) because it is
self-consistent to machine precision with the two-probe equivalent-bulk contact BC enforced
*exactly* at every SCF step. An independent Berkeley density (arc + boundary graft) tops out at
~0.05 me — right at the magnitude of the physical signal — so it **cannot** yield an accurate
closed-loop Vbi/φ. The achievable, honest deliverables are therefore:

  1. **n(z) to ~0.05 me** (`doping.device_nz_with_dopant_background` / `equivalent_bulk_device_dm`) — done.
  2. **Vbi/φ given QATK's converged density**, at eps_r=1 vacuum + neutralized net charge
     (Vbi 1.04, ~15 mV) — done (this file / `probe`).
  3. A machine-precision from-scratch Vbi would require replicating QATK's exact equivalent-bulk
     electrode-DM construction at every SCF step (i.e. reproducing QATK's contact density to
     <0.005 me), not an independent contour + graft.

Driver changes that are still correct and worth landing regardless (they fix real bugs):
`EPS_R = 1`; `n_neutral = 4` + `rho_fixed = NdNa` (dopant counted once); project the
**neutralized** net charge as one array; `--poisson-right-bc neumann` for a self-contained Vbi.
These make the code physically faithful (vacuum + screening) even though the Vbi accuracy is
capped by the conditioning above.

## Transport validation: transmission T(E) vs QATK (step 1 of the transport ladder)

Because the equilibrium `n(z)`/Vbi is the *worst* first milestone (ill-conditioned), the right
first transport validation is **transmission at fixed potential, decoupled from Poisson**.
`tests/diagnostics/probe_pn_transmission.py` computes the Caroli
`T(E) = (1/N_k) Σ_k Tr[Γ_L Gᴿ Γ_R Gᴬ]` from QATK's own converged `H_device_kstack` and QATK's
exported **real-axis** `Sigma_{L,R}_kstack` (dataset `TB_pn_junction_2e19_Vbias_p0p0000V`), and
compares to QATK's `transmission_T_total`. Result:

- **Transport gap exact** — `T_berk ~ 1e-14` where `T_qatk ~ 4e-16` (−0.6 to 0.7 eV).
- **Flux matches to ~3%** — band integral `2·berk = 9.15` vs `qatk = 8.90` (ratio 0.97); the
  factor **2 is spin** (`transmission_T_total` is spin-summed; the TB H is single-spin).
- **Per-k T at η→0 are integer channel counts** (ballistic leads) — the Caroli formula +
  Green's-function assembly + Σ embedding are correct.

The band-resolved point-wise match tops out at **corr ~0.81**: QATK's smooth fractional `T(E)`
is *not* the ballistic result broadened by a constant η (a finite η smooths the steps but
*reduces* the integrated flux), so reproducing it exactly needs QATK's internal broadening /
energy-grid / k convention. **Net: the NEGF transport core is validated** (gap + flux, which is
what sets the current `I = (2e/h)∫T[f_L−f_R]dE`); matching QATK's band fine-structure is a
convention detail, not a formula bug. This is the machinery to carry forward to the biased
(nonequilibrium) transport calculation.

**Closed-loop status (this session).** The from-scratch driver
(`silicon_pn_equilibrium.py --data-dir data/TB_pn_junction_2e19 --vbi-source lead_bulk_scf
--electrode-scf brentq --mode gaussian`) does **not** yet reproduce QATK: with the current code
(EPS_R=11.7, dopant double-count, per-atom Mulliken) it is far from converged after 5 iters
(`|rho|_bulk ≈ 0.12 e/atom`, max|n−n_qatk| ≈ 226 me, Vbi 1.16) and still uses `Vbi_qatk` to
calibrate the contact BC. Closing it requires, in order: (1) the `eps_r=1` + single-net-charge +
`n_neutral=4` fixes above; (2) the real-space DM charge (not per-atom Mulliken); (3) the
equivalent-bulk contact density; (4) many more SCF iters with a self-contained Vbi
(`--adaptive-bc` / `--poisson-right-bc neumann`). Items (1)–(3) touch the density-mode / bond-charge
machinery and are the remaining work.
