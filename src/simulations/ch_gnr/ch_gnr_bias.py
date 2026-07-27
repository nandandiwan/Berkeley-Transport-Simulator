"""Finite-bias self-consistent NEGF + 3D-vacuum Poisson for the REAL C-H armchair
GNR PN junction (non-orthogonal Hoffmann Extended Huckel, C=4 + H=1 orb, S != I),
and the coherent Landauer I(V).  This is rung 3 of the CH-GNR transport ladder --
the finite-bias analogue of simulations/gnr_equilibrium/gnr_bias.py, but for the
non-orthogonal device and using the RGF transmission engine (ch_gnr_transmission).

Physics (coherent / mean-field, common energy frame = equilibrium Ef):
  - Applied bias V:  **mu_L = Ef, mu_R = Ef - V** -- one signed formula, correct for
    BOTH signs (V>0: window below Ef, inject L; V<0: window above Ef, inject R).
    QATK's electrode_voltages=[0,V] raises the RIGHT electrode's electrostatic
    potential, lowering its electron electrochemical potential.  Berkeley V maps to
    QATK V with the SAME sign.  (The old symmetric Ef +- V/2 was disproven by the
    frozen-H mu-convention scan.)
  - Potential enters the H in the SCC-DFTB / Extended-Huckel form the non-orthogonal
    Huckel H actually uses:  **H = H0 - 0.5 S (v_i + v_j)** (`dftb_perturb`), NOT on
    the diagonal -- diagonal-only is 60% wrong in dH here (max|S-I|=0.49) and is
    invisible only at equilibrium, where the QATK-frame fixed point has dphi=0.
  - The LEADS sit at their applied potentials (left 0, right V): ArcDensity is built
    from the ramped H so Sigma/g/tau/closures carry the shifted contact reference.
    Building them from the equilibrium H leaves both contacts at V=0 and costs
    ~18 me in n(z) -- see solve_bias.
  - Non-equilibrium density = equilibrium part at the LOWER mu (Ozaki arc, contour
    at mu_lo, Berkeley Sancho-Rubio Sigma) + the bias-window injection of the
    HIGHER-mu lead:
        rho_win = (1/2pi) \\int_{mu_lo}^{mu_hi} G^r Gamma_in G^a (f_hi - f_lo) dE
        n_win[orb] = diag(rho_win @ S)          (Mulliken, non-orthogonal), x2 spin
  - Poisson: phi = phi_qatk + Poisson[smear(n - n_qatk)] + ramp, ramp = linear 0..+V
    (right raised).  QATK's true bias dphi(z) is a SIGMOID (flat in both electrodes,
    dropping across the junction, 15-20% of V away from linear); the homogeneous-BC
    Poisson term supplies that bending self-consistently.
  - Current (Landauer, RGF transmission):  I = G0 \\int T(E)[f_L - f_R] dE, reported
    multiplied by QATK_CURRENT_SIGN so it overlays QATK's I(V) directly.

All heavy energy loops run 16-wide: the arc poles and the bias window over threads
(numpy.linalg.solve drops the GIL), the transmission over a 16-process pool.

QATK references: data/TB_ch_gnr_pn_<dop>/qatk_iv.npz (I(V), qatk_ch_gnr_iv.py) and
T_qatk_Vbias_<tag>.npz (T(E), qatk_ch_gnr_transmission.py).  When comparing T(E):
QATK's T is SPIN-SUMMED (= 2x ours) and its energies are relative to the AVERAGE
electrode Fermi level, so E_abs = E_qatk + (Ef - V/2).

Run:  PYTHONPATH=src ~/.conda/envs/negf_env/bin/python \\
        simulations/ch_gnr/ch_gnr_bias.py [--dop 0.004] [--vmax 0.9 --nv 9]
        [--iters 60 --mix 0.4 --workers 16]
"""
from __future__ import annotations
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
for _p in (_SRC, _SRC / "negf", _SRC / "negf" / "self_energy", _SRC / "poisson", _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from negf_functions import KT
from ch_gnr_equilibrium import (load_device, ArcDensity, DeviationPoisson,
                                dftb_charge_widths, gauss_charge_widths,
                                dftb_perturb, dopant_ion_per_atom)
from ch_gnr_transmission import (transmission_curve, landauer_current, _fermi,
                                 G0_SIEMENS)

PLOTS = _HERE / "plots"

# QATK reports the current with the opposite sign to our physical convention
# I = G0 \int T (f_L - f_R) dE:  at V=+0.45 (mu_L > mu_R, electrons flow L->R) we
# get +2.232e-7 A where QATK reports -2.241e-7 A.  Bias-independent, and pinned to
# 0.4% by the frozen-H check, so multiply by this to overlay on QATK's I(V).
QATK_CURRENT_SIGN = -1.0


def _window_grid(mu_L, mu_R, ne, pad_kT=10.0):
    """Energy grid SPANNING the bias window [mu_lo, mu_hi] plus Fermi tails.

    The old grid was centred on Ef with half-width |V|/2, which under the
    (validated) asymmetric convention mu_L=Ef, mu_R=Ef-V misses the far edge of
    the window entirely."""
    lo, hi = min(mu_L, mu_R), max(mu_L, mu_R)
    pad = pad_kT * KT
    return np.linspace(lo - pad, hi + pad, ne)


# --------------------------------------------------------- non-orthogonal density
def neq_window_orbital(dens, H, mu_lo, mu_hi, in_lead, *, n_pts, eta, workers):
    """Per-orbital Mulliken increment (1 spin) from the bias-window injection of the
    higher-mu lead:  n_win[orb] = diag( (1/2pi)\\int G^r Gamma_in G^a (f_hi-f_lo)dE @ S ).
    Only the b columns of G touching the injecting lead are needed, so we solve
    (zS - H - Sigma) X = e_cols instead of a full inverse.  Threaded over energy."""
    S, b, N = dens.S, dens.b, dens.N
    E = np.linspace(mu_lo - 6 * KT, mu_hi + 6 * KT, n_pts)
    rhs = np.zeros((N, b), dtype=np.complex128)
    if in_lead == "L":
        rhs[:b, :] = np.eye(b)
    else:
        rhs[-b:, :] = np.eye(b)

    def one(Ei):
        z = Ei + 1j * eta
        SL = dens.leadL.self_energy(z, side="right")
        SR = dens.leadR.self_energy(z, side="right")
        A = z * S - H
        A[:b, :b] -= SL
        A[-b:, -b:] -= SR
        Gc = np.linalg.solve(A, rhs)                 # G[:, cols] : N x b
        Gam = (1j * (SL - SL.conj().T) if in_lead == "L"
               else 1j * (SR - SR.conj().T))
        rho = Gc @ Gam @ Gc.conj().T                 # G^r Gamma_in G^a  (N x N)
        w = _fermi(Ei, mu_hi, KT) - _fermi(Ei, mu_lo, KT)
        return np.real(np.einsum("ij,ji->i", rho, S)) * w   # diag(rho @ S)

    nw = min(workers, n_pts)
    with ThreadPoolExecutor(nw) as ex:
        vals = list(ex.map(one, E))
    dE = E[1] - E[0]
    return np.sum(vals, axis=0) * dE / (2 * np.pi)


def density_under_bias(dens, phi_at, phi_qatk_at, mu_lo, mu_hi, in_lead,
                       *, n_window, eta, workers, return_parts=False):
    """Per-atom Mulliken n(z) at applied bias and the device H used to make it.
    n = n_eq(mu_lo)[spin-summed, with spill] + n_window[x2 spin, interior].
    With return_parts=True returns (n_eq_atom, n_win_atom, H) so the equilibrium-at-
    mu_lo part and the bias-window injection can be inspected separately (n_neq debug)."""
    N, opa, off = dens.N, dens.opa, dens.off
    # QATK-frame potential perturbation, applied in the SCC-DFTB / Extended-Huckel
    # form the H actually uses:  H = H0 - 0.5 S (v_i + v_j).  Putting it on the
    # DIAGONAL only is 60% wrong here (max|S-I|=0.49).  That error is invisible at
    # equilibrium -- the QATK-frame fixed point has dphi=0, so every form collapses
    # to H_device -- but dominant under bias, where dphi is the ~V ramp itself.
    # Measured residual of dH vs QATK's own H(V): 0.037 (this form) vs 0.605 (diag).
    H = dftb_perturb(dens.H0, phi_at - phi_qatk_at, dens.S, opa)
    n_eq_atom = dens._n_from_P(*dens._accumulate(H, workers))   # spin-summed
    if mu_hi - mu_lo > 1e-9:
        n_win_orb = neq_window_orbital(dens, H, mu_lo, mu_hi, in_lead,
                                       n_pts=n_window, eta=eta, workers=workers)
        n_win_atom = 2.0 * np.array(
            [n_win_orb[off[a]:off[a + 1]].sum() for a in range(len(opa))])
    else:
        n_win_atom = np.zeros(len(opa))
    if return_parts:
        return n_eq_atom, n_win_atom, H
    return n_eq_atom + n_win_atom, H


# ------------------------------------------------------------------ per-bias SCF
class _Anderson:
    """Anderson (Pulay) mixing on the potential fixed point F(phi) = phi.

    Plain linear mixing limit-cycles here: at +0.45 V the bias window carries
    ~10 e, so the density response to phi is very stiff and the vacuum-Poisson
    gain amplifies it (observed: |dphi| growing to 0.79 V, n_tot to 1204.7).
    Anderson extrapolates over the last `depth` residuals and converges where
    linear mixing does not."""

    def __init__(self, depth=6, beta=0.3):
        self.depth, self.beta = depth, beta
        self.X, self.R = [], []

    def step(self, x, fx):
        r = fx - x
        self.X.append(np.asarray(x, float).copy())
        self.R.append(np.asarray(r, float).copy())
        if len(self.X) > self.depth:
            self.X.pop(0); self.R.pop(0)
        m = len(self.X)
        if m == 1:
            return x + self.beta * r
        Rm = np.stack(self.R, axis=1)                 # (n, m)
        A = Rm.T @ Rm
        A = A + 1e-12 * (np.trace(A) / m + 1e-30) * np.eye(m)   # regularise
        try:                                          # min||R a||, sum(a)=1
            y = np.linalg.solve(A, np.ones(m))
        except np.linalg.LinAlgError:
            return x + self.beta * r
        s = y.sum()
        if not np.isfinite(s) or abs(s) < 1e-30:
            return x + self.beta * r
        a = y / s
        return np.stack(self.X, axis=1) @ a + self.beta * (Rm @ a)


def _contact_flat_ramp(z, V, flat_pl, period):
    """Bias ramp that is flat (0) over the first `flat_pl` principal layers and flat
    (V) over the last `flat_pl`, rising linearly in between.  flat_pl=0 reproduces
    the plain linear ramp."""
    z = np.asarray(z, float)
    if flat_pl <= 0:
        return V * (z - z.min()) / (z.max() - z.min())
    per = np.floor((z - z.min()) / period + 1e-6).astype(int)
    uper = np.unique(per)
    if len(uper) <= 2 * flat_pl:               # too few layers to clamp meaningfully
        return V * (z - z.min()) / (z.max() - z.min())
    lo = z[per == uper[flat_pl - 1]].max()     # inner edge of the left contact block
    hi = z[per == uper[-flat_pl]].min()        # inner edge of the right contact block
    return V * np.clip((z - lo) / (hi - lo), 0.0, 1.0)


def local_dos_per_atom(dens, H, E, *, eta=1e-4, workers=16):
    """Mulliken-projected local DOS per atom at ONE energy, states/eV/atom
    (spin-summed):   D_a(E) = -(2/pi) Im sum_{i in a} [G^r(E) S]_ii ."""
    S, b, N = dens.S, dens.b, dens.N
    zc = E + 1j * eta
    SL = dens.leadL.self_energy(zc, side="right")
    SR = dens.leadR.self_energy(zc, side="right")
    A = zc * S - H
    A[:b, :b] -= SL
    A[-b:, -b:] -= SR
    G = np.linalg.solve(A, np.eye(N, dtype=np.complex128))
    gs = np.imag(np.einsum("ij,ji->i", G, S))
    off, opa = dens.off, dens.opa
    return np.array([-2.0 / np.pi * gs[off[a]:off[a + 1]].sum()
                     for a in range(len(opa))])


def response_per_atom(dens, H, mu_lo, mu_hi, *, eta=1e-4, n_pts=24, workers=16):
    """Per-atom response D_a = dn_a/dphi_a for the LDOS preconditioner.

    The response is NOT the DOS at a single energy -- it is the THERMALLY AVERAGED
    DOS, and at finite bias it spans the whole bias window:

        dn/dphi = \\int LDOS(E) * [ -df_L/dE - df_R/dE ] / 2 dE

    -df/dE has width ~4kT ~ 100 meV, and the window itself is 225 meV at V=0.225,
    over which the LDOS varies by orders of magnitude (band edge / gap).  Sampling
    one energy with a 1 meV eta -- as the first version did -- therefore mis-scales
    the Newton step badly, which is why plain LDOS-Newton converged WORSE than a
    tuned scalar lam_TF (16 vs 12 iterations to 1e-3).

    Integrated over [mu_lo - 6kT, mu_hi + 6kT]; threaded over energy.  Cost is one
    density evaluation, paid ONCE per bias.
    """
    E = np.linspace(mu_lo - 6 * KT, mu_hi + 6 * KT, n_pts)
    w = 0.5 * (_dfermi(E, mu_lo, KT) + _dfermi(E, mu_hi, KT))

    def one(i):
        return local_dos_per_atom(dens, H, E[i], eta=eta) * w[i]

    nw = max(1, min(workers, n_pts))
    with ThreadPoolExecutor(nw) as ex:
        vals = list(ex.map(one, range(n_pts)))
    dE = E[1] - E[0]
    return np.sum(vals, axis=0) * dE


def _dfermi(E, mu, kT):
    """-df/dE = 1/(4kT) sech^2((E-mu)/2kT), the thermal response weight."""
    x = np.clip((E - mu) / (2.0 * kT), -300, 300)
    return 1.0 / (4.0 * kT * np.cosh(x) ** 2)


class _LDOSPrecond:
    """Parameter-free inhomogeneous preconditioner from the local density of states
    (Herbst & Levitt, J. Phys. Condens. Matter 33, 085503 (2021); cf. the elliptic
    preconditioner of Lin & Yang, SIAM J. Sci. Comput. 35, S277 (2013)).

    Kerker assumes a HOMOGENEOUS electron gas -- one global screening length.  Our
    device is metallic at the degenerate contacts and gapped through the depletion
    region (mu sits in the 1.1 eV gap there), so no single lam_TF can serve both: too
    much damping and the gap region crawls, too little and the contacts slosh.  That
    mismatch IS the ~0.96/iter tail.

    The fix is to use the actual, position-resolved response.  Linearising the SCF
    map phi -> phi_ref + K[n(phi) - n_ref] about the current iterate gives Jacobian
    J = K.D with D_a = dn_a/dphi_a (= the LDOS at mu, since raising phi lowers the
    onsite level and fills it).  The Newton/preconditioned step then solves

        (I - K.D) x = r

    which we apply matrix-free: one application costs ONE Poisson solve, and the
    problem is only n_atom-dimensional, so a handful of GMRES iterations is free next
    to a single NEGF density evaluation.  D varies over orders of magnitude across
    the junction, which is exactly the information Kerker throws away.
    """

    def __init__(self, pois, D_atom, *, tol=1e-8, maxiter=60):
        self.pois = pois
        # clip tiny/negative LDOS (numerical noise in the gap) -- the response there
        # is genuinely ~0, which the preconditioner should represent as "no damping"
        self.D = np.clip(np.asarray(D_atom, float), 0.0, None)
        self.tol, self.maxiter = tol, maxiter
        self.n = len(self.D)

    def _K(self, dn):
        """Per-atom electron-count change -> per-atom potential (one Poisson solve).
        Uses a stateless solve: `prev` is zeroed so no Debye history leaks in."""
        saved = self.pois.prev
        self.pois.prev = np.zeros_like(saved)
        try:
            phi_at, _ = self.pois.step(dn)
        finally:
            self.pois.prev = saved
        return phi_at

    def __call__(self, r):
        from scipy.sparse.linalg import LinearOperator, gmres
        r = np.asarray(r, float)

        def mv(v):
            return v - self._K(self.D * v)

        A = LinearOperator((self.n, self.n), matvec=mv, dtype=float)
        try:
            x, info = gmres(A, r, rtol=self.tol, maxiter=self.maxiter)
        except TypeError:                       # older scipy: tol= instead of rtol=
            x, info = gmres(A, r, tol=self.tol, maxiter=self.maxiter)
        if info != 0 or not np.all(np.isfinite(x)):
            return r                            # fall back to the raw residual
        return x


class _Kerker:
    """Kerker preconditioner for the SCF residual (Kerker, Phys. Rev. B 23, 3082
    (1981)) -- the standard cure for charge sloshing in self-consistent electronic
    structure, and the recommended partner for Anderson mixing in NEGF-Poisson
    solvers.

    In reciprocal space the preconditioner is

        P(q) = q^2 / (q^2 + q0^2),      q0 = 1 / lam_TF   (Thomas-Fermi wavevector)

    It passes short-wavelength structure through unchanged (P -> 1) and suppresses
    the long-wavelength q -> 0 modes that slosh (P -> 0), which is exactly the
    instability seen here: charge swinging +-0.2-0.4 e between the two ends of the
    device while the local structure is fine.

    Crucially this is STATELESS -- a fixed linear filter applied to the residual --
    unlike the `kappa2 * self.prev` term inside DeviationPoisson, which is a Newton
    linearisation about the previous iterate and therefore makes the SCF map
    non-stationary.  Because this filter is stationary, Anderson mixing stays valid
    on top of it (the combination the NEGF-Poisson literature recommends).

    The sloshing mode in this device is long-wavelength along the transport
    direction, so the filter is applied to the z-PROFILE of the residual only; the
    residual's local and transverse structure is passed through untouched:

        r  ->  (r - Pz r) + filter(Pz r)

    where Pz averages the residual into z bins.  Dirichlet ends are physical: the
    contacts are pinned by the bias boundary conditions, so the residual vanishes
    there.
    """

    def __init__(self, z_atom, lam_TF, n_bins=None):
        z = np.asarray(z_atom, float)
        self.zmin, self.zmax = float(z.min()), float(z.max())
        span = self.zmax - self.zmin
        nb = int(n_bins) if n_bins else max(16, min(96, len(np.unique(np.round(z, 3)))))
        self.nb = nb
        edges = np.linspace(self.zmin, self.zmax, nb + 1)
        idx = np.clip(np.digitize(z, edges) - 1, 0, nb - 1)
        self.idx = idx
        self.counts = np.bincount(idx, minlength=nb).astype(float)
        self.counts[self.counts == 0] = 1.0
        h = span / nb
        # -d^2/dz^2 with Dirichlet ends, on the bin centres
        main = 2.0 * np.ones(nb) / h ** 2
        off = -1.0 * np.ones(nb - 1) / h ** 2
        L = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
        lam, Q = np.linalg.eigh(L)
        lam = np.clip(lam, 0.0, None)
        q0sq = 0.0 if lam_TF <= 0 else 1.0 / float(lam_TF) ** 2
        self.gain = lam / (lam + q0sq) if q0sq > 0 else np.ones_like(lam)
        self.Q = Q

    def __call__(self, r_atom):
        r = np.asarray(r_atom, float)
        prof = np.bincount(self.idx, weights=r, minlength=self.nb) / self.counts
        filt = self.Q @ (self.gain * (self.Q.T @ prof))
        # replace only the z-profile component; keep everything else untouched
        return r - prof[self.idx] + filt[self.idx]


def solve_bias(dev, V, *, sigma="sancho_rubio", max_iter=60, mixp=1.0, tol=2e-4,
               a_orb=3.0, lam_TF=0.0, eta=1e-5, n_window=256, workers=16,
               verbose=True, return_context=False, phi_init=None,
               orbital_hartree=False, anderson=6, kerker=0.0, grid_anderson=0,
               ldos_precond=True, ldos_eta=1e-4, contact_flat_pl=1):
    """Self-consistent NEGF-Poisson at applied bias V; returns the converged
    per-atom density, potential, and device Hamiltonian for the current step.

    mu/ramp convention (session-14 frozen-H validation, [[ch-gnr-bias-density-mu-convention]]):
    QATK electrode_voltages=[0,V] raises the RIGHT electrode's electrostatic
    potential, lowering its electron electrochemical potential.  The single signed
    formula  mu_L=Ef, mu_R=Ef-V  is correct for BOTH bias signs (V>0: window below
    Ef, inject L; V<0: window above Ef, inject R).  Berkeley V then maps to QATK V
    directly (same sign).  eta=1e-5/n_window=256 sit in the eta-converged regime."""
    # ---- MEASURED BEST RECIPE (V=+0.225, diagnostics/probe_ldos_precond.py) ---
    #   ldos_precond=True, lam_TF=0.0, anderson=6  ->  5 iters to 1e-3, 8 to 2e-4,
    #   10 to 1e-5, fully converged (1e-9) by 16.  Superlinear (0.5 -> 0.2 /iter).
    # Same bias, same step metric, for comparison:
    #   semi-impl lam_TF=1.0, no mixing : 12 to 1e-3, >20 to 2e-4  (0.845->0.96/iter)
    #   grid map + Anderson(6)          :  9 to 1e-3,  16 to 2e-4
    #   LDOS Newton alone (no Anderson) :  7 to 1e-3,  10 to 2e-4
    #   LDOS + semi-impl lam_TF=1.0     : 11 to 1e-3, >20 to 2e-4  <- DOUBLE-DAMPED.
    #     The preconditioner IS the damping; do NOT also switch on kappa2.
    # --------------------------------------------------------------------------
    Ef, b = dev["Ef"], dev["block"]
    z = dev["coords"][:, 2]
    n_ref = dev["n_ref"]
    phi_qatk_at = dev["phi_qatk_at"]
    mu_L, mu_R = Ef, Ef - V                             # signed; correct both signs
    mu_lo, mu_hi = min(mu_L, mu_R), max(mu_L, mu_R)
    in_lead = "L" if mu_L >= mu_R else "R"             # higher-mu lead injects

    # Bias ramp, held FLAT over the outermost `contact_flat_pl` principal layers.
    # The NEGF partitioning assumes those layers ARE bulk electrode at the applied
    # voltage, so their potential is known data (0 / V), not something to solve for.
    # A plain linear ramp instead tilts them by ~9.9 mV where QATK's true dphi is flat
    # to <1 mV, which makes Sigma inconsistent with the block it was built from.
    # Measured at V=+0.225 against QATK's own converged phi (probe_flat_contact_ramp):
    #   flat PLs :  0        1        2
    #   all  rms : 0.706    0.624    0.673   me   <- minimum at 1
    #   interior : 0.539    0.506    0.481   me   <- keeps improving
    #   terminal : 1.600    1.638    2.184   me   <- keeps degrading
    # So ONE layer is the optimum: clamping more buys interior accuracy by pushing
    # error into the contacts (and erases depletion physics -- same failure mode as
    # the from-scratch loop's buffer clamp).  NOTE this does NOT remove the terminal
    # spike itself; that is the electrode/surface-GF floor, a different problem.
    ramp = _contact_flat_ramp(z, V, contact_flat_pl,
                              float(dev["meta"]["armchair_period_angstrom"]))

    # Leads must sit at their APPLIED potentials (left 0, right V).  ArcDensity
    # builds leadL/leadR, Sigma, surface g, tau and the z->inf closures from
    # dev["H"] -- the EQUILIBRIUM H -- so passing plain `dev` under bias leaves both
    # contacts at V=0 while the device interior carries the ramp, i.e. an unphysical
    # potential step of size V right at the right contact.  (The frozen-H open-loop
    # check never hit this: it passed H_qatk_bias, so its leads WERE shifted -- which
    # is why open loop was 0.06 me and the closed loop 9.3 me.)  The lead potentials
    # are pinned by the boundary conditions and do not move during the SCF, so build
    # them ONCE from the ramped H; keep H0 = equilibrium H as the perturbation
    # baseline so density_under_bias does not double-count the ramp.
    dev_leads = dict(dev)
    dev_leads["H"] = dftb_perturb(dev["H"], ramp, dev["S"], dev["opa"])
    dens = ArcDensity(dev_leads, sigma=sigma, mu=mu_lo)   # equilibrium part at mu_lo
    dens.H0 = dev["H"]                                   # perturbation baseline
    # orbital_hartree replaces the broad per-atom monopole smear (a_orb=3 A) by each
    # atom's own DFTB2-gamma charge shell (w = 1/(3.2 U) ~ 0.42 A) with a
    # shell-averaged onsite potential.  That is the more accurate operator -- it is
    # calibrated to 4.3 mV vs phi_exact on this same 0.37 A grid and is validated
    # end-to-end in the ABSOLUTE loop (run_absolute / step_abs) -- and it is what
    # could close the ~11 mV gap between our phi and QATK's per-atom v.
    # OFF by default because it makes THIS (QATK-frame) loop diverge: |dphi| ran to
    # 1.4-2.3 V at V=+0.15 where the monopole smear starts at 4e-2 V.  The narrow
    # shell carries a large self-term (~U), so dphi/dn is far stiffer and the
    # fixed-point iteration leaves its basin; the absolute loop tolerates it because
    # NEGF screening balances that self-term there.  Turning it on needs a stiffness-
    # aware update (e.g. subtract the self/U term, or a Jacobian-preconditioned step),
    # NOT just a smaller mixing parameter.
    # KERNEL.  "gaussU" = Gaussian charge of sigma = sqrt(2/pi)/U with a POINT
    # readback -- the width follows from the Hubbard U in huckel_params.json (the
    # point-readback analogue of DFTB2's shell-averaged tau=3.2U), so it needs NOTHING
    # from QATK's grids.  Measured vs phi_exact / v_neutral:
    #   monopole a_orb=3.0 / point      53.6 mV  /   --
    #   shell3.2U          / shell-avg   2.91 mV /  27.0 meV
    #   gaussU             / point       1.35 mV /  12.3 meV   <== default
    widths = dftb_charge_widths(dev) if orbital_hartree else None
    pois = DeviationPoisson(dev["phi_grid"], dev["dsp"], dev["coords"],
                            a_orb=a_orb, lam_TF=lam_TF, widths=widths)

    # start WITH the ramp already applied (starting at phi_qatk means the first
    # density sees no bias at all, then phi jumps by the full ramp)
    phi_at = (phi_qatk_at + ramp) if phi_init is None else np.asarray(phi_init).copy()
    mixer = _Anderson(depth=anderson, beta=mixp) if anderson else None
    # LDOS preconditioner: build D_a = dn_a/dphi_a once from the local DOS at the
    # middle of the bias window, using the ramped H (so the contacts are at their
    # applied potentials).  Pair with a STATELESS Poisson (lam_TF=0): the
    # preconditioner IS the damping, and the kappa2 history would double-count it.
    lprec = None
    if ldos_precond:
        H_ramp = dftb_perturb(dev["H"], ramp, dev["S"], dev["opa"]).astype(
            np.complex128)
        D_at = response_per_atom(dens, H_ramp, mu_lo, mu_hi,
                                 eta=ldos_eta, workers=workers)
        lprec = _LDOSPrecond(pois, D_at)
        if verbose:
            print(f"    LDOS preconditioner: D_a = {D_at.min():.3e} .. "
                  f"{D_at.max():.3e} states/eV/atom  (ratio "
                  f"{D_at.max()/max(D_at[D_at>0].min(), 1e-30):.1e} -- this spread is "
                  f"exactly what a single lam_TF cannot represent)", flush=True)
    # kerker > 0: stateless q^2/(q^2+q0^2) filter on the residual, q0 = 1/kerker.
    # Pair it with a STATELESS Poisson (lam_TF=0) -- using both this and the
    # kappa2*prev linearisation would damp twice and re-break stationarity.
    kfilt = _Kerker(z, kerker) if kerker and kerker > 0 else None
    n_atom = n_ref.copy()
    H_cur = None

    if grid_anderson:
        # ---- stationary-map formulation: iterate on the GRID deviation ----------
        # DeviationPoisson.step() adds kappa2*self.prev to the source, i.e. `prev` is
        # the Newton LINEARISATION POINT of the semi-implicit scheme.  Left to update
        # itself it becomes hidden state, the SCF map is non-stationary, and Anderson
        # (which assumes a fixed F) breaks -- which is why the per-atom path can only
        # be run with mixing OFF, and is stuck at ~0.96/iter in the tail.
        # Setting `prev` explicitly from the iteration state makes
        #     dphi_grid_{k+1} = Solve( rho(n(phi(dphi_grid_k)))/eps0 + kappa2 dphi_grid_k )
        # a genuine function of dphi_grid alone, so Anderson is valid on top.  The
        # fixed point is unchanged (kappa2*dphi cancels), so this cannot bias the
        # answer -- only the path.
        dphi_grid = np.zeros(dev["phi_grid"].shape)
        gmix = _Anderson(depth=grid_anderson, beta=mixp)
        for it in range(max_iter):
            phi_at = phi_qatk_at + pois.onsite(dphi_grid) + ramp
            n_atom, H_cur = density_under_bias(
                dens, phi_at, phi_qatk_at, mu_lo, mu_hi, in_lead,
                n_window=n_window, eta=eta, workers=workers)
            pois.prev = dphi_grid                      # explicit linearisation point
            _, g_new = pois.step(n_atom - n_ref)
            # measure the residual on the ATOMS so it is comparable to the other path
            dmax = float(np.abs(pois.onsite(g_new) - pois.onsite(dphi_grid)).max())
            dphi_grid = gmix.step(dphi_grid.ravel(), g_new.ravel()).reshape(g_new.shape)
            if verbose:
                print(f"    V={V:+.3f} it{it:3d} |dphi|={dmax:.2e} V  "
                      f"n_tot={n_atom.sum():.3f}  [grid+Anderson]", flush=True)
            if dmax < tol:
                break
        phi_at = phi_qatk_at + pois.onsite(dphi_grid) + ramp
        out = dict(V=V, phi=phi_at, n=n_atom, H=H_cur, S=dens.S, b=b, Ef=Ef,
                   mu_L=mu_L, mu_R=mu_R)
        if return_context:
            n_eq, n_win, _ = density_under_bias(
                dens, phi_at, phi_qatk_at, mu_lo, mu_hi, in_lead,
                n_window=n_window, eta=eta, workers=workers, return_parts=True)
            out.update(n_eq=n_eq, n_win=n_win, mu_lo=mu_lo, mu_hi=mu_hi,
                       in_lead=in_lead, dens=dens)
        return out

    for it in range(max_iter):
        n_atom, H_cur = density_under_bias(
            dens, phi_at, phi_qatk_at, mu_lo, mu_hi, in_lead,
            n_window=n_window, eta=eta, workers=workers)
        dphi_at, _ = pois.step(n_atom - n_ref)
        phi_new = phi_qatk_at + dphi_at + ramp
        raw = float(np.abs(phi_new - phi_at).max())     # UNpreconditioned residual
        if lprec is not None:
            # Newton/preconditioned step: solve (I - K.D) x = r for the update
            phi_new = phi_at + lprec(phi_new - phi_at)
        if kfilt is not None:
            # precondition the residual, then mix on the preconditioned map
            phi_new = phi_at + kfilt(phi_new - phi_at)
        phi_prev = phi_at
        phi_at = (mixer.step(phi_at, phi_new) if mixer
                  else (1 - mixp) * phi_at + mixp * phi_new)
        # Converge on the ACTUAL step taken, not the raw residual.  The raw residual
        # is not comparable across schemes: with the semi-implicit Poisson (lam_TF>0)
        # it is already kappa2-damped, whereas with lam_TF=0 (as the LDOS
        # preconditioner wants) it is the undamped vacuum-Poisson value -- ~57x
        # larger at iteration 0 for the SAME problem.  Comparing those two numbers
        # made a scheme with a much BETTER contraction rate (0.65/iter constant, vs
        # 0.845 degrading to 0.96) look 4 iterations worse.
        dmax = float(np.abs(phi_at - phi_prev).max())
        if verbose:
            print(f"    V={V:+.3f} it{it:3d} |dphi|={dmax:.2e} V  "
                  f"(raw {raw:.2e})  n_tot={n_atom.sum():.3f}", flush=True)
        if dmax < tol:
            break
    out = dict(V=V, phi=phi_at, n=n_atom, H=H_cur, S=dens.S, b=b, Ef=Ef,
               mu_L=mu_L, mu_R=mu_R, dmax=dmax, converged=bool(dmax < tol),
               iters=it + 1)
    if not out["converged"] and verbose:
        print(f"    [!] V={V:+.3f} did NOT converge: |dphi|={dmax:.2e} > tol={tol:.1e}"
              f" after {it + 1} iters", flush=True)
    if return_context:
        n_eq, n_win, _ = density_under_bias(
            dens, phi_at, phi_qatk_at, mu_lo, mu_hi, in_lead,
            n_window=n_window, eta=eta, workers=workers, return_parts=True)
        out.update(n_eq=n_eq, n_win=n_win, mu_lo=mu_lo, mu_hi=mu_hi,
                   in_lead=in_lead, dens=dens)
    return out


_bias_ref_cache = {}


def solve_bias_absolute(data_dir, data_dir_neutral, V, *, sigma="sancho_rubio",
                        max_iter=120, mixp=0.3, tol=2e-4, a_orb=3.0, lam_TF=2.0,
                        eta=1e-5, n_window=256, workers=32, lead_clamp=1,
                        buffer_layers=2, Vbi=None, Ef=None, anderson=0,
                        ldos_precond=False, ldos_eta=1e-4, orbital_hartree=True,
                        verbose=True, phi_init=None, step_cap=0.15,
                        clamp_mode="mean", kernel="gaussU",
                        electrode_pin=True):
    """FROM-SCRATCH finite-bias NEGF+Poisson -- no QATK frame.

    The QATK-frame loop (`solve_bias`) perturbs QATK's own converged H_device and
    writes phi = phi_qatk + dphi + ramp, so QATK's converged answer is baked into
    the baseline.  Here nothing of the converged solution is used:

      * baseline  = the NEUTRAL BARE H (H_neutral), the pure Extended-Huckel matrix.
                    `bare_huckel.py` reconstructs it exactly from the static Huckel
                    parameters (fro ~1e-13), so this is a parameter-level input.
      * device H  = dftb_perturb(H_neutral, phi_absolute)  -- the FULL SCC-DFTB form
                    H = H0 - 0.5 S (v_i+v_j), with the ABSOLUTE potential, not a
                    deviation from a converged reference.
      * leads     = the same neutral H rigidly shifted to the electrode potentials:
                    0 on the left, (Vbi + V) on the right.
      * phi       = Dirichlet ramp 0 .. (Vbi+V), plus the vacuum Poisson of the net
                    charge (n - n_neutral) - dopant_ion.  The TOTAL drop is the
                    built-in Vbi PLUS the applied V -- checked against QATK: at
                    V=+0.225 the measured end-to-end drop is 1.306 V = 1.081 + 0.225.
      * mu_L = Ef, mu_R = Ef - V (applied bias only; Vbi is electrostatic and lives
                    in phi, not in the electrochemical potentials).

    Remaining QATK inputs: geometry, S, the bare neutral H, the static Huckel
    parameters, and the two SCALARS Vbi and Ef from the isolated-electrode SCF.
    n_ref / phi_qatk are loaded for COMPARISON ONLY and never enter the loop.
    """
    dev = load_device(data_dir)                     # doped: geometry + refs (compare only)
    H_neutral = np.load(Path(data_dir_neutral) / "H_device.npy").astype(np.complex128)
    n_neutral = np.load(Path(data_dir_neutral) / "mulliken_qatk_per_atom.npy").astype(float)
    S, opa, off, b = dev["S"], dev["opa"], dev["off"], dev["block"]
    N = dev["H"].shape[0]; nb = N // b
    z = dev["coords"][:, 2]
    lay = np.array([off[a] // b for a in range(len(opa))])
    if Vbi is None:
        Vbi = float(dev["phi_grid"][:, :, -1].mean() - dev["phi_grid"][:, :, 0].mean())
    if Ef is not None:
        dev["Ef"] = float(Ef)
    Ef_use = dev["Ef"]

    V_tot = Vbi + V                                 # total electrostatic drop
    mu_L, mu_R = Ef_use, Ef_use - V                 # applied bias only
    mu_lo, mu_hi = min(mu_L, mu_R), max(mu_L, mu_R)
    in_lead = "L" if mu_L >= mu_R else "R"

    # leads: neutral H rigidly shifted to the two electrode potentials (0 / V_tot),
    # flat over the outermost PL so the semi-infinite bulk is genuinely bulk-like
    phi_lead = np.where(lay <= lead_clamp - 1, 0.0,
                        np.where(lay >= nb - lead_clamp, V_tot,
                                 V_tot * (lay - (lead_clamp - 1))
                                 / max(nb - 2 * lead_clamp + 1, 1)))
    dev_leads = dict(dev)
    dev_leads["H"] = dftb_perturb(H_neutral, phi_lead, S, opa)
    dens = ArcDensity(dev_leads, sigma=sigma, mu=mu_lo)
    dens.H_baseline = H_neutral                     # absolute DFTB baseline

    # orbital_hartree=True.  It USED to default False, on the strength of a 2x2 that
    # pushed QATK's own converged charge through our Poisson and scored phi against
    # phi_qatk -- the WRONG REFERENCE.  phi_qatk (the point-sampled grid potential) is
    # offset from the quantity the SCF actually needs by ~49 mV BY CONSTRUCTION.  What
    # the loop must reproduce is phi_exact, defined by the exact SCC-DFTB identity
    #     H(V) == H_neutral - dftb_perturb(H_neutral, phi_exact(V), S, opa)
    # which holds to ~1e-14 eV at EVERY exported bias (V=0, +-0.225, +-0.45).
    # Re-scored against phi_exact (diagnostics/calib_bias_kernel.py), demeaned rms in
    # mV over interior PL 2..7, at V = 0 / +0.225 / -0.225 / +0.45 / -0.45:
    #   monopole slater a_orb=3.0  / point      53.6  57.0  48.9  58.8  42.4   <-- OLD
    #   DFTB shell tau=3.2U        / shell-avg   2.9   3.4   2.3   4.1   1.8   <== USE
    #   DFTB shell tau=3.2U        / point      19.3  21.8  16.4  24.2  13.5
    #   measured QATK atomic prof. / point       0.9   1.2   0.6   1.7   0.5
    # So the old monopole was ~15x WORSE, not better.  The "depletion 19% too narrow"
    # objection dissolves with it: it compared widths of phi_qatk, and a 2-4 mV match
    # to phi_exact pins the width to well under 1%.  tau=3.2U comes from the Hubbard U
    # in huckel_params.json, so this kernel stays PARAMETER-ONLY (no QATK grid input).
    # The last row is a per-species radial profile fitted to QATK's exported density
    # grids -- 2-4x better still, but it is a QATK-derived input, so it is only a
    # reference for how much of the residual is charge-shape representation.
    # KERNEL SELECTION.  The charge width follows from the Hubbard U -- but WHICH
    # condition depends on the readback, and that is what had been wrong:
    #   shell-averaged Slater  -> tau = 3.2 U          (the DFTB2 condition)
    #   POINT-sampled Gaussian -> sigma = sqrt(2/pi)/U (phi(0) = U)   <== better
    # Measured (diagnostics/verify_sigma_from_U.py), doping response vs phi_exact /
    # neutral baseline vs v_neutral:
    #   monopole a_orb=3.0        / point      53.6 mV  /    --
    #   shell3.2U                 / shell-avg   2.91 mV /  27.0 meV
    #   gaussU sigma=sqrt(2/pi)/U / point       1.35 mV /  12.3 meV   <== default
    # gaussU needs NOTHING from QATK's grids -- only U from huckel_params.json.
    if not orbital_hartree or kernel == "monopole":
        widths, smear, readback = None, "slater", "point"
    elif kernel == "shell3.2U":
        widths, smear, readback = dftb_charge_widths(dev), "slater", "avg"
    elif kernel == "gaussU":
        widths, smear, readback = gauss_charge_widths(dev), "gauss", "point"
    else:
        raise ValueError(f"unknown kernel {kernel!r}")
    pois = DeviationPoisson(dev["phi_grid"], dev["dsp"], dev["coords"],
                            a_orb=a_orb, lam_TF=lam_TF, widths=widths, smear=smear,
                            readback=readback)
    dop = dopant_ion_per_atom(dev)

    buf = (lay < buffer_layers) | (lay >= nb - buffer_layers)
    interior = ~buf

    if phi_init is None:
        phi_at = V_tot * (z - z.min()) / (z.max() - z.min())     # cold ramp
    else:
        phi_at = np.asarray(phi_init, float).copy()
    mclL = lay < lead_clamp
    mclR = lay >= nb - lead_clamp

    def _clamp(p):
        """Electrode BC on the terminal PL(s).  clamp_mode='mean' pins only the PL
        MEAN (0 / V_tot) and leaves the intra-cell structure to Poisson; 'flat' pins
        every atom.  'flat' over-constrains -- phi_exact carries real intra-cell
        structure at the contacts (rms 4.9/5.9 mV) that one constant cannot represent,
        and the error is exactly that structure.  Switching to 'mean' cut all-atom
        n rms 0.92 -> 0.58 me at V=0 with the interior unchanged.
        """
        if clamp_mode == "mean":
            p[mclL] -= p[mclL].mean()
            p[mclR] += V_tot - p[mclR].mean()
        else:
            p[mclL] = 0.0
            p[mclR] = V_tot
        return p

    phi_at = _clamp(phi_at)

    lprec = None
    if ldos_precond:
        D_at = response_per_atom(dens, dftb_perturb(H_neutral, phi_at, S, opa),
                                 mu_lo, mu_hi, eta=ldos_eta, workers=workers)
        lprec = _LDOSPrecond(pois, D_at)
    mixer = _Anderson(depth=anderson, beta=mixp) if anderson else None

    n_atom = n_neutral.copy(); H_cur = None; dmax = np.inf
    for it in range(max_iter):
        H_cur = dftb_perturb(H_neutral, phi_at, S, opa)          # ABSOLUTE onsite
        n_eq = dens._n_from_P(*dens._accumulate(H_cur, workers))
        if mu_hi - mu_lo > 1e-9:
            nwo = neq_window_orbital(dens, H_cur, mu_lo, mu_hi, in_lead,
                                     n_pts=n_window, eta=eta, workers=workers)
            n_win = 2.0 * np.array([nwo[off[a]:off[a + 1]].sum()
                                    for a in range(len(opa))])
        else:
            n_win = np.zeros(len(opa))
        n_atom = n_eq + n_win

        src = (n_atom - n_neutral) - dop                          # net charge
        if electrode_pin:
            # COPY QATK's ELECTRODE EXTENSION.  metadata gives
            # equivalent_electrode_lengths = [8.52, 8.52] A = exactly ONE principal
            # layer per side: QATK solves the electrode separately (bulk, periodic) and
            # PINS those layers to the bulk solution -- density included.  A compensated
            # doped bulk is neutral at phi_bulk = 0 (n = 4 + Nd-Na), so the electrode
            # extension contributes ZERO net charge to the device Poisson.  We were
            # instead letting the NEGF compute the density there and only clamping phi,
            # so the terminal layers injected spurious charge into the source.  Measured
            # at V=0: with the EXACT phi the terminal density error is 0.016-0.37 me, but
            # with our clamped phi it is 1.24-1.42 me -- i.e. the terminal error is this
            # BC, not the surface Green's function.
            src[mclL] = 0.0
            src[mclR] = 0.0
        phi_samp, _ = pois.step_abs(src, V_tot)
        phi_new = phi_samp.copy()
        phi_new = _clamp(phi_new)                                 # electrode BCs

        raw = float(np.abs(phi_new - phi_at).max())
        if lprec is not None:
            step = lprec(phi_new - phi_at)
            # TRUST REGION.  A Newton step is only trustworthy near the solution.
            # Unlike the QATK-frame loop -- whose source (n - n_qatk) starts small
            # because it begins at QATK's answer -- the from-scratch source is the
            # FULL doping charge from a cold ramp, so the first raw residual is ~40 V
            # and an unconstrained Newton step overshoots catastrophically
            # (observed: interior n rms 3.5 -> 43.9 me in one iteration).  Capping
            # the step keeps early iterations in the linear regime; once the residual
            # falls below the cap this is inert and full Newton/superlinear behaviour
            # resumes.
            smax = float(np.abs(step).max())
            if step_cap and smax > step_cap:
                step *= step_cap / smax
            phi_new = phi_at + step
            phi_new = _clamp(phi_new)
        phi_prev = phi_at
        phi_at = (mixer.step(phi_at, phi_new) if mixer
                  else (1 - mixp) * phi_at + mixp * phi_new)
        # Re-apply the trust region to the ACCEPTED move.  Capping only the
        # preconditioned step is not enough: Anderson extrapolates from its history
        # and can jump far beyond the cap (observed |dphi|=8.87 V under a 0.15 V cap,
        # while the loop ran away to n rms ~1000 me).
        acc = phi_at - phi_prev
        amax = float(np.abs(acc).max())
        if step_cap and amax > step_cap:
            phi_at = phi_prev + acc * (step_cap / amax)
        phi_at = _clamp(phi_at)
        dmax = float(np.abs(phi_at - phi_prev).max())
        if verbose:
            # Progress reference: at V=0 dev["n_ref"] IS the right target, but under
            # bias it is the EQUILIBRIUM density, so quote it against the bias
            # Mulliken when that file exists (else label it as the eq reference).
            ref, lbl = dev["n_ref"], "vs eq"
            if _bias_ref_cache.get(V) is None:
                _f = (Path(data_dir) /
                      f"mulliken_qatk_Vbias_{_bias_tag(round(V, 4))}.npy")
                _bias_ref_cache[V] = (np.load(_f), "vs bias") if _f.exists() \
                    else (dev["n_ref"], "vs eq")
            ref, lbl = _bias_ref_cache[V]
            dn_i = (n_atom - ref)[interior] * 1e3
            print(f"    [abs] V={V:+.3f} it{it:3d} |dphi|={dmax:.2e} V (raw {raw:.2e})"
                  f"  interior n rms={np.sqrt((dn_i ** 2).mean()):.4f} me ({lbl})"
                  f"  n_tot={n_atom.sum():.3f}", flush=True)
        if dmax < tol:
            break

    return dict(V=V, V_tot=V_tot, Vbi=Vbi, phi=phi_at, n=n_atom, H=H_cur, S=dens.S,
                b=b, Ef=Ef_use, mu_L=mu_L, mu_R=mu_R, lay=lay, interior=interior,
                n_neutral=n_neutral, dmax=dmax, converged=bool(dmax < tol),
                iters=it + 1, dens=dens)


def solve_bias_continuation(dev, V, *, steps=3, verbose=True, **kw):
    """Reach bias V by ramping through `steps` stages, warm-starting each stage
    from the previous converged potential (shifted by the ramp increment).

    A cold start at the full bias is what diverges: the fixed point at +0.45 V is
    far from phi_eq + linear ramp, and the intermediate iterates wander into
    regions where the window density swings by electrons.  Continuation keeps every
    stage inside its basin, and is what an I(V) sweep wants anyway."""
    want_ctx = kw.pop("return_context", False)
    z = dev["coords"][:, 2]
    shape = (z - z.min()) / (z.max() - z.min())
    phi, r, V_prev = None, None, 0.0
    for k in range(1, steps + 1):
        Vk = V * k / steps
        if phi is not None:
            phi = phi + (Vk - V_prev) * shape          # carry the ramp increment
        if verbose:
            print(f"  [continuation {k}/{steps}]  V={Vk:+.4f}", flush=True)
        r = solve_bias(dev, Vk, phi_init=phi, verbose=verbose,
                       return_context=(want_ctx and k == steps), **kw)
        phi, V_prev = r["phi"], Vk
    return r


# ---------------------------------------------------------------------- IV sweep
def iv_curve(dop="0.004", vmax=0.9, nv=9, *, iters=40, mixp=1.0, workers=32,
             eta_scf=1e-5, eta_T=1e-5, n_window=256, ne_T=401):
    dev = load_device(_SRC / "data" / f"TB_ch_gnr_pn_{dop}")
    Ef, b = dev["Ef"], dev["block"]
    Vs = np.linspace(-vmax, vmax, nv)
    I = np.zeros(nv)
    conv = np.zeros(nv, bool)
    res = np.full(nv, np.nan)
    done = np.zeros(nv, bool)
    z = dev["coords"][:, 2]
    shape = (z - z.min()) / (z.max() - z.min())
    print(f"=== Berkeley CH-GNR finite-bias I(V)  dop={dop}  workers={workers} ===")
    # sweep outward from V=0 in both directions, warm-starting each point from its
    # neighbour: a cold start at large |V| diverges (see solve_bias_continuation)
    j0 = int(np.argmin(np.abs(Vs)))
    order = ([j0] + list(range(j0 - 1, -1, -1)) + list(range(j0 + 1, nv)))
    phi_prev = {}
    for j in order:
        V = Vs[j]
        jn = min(phi_prev, key=lambda k: abs(Vs[k] - V), default=None)
        phi0 = (phi_prev[jn] + (V - Vs[jn]) * shape) if jn is not None else None
        r = solve_bias(dev, V, max_iter=iters, mixp=mixp, eta=eta_scf,
                       n_window=n_window, workers=workers, phi_init=phi0)
        phi_prev[j] = r["phi"]
        done[j] = True
        Eg = _window_grid(r["mu_L"], r["mu_R"], ne_T)
        T = transmission_curve(Eg, r["H"], r["S"], b, eta=eta_T, n_workers=workers)
        I[j] = QATK_CURRENT_SIGN * landauer_current(Eg, T, r["mu_L"], r["mu_R"], KT)
        conv[j] = bool(r.get("converged", False))
        res[j] = float(r.get("dmax", np.nan))
        flag = "" if conv[j] else "   [!] NOT CONVERGED"
        print(f"  ==> V={V:+.4f} V   I={I[j]:+.6e} A   "
              f"({r.get('iters', -1)} iters, |dphi|={res[j]:.1e}){flag}", flush=True)
        PLOTS.mkdir(parents=True, exist_ok=True)
        # save the FULL arrays (not a prefix): the sweep runs outward from V=0, so
        # `Vs[:j+1]` would mis-associate currents with biases
        np.savez(_SRC / "data" / f"TB_ch_gnr_pn_{dop}" / "berk_iv.npz",
                 V=Vs, I=I, converged=conv, residual=res, done=done)
    _plot_iv(dop, Vs, I, conv)
    return Vs, I


def _plot_iv(dop, Vs, I, conv=None):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    D = _SRC / "data" / f"TB_ch_gnr_pn_{dop}"
    qf = D / "qatk_iv.npz"
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].plot(Vs, I * 1e6, "-", color="tab:blue", label="Berkeley")
    ax[1].semilogy(Vs, np.abs(I) + 1e-18, "-", color="tab:blue", label="Berkeley")
    # filled = SCF converged at that bias, hollow red = did NOT converge (the
    # reported current is then the last iterate, not a fixed point -- do not trust it)
    c = np.ones(len(Vs), bool) if conv is None else np.asarray(conv, bool)
    for a, y in ((ax[0], I * 1e6), (ax[1], np.abs(I) + 1e-18)):
        a.plot(Vs[c], y[c], "o", color="tab:blue", ms=6)
        if (~c).any():
            a.plot(Vs[~c], y[~c], "o", mfc="none", mec="tab:red", mew=1.8, ms=9,
                   label="NOT converged")
    if qf.exists():
        q = np.load(qf); qV, qI = q["V"], q["I"]
        # session-14: Berkeley (mu_L=Ef, mu_R=Ef-V, ramp raises RIGHT) matches QATK
        # electrode_voltages=[0,V] (also raises RIGHT) with the SAME sign -> no flip.
        ax[0].plot(qV, qI * 1e6, "s--", color="tab:red", label="QATK")
        ax[1].semilogy(qV, np.abs(qI) + 1e-18, "s--", color="tab:red", label="QATK |I|")
    for a in ax:
        a.axhline(0, color="0.85"); a.axvline(0, color="0.85")
        a.set_xlabel("V (V)"); a.legend()
    ax[0].set_ylabel("I (uA)"); ax[0].set_title(f"CH-GNR PN I(V)  (dop={dop})")
    ax[1].set_ylabel("|I| (A)"); ax[1].set_title("|I(V)| (log)")
    fig.suptitle("CH-GNR coherent finite-bias I(V) — Berkeley (own SR Sigma, RGF) vs QATK")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = PLOTS / f"ch_gnr_iv_{dop}.png"
    fig.savefig(out, dpi=140); print(f"figure -> {out}")


# ------------------------------------------------------- single-bias n(z) debug
def _bias_tag(v):
    """Match scripts/qatk/qatk_ch_gnr_bias_density.py exactly."""
    return "{:+.4f}".format(v).replace(".", "p").replace("+", "p").replace("-", "m")


def _load_qatk_bias_mulliken(data_dir, V):
    """Load the QATK bias Mulliken n(z). Berkeley (mu_L=Ef+V/2) and QATK
    (electrode_voltages=[0,V], raises the RIGHT electrode) use OPPOSITE sign
    conventions, so the physically-matching QATK file may be at -V. Try both tags,
    return (n_qatk, phi_qatk, v_qatk_tag) for each available; the caller picks the
    lower-rms match, which also confirms the sign mapping."""
    out = {}
    for vq in (V, -V):
        tag = _bias_tag(round(vq, 4))
        f = data_dir / f"mulliken_qatk_Vbias_{tag}.npy"
        if f.exists():
            phi_f = data_dir / f"phi_qatk_atom_Vbias_{tag}.npy"
            phi = np.load(phi_f) if phi_f.exists() else None
            out[round(vq, 4)] = (np.load(f), phi, tag)
    return out


def _current_at(dev, r, *, workers, eta_T=1e-5, ne_T=401):
    """Coherent Landauer current at the converged bias H (RGF transmission, 16-wide).

    Returned I is in QATK's sign convention so it overlays their I(V) directly."""
    b = dev["block"]
    Eg = _window_grid(r["mu_L"], r["mu_R"], ne_T)
    Te = transmission_curve(Eg, r["H"], r["S"], b, eta=eta_T, n_workers=workers)
    I = QATK_CURRENT_SIGN * landauer_current(Eg, Te, r["mu_L"], r["mu_R"], KT)
    return I, Eg, Te


def _qatk_current(data_dir, V):
    """QATK current physically matching Berkeley bias V. Session-14: Berkeley
    (mu_L=Ef, mu_R=Ef-V, ramp raises RIGHT) matches QATK electrode_voltages=[0,V]
    (also raises RIGHT) with the SAME sign, so Berkeley V -> QATK V directly.
    (The opposite-sign 'flipped' entry is kept only as a cross-check.)"""
    f = data_dir / "qatk_iv.npz"
    if not f.exists():
        return None
    q = np.load(f); qV, qI = q["V"], q["I"]
    out = {}
    for lbl, target in (("same", V), ("flipped", -V)):
        j = int(np.argmin(np.abs(qV - target)))
        if abs(qV[j] - target) < 1e-6:
            out[lbl] = (float(qV[j]), float(qI[j]))
    return out


def debug_bias_nz(dop="0.004", V=0.45, *, iters=60, mixp=0.4, workers=16,
                  n_window=256, eta_scf=1e-5, sr_convergence_sweep=False,
                  with_current=True, eta_T=1e-5, ne_T=401, steps=3,
                  anderson=0, lam_TF=1.0):
    """Compare Berkeley bias n(z) vs QATK Mulliken at a single bias, decomposed into
    the equilibrium-at-mu_lo part and the bias-window injection n_win (the n_neq we
    are debugging). Reports rms/max in me, the current I(V) (16-worker RGF), and
    localizes the error."""
    data_dir = _SRC / "data" / f"TB_ch_gnr_pn_{dop}"
    dev = load_device(data_dir)
    print(f"=== CH-GNR bias checks   V={V:+.3f}   dop={dop}   workers={workers} ===")
    r = solve_bias_continuation(dev, V, steps=steps, max_iter=iters, mixp=mixp,
                                eta=eta_scf, n_window=n_window, workers=workers,
                                anderson=anderson, lam_TF=lam_TF,
                                return_context=True)
    n_tot, n_eq, n_win = r["n"], r["n_eq"], r["n_win"]
    print(f"  converged: n_tot={n_tot.sum():.4f}  sum(n_win)={n_win.sum():+.4f} e  "
          f"mu_lo={r['mu_lo']:.4f} mu_hi={r['mu_hi']:.4f}  inject={r['in_lead']}")

    qatk = _load_qatk_bias_mulliken(data_dir, V)
    if not qatk:
        print("  [!] no QATK bias Mulliken found (mulliken_qatk_Vbias_*.npy). "
              "Run scripts/qatk/qatk_ch_gnr_bias_density.py first.")
        best = None
    else:
        rows = []
        for vq, (nq, phiq, tag) in qatk.items():
            dn = (n_tot - nq) * 1e3
            rows.append((np.sqrt((dn ** 2).mean()), vq, nq, phiq, tag))
        rows.sort()
        for rms, vq, _, _, tag in rows:
            print(f"  vs QATK V={vq:+.4f} (tag {tag}):  n(z) rms={rms:.3f} me")
        rms, vq, nq, phiq, tag = rows[0]
        best = (vq, nq, phiq, tag, rms)
        print(f"  -> best-matching QATK bias = {vq:+.4f} "
              f"({'same' if vq == round(V,4) else 'FLIPPED'} sign)  rms={rms:.3f} me")

    # --- charge (n) + phi residual vs QATK bias reference ---
    if best is not None:
        vq, nq, phiq, tag, rms_n = best
        dn = (n_tot - nq) * 1e3
        print(f"  n(z):   rms={np.sqrt((dn ** 2).mean()):.3f} me   "
              f"max={np.abs(dn).max():.3f} me")
        if phiq is not None:
            dph = (r["phi"] - phiq) * 1e3          # phi has an arbitrary constant
            dph0 = dph - dph.mean()                 # ... compare mean-removed
            print(f"  phi(z): rms={np.sqrt((dph0 ** 2).mean()):.2f} mV (mean-removed)  "
                  f"max={np.abs(dph0).max():.2f} mV  raw offset={dph.mean():+.1f} mV")

    # --- current at this bias (16-worker RGF transmission) ---
    I = np.nan
    if with_current:
        I, _, _ = _current_at(dev, r, workers=workers, eta_T=eta_T, ne_T=ne_T)
        qc = _qatk_current(data_dir, V)
        msg = f"  I(V={V:+.3f}) = {I:+.4e} A"
        if qc and "same" in qc:
            vq, Iq = qc["same"]
            msg += (f"   | QATK(V={vq:+.3f}, same sign) = {Iq:+.4e} A"
                    f"   |I|-ratio={abs(I) / abs(Iq) if Iq else float('nan'):.3g}")
            if "flipped" in qc:
                msg += f"   [flipped V={qc['flipped'][0]:+.3f}: {qc['flipped'][1]:+.4e} A]"
        elif qc and "flipped" in qc:
            vq, Iq = qc["flipped"]
            msg += f"   | QATK(V={vq:+.3f}, opposite sign only) = {Iq:+.4e} A"
        else:
            msg += "   | QATK current not available yet"
        print(msg)
    r["I"] = I

    # persist the converged state + spectrum so figures can be remade without re-SCF
    tag = _bias_tag(round(V, 4))
    np.savez(_HERE / f"ch_gnr_bias_result_{tag}.npz",
             V=V, z=dev["coords"][:, 2], Z=dev["Z"], coords=dev["coords"],
             n=n_tot, n_eq=n_eq, n_win=n_win, phi=r["phi"], I=I,
             mu_L=r["mu_L"], mu_R=r["mu_R"], Ef=dev["Ef"],
             n_qatk=(best[1] if best is not None else np.zeros(0)),
             phi_qatk=(best[2] if (best is not None and best[2] is not None)
                       else np.zeros(0)))
    _plot_bias_transmission(dop, dev, V, r, workers=workers, eta_T=eta_T, ne_T=ne_T)

    if sr_convergence_sweep and r["mu_hi"] - r["mu_lo"] > 1e-9:
        print("  --- n_win convergence (rms of per-atom n_win, me) ---")
        for npw in (32, 64, 128):
            for et in (1e-3, 3e-4, 1e-4):
                nw = density_under_bias(
                    r["dens"], r["phi"], dev["phi_qatk_at"], r["mu_lo"], r["mu_hi"],
                    r["in_lead"], n_window=npw, eta=et, workers=workers,
                    return_parts=True)[1]
                print(f"      n_pts={npw:4d} eta={et:.0e}: "
                      f"sum={nw.sum():+.4f} e  rms={np.sqrt(((nw*1e3)**2).mean()):.3f} me")

    _plot_bias_nz(dop, dev, V, n_tot, n_eq, n_win, r["phi"], best)
    return r, best


def _plot_bias_transmission(dop, dev, V, r, *, workers=16, eta_T=1e-5, ne_T=401):
    """Berkeley T(E) at the converged bias H vs QATK's exported spectrum.

    Two QATK conventions must be undone to compare (both pinned in session 15):
      * QATK's T is SPIN-SUMMED, ours is per-spin  -> plot T_qatk/2.
      * QATK's energies are relative to the AVERAGE electrode Fermi level
        -> E_abs = E_qatk + (Ef - V/2)  for mu_L=Ef, mu_R=Ef-V.
    """
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    D = _SRC / "data" / f"TB_ch_gnr_pn_{dop}"
    tag = _bias_tag(round(V, 4))
    qf = D / f"T_qatk_Vbias_{tag}.npz"
    Ef, b = dev["Ef"], dev["block"]
    mu_L, mu_R = r["mu_L"], r["mu_R"]

    if qf.exists():
        q = np.load(qf)
        E_abs = q["E"] + (Ef - V / 2.0)
        Tq = q["T"] / 2.0                      # spin-summed -> per spin
        Iq = float(q["I"])
    else:
        E_abs, Tq, Iq = _window_grid(mu_L, mu_R, ne_T), None, float("nan")

    Tb = transmission_curve(E_abs, r["H"], r["S"], b, eta=eta_T, n_workers=workers)
    I_b = QATK_CURRENT_SIGN * landauer_current(E_abs, Tb, mu_L, mu_R, KT)

    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True,
                           gridspec_kw={"height_ratios": [3, 2]})
    x = E_abs - Ef
    ax[0].semilogy(x, np.maximum(Tb, 1e-16), "-", lw=1.3, color="tab:blue",
                   label="ours (RGF Caroli, per spin)")
    if Tq is not None:
        ax[0].semilogy(x, np.maximum(Tq, 1e-16), "--", lw=1.1, color="k",
                       label="QATK / 2 (spin-summed → per spin)")
    for mu, c, lab in ((mu_L, "tab:red", "μ_L"), (mu_R, "tab:green", "μ_R")):
        ax[0].axvline(mu - Ef, color=c, ls=":", lw=1.2, label=f"{lab}")
    ax[0].axvspan(min(mu_L, mu_R) - Ef, max(mu_L, mu_R) - Ef, color="0.9", zorder=0)
    ax[0].set_ylabel("T(E)"); ax[0].legend(fontsize=9, loc="best"); ax[0].grid(alpha=0.3)
    ax[0].set_title("transmission (shaded = bias window)", fontsize=10, loc="left")

    if Tq is not None:
        m = Tq > 1e-6
        ax[1].semilogy(x[m], np.abs(Tb - Tq)[m] / Tq[m], ".", ms=3, color="tab:purple")
        ax[1].set_ylabel("|ΔT| / T$_{QATK}$")
        ax[1].set_title("relative transmission error (where T > 1e-6)",
                        fontsize=10, loc="left")
    ax[1].set_xlabel("E − E$_F$ (eV)"); ax[1].grid(alpha=0.3)

    rat = (abs(I_b) / abs(Iq)) if (Iq and np.isfinite(Iq)) else float("nan")
    fig.suptitle(f"CH-GNR PN junction — transmission at V={V:+.3f} V\n"
                 f"ours I={I_b:+.4e} A   QATK I={Iq:+.4e} A   |ratio|={rat:.4f}",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    PLOTS.mkdir(parents=True, exist_ok=True)
    out = PLOTS / f"ch_gnr_bias_TE_{tag}.png"
    fig.savefig(out, dpi=150); print(f"figure -> {out}")
    print(f"  T(E) vs QATK: I_ours={I_b:+.4e} A  I_qatk={Iq:+.4e} A  |ratio|={rat:.4f}")
    return E_abs, Tb, Tq


def _plot_bias_nz(dop, dev, V, n_tot, n_eq, n_win, phi, best):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    z = dev["coords"][:, 2]; Z = dev["Z"]; T = float(dev["meta"]["armchair_period_angstrom"])
    zj = float(dev["meta"]["junction_z_angstrom"])
    C = Z == 6; Hm = ~C; nC, nH = int(C.sum()), int(Hm.sum())
    tag = _bias_tag(round(V, 4))

    per = np.floor((z - z.min()) / T + 1e-6).astype(int)
    per = np.clip(per, 0, int(round((z.max() - z.min()) / T)) - 1)
    uper = np.unique(per)
    pav = lambda m, a: (np.array([z[m & (per == p)].mean() for p in uper]),
                        np.array([a[m & (per == p)].mean() for p in uper]))
    psum = lambda a: np.array([a[per == p].sum() for p in uper])
    zp = np.array([z[per == p].mean() for p in uper])

    nq = best[1] if best is not None else None
    phiq = best[2] if best is not None else None
    fig, ax = plt.subplots(6, 1, figsize=(11, 15), sharex=True,
                           gridspec_kw={"height_ratios": [3, 3, 3, 3, 3, 2]})
    Lz = z.max() - z.min() + T / 4
    match = "" if best is None else (f"  [QATK V={best[0]:+.3f}, "
                                     f"{'flipped' if best[0]!=round(V,4) else 'same'} sign]")
    fig.suptitle(f"CH-GNR PN junction finite-bias n(z) — Berkeley (own SR Σ, RGF) vs QATK\n"
                 f"V={V:+.3f} V, ±{float(dop):g} e/atom, {len(z)} atoms "
                 f"({nC} C + {nH} H), L={Lz:.1f} Å{match}", fontsize=12)

    # 0: potential
    zpb, phib = zp, np.array([phi[per == p].mean() for p in uper])
    ax[0].plot(zpb, phib, "-", lw=1.4, color="tab:purple", label="ours φ (period avg)")
    if phiq is not None:
        ax[0].plot(zp, np.array([phiq[per == p].mean() for p in uper]), "-o", ms=3,
                   color="k", mfc="none", label="QATK φ (bias)")
    ax[0].set_ylabel("V(z) (V)"); ax[0].legend(fontsize=9, loc="best"); ax[0].grid(alpha=0.3)
    ax[0].set_title("self-consistent potential", fontsize=10, loc="left")

    # 1,2: C / H density
    for k, (m, col, lab) in enumerate([(C, "tab:red", "C"), (Hm, "tab:blue", "H")]):
        zc, nb = pav(m, n_tot)
        ax[k + 1].plot(zc, nb, "-", lw=1.4, color=col, label="ours total")
        _, neqp = pav(m, n_eq)
        ax[k + 1].plot(zc, neqp, "--", lw=1.0, color=col, alpha=0.6, label="ours n_eq(μ_lo)")
        if nq is not None:
            _, nqp = pav(m, nq)
            ax[k + 1].plot(zc, nqp, "-o", ms=3, color="k", mfc="none", label="QATK")
        ax[k + 1].set_ylabel(f"⟨n⟩ per {lab} atom (e)")
        ax[k + 1].legend(fontsize=9, loc="best"); ax[k + 1].grid(alpha=0.3)
        ax[k + 1].set_title(f"{lab} density (period average)", fontsize=10, loc="left")

    # 3: sum per period
    ax[3].plot(zp, psum(n_tot), "-", lw=1.4, color="tab:green", label="ours total")
    if nq is not None:
        ax[3].plot(zp, psum(nq), "-o", ms=3, color="k", mfc="none", label="QATK")
    ax[3].set_ylabel("Σn per period (e)"); ax[3].legend(fontsize=9, loc="best")
    ax[3].grid(alpha=0.3); ax[3].set_title("total electrons per period (C+H)",
                                           fontsize=10, loc="left")

    # 4: window injection n_win per period
    ax[4].plot(zp, psum(n_win) * 1e3, "-", lw=1.4, color="tab:orange",
               label="ours n_win (bias-window)")
    ax[4].axhline(0, color="k", lw=0.5)
    ax[4].set_ylabel("Σ n_win per period (me)"); ax[4].legend(fontsize=9, loc="best")
    ax[4].grid(alpha=0.3)
    ax[4].set_title("non-equilibrium window density n_neq", fontsize=10, loc="left")

    # 5: residual
    for m, col, lab in [(C, "tab:red", "carbons"), (Hm, "tab:blue", "hydrogens")]:
        o = np.argsort(z[m])
        if nq is not None:
            err = ((n_tot - nq) * 1e3)[m][o]
            ax[5].plot(z[m][o], err, ".-", ms=4, lw=0.6, color=col, label=lab)
    ax[5].axhline(0, color="k", lw=0.5)
    ax[5].set_xlabel("z (Å)"); ax[5].set_ylabel("ours − QATK (me/atom)")
    ax[5].legend(fontsize=9, loc="best"); ax[5].grid(alpha=0.3)
    rms = "" if best is None else f"  (n rms {best[4]:.3f} me)"
    ax[5].set_title(f"residual{rms}", fontsize=10, loc="left")

    for a in ax:
        a.axvline(zj, color="0.8", ls="--")
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    PLOTS.mkdir(parents=True, exist_ok=True)
    out = PLOTS / f"ch_gnr_bias_nz_{tag}.png"
    fig.savefig(out, dpi=150); print(f"figure -> {out}")


def check_frozen_qatk_H(dop="0.004", Vq=0.45, *, workers=16, n_window=64,
                        eta=1e-3, sweep=True, hyps=None,
                        sweep_npts=(128, 256, 512), sweep_etas=(3e-4, 1e-4, 3e-5)):
    """OPEN-LOOP n(z) validation: freeze QATK's converged bias Hamiltonian and test
    whether our two-terminal density  rho = rho_eq(mu_lo) + rho_win(mu_lo->mu_hi)
    reproduces QATK's bias Mulliken -- the exact analogue of the equilibrium
    0.45-me validation, now at bias and with NO SCF loop.  This isolates the
    n_neq density functional (formula + window resolution) from SCF stability.

    Leads are (re)built from QATK's bias-H OWN corner blocks, so the semi-infinite
    electrode self-energies inherit the shifted-contact reference baked into H(V) --
    the physically consistent finite-bias embedding.  We do NOT know a priori how
    QATK splits the applied bias into mu_L/mu_R in this energy frame, so we try a
    small set of physical hypotheses and report which reproduces QATK (a discrete
    calibration, like the equilibrium sign resolution).  `Vq` is the QATK bias tag
    to load (signed); its magnitude sets the window width."""
    data_dir = _SRC / "data" / f"TB_ch_gnr_pn_{dop}"
    dev = load_device(data_dir)
    Ef = dev["Ef"]
    tag = _bias_tag(round(Vq, 4))
    Hf = data_dir / f"H_qatk_Vbias_{tag}.npy"
    if not Hf.exists():
        print(f"  [!] {Hf.name} not found -- run the (patched) QATK bias-density "
              f"export first (scripts/qatk/qatk_ch_gnr_bias_density.py).")
        return None
    H_bias = np.load(Hf).astype(np.complex128)
    Sf = data_dir / f"S_qatk_Vbias_{tag}.npy"
    S_bias = (np.load(Sf).astype(np.complex128) if Sf.exists()
              else dev["S"])                       # S is bias-independent
    nqf = data_dir / f"mulliken_qatk_Vbias_{tag}.npy"
    n_qatk = np.load(nqf).astype(float) if nqf.exists() else None
    phif = data_dir / f"phi_qatk_atom_Vbias_{tag}.npy"
    phi_qatk = np.load(phif).astype(float) if phif.exists() else None

    d0 = np.real(np.diag(H_bias))
    nl = min(80, d0.size // 2)
    ramp = float(d0[-nl:].mean() - d0[:nl].mean())
    print(f"=== FROZEN QATK-H open-loop n(z) check   QATK V={Vq:+.3f} (tag {tag}) "
          f"  dop={dop}  workers={workers} ===")
    print(f"  H(V): shape={H_bias.shape}  onsite ramp(end-start)={ramp:+.4f} eV  "
          f"Ef={Ef:.4f} eV   (equilibrium H_device ramp was ~ -1.08 V of Vbi)")
    if n_qatk is not None:
        print(f"  QATK bias Mulliken: sum={n_qatk.sum():.4f} e")

    fake = dict(dev); fake["H"] = H_bias; fake["S"] = S_bias

    a = abs(Vq)
    if hyps is None:
        # (label, mu_L, mu_R). QATK electrode_voltages=[0,Vq] raises the RIGHT
        # electrode's electrostatic potential (baked into H(V)), which LOWERS its
        # electron electrochemical potential to mu_R = Ef - e*Vq.  The split /
        # which-lead-is-injector is the unknown -> enumerate all placements:
        # both leads pinned-at-Ef asymmetric (window below AND above Ef) plus
        # symmetric, plus the equilibrium baseline.
        hyps = [
            ("muL=Ef, muR=Ef-V", Ef,         Ef - a),   # right lowered, inj=L, win<Ef
            ("muR=Ef, muL=Ef-V", Ef - a,     Ef),       # left lowered,  inj=R, win<Ef
            ("muL=Ef, muR=Ef+V", Ef,         Ef + a),   # right raised,  inj=R, win>Ef
            ("muR=Ef, muL=Ef+V", Ef + a,     Ef),       # left raised,   inj=L, win>Ef
            ("sym muL=Ef+V/2",   Ef + a / 2, Ef - a / 2),
            ("sym muR=Ef+V/2",   Ef - a / 2, Ef + a / 2),
            ("eq@Ef (baseline)", Ef,         Ef),
        ]

    def one_hyp(muL, muR):
        mu_lo, mu_hi = min(muL, muR), max(muL, muR)
        in_lead = "L" if muL >= muR else "R"
        dens = ArcDensity(fake, sigma="sancho_rubio", mu=mu_lo)
        n_eq = dens._n_from_P(*dens._accumulate(H_bias, workers))
        if mu_hi - mu_lo > 1e-9:
            nwo = neq_window_orbital(dens, H_bias, mu_lo, mu_hi, in_lead,
                                     n_pts=n_window, eta=eta, workers=workers)
            off = dens.off
            n_win = 2.0 * np.array(
                [nwo[off[i]:off[i + 1]].sum() for i in range(len(dens.opa))])
        else:
            n_win = np.zeros(len(dens.opa))
        return n_eq, n_win, dens, mu_lo, mu_hi, in_lead

    print("  --- mu-convention hypotheses (n(z) rms/max vs QATK, me) ---")
    results = []
    for label, muL, muR in hyps:
        n_eq, n_win, dens, mu_lo, mu_hi, in_lead = one_hyp(muL, muR)
        n_tot = n_eq + n_win
        if n_qatk is not None:
            dn = (n_tot - n_qatk) * 1e3
            rms, mx = float(np.sqrt((dn ** 2).mean())), float(np.abs(dn).max())
        else:
            rms = mx = float("nan")
        print(f"    {label:22s} inj={in_lead} win=[{mu_lo:.3f},{mu_hi:.3f}] "
              f"sum(n_eq)={n_eq.sum():.3f} sum(n_win)={n_win.sum():+.4f} "
              f"sum(n_tot)={n_tot.sum():.3f}e  n(z) rms={rms:.3f} max={mx:.3f} me")
        results.append((rms, label, n_tot, n_eq, n_win, dens, mu_lo, mu_hi, in_lead))

    results.sort(key=lambda r: (np.inf if np.isnan(r[0]) else r[0]))
    rms, label, n_tot, n_eq, n_win, dens, mu_lo, mu_hi, in_lead = results[0]
    print(f"  -> best hypothesis: {label}  (n rms={rms:.3f} me)   "
          f"[equilibrium floor was ~0.45 me]")

    if sweep and mu_hi - mu_lo > 1e-9:
        print("  --- n_win window-integral convergence at best hypothesis "
              f"({label}, win below Ef) ---")
        print("      (n_tot = n_eq + n_win; target = QATK 0.45-me floor)")
        off = dens.off
        for npw in sweep_npts:
            for et in sweep_etas:
                nwo = neq_window_orbital(dens, H_bias, mu_lo, mu_hi, in_lead,
                                         n_pts=npw, eta=et, workers=workers)
                nw = 2.0 * np.array(
                    [nwo[off[i]:off[i + 1]].sum() for i in range(len(dens.opa))])
                nt = n_eq + nw
                if n_qatk is not None:
                    dn = (nt - n_qatk) * 1e3
                    rms_t = float(np.sqrt((dn ** 2).mean()))
                    mx_t = float(np.abs(dn).max())
                else:
                    rms_t = mx_t = float("nan")
                print(f"      n_pts={npw:5d} eta={et:.0e}: sum(n_win)={nw.sum():+.4f}e "
                      f"sum(n_tot)={nt.sum():.3f}e  rms(n_win)="
                      f"{np.sqrt(((nw*1e3)**2).mean()):.3f}  "
                      f"n(z) rms={rms_t:.3f} max={mx_t:.3f} me")

    best = None if n_qatk is None else (round(Vq, 4), n_qatk, phi_qatk, tag, rms)
    _plot_bias_nz(dop, dev, Vq, n_tot, n_eq, n_win,
                  phi_qatk if phi_qatk is not None else np.zeros(len(dev["opa"])),
                  best)
    return dict(Vq=Vq, best_label=label, rms=rms, n_tot=n_tot, n_eq=n_eq,
                n_win=n_win, mu_lo=mu_lo, mu_hi=mu_hi, in_lead=in_lead)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["iv", "nz", "check", "frozen"], default="iv",
                    help="iv = full I(V) sweep; nz = single-bias n(z) debug vs QATK; "
                         "check = focused I(V)+n_neq+phi checks at +/-0.45; "
                         "frozen = open-loop n(z) on QATK's frozen bias H (no SCF)")
    ap.add_argument("--dop", default="0.004")
    ap.add_argument("--vmax", type=float, default=0.9)
    ap.add_argument("--nv", type=int, default=9)
    ap.add_argument("--V", type=float, default=0.45, help="bias for --mode nz")
    ap.add_argument("--Vs", default="0.45,-0.45",
                    help="--mode check: comma-separated biases (default 0.45,-0.45)")
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--mix", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--nwindow", type=int, default=256)
    ap.add_argument("--steps", type=int, default=3,
                    help="bias-continuation stages (cold start at full V diverges)")
    ap.add_argument("--anderson", type=int, default=6,
                    help="Anderson history depth; 0 = plain linear mixing. Use 0 with "
                         "--mix 1.0 for the PURE semi-implicit scheme, where the "
                         "kappa^2*phi_prev term is itself the Newton linearisation "
                         "and extra mixing would break prev == evaluation point.")
    ap.add_argument("--kerker", type=float, default=0.0,
                    help="Kerker preconditioner length lam_TF (A); 0 = off. Filters "
                         "the residual by q^2/(q^2+q0^2), q0=1/lam_TF, killing the "
                         "long-wavelength sloshing modes. STATELESS, so Anderson is "
                         "valid on top -- pair with --lam-tf 0 to avoid double damping.")
    ap.add_argument("--lam-tf", dest="lam_tf", type=float, default=0.0,
                    help="Debye/Kerker preconditioner length (A). SHORTER = stronger "
                         "damping of charge sloshing. Fixed-point-preserving: the "
                         "kappa^2*phi_prev term cancels at convergence, so this "
                         "changes only the path, never the converged potential.")
    ap.add_argument("--sweep", action="store_true",
                    help="also sweep n_window/eta convergence of n_win")
    ap.add_argument("--etas", default="",
                    help="--mode frozen --sweep: comma-separated eta values to sweep "
                         "(default 3e-4,1e-4,3e-5). QATK uses ~1e-5/1e-6.")
    ap.add_argument("--npts", default="",
                    help="--mode frozen --sweep: comma-separated n_window values "
                         "(default 128,256,512)")
    a = ap.parse_args()
    if a.mode == "frozen":
        Vs = [round(float(x), 4) for x in a.Vs.split(",") if x.strip()]
        etas = (tuple(float(x) for x in a.etas.split(",") if x.strip())
                or (3e-4, 1e-4, 3e-5))
        npts = (tuple(int(x) for x in a.npts.split(",") if x.strip())
                or (128, 256, 512))
        for V in Vs:
            check_frozen_qatk_H(dop=a.dop, Vq=V, workers=a.workers,
                                n_window=a.nwindow, sweep=a.sweep,
                                sweep_npts=npts, sweep_etas=etas)
    elif a.mode == "nz":
        debug_bias_nz(dop=a.dop, V=a.V, iters=a.iters, mixp=a.mix, workers=a.workers,
                      n_window=a.nwindow, sr_convergence_sweep=a.sweep, steps=a.steps,
                      anderson=a.anderson, lam_TF=a.lam_tf)
    elif a.mode == "check":
        Vs = [round(float(x), 4) for x in a.Vs.split(",") if x.strip()]
        summary = []
        for V in Vs:
            r, best = debug_bias_nz(
                dop=a.dop, V=V, iters=a.iters, mixp=a.mix, workers=a.workers,
                n_window=a.nwindow, sr_convergence_sweep=a.sweep, steps=a.steps,
                anderson=a.anderson, lam_TF=a.lam_tf)
            summary.append((V, r.get("I", float("nan")),
                            None if best is None else best[4]))
        print("\n=== focused check summary (Berkeley, 16-worker) ===")
        for V, I, rms in summary:
            rms_s = "n/a" if rms is None else f"{rms:.3f} me"
            print(f"  V={V:+.3f}   I={I:+.4e} A   n(z) rms vs QATK={rms_s}")
    else:
        iv_curve(dop=a.dop, vmax=a.vmax, nv=a.nv, iters=a.iters, mixp=a.mix,
                 workers=a.workers, n_window=a.nwindow)


if __name__ == "__main__":
    main()
