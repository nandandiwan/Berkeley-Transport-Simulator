"""The from-scratch NEGF + Poisson fixed point.

    phi -> H(phi) -> n(H) -> src = (n - n_neutral) - dopant_ions -> Poisson -> phi

Nothing here knows what the material is.  The `system` argument only has to provide:

    system.H(phi_atom)   -> device Hamiltonian (N x N) for a per-atom potential
    system.S             -> overlap (N x N); S = I is fine
    system.block         -> principal-layer size in orbitals
    system.opa           -> orbitals per atom (int array, in matrix order)
    system.layer_of_atom -> principal-layer index per atom
    system.n_layers      -> number of principal layers
    system.z             -> transport-direction coordinate per atom (Angstrom)
    system.n_neutral     -> per-atom population of the neutral system
    system.dopant_ions   -> per-atom ionised dopant background (+Nd, -Na)
    system.Vbi           -> built-in potential across the device (V)
    system.Ef            -> equilibrium Fermi level (eV)
    system.poisson       -> a core.poisson.RealSpacePoisson

Everything else -- the leads, the contour, the bias window -- solve_scf builds from
`system.H` itself, which is why the loop is geometry- and material-agnostic.

Conventions and settings that are LOAD-BEARING (each was established by measurement;
changing one silently degrades the result):

  mu_L = Ef, mu_R = Ef - V.  The applied bias enters the chemical potentials; the
      built-in Vbi is electrostatic and enters only phi (`v_span = Vbi + V`).
  lead_clamp = 1.  The bias ramp is flat over EXACTLY ONE terminal principal layer --
      the leads must see genuine bulk, but flattening 2+ layers erases the depletion
      overshoot and bleeds ~14 me into the neighbouring layers.
  clamp_mode = "mean".  Pin only the terminal-PL MEAN to 0 / v_span.  "flat" pins
      every atom and over-constrains: phi_exact carries real intra-cell structure at
      the contacts (rms ~5 mV) that one constant cannot represent.
  electrode_pin = True.  Zero the SOURCE on the terminal PLs, copying QATK's
      electrode extension (equivalent_electrode_lengths = 8.52 A = one PL/side): a
      compensated doped bulk is neutral at phi = 0, so those layers contribute no
      net charge.  Letting NEGF supply their density injects spurious charge (max|dn|
      8.04 -> 2.14 me).
  step_cap = 0.15, applied to the ACCEPTED move.  From a cold ramp the first raw
      residual is ~40 V; an uncapped step overshoots catastrophically.  Inert once
      the residual is below the cap.
  lam_TF = 2.0 (in the Poisson object).  A fixed-point-preserving preconditioner,
      not physics -- see core/poisson.py.
  buffer_layers = 2 is a REPORTING mask only; it never constrains the solve.
"""
from dataclasses import dataclass, field

import numpy as np

from core.constants import KT
from core.density import ArcDensity, bias_window_atom


@dataclass
class SCFResult:
    V: float
    v_span: float                 # total electrostatic drop = Vbi + V
    Vbi: float
    phi: np.ndarray               # per-atom potential (V), AFTER the last update
    n: np.ndarray                 # per-atom population (electrons)
    H: np.ndarray                 # converged device Hamiltonian
    S: np.ndarray
    phi_n: np.ndarray             # the iterate H and n were evaluated at (= phi - the
                                  # last accepted step, so |phi_n - phi| = dmax).  H(phi_n)
                                  # == H and n(H(phi_n)) == n EXACTLY; reproducing the
                                  # saved density needs this, not `phi`.
    phi_screen: np.ndarray        # the kappa2 preconditioner iterate; pass it back as
                                  # phi_screen_init to restart the loop exactly.
    block: int
    Ef: float
    mu_L: float
    mu_R: float
    layer_of_atom: np.ndarray
    interior: np.ndarray          # reporting mask (buffer_layers excluded)
    n_neutral: np.ndarray
    dmax: float                   # last |dphi|_inf
    converged: bool
    iters: int
    density: ArcDensity = field(repr=False, default=None)
    history: list = field(repr=False, default_factory=list)


def lead_ramp(layer_of_atom, n_layers, v_span, lead_clamp=1):
    """Rigid electrode potential: 0 over the first `lead_clamp` PLs, `v_span` over the
    last, linear in between.  The leads are built from H at THIS potential so the
    semi-infinite bulk on each side is genuinely bulk-like."""
    lay = np.asarray(layer_of_atom)
    return np.where(lay <= lead_clamp - 1, 0.0,
                    np.where(lay >= n_layers - lead_clamp, v_span,
                             v_span * (lay - (lead_clamp - 1))
                             / max(n_layers - 2 * lead_clamp + 1, 1)))


def solve_scf(system, V=0.0, *, mixp=0.3, tol=2e-4, max_iter=120, step_cap=0.15,
              n_poles=64, n_window=256, eta=1e-5, workers=32, lead_clamp=1,
              buffer_layers=2, clamp_mode="mean", electrode_pin=True,
              phi_init=None, phi_screen_init=None, n_ref=None, verbose=True, kT=KT):
    """Self-consistent NEGF + Poisson at applied bias V.  Returns an SCFResult.

    phi_init: warm start (per-atom V).  None -> cold linear ramp 0..Vbi+V in z.
    phi_screen_init: warm start for the kappa2 preconditioner iterate (grid-shaped).
        The loop has TWO state variables, not one: with lam_TF > 0 the Poisson RHS
        carries kappa2*phi_screen_prev, so restarting from a converged `phi` with
        phi_screen = 0 is NOT a fixed point (the first step then moves phi by ~0.1 V).
        Pass `SCFResult.phi_screen` back to restart exactly.  The validated bias
        continuation deliberately does NOT do this -- it re-climbs from 0 each bias.
    n_ref   : optional per-atom reference population, for the progress line only.
    """
    S, b, opa = system.S, int(system.block), np.asarray(system.opa, int)
    lay = np.asarray(system.layer_of_atom, int)
    nb = int(system.n_layers)
    z = np.asarray(system.z, float)
    n_neutral = np.asarray(system.n_neutral, float)
    dop = np.asarray(system.dopant_ions, float)
    Ef, Vbi = float(system.Ef), float(system.Vbi)
    pois = system.poisson
    na = len(opa)

    v_span = Vbi + V                              # total electrostatic drop
    mu_L, mu_R = Ef, Ef - V                       # applied bias only
    mu_lo, mu_hi = min(mu_L, mu_R), max(mu_L, mu_R)
    in_lead = "L" if mu_L >= mu_R else "R"

    # Leads: the system's own H at the rigid electrode potential.  Built once -- the
    # electrode bulk does not move during the loop.
    H_leads = system.H(lead_ramp(lay, nb, v_span, lead_clamp))
    dens = ArcDensity(H_leads, S, b, opa, mu_lo, ef=Ef, kT=kT, n_poles=n_poles)

    mclL = lay < lead_clamp
    mclR = lay >= nb - lead_clamp
    interior = ~((lay < buffer_layers) | (lay >= nb - buffer_layers))

    def clamp(p):
        """Electrode boundary condition on the terminal PL(s), in place."""
        if clamp_mode == "mean":
            p[mclL] -= p[mclL].mean()
            p[mclR] += v_span - p[mclR].mean()
        else:
            p[mclL] = 0.0
            p[mclR] = v_span
        return p

    if phi_init is None:
        phi_at = v_span * (z - z.min()) / (z.max() - z.min())      # cold ramp
    else:
        phi_at = np.asarray(phi_init, float).copy()
    phi_at = clamp(phi_at)

    phi_screen = phi_screen_init                  # the kappa2 preconditioner iterate
    n_atom = n_neutral.copy()
    H_cur, dmax, history = None, np.inf, []
    phi_n = phi_at.copy()
    it = -1
    for it in range(max_iter):
        phi_n = phi_at.copy()                     # the iterate H/n belong to
        H_cur = system.H(phi_at)                                   # absolute onsite
        n_atom = dens.mulliken(H_cur, workers)
        n_atom = n_atom + bias_window_atom(dens, H_cur, mu_lo, mu_hi, in_lead,
                                           n_pts=n_window, eta=eta, workers=workers,
                                           kT=kT)

        src = (n_atom - n_neutral) - dop                           # net charge
        if electrode_pin:
            src[mclL] = 0.0
            src[mclR] = 0.0
        pr = pois.solve(src, v_span, phi_prev=phi_screen)
        phi_screen = pr.phi_screen
        phi_new = clamp(pr.phi_atom.copy())

        raw = float(np.abs(phi_new - phi_at).max())
        phi_prev = phi_at
        phi_at = (1 - mixp) * phi_at + mixp * phi_new
        # Trust region on the ACCEPTED move, not on the Poisson step.
        acc = phi_at - phi_prev
        amax = float(np.abs(acc).max())
        if step_cap and amax > step_cap:
            phi_at = phi_prev + acc * (step_cap / amax)
        phi_at = clamp(phi_at)
        dmax = float(np.abs(phi_at - phi_prev).max())

        rms = np.nan
        if n_ref is not None:
            dn_i = (n_atom - np.asarray(n_ref, float))[interior] * 1e3
            rms = float(np.sqrt((dn_i ** 2).mean()))
        history.append(dict(it=it, dmax=dmax, raw=raw, n_tot=float(n_atom.sum()),
                            net_charge=pr.net_charge, pois_residual=pr.residual,
                            interior_rms_me=rms))
        if verbose:
            msg = (f"    V={V:+.3f} it{it:3d} |dphi|={dmax:.2e} V (raw {raw:.2e})"
                   f"  n_tot={n_atom.sum():.3f}  Qnet={pr.net_charge:+.3e}")
            if n_ref is not None:
                msg += f"  interior n rms={rms:.4f} me"
            print(msg, flush=True)
        if dmax < tol:
            break

    return SCFResult(V=float(V), v_span=v_span, Vbi=Vbi, phi=phi_at, n=n_atom,
                     H=H_cur, S=S, phi_n=phi_n, phi_screen=phi_screen,
                     block=b, Ef=Ef, mu_L=mu_L, mu_R=mu_R,
                     layer_of_atom=lay, interior=interior, n_neutral=n_neutral,
                     dmax=dmax, converged=bool(dmax < tol), iters=it + 1,
                     density=dens, history=history)
