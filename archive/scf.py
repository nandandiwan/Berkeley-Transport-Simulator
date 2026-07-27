"""Generic self-consistent NEGF-Poisson iteration utilities.

The Gummel loop in ``run_negf_poisson_scf`` couples a NEGF density evaluator
to a linearised Poisson Newton step. For heavily-doped junctions the
density-vs-phi response is highly non-linear and a naive Newton update can
overshoot and cause the charge residual to grow. This module therefore
supports three layered stabilisations on top of the bare Gummel iteration:

1. **Density (Picard) mixing.** The density that feeds the Poisson source
   is a damped average of the previously accepted density and the latest
   NEGF call. This smooths NEGF noise and eliminates the bare Newton's
   tendency to chase carrier swings on the first few iterations.
2. **Adaptive Picard mix factor.** When the cell-wise charge residual
   ``|rho|_inf`` grows between iterations, ``mix`` is shrunk by
   ``mix_shrink`` (down to ``min_mix``); when it shrinks the factor is
   grown back toward the user-requested value.
3. **Adaptive trust radius.** The maximum allowed potential update
   ``max_phi_step`` is tightened on bad iterations and relaxed on good
   ones. When the trust radius shrinks we also clear the Anderson history
   in the Poisson solver because previous (phi, F) pairs are stale.

All of the new behaviours are opt-in and default to the previous bare
Gummel iteration so existing callers keep working unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional
import time
import numpy as np


def bulk_rho_mask_atoms(
    atom_z_coords: np.ndarray,
    z_junction: float,
    *,
    junction_half_width: float = 8.0,
    contact_exclude_atoms: int = 8,
) -> np.ndarray:
    """Mask for the |rho|_bulk SCF convergence metric.

    Excludes (1) the metallurgical junction strip and (2) ``contact_exclude_atoms``
    from each contact face.  Contact-extension atoms carry irreducible FEM /
    lead-Sigma / edge-pin artifacts; including them makes |rho|_bulk plateau
    at O(1–3 me/atom) even when the interior is self-consistent.
    """
    n_atoms = int(np.asarray(atom_z_coords).size)
    idx = np.arange(n_atoms)
    w = max(0, int(contact_exclude_atoms))
    return (
        (np.abs(np.asarray(atom_z_coords, dtype=float) - float(z_junction))
         > float(junction_half_width))
        & (idx >= w)
        & (idx < n_atoms - w)
    )


@dataclass
class SCFConfig:
    mix: float = 0.2
    max_iter: int = 100
    tol: float = 1.0e-3
    # Optional secondary convergence threshold on the *charge metric*
    # returned by ``set_poisson_inputs`` (e.g. |rho|_bulk in e/atom).
    # When set, the SCF requires BOTH residual < tol AND
    # charge_metric < charge_tol before declaring convergence.  Leaving
    # this ``None`` reproduces the legacy behaviour (residual-only).
    # Recommended: pass a bulk-only |rho| (junction strip excluded) so
    # the metric can actually decay to zero; a global L_inf over all
    # atoms is dominated by the intrinsic n-step at the metallurgical
    # junction and does not asymptote to zero even at SCF fixed point.
    charge_tol: Optional[float] = None
    verbose: bool = True
    adaptive_mix: bool = False
    min_mix: float = 1.0e-3
    max_mix: Optional[float] = None
    mix_shrink: float = 0.5
    mix_growth: float = 1.1
    # Density (Picard) mixing of the Poisson source charge across iterations.
    # ``density_mix`` is the weight of the latest NEGF call when blending
    # against the previously accepted Poisson density. ``density_mix=1.0``
    # disables density mixing (legacy behaviour). ``density_min_mix`` floors
    # the adaptive shrink, and ``density_mix_shrink`` halves it whenever the
    # charge residual grows.
    density_mix: float = 1.0
    density_min_mix: float = 0.05
    density_mix_shrink: float = 0.5
    # Adaptive trust radius for ``solve_poisson_step``. ``max_phi_step`` is
    # the user-requested ceiling; ``trust_shrink`` and ``trust_growth``
    # control how aggressively it is tightened/relaxed across iterations.
    # ``min_phi_step`` floors the trust radius.
    max_phi_step: Optional[float] = None
    min_phi_step: float = 1.0e-4
    trust_shrink: float = 0.5
    trust_growth: float = 1.25
    # Hooks invoked when the charge residual grows by more than the
    # rejection tolerance. The Poisson reset hook should clear any Anderson
    # history so the next step starts from a clean linear-response model.
    reject_grow_factor: float = 1.5
    on_reject: Optional[Callable[[], None]] = None


def run_negf_poisson_scf(config, get_phi_orb, compute_density,
                         set_poisson_inputs, solve_poisson_step,
                         apply_density: Optional[Callable[[dict], dict]] = None,
                         iter_callback: Optional[Callable[[dict], None]] = None):
    """Run a stabilised Gummel loop around caller-provided NEGF/Poisson hooks.

    Hook contract:
      - ``get_phi_orb() -> ndarray``
      - ``compute_density(phi_orb) -> dict`` with at least ``n_atom``,
        ``p_atom``, ``J_atom``
      - ``set_poisson_inputs(density_dict) -> optional charge metric
        (e.g. |rho|_inf, used for adaptation)``
      - ``solve_poisson_step(mix, max_step) -> max potential update``
      - ``apply_density(density_dict) -> blended_density_dict`` (optional)
      - ``iter_callback(state_dict) -> None`` (optional)

    The optional ``apply_density`` hook is responsible for any side effects
    that depend on the *blended* density (e.g. caching the previous
    accepted density for the Picard rule).

    The optional ``iter_callback`` is invoked at the end of every iteration
    with a dictionary of diagnostic state (``iter``, ``residual``, ``charge``,
    ``mix``, ``max_step``, ``rejected``, ``density``). It is intended for
    side effects like dumping per-iteration plots or checkpoints.
    """
    history = {"residual": [], "charge": [], "mix": [], "max_step": []}
    mix = float(config.mix)
    max_mix = config.mix if config.max_mix is None else config.max_mix
    density_mix = float(config.density_mix)
    density_min = float(config.density_min_mix)

    # Adaptive trust radius. ``max_phi_step=None`` keeps the legacy
    # uncapped behaviour; in that mode trust-radius adaptation is a no-op.
    max_step = config.max_phi_step
    base_max_step = max_step
    min_step = float(config.min_phi_step)

    prev_charge = None
    prev_density = None

    def _blend(density_new):
        """Mix the latest NEGF density with the previously accepted one."""
        nonlocal prev_density
        if density_mix >= 1.0 or prev_density is None:
            blended = density_new
        else:
            alpha = density_mix
            blended = {}
            for key, val in density_new.items():
                old = prev_density.get(key)
                if old is None:
                    blended[key] = val
                else:
                    blended[key] = (1.0 - alpha) * np.asarray(old) + alpha * np.asarray(val)
        return blended

    for it in range(config.max_iter):
        t0 = time.time()
        density_new = compute_density(get_phi_orb())
        density_used = _blend(density_new)
        if apply_density is not None:
            density_used = apply_density(density_used) or density_used
        charge_metric = set_poisson_inputs(density_used)

        rejected = False
        if (prev_charge is not None and charge_metric is not None
                and np.isfinite(charge_metric) and prev_charge > 0.0):
            grow_ratio = float(charge_metric) / float(prev_charge)
            if (config.reject_grow_factor > 0.0
                    and grow_ratio > config.reject_grow_factor):
                rejected = True

        # Adaptive mix follows the same rule as the trust radius: only
        # shrink on outright rejection so that minor local |rho| upticks
        # do not throttle a globally-correct Newton direction.
        if config.adaptive_mix and prev_charge is not None and charge_metric is not None:
            if rejected:
                mix = max(config.min_mix, mix * config.mix_shrink)
                density_mix = max(density_min,
                                  density_mix * config.density_mix_shrink)
            elif charge_metric < prev_charge:
                mix = min(max_mix, mix * config.mix_growth)
                density_mix = min(float(config.density_mix),
                                  density_mix / config.density_mix_shrink)
        # Adaptive trust radius. Only shrink on rejection (large charge
        # growth) because |rho|_inf is a *local* metric: a Newton step that
        # globally improves the Poisson residual can still push |rho|_inf
        # up locally for one or two iterations as carriers redistribute.
        # Shrinking on every minor uptick would walk the trust radius into
        # the convergence tolerance and stall the iteration.
        if (max_step is not None and prev_charge is not None
                and charge_metric is not None):
            if rejected:
                max_step = max(min_step, max_step * config.trust_shrink)
                if config.on_reject is not None:
                    config.on_reject()
            elif charge_metric < prev_charge:
                max_step = min(base_max_step, max_step * config.trust_growth)

        residual = float(solve_poisson_step(mix, max_step))

        history["residual"].append(residual)
        history["mix"].append(float(mix))
        if max_step is not None:
            history["max_step"].append(float(max_step))
        if charge_metric is not None:
            history["charge"].append(float(charge_metric))
            prev_charge = float(charge_metric)
        prev_density = {k: np.asarray(v).copy() for k, v in density_used.items()}

        if config.verbose:
            msg = f"  iter {it + 1:3d}  |dphi|={residual:.3e}"
            if charge_metric is not None:
                msg += f"  |rho|={float(charge_metric):.3e}"
            msg += f"  mix={mix:.3e}"
            if density_mix < 1.0:
                msg += f"  dmix={density_mix:.3e}"
            if max_step is not None:
                msg += f"  step<={max_step:.3e}"
            if rejected:
                msg += "  [rej]"
            print(f"{msg}  ({time.time() - t0:.1f}s)")

        if iter_callback is not None:
            iter_callback({
                "iter": it + 1,
                "residual": residual,
                "charge": (None if charge_metric is None
                           else float(charge_metric)),
                "mix": float(mix),
                "max_step": (None if max_step is None else float(max_step)),
                "rejected": bool(rejected),
                "density": density_used,
            })

        if not np.isfinite(residual):
            raise FloatingPointError("SCF residual became non-finite")
        residual_ok = residual < config.tol
        charge_ok = (config.charge_tol is None
                     or charge_metric is None
                     or float(charge_metric) < float(config.charge_tol))
        if residual_ok and charge_ok:
            if config.verbose:
                msg = f"  converged at iter {it + 1}  (|dphi|={residual:.2e}"
                if charge_metric is not None:
                    msg += f", |rho|={float(charge_metric):.2e}"
                msg += ")"
                print(msg)
            break
        if config.verbose and residual_ok and not charge_ok:
            # |dphi| would have triggered legacy convergence; keep going
            # because the user-supplied charge tolerance is not yet met.
            print(f"    [|dphi| < tol but |rho|={float(charge_metric):.2e} "
                  f">= {float(config.charge_tol):.2e}, continuing]")
    return history
