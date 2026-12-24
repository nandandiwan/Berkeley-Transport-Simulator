"""Self-consistent loop between a quantum population and the Poisson equation."""
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from scipy import linalg
from scipy.sparse.linalg import LinearOperator, gmres, lgmres


@dataclass(frozen=True)
class MixingOptions:
    """Potential mixing or a matrix-free Newton–Krylov step."""

    method: str = "anderson"
    fraction: float = .02
    history: int = 12
    step_limit: float = .15           # V, largest change of the potential per iteration
    restart_factor: float = 1.5
    minimum_fraction: float = 1e-4
    anderson_below: float | None = None   # V; above this residual take plain steps along the direction
    backtracking: bool = False           # Anderson: require a decrease in the raw residual 2-norm
    # Interior site cuts enable a local start, joint residual fit and adaptive damping.
    aitken_cuts: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.method not in ("linear", "adaptive", "diis", "anderson", "krylov"):
            raise ValueError("unknown SCF mixing method")
        if not 0 < self.fraction <= 1 or self.history < 1 or self.step_limit <= 0:
            raise ValueError("mixing fraction, history, and step limit must be positive")
        if self.restart_factor < 1 or not 0 < self.minimum_fraction <= 1:
            raise ValueError("restart_factor >= 1 and 0 < minimum_fraction <= 1 are required")
        if self.backtracking and self.method != "anderson":
            raise ValueError("backtracking requires Anderson mixing")
        if self.aitken_cuts is not None:
            if self.method != "anderson" or self.backtracking or self.anderson_below is not None:
                raise ValueError("block Aitken startup requires ordinary Anderson mixing")
            if self.history < 2:
                raise ValueError("block Aitken startup needs a history of at least two fields")
            cuts = np.asarray(self.aitken_cuts)
            if (cuts.ndim != 1 or not cuts.size or cuts.dtype.kind not in 'iu'
                    or cuts[0] <= 0 or np.any(cuts[1:] <= cuts[:-1])):
                raise ValueError("expected strictly increasing interior site cuts")


@dataclass(frozen=True)
class ConvergenceOptions:
    potential_tolerance: float = 1e-4         # V
    poisson_tolerance: float | None = 1e-4    # V; None: same as potential_tolerance
    max_iterations: int = 80

    def __post_init__(self):
        if self.potential_tolerance <= 0 or self.max_iterations < 1:
            raise ValueError("convergence tolerance and max_iterations must be positive")
        if self.poisson_tolerance is not None and self.poisson_tolerance <= 0:
            raise ValueError("poisson_tolerance must be positive")


@dataclass(frozen=True)
class SCFOptions:
    mixing: MixingOptions = field(default_factory=MixingOptions)
    convergence: ConvergenceOptions = field(default_factory=ConvergenceOptions)
    verbose: bool = False


@dataclass(frozen=True)
class SCFState:
    """Result of the fixed-point iteration (potentials are site energy shifts in eV)."""

    potential: np.ndarray
    evaluated_potential: np.ndarray
    observables: object
    converged: bool
    iterations: int
    potential_residual: float
    poisson_residual: float
    history: tuple[dict, ...]
    residual: np.ndarray | None = field(default=None, repr=False)  # target minus evaluated potential


def _diis_step(hist, phi_at, r, max_history):
    """Pulay/Anderson (DIIS) extrapolation over the iteration history.

    `hist` is a list of (phi_i, r_i) pairs the caller owns and mutates in place
    (append here, pop the oldest once over `max_history`).  Returns (phi_bar, r_bar),
    the history-weighted combination minimising ||sum c_i r_i||^2 subject to
    sum c_i = 1 -- the constrained least-squares problem solved via the Lagrange
    condition B c = 1 (B = R R^T), same construction as quatrex's
    `electrostatics/mixer.py` DIIS path (github.com/quatrex/quatrex), itself citing
    Banerjee, Suryanarayana & Pask, Chem. Phys. Lett. 660, 47 (2016).  With one point in
    history this is just (phi_at, r): a plain Picard step, so `mixer="diis"` behaves
    like `mixer="linear"` on the very first iteration.
    """
    hist.append((phi_at.copy(), r.copy()))
    if len(hist) > max_history:
        hist.pop(0)
    m = len(hist)
    if m == 1:
        return hist[0][0].copy(), hist[0][1].copy()
    R = np.stack([h[1] for h in hist])                    # (m, N)
    P = np.stack([h[0] for h in hist])
    B = R @ R.T
    scale = float(np.trace(B)) / m
    B = B + (1e-10 * scale if scale > 0 else 1e-10) * np.eye(m)
    ones = np.ones(m)
    try:
        c = np.linalg.solve(B, ones)
        c = c / c.sum()
    except np.linalg.LinAlgError:
        c = ones / m
    return np.tensordot(c, P, axes=1), np.tensordot(c, R, axes=1)


def _anderson_step(history, potential, direction, fraction, length, *, raw=None):
    """Damped type-II Anderson using residual differences, not normal equations.

    Walker (2011), doi:10.1137/10078356X. SVD discards numerically dependent
    secants; the caller separately checks the next physical residual.
    """
    history.append((potential.copy(), direction.copy(), None if raw is None else raw.copy()))
    del history[:-length]
    proposal = potential+fraction*direction
    if len(history) < 2:
        return proposal
    dx = np.diff(np.stack([item[0] for item in history]), axis=0).T
    dr = np.diff(np.stack([item[1] for item in history]), axis=0).T
    matrix, rhs = dr, direction
    if raw is not None:
        # A screened step can be small even when the physical residual is large.
        # Give both residuals equal relative weight in the least-squares objective.
        scale = np.linalg.norm(direction) / max(np.linalg.norm(raw), 1e-30)
        df = np.diff(np.stack([item[2] for item in history]), axis=0).T
        matrix = np.vstack((dr, scale*df))
        rhs = np.r_[direction, scale*raw]
    try:
        coefficients = linalg.lstsq(matrix, rhs, cond=1e-10, lapack_driver="gelsd")[0]
        accelerated = proposal-(dx+fraction*dr)@coefficients
        if np.all(np.isfinite(accelerated)):
            return accelerated
    except linalg.LinAlgError:
        pass
    del history[:-1]
    return proposal


def _limit_direction(direction, limit):
    magnitude = float(np.max(np.abs(direction)))
    return direction * (limit/magnitude) if magnitude > limit else direction


def _aitken_start(x0, x1, r0, r1, cuts, fraction, fallback):
    """Minimize the predicted raw residual along the first step in each site block."""
    edges = np.r_[0, cuts, x0.size]
    delta = r0.ravel() - r1.ravel()
    cross = np.add.reduceat(r0.ravel()*delta, edges[:-1])
    norm = np.add.reduceat(delta*delta, edges[:-1])
    # Pool neighboring cells to avoid a discontinuous step at a single noisy plane.
    def smooth(a):
        return 2*a + np.r_[0., a[:-1]] + np.r_[a[1:], 0.]

    denom = smooth(norm)
    factor = np.divide(smooth(cross), denom, out=np.ones_like(denom), where=denom > 0)
    factor = np.minimum(factor, 1./fraction)
    scale = np.repeat(factor, np.diff(edges)).reshape(x0.shape)
    return np.where(scale > 1., x0 + scale*(x1-x0), fallback)


def _secant_fraction(anchor, potential, direction, fraction):
    """Fit a scalar inverse to the last change of the screened residual (BB2)."""
    old_potential, old_direction, _ = anchor
    y = (old_direction - direction).ravel()
    den = y @ y
    if den == 0:
        return fraction
    value = (potential - old_potential).ravel() @ y / den
    return float(np.clip(value, fraction, max(fraction, .5)))


def coupled_jacobian(mesh, charge):
    """Schur complement of the Poisson–NEGF linearization for onsite energies.

    The target onsite energy is -phi in eV, so J = I + (dphi/dn)(dn/dU).
    Charge must include every population contribution at fixed terminal bias.
    """
    shape = (len(mesh.coords),)*2
    if charge.shape != shape:
        raise ValueError("charge response must map site energies to site populations")

    def forward(x):
        x = x.ravel()
        return x + mesh.site_response(charge.matvec(x))

    def backward(y):
        y = y.ravel()
        return y + charge.rmatvec(mesh.site_response(y, adjoint=True))

    return LinearOperator(shape, matvec=forward, rmatvec=backward, dtype=float)


def _krylov_step(potential, residual, evaluate, poisson, length, precondition,
                 response_evaluate=None, jacobian=None):
    """Solve (I - dPoisson[n]/dv) step = residual including the moving contacts."""
    probes = 0
    base = residual
    operator = jacobian(potential) if jacobian is not None else None
    if response_evaluate is not None:
        evaluate = response_evaluate
        base = poisson(evaluate(potential)) - potential
        probes += 1

    def action(vector):
        nonlocal probes
        if not np.any(vector):
            return np.zeros_like(vector)
        direction = precondition(vector.reshape(potential.shape))
        if operator is not None:
            probes += 1
            return operator.matvec(direction.ravel())
        scale = np.max(np.abs(direction))
        if scale == 0:
            return np.zeros_like(vector)
        # Fix the perturbation in site eV, independently of GMRES normalization.
        epsilon = 1e-4 / scale
        trial = potential + epsilon*direction
        obs = evaluate(trial)
        if getattr(obs, "scattering", None) is not None:
            raise ValueError("Newton–Krylov probes require a converged deterministic ballistic charge")
        trial_residual = poisson(obs) - trial
        probes += 1
        return ((base - trial_residual) / epsilon).ravel()

    matrix = LinearOperator((potential.size, potential.size), matvec=action, dtype=float)
    width = min(length, potential.size)
    if operator is not None:
        # One unaugmented cycle uses at most width expensive responses.
        # The nonlinear line search checks the actual residual at the new field.
        step, _ = lgmres(matrix, residual.ravel(), rtol=.01, atol=0.,
                         inner_m=width, outer_k=0, maxiter=1)
    else:
        step, _ = gmres(matrix, residual.ravel(), rtol=.15, atol=0., restart=width, maxiter=1)
    return precondition(step.reshape(potential.shape)), probes


def solve_coupled_scf(initial_potential, evaluate, poisson_map, *,
                      options=SCFOptions(), iteration_callback=None, preconditioner=None,
                      response_evaluate=None, jacobian=None):
    """Solve a general quantum-population/Poisson fixed point.

    ``evaluate(potential)`` returns any transport result with a ``population`` and
    ``poisson_map(result)`` returns its unmixed electrostatic potential.  The
    callback contract preserves block-native and matrix-free representations.

    Optional preconditioner(potential, residual, observables) returns a mixing
    direction. Termination and safeguards always use the original Poisson
    residual. Anderson mixing with ``backtracking=True`` measures progress in
    the raw residual 2-norm and retries from the preceding accepted field
    when that norm grows. Convergence still uses the maximum absolute residual.
    For Krylov mixing, jacobian(U) can supply a matrix-free derivative of
    U - poisson_map(evaluate(U)), replacing finite-difference probes.
    """
    mix, conv = options.mixing, options.convergence
    if jacobian is not None and (mix.method != "krylov" or response_evaluate is not None):
        raise ValueError("an analytic Jacobian requires Krylov mixing without difference probes")
    potential = np.asarray(initial_potential, dtype=float).copy()
    if potential.size == 0 or not np.all(np.isfinite(potential)):
        raise ValueError("initial_potential must be a nonempty finite array")
    if mix.aitken_cuts is not None and mix.aitken_cuts[-1] >= potential.size:
        raise ValueError("site cuts must lie inside the potential")
    if preconditioner is not None and not callable(preconditioner):
        raise TypeError("preconditioner must be callable")
    poisson_tolerance = (conv.potential_tolerance if conv.poisson_tolerance is None
                         else conv.poisson_tolerance)
    diis_history, history = [], []
    previous_raw = None
    adaptive_fraction = mix.fraction
    observables = None
    evaluated_potential = potential.copy()
    accepted_residual = raw_residual = np.inf
    converged = False
    best_raw = np.inf
    recovery_fraction = mix.fraction
    minimum_fraction = min(mix.fraction, mix.minimum_fraction)
    anderson_anchor = None
    rejections = 0
    search_anchor = None
    use_preconditioner = preconditioner is not None
    krylov = mix.method == "krylov"

    for iteration in range(1, conv.max_iterations + 1):
        started = perf_counter()
        evaluated_potential = potential.copy()
        observables = evaluate(evaluated_potential)
        quantum_seconds = perf_counter() - started
        poisson_started = perf_counter()
        target = np.asarray(poisson_map(observables), dtype=float)
        poisson_seconds = perf_counter() - poisson_started
        if target.shape != potential.shape or not np.all(np.isfinite(target)):
            raise ValueError("poisson_map must return a finite array matching potential")
        residual = target - potential
        raw_residual = float(np.max(np.abs(residual)))
        poisson_converged = raw_residual < min(conv.potential_tolerance, poisson_tolerance)
        scattering = getattr(observables, "scattering", None)
        quantum_converged = scattering is None or bool(scattering.get("converged", False))
        candidate = poisson_converged and quantum_converged
        residual_norm = float(np.linalg.norm(residual)) if mix.backtracking or krylov else None
        retry = ((mix.backtracking or krylov) and quantum_converged and not candidate
                 and search_anchor is not None and residual_norm >= search_anchor[2])
        direction = residual
        if use_preconditioner and not krylov and not retry and not poisson_converged:
            direction = np.asarray(preconditioner(potential.copy(), residual.copy(), observables))
            if (np.iscomplexobj(direction) or direction.shape != potential.shape
                    or not np.all(np.isfinite(direction))):
                raise ValueError("preconditioner must return a finite real array matching potential")
            direction = np.asarray(direction, dtype=float)
        previous_potential = potential.copy()

        mixer_restarted = False
        local_start = False
        step_rejected = False
        used_fraction = mix.fraction
        stalled = False
        probes = 0
        if poisson_converged:
            proposal = potential
        elif krylov:
            if scattering is not None:
                raise ValueError("Newton–Krylov requires ballistic charge")
            rebuild = retry and response_evaluate is not None and recovery_fraction <= .25*mix.fraction
            if retry and not rebuild:
                previous_potential, step, _, _ = search_anchor
                recovery_fraction *= .5
                step_rejected = True
                stalled = recovery_fraction < minimum_fraction
            else:
                if rebuild:
                    # The coarse derivative failed the exact line search. Rebuild at the accepted field.
                    previous_potential, _, anchor_norm, anchor_residual = search_anchor
                    response_evaluate = None
                else:
                    anchor_norm, anchor_residual = residual_norm, residual
                    anchor_observables = observables
                def precondition(vector):
                    return preconditioner(previous_potential, vector, anchor_observables) if use_preconditioner else vector
                step, probes = _krylov_step(previous_potential, anchor_residual, evaluate, poisson_map,
                                            mix.history, precondition, response_evaluate, jacobian)
                step = _limit_direction(step, mix.step_limit)
                search_anchor = (previous_potential.copy(), step, anchor_norm, anchor_residual)
                recovery_fraction = mix.fraction
            used_fraction = recovery_fraction
            proposal = previous_potential + recovery_fraction*step
        elif mix.backtracking:
            if retry:
                previous_potential, fallback, anchor_norm, anchor_residual = search_anchor
                diis_history.clear()
                mixer_restarted = step_rejected = True
                if use_preconditioner and rejections >= 2:
                    # The approximate Newton direction may fail to yield descent.
                    use_preconditioner = False
                    fallback = _limit_direction(anchor_residual, mix.step_limit)
                    search_anchor = (previous_potential, fallback, anchor_norm, anchor_residual)
                    recovery_fraction = mix.fraction
                    rejections = 0
                else:
                    stalled = rejections > 0 and recovery_fraction <= minimum_fraction
                    recovery_fraction = max(.5*recovery_fraction, minimum_fraction)
                proposal = (potential if stalled else previous_potential+recovery_fraction*fallback)
                if stalled:
                    previous_potential = potential
                rejections += 1
            else:
                if search_anchor is not None and rejections == 0:
                    recovery_fraction = min(mix.fraction, 1.2*recovery_fraction)
                rejections = 0
                # Limit the fallback before halving so each retry moves less.
                fallback = _limit_direction(direction, mix.step_limit)
                search_anchor = (potential.copy(), fallback, residual_norm, residual) if quantum_converged else None
                if mix.anderson_below is not None and raw_residual > mix.anderson_below:
                    diis_history.clear()
                    proposal = potential+recovery_fraction*fallback
                else:
                    proposal = _anderson_step(diis_history, potential.ravel(), fallback.ravel(),
                        recovery_fraction, mix.history).reshape(potential.shape)
            used_fraction = recovery_fraction
        elif mix.method == "anderson" and mix.anderson_below is not None and raw_residual > mix.anderson_below:
            # far from the solution (and with a state-dependent preconditioner) the secant
            # history misleads Anderson: plain damped steps until the residual is small
            diis_history.clear()
            anderson_anchor = None
            proposal = potential+mix.fraction*direction
        elif mix.method == "anderson":
            trial_fraction = None
            if (anderson_anchor is not None and rejections < 2
                    and raw_residual > mix.restart_factor*anderson_anchor[2]
                    and raw_residual >= min(conv.potential_tolerance, poisson_tolerance)):
                previous_potential, previous_direction, _ = anderson_anchor
                diis_history.clear()
                recovery_fraction = max(.5*recovery_fraction, minimum_fraction)
                proposal = previous_potential+recovery_fraction*previous_direction
                mixer_restarted = step_rejected = True
                rejections += 1
            else:
                if rejections >= 2:
                    # two shorter steps from the anchor did not help: continue from here
                    diis_history.clear()
                    mixer_restarted = True
                rejections = 0
                if anderson_anchor is not None and raw_residual < anderson_anchor[2]:
                    recovery_fraction = min(mix.fraction, 1.2*recovery_fraction)
                objective = residual.ravel() if mix.aitken_cuts is not None else None
                trial_fraction = recovery_fraction
                if (objective is not None and anderson_anchor is not None and iteration > 2
                        and diis_history and recovery_fraction == mix.fraction):
                    trial_fraction = _secant_fraction(anderson_anchor, potential, direction, mix.fraction)
                anderson_anchor = (potential.copy(), direction.copy(), raw_residual)
                proposal = _anderson_step(
                    diis_history, potential.ravel(), direction.ravel(), trial_fraction,
                    mix.history, raw=objective,
                ).reshape(potential.shape)
                if (mix.aitken_cuts is not None and iteration == 2
                        and len(diis_history) == 2 and not history[-1]["capped"]):
                    x0, _, r0 = diis_history[0]
                    proposal = _aitken_start(
                        x0.reshape(potential.shape), potential, r0, residual,
                        mix.aitken_cuts, mix.fraction, proposal,
                    )
                    local_start = True
            used_fraction = recovery_fraction if trial_fraction is None else trial_fraction
        elif mix.method == "diis":
            if raw_residual > mix.restart_factor * best_raw:
                # Recover conservatively, but do not keep shrinking improving steps.
                if previous_raw is None or raw_residual > mix.restart_factor * previous_raw:
                    diis_history.clear()
                    recovery_fraction = max(0.5 * recovery_fraction, minimum_fraction)
                    mixer_restarted = True
                    # Compare against this DIIS epoch, not discarded history.
                    best_raw = raw_residual
                proposal = potential + recovery_fraction * direction
            else:
                base, mixed_direction = _diis_step(
                    diis_history, potential.ravel(), direction.ravel(), mix.history)
                proposal = (base + recovery_fraction * mixed_direction).reshape(potential.shape)
            used_fraction = recovery_fraction
        elif mix.method == "adaptive":
            if previous_raw is not None:
                adaptive_fraction = (min(adaptive_fraction * 1.1, mix.fraction)
                                     if raw_residual < previous_raw else
                                     max(adaptive_fraction * 0.5, minimum_fraction))
            proposal = potential + adaptive_fraction * direction
            used_fraction = adaptive_fraction
        elif mix.method == "linear":
            proposal = potential + mix.fraction * direction
        else:
            raise ValueError("mixing method must be linear, diis, anderson, or adaptive")
        previous_raw = raw_residual

        if raw_residual < best_raw:
            best_raw = raw_residual
            if mix.method != "anderson":
                recovery_fraction = min(mix.fraction, 1.2 * recovery_fraction)

        step = proposal - previous_potential
        step_max = float(np.max(np.abs(step)))
        if (mix.method == "diis"
                and step_max < min(conv.potential_tolerance, 1e-3 * mix.fraction * raw_residual)
                and raw_residual >= poisson_tolerance):
            diis_history.clear()
            recovery_fraction = max(recovery_fraction, minimum_fraction)
            step = recovery_fraction * direction
            used_fraction = recovery_fraction
            step_max = float(np.max(np.abs(step)))
            mixer_restarted = True
        capped = step_max > mix.step_limit
        if capped:
            step *= mix.step_limit / step_max
        accepted_residual = float(np.max(np.abs(step)))
        if poisson_converged:
            # The evaluated state already satisfies Poisson; do not extrapolate away.
            # If SCBA is unfinished, keep this potential and continue its inner iteration.
            step = np.zeros_like(step)
            accepted_residual = 0.0

        record = dict(
            iteration=iteration,
            accepted_residual=accepted_residual,
            poisson_residual=raw_residual, residual_site=int(np.argmax(np.abs(residual))), capped=capped,
            mixer_restarted=mixer_restarted,
            step_rejected=step_rejected,
            quantum_converged=quantum_converged,
            mixing_fraction=used_fraction,
            quantum_seconds=quantum_seconds, poisson_seconds=poisson_seconds,
            iteration_seconds=perf_counter() - started)
        integration = getattr(observables, "integration", None)
        if mix.aitken_cuts is not None:
            record["local_start"] = local_start
        if mix.backtracking or krylov:
            record.update(poisson_residual_l2=residual_norm, backtracking_stalled=stalled,
                          preconditioned_proposal=use_preconditioner)
        if krylov:
            record["krylov_probes"] = probes
        if integration is not None:
            record["charge_integration"] = dict(integration)
        history.append(record)
        if options.verbose:
            print(f"    it={iteration:03d} step {accepted_residual:.3e} V "
                  f"Poisson residual {raw_residual:.3e} V", flush=True)
        accepted_potential = (previous_potential if candidate else
                              previous_potential + step)
        state = SCFState(
            potential=accepted_potential.copy(),
            evaluated_potential=evaluated_potential.copy(),
            observables=observables, converged=bool(candidate),
            iterations=iteration, potential_residual=accepted_residual,
            poisson_residual=raw_residual,
            history=tuple(dict(item) for item in history), residual=residual.copy())
        if iteration_callback is not None:
            iteration_callback(state)
        if candidate:
            converged = True
            potential = previous_potential
            break
        if stalled:
            break
        if iteration < conv.max_iterations:
            potential = previous_potential + step

    return SCFState(
        potential=potential.copy(),
        evaluated_potential=evaluated_potential.copy(),
        observables=observables, converged=converged,
        iterations=len(history), potential_residual=accepted_residual,
        poisson_residual=raw_residual,
        history=tuple(dict(item) for item in history), residual=residual.copy())
