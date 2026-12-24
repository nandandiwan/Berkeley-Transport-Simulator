"""Interleaved Born and electrostatic updates on a fixed energy grid."""
from time import perf_counter

import numpy as np

from .._runtime import single_threaded_blas
from ..electrons.scattering import SCBA
from ..electrons.scf import SCFOptions, solve_coupled_scf
from .device import ModePopulation


@single_threaded_blas
def solve_scattering_scf(model, solver, initial, poisson_map, *, reservoir_shifts,
                         options=SCFOptions(), mixing=.7, tolerance=1e-5,
                         current_rtol=1e-3, current_atol=1e-14,
                         max_born_steps=1, audit_ladders=False, iteration_callback=None,
                         born_callback=None, ballistic_reference=False, **quadrature):
    """Solve electron SCBA and Poisson with fixed semiconductor reservoirs.

    The contour ends in the gap. The fixed SCBA grid supplies all mobile
    electrons and must cover their occupied spectrum throughout the solve.
    Current tolerances apply to the entire device in amperes. When allowed
    multiple Born steps, tighten the inner target as the field settles.
    Intermediate targets never relax acceptance.

    With ballistic_reference, start from the finite-bias ballistic population
    and add scattered minus ballistic lesser charge on the same SCBA grid.
    Quadrature options then specify the ballistic reference, including an
    optional split contour. Terminal currents always come from SCBA.
    """
    if not isinstance(max_born_steps, int) or max_born_steps < 1:
        raise ValueError("max_born_steps must be a positive integer")
    if not 0 < mixing <= 1 or min(tolerance, current_rtol, current_atol) <= 0:
        raise ValueError("invalid Born mixing or convergence tolerances")
    if options.mixing.method == "krylov" or options.mixing.backtracking:
        raise ValueError("line searches require a stateless population map")
    if solver.n != model.layers or not np.array_equal(solver.w, model.w):
        raise ValueError("incompatible device and scattering solver")
    if audit_ladders and solver.shift % 2:
        raise ValueError("independent subgrids require an even phonon stride")
    last = filled = baseline = None
    previous_pass = False
    inner_target = .02

    def project(rho):
        sites = np.einsum("lij,sji->ls", rho, model.P, optimize=True)
        return model.degeneracy*sites.real.ravel()

    def report(state):
        nonlocal inner_target
        inner_target = max(tolerance, min(.02, .5*state.poisson_residual))
        if iteration_callback is not None:
            iteration_callback(state)

    def evaluate(v):
        nonlocal last, filled, previous_pass, baseline
        start = perf_counter()
        same = np.array_equal(last, v)
        if not same:
            last = v.copy()
            solver.hs = model.hamiltonians(model._shape(v))
            mus = (model.neutral_mu, model.neutral_mu)
            if ballistic_reference:
                mus = (solver.mu_left, solver.mu_right)
                if not np.isclose(solver.kt, model.kt, rtol=1e-12, atol=0):
                    raise ValueError("ballistic and SCBA temperatures must match")
                if baseline is None:
                    leads = model.hamiltonians(np.asarray(reservoir_shifts))
                    left, right = model.lead_self_energies(
                        solver.E+1j*model.eta, leads, grid="scattering")
                    baseline = SCBA(solver.hs, model.w, left, right, [None]*model.layers,
                                    solver.E, *mus, model.kt, workers=solver.workers)
                baseline.hs = solver.hs
                baseline.solve(split=audit_ladders)
            filled = model.population(*mus, v, reservoir_shifts=reservoir_shifts, **quadrature)
        # An extra sweep at a held field verifies a candidate independently.
        limit = 1 if same and previous_pass else max_born_steps
        for count in range(1, limit+1):
            if audit_ladders and same and previous_pass:
                solver.solve(split=True)
            else:
                solver.solve()
            if born_callback is not None:
                born_callback(solver)
            change = solver.update(mixing)
            if change < inner_target:
                break
        rho = solver.rho_lesser
        difference = solver.rho_difference
        if baseline is not None:
            rho = rho - baseline.rho_lesser
            if difference is not None:
                difference = difference - baseline.rho_difference
        currents = solver.currents()
        left = model.amperes(currents["left"])
        right = -model.amperes(currents["right"])
        flux = np.r_[left, model.amperes(solver.J.sum(axis=1)*solver.de), right]
        mismatch = float(np.ptp(flux))
        balanced = mismatch <= current_atol+current_rtol*max(abs(left), abs(right))
        passed = bool(change < tolerance and balanced)
        info = dict(converged=passed and same and previous_pass, change=change, born_steps=count,
                    retarded=solver.retarded_residual, lesser=solver.lesser_residual,
                    current_A=float(left), right_A=float(right), spread_A=mismatch)
        if baseline is not None:
            info["ballistic_grid_A"] = model.amperes(baseline.currents()["left"])
            info["ballistic_reference_A"] = model.amperes(filled.current_integral_eV or 0.)
        previous_pass = passed
        return ModePopulation(filled.population+project(rho), currents["left"],
                              perf_counter()-start, scattering=info,
                              split_delta_n=None if difference is None else project(difference))

    return solve_coupled_scf(initial, evaluate, poisson_map, options=options,
                             iteration_callback=report)
