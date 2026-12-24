"""Adaptive quadrature for local scattering with one dispersionless optical energy."""
from collections import deque
from dataclasses import dataclass

import numpy as np


NATIVE_FLUX_ATOL = 1e-12


def _relative_flux_error(error, source, atol):
    if np.ndim(atol) or np.asarray(atol).dtype.kind not in "iuf" or not np.isfinite(atol) or atol < 0:
        raise ValueError("expected a nonnegative finite flux tolerance")
    return np.maximum(error - atol, 0.) / np.maximum(abs(source), 1e-30)


def _ladder_errors(flux, atol):
    x = np.asarray(flux)
    if (x.ndim != 2 or x.shape[0] < 2 or not x.shape[1] or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all()):
        raise ValueError("expected finite real bond currents for each offset")
    x = x.astype(float, copy=False)
    return _relative_flux_error(np.ptp(x, axis=0), x[0], atol)


def ladder_spread(flux, *, atol=NATIVE_FLUX_ATOL):
    """Worst conservation error after summing replicas within each offset.

    Supply (bonds, offsets), source first, with both terminals oriented in the
    same direction. The default roundoff allowance is in dimensionless SCBA
    spectral flux per spin. Scale it explicitly for other current units.
    """
    return float(np.max(_ladder_errors(flux, atol)))


@dataclass(frozen=True)
class LadderGrid:
    """Integrate the offset in one phonon period, repeating each weight on all replicas.

    A panel has five uniformly spaced offsets. Boole's rule uses positive
    weights and reuses all five after bisection. The two endpoint columns
    are one-sided limits of a finite energy window and are solved separately.
    """
    period: float
    edges: tuple = (0., 1.)

    def __post_init__(self):
        e = np.asarray(self.edges, float)
        if (not np.isfinite(self.period) or self.period <= 0 or e.ndim != 1 or len(e)<2
                or e[0] != 0 or e[-1] != 1 or not np.isfinite(e).all() or (np.diff(e)<=0).any()):
            raise ValueError("need a positive phonon period and increasing edges from 0 to 1")
        object.__setattr__(self, "edges", tuple(e))

    @property
    def offsets(self):
        left, right = np.asarray(self.edges[:-1]), np.asarray(self.edges[1:])
        steps = (right-left)/4
        return np.r_[(left[:, None]+steps[:, None]*np.arange(4)).ravel(), 1.]

    @property
    def weights(self):
        weights = np.zeros(4*(len(self.edges)-1)+1)
        widths = np.diff(self.edges)*self.period
        for k, factor in enumerate((7,32,12,32,7)):
            weights[k:k+4*len(widths):4] += widths*(factor/90)
        return weights

    def integrate(self, values):
        """Values have already been summed over the phonon replicas."""
        values = np.asarray(values)
        if values.ndim == 0 or len(values) != len(self.offsets) or not np.isfinite(values).all():
            raise ValueError("need a finite value for each offset")
        return np.tensordot(self.weights, values, axes=1)

    def defects(self, values):
        """Local difference between Boole and composite Simpson, for refinement priority."""
        x = np.asarray(values)
        if x.ndim == 0 or len(x) != len(self.offsets) or not np.isfinite(x).all():
            raise ValueError("need a finite value for each offset")
        widths = np.diff(self.edges).reshape((-1,)+(1,)*(x.ndim-1))
        return (self.period/180)*widths*(-x[:-1:4]+4*x[1::4]-6*x[2::4]+4*x[3::4]-x[4::4])

    def refine(self, scores=None, *, count=None):
        """Bisect panels in decreasing priority. With no scores, refine every panel."""
        e = np.asarray(self.edges)
        if scores is None:
            if count is not None:
                raise ValueError("need scores for selective refinement")
            ids = np.arange(len(e)-1)
        else:
            scores = np.asarray(scores, float)
            if (scores.shape != (len(e)-1,) or not np.isfinite(scores).all()
                    or np.any(scores<0) or not isinstance(count, (int,np.integer)) or not 0<count<len(e)):
                raise ValueError("need one nonnegative score per panel and a valid count")
            ids = np.argsort(-scores, kind="stable")[:count]
        return LadderGrid(self.period, tuple(np.sort(np.r_[e, (e[ids]+e[ids+1])/2])))


def ladder_energies(lower, upper, period, offsets):
    """Return replica-major energies for one batch of offsets in [0, 1]."""
    t = np.asarray(offsets, float)
    if (not np.isfinite([lower, upper, period]).all() or period <= 0 or t.ndim != 1
            or not t.size or not np.isfinite(t).all() or t[0]<0 or t[-1]>1 or (np.diff(t)<=0).any()):
        raise ValueError("invalid window or ladder offsets")
    n = round((upper-lower)/period)
    if n < 2 or abs(upper-lower-n*period)>1e-12:
        raise ValueError("choose a window spanning whole phonon periods")
    if t[0]==0 and t[-1]==1:
        raise ValueError("solve the two one-sided limits in separate batches")
    return (lower + period*(np.arange(n)[:,None] + t)).ravel()


def _oscillating(sc, change, history):
    """Watch the lesser and retarded target magnitudes at the worst energy."""
    history.append((change, np.stack(sc._ladder_scales)))
    if len(history) < 5 or change < .5*history[0][0]:
        return False
    j = np.argmax(sc.energy_residual)
    steps = np.diff([scales[:, j] for _, scales in history], axis=0)
    return bool(np.any(np.all(steps[1:]*steps[:-1] < 0., axis=0)))


def settle_ladders(sc, *, tolerance=1e-5, spread_limit=.001, iterations=80, callback=None,
                   damping_fallback=False, selective_continuity=False):
    """Settle the local Born terms and recheck the fixed point on the complete grid.

    During iteration only refresh energies whose self-energies are changing.
    With selective continuity, once the Born residual passes, revisit all
    phonon replicas of each offset that still fails current conservation.
    Always confirm the residual with every Green function recomputed together.
    Optional half mixing starts if four alternating unit steps fail to halve
    the residual. It consumes the remaining budget with dense Born updates.
    """
    if sc.ladder_weights is None or sc.interfaces:
        raise ValueError("expected local scattering on complete optical ladders")
    width = len(sc.ladder_weights)
    active = None
    sc.converged = False
    history = deque(maxlen=5)
    damped = False
    repairing = False
    for i in range(iterations):
        sc.solve(active=active)
        # Only complete sweeps can converge and need rollback. The first unit
        # step establishes the target at every energy before sparse updates.
        previous = (sc.sig_r.copy(), sc.sig_l.copy()) if active is None else None
        mixing = .5 if damped else (.75 if i<2 else 1.)
        change = sc.update(mixing, sparse=active is not None and i>=3 and not damped)
        spread = None
        if active is None or repairing:
            flux = np.vstack((sc.iL, sc.J, -sc.iR)).reshape(sc.n+1, -1, width).sum(1)
            error = _ladder_errors(flux, NATIVE_FLUX_ATOL)
        if active is None:
            spread = float(error.max())
            if change < tolerance and spread < spread_limit:
                sc.sig_r, sc.sig_l = previous
                sc._ladder_scales = None
                sc.converged = True
        if callback is not None:
            callback(sc, i+1, change, spread, len(sc.E) if active is None else int(active.sum()))
        if sc.converged:
            return sc
        del previous
        if (selective_continuity and (active is None or repairing)
                and change < tolerance and i+2 < iterations):
            failed = error >= spread_limit
            if failed.any() and not failed.all():
                active = np.tile(failed, len(sc.E)//width)
                repairing = True
                continue
        repairing = False
        if damping_fallback and mixing == 1. and _oscillating(sc, change, history):
            damped = True
            active = None
            continue
        mask = sc.energy_residual > tolerance*.2
        active = None if change < tolerance or mask.all() else mask
    raise RuntimeError("optical ladders did not reach a fully checked Born fixed point")


@dataclass
class LadderIntegral:
    grid: LadderGrid
    charge: np.ndarray
    flux: np.ndarray
    charge_defect: np.ndarray
    flux_defect: np.ndarray
    scores: np.ndarray

    def relative_flux_error(self, delta, *, flux_atol=0.):
        """Compare a bondwise current change in the units of the integrated flux."""
        delta = np.asarray(delta)
        if delta.shape != self.flux.shape or not np.isfinite(delta).all():
            raise ValueError("expected one finite current change per bond")
        return float(np.max(_relative_flux_error(np.max(abs(delta)), self.flux[0], flux_atol)))

    def check(self, site_response, *, field_tol=1e-4, current_tol=.01, spread_tol=.001,
              flux_atol=0.):
        """Compare quadrature rules with an optional floor in integrated current units."""
        shift = np.asarray(site_response(self.charge_defect))
        if shift.shape != self.charge.shape or not np.isfinite(shift).all():
            raise ValueError("expected one finite Poisson response per site")
        peak = float(np.max(np.abs(shift)))
        current = self.relative_flux_error(self.flux_defect, flux_atol=flux_atol)
        spread = ladder_spread(self.flux[:, None], atol=flux_atol)
        return dict(field_change=peak, peak_site=int(np.argmax(abs(shift))),
                    current_change=current, spread=spread,
                    passed=peak<field_tol and current<current_tol and spread<spread_tol)


def integrate_samples(grid, charge, flux):
    """Use spatial errors to mark panels. Never cancel different sites when ranking."""
    charge, flux = np.asarray(charge), np.asarray(flux)
    if (charge.ndim != 2 or flux.ndim != 2 or not charge.shape[1] or flux.shape[1]<2
            or not np.isrealobj(charge) or not np.isrealobj(flux)):
        raise ValueError("need real site charges and bond currents per offset")
    n = grid.integrate(charge)
    i = grid.integrate(flux)
    dn = grid.defects(charge)
    di = grid.defects(flux)
    # Refine using both integrated absolute error and local maxima. An
    # electrostatic decision always uses the actual Poisson response.
    def relative(errors, values):
        return np.max(abs(errors), axis=1)/max(np.max(abs(values)), 1e-30)
    scores = np.maximum(relative(dn,n), relative(di,i))
    scores = np.maximum(scores, np.sum(abs(dn),axis=1)/max(np.sum(abs(n)),1e-30))
    return LadderIntegral(grid,n,i,dn.sum(0),di.sum(0),scores)


def adaptive_ladders(sample, period, site_response, *, initial_panels=8, max_panels=64,
                     batch_size=16, field_tol=1e-4, current_tol=.01, callback=None,
                     site_adjoint=None, flux_atol=0.):
    """Integrate fixed-field charge and flux, then audit on fresh points.

    sample(offsets) returns two real arrays (offset, site) and (offset, bond)
    summed over phonon replicas without energy weights. Cache only for this
    field. A candidate must pass another bisection of *every* panel before
    returning. This checks consistency within the chosen energy window.
    flux_atol is an absolute tolerance in integrated current units.
    The optional callback receives the integral and diagnostics at each level.
    With a Poisson adjoint, also check the sum of absolute panel errors at
    the peak site, so large contributions with opposite signs cannot cancel.
    """
    if (any(not isinstance(x, (int, np.integer)) for x in (initial_panels,max_panels,batch_size))
            or not 1 <= initial_panels <= max_panels or batch_size<1
            or not np.isfinite([field_tol,current_tol]).all() or field_tol<=0 or current_tol<=0):
        raise ValueError("invalid quadrature limits")
    grid = LadderGrid(period,tuple(np.linspace(0,1,initial_panels+1)))
    cache = {}
    rows = {}
    previous = None
    history = []
    while True:
        t = grid.offsets
        missing = [v for v in t if v not in cache]
        while missing:
            count = min(batch_size,len(missing))
            if missing[0]==0 and missing[count-1]==1:
                count -= 1
            batch = np.array(missing[:count])
            del missing[:count]
            n,i = sample(batch)
            cache.update(zip(batch,zip(n,i,strict=True),strict=True))
        n,i = map(np.stack,zip(*(cache[v] for v in t)))
        result = integrate_samples(grid,n,i)
        check = result.check(site_response, field_tol=field_tol, current_tol=current_tol,
                             flux_atol=flux_atol)
        if site_adjoint is not None:
            site = check["peak_site"]
            if site not in rows:
                seed = np.zeros_like(result.charge)
                seed[site] = 1.
                row = np.asarray(site_adjoint(seed))
                if row.shape != seed.shape or not np.isrealobj(row) or not np.isfinite(row).all():
                    raise ValueError("invalid Poisson adjoint")
                rows[site] = row
            panels = grid.defects(n @ rows[site])
            if not np.isclose(abs(panels.sum()),check["field_change"],atol=1e-8,rtol=1e-4):
                raise ValueError("Poisson response and adjoint disagree")
            total = float(np.sum(abs(panels)))
            check["absolute_panel_sum"] = total
            check["passed"] = check["passed"] and total < field_tol
            if total > 0:
                result.scores += abs(panels)/total * result.scores.max()
        accepted = False
        if previous is not None:
            shift = np.asarray(site_response(result.charge-previous.charge))
            if shift.shape != result.charge.shape or not np.isfinite(shift).all():
                raise ValueError("invalid audit response")
            peak = float(np.max(abs(shift)))
            current = result.relative_flux_error(result.flux-previous.flux, flux_atol=flux_atol)
            check.update(audit_field=peak,audit_current=current)
            accepted = check["passed"] and peak < field_tol and current < current_tol
        history.append(dict(offsets=len(t),accepted=accepted,**check))
        if callback is not None:
            callback(result, history[-1].copy())
        if accepted:
            return result, history
        panels = len(grid.edges)-1
        previous = result if check["passed"] else None
        count = panels if previous is not None else min(max_panels-panels, (panels+3)//4)
        if count < 1 or panels+count>max_panels:
            raise RuntimeError(f"ladder refinement exhausted its budget before a passing audit: {history[-1]}")
        grid = grid.refine(result.scores,count=count)
