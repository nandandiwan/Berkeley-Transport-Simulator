"""Nested positive quadrature for a phonon ladder with narrow resonances."""
from dataclasses import dataclass

import numpy as np

from .ladders import LadderGrid, LadderIntegral


def _bisect(x):
    x = np.asarray(x)
    return np.sort(np.r_[x, x[:-1] + 0.5 * np.diff(x)])


def _fit(matrix, moments, prior):
    """Positive weighted least-change rule. Request more nodes if infeasible."""
    size = np.max(abs(matrix), axis=1)
    if np.any(size == 0) or np.any(prior <= 0):
        return None
    matrix, moments = matrix / size[:, None], moments / size
    floor = 1e-3 * prior
    scale = np.sqrt(prior)
    free = np.ones(len(prior), dtype=bool)
    for _ in range(len(prior)):
        w = np.where(free, prior, floor)
        a = matrix[:, free] * scale[free]
        change = np.linalg.lstsq(a, moments - matrix @ w, rcond=1e-13)[0]
        w[free] += change * scale[free]
        if np.any(w < floor):
            free[np.argmin((w - floor) / scale)] = False
            continue
        if np.allclose(matrix @ w, moments, rtol=2e-10, atol=1e-14):
            return w
        break
    return None


def _moments(nodes, left, right, poles, order):
    """Mean values over one panel of polynomials and even/odd pole shapes."""
    length = right - left
    x = 2 * (nodes - left) / length - 1
    matrix = list(np.polynomial.legendre.legvander(x, 4).T)
    moments = [1.0, 0.0, 0.0, 0.0, 0.0]
    prior = np.diff(np.r_[-1.0, (x[1:] + x[:-1]) / 2, 1.0]) / 2
    for c, width in poles:
        u = (nodes - c) / width
        even = 1 / (1 + u * u)
        matrix.extend([even, u * even])
        a, b = left - c, right - c
        moments.extend(
            [
                width / length * np.arctan2(width * length, width**2 + a * b),
                width / length * np.log(np.hypot(b, width) / np.hypot(a, width)),
            ]
        )
        # Higher powers also match derivatives with respect to the pole
        # position and width. This reduces sensitivity to the initial guess.
        if left - 4 * width <= c <= right + 4 * width and 10 * width < length:
            q = np.array([a, b]) / width
            v = 1 / (1 + q * q)
            for power in range(2, order + 1):
                k = 2 * (power - 1)
                matrix.extend([even**power, u * even**power])
                moments.extend(
                    [
                        ((k - 1) * moments[-2] + width / length * np.diff(q * v ** (power - 1))[0]) / k,
                        -width / length * np.diff(v ** (power - 1))[0] / k,
                    ]
                )
        prior = np.minimum(prior, np.maximum(abs(nodes - c), width) / length)
    return np.array(matrix), np.array(moments), prior


def _panel(left, right, poles, retained):
    base = _bisect(_bisect([left, right]))
    # Ordinary panels keep Boole and the embedded composite Simpson rule.
    if not len(poles) and np.isin(retained, base).all():
        return base, np.array([7, 32, 12, 32, 7]) / 90, np.array([-1, 4, -6, 4, -1]) / 180
    probes = []
    for c, w in poles:
        if c < 0 or c > 1:
            # At an outside pole only its tail is visible. Start at the
            # nearest endpoint and resolve the distance to the complex pole.
            edge = left if c < 0 else right
            scale = np.copysign(np.hypot(edge - c, w), edge - c)
            probes.append(edge + scale * np.array([0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]))
            continue
        scale = max(w, left - c, c - right)
        probe = np.array([-16.0, -4.0, -1.0, 0.0, 1.0, 4.0, 16.0])
        if min(c - left, right - c) < 16 * w:
            probe = _bisect(probe)
        probes.append(c + scale * probe)
    extras = np.concatenate([np.empty(0), *probes])
    extras = extras[(extras >= left) & (extras <= right)]
    base = _bisect(base)
    # Avoid coincident floating-point energies when a pole lands on a dyadic node.
    accepted = np.unique(np.r_[base, retained])
    margin = 64 * np.finfo(float).eps
    extras = np.unique(extras)
    index = np.searchsorted(accepted, extras).clip(1, len(accepted) - 1)
    useful = (extras - accepted[index - 1] > margin) & (accepted[index] - extras > margin)
    extras = np.unique(np.r_[retained, extras[useful & (np.diff(extras, prepend=-1) > margin)]])
    for level in range(3):
        if level == 2:
            base = _bisect(base)
        if level:
            extras = _bisect(np.unique(np.r_[left, extras, right]))
        t = np.unique(np.r_[base, extras])
        for order in (3, 2, 1):
            matrix, moments, prior = _moments(t, left, right, poles, order)
            high = _fit(matrix, moments, prior)
            if high is None:
                continue
            # Drop P4 and bias the embedded cubic rule toward alternating nodes.
            mask = np.arange(len(moments)) != 4
            prior[1::2] *= 0.1
            low = _fit(matrix[mask], moments[mask], prior)
            if low is not None:
                return t, high, high - low
    raise ArithmeticError("cannot fit a positive pole quadrature on this panel")


@dataclass(frozen=True)
class _Panel:
    section: slice
    weights: np.ndarray
    defect: np.ndarray


def _line_shapes(poles):
    """An interior ladder resonance can contribute on both sides of an offset seam."""
    centers, widths = poles.T
    # Even a narrow tail many widths from the seam matters if it fits
    # between two background samples on the other side of the seam.
    radius = np.maximum(16 * widths, 1 / 32)
    left = poles[1 - centers <= radius] - [1.0, 0.0]
    right = poles[centers <= radius] + [1.0, 0.0]
    return np.unique(np.vstack([poles, left, right]), axis=0)


class PoleGrid:
    """Integrate optical replicas using pole centers and HWHMs in units of one period.

    Poles guide the nodes and weights only. Every offset is evaluated using
    the supplied spectrum. The positive rules integrate an unknown mixture
    of Lorentzian and dispersive terms plus a smooth background near each
    pole. The independent variable is an offset in [0, 1], with distinct
    one-sided endpoints. Quadrature weights have the units of period.
    """

    def __init__(self, period, poles, edges=(0.0, 1.0), *, retained=()):
        background = LadderGrid(period, edges)
        self.period, self.edges = background.period, background.edges
        seeds = np.asarray(poles, dtype=float)
        if not seeds.size:
            seeds = np.empty((0, 2))
        if (
            seeds.ndim != 2
            or seeds.shape[1] != 2
            or not np.isfinite(seeds).all()
            or np.any((seeds[:, 0] < 0) | (seeds[:, 0] > 1))
            or np.any(seeds[:, 1] <= 0)
        ):
            raise ValueError("expected (normalized offset, positive half-width) pairs")
        self.poles = np.unique(seeds, axis=0)
        # Translate the quadrature basis only. Each endpoint still gets its
        # own evaluation of the actual finite set of phonon partners.
        self._shapes = _line_shapes(self.poles)
        retained = np.asarray(retained, dtype=float)
        if (
            retained.ndim != 1
            or not np.isfinite(retained).all()
            or np.any((retained < 0) | (retained > 1))
        ):
            raise ValueError("invalid retained offsets")
        panels, offsets = [], [0.0]
        for left, right in zip(self.edges[:-1], self.edges[1:]):
            h = right - left
            centers, widths = self._shapes.T
            distance = np.maximum(left - centers, centers - right)
            active = distance <= 4 * widths
            # Distant tails are smooth. Fit the nearest one to avoid nearly
            # dependent moment constraints from several neighboring modes.
            tails = np.flatnonzero(~active & (distance < h))
            if tails.size:
                active[tails[distance[tails].argmin()]] = True
            # A cluster outside the panel gives nearly identical smooth
            # moments. Keep the nearest tails on either side and all peaks.
            for side in (centers < left, centers > right):
                ids = np.flatnonzero(active & side & (distance > h / 8))
                if len(ids) > 2:
                    order = np.argsort(np.hypot(distance[ids], widths[ids]))
                    active[ids[order[2:]]] = False
            # Once the entire interval is much narrower than the pole,
            # a polynomial resolves it and rational moments lose rank.
            nearby = self._shapes[active & (widths <= 4 * h)]
            keep = retained[(retained >= left) & (retained <= right)]
            nodes, w, d = _panel(left, right, nearby, keep)
            section = slice(len(offsets) - 1, len(offsets) - 1 + len(nodes))
            panels.append(_Panel(section, period * h * w, period * h * d))
            offsets.extend(nodes[1:])
        self.panels = tuple(panels)
        self.offsets = np.asarray(offsets)
        self.weights = np.zeros(len(self.offsets))
        for p in self.panels:
            self.weights[p.section] += p.weights
        if np.any(np.diff(self.offsets) <= 0) or np.any(self.weights <= 0):
            raise ArithmeticError("offsets cannot be resolved in floating point")

    def state(self):
        return dict(
            pole_period=self.period,
            pole_centers_widths=self.poles,
            pole_edges=np.array(self.edges),
            pole_offsets=self.offsets,
            pole_shapes=self._shapes,
        )

    @classmethod
    def from_state(cls, saved):
        grid = cls(
            float(saved["pole_period"]),
            saved["pole_centers_widths"],
            saved["pole_edges"],
            retained=saved["pole_offsets"],
        )
        if not np.array_equal(grid._shapes, saved.get("pole_shapes", grid.poles)):
            raise ValueError("inconsistent pole shapes at the ladder endpoints")
        if not np.array_equal(grid.offsets, saved["pole_offsets"]):
            raise ValueError("inconsistent saved quadrature nodes")
        return grid

    def with_poles(self, extra):
        added = np.asarray(extra, float)
        if not added.size:
            return self
        return PoleGrid(self.period, np.vstack([self.poles, added]), self.edges, retained=self.offsets)

    def _values(self, values):
        x = np.asarray(values)
        if x.ndim == 0 or len(x) != len(self.offsets) or not np.isfinite(x).all():
            raise ValueError("need a finite value for each offset")
        return x

    def integrate(self, values):
        return np.tensordot(self.weights, self._values(values), axes=1)

    def defects(self, values):
        x = self._values(values)
        return np.stack([np.tensordot(p.defect, x[p.section], axes=1) for p in self.panels])

    def refine(self, scores=None, *, count=None):
        """Bisect selected background panels and the inner pole probes on them."""
        refined = LadderGrid(self.period, self.edges).refine(scores, count=count)
        new = np.setdiff1d(refined.edges, self.edges)
        selected = np.searchsorted(self.edges, new) - 1
        extra = [self.offsets]
        for j in selected:
            t = self.offsets[self.panels[j].section]
            mid = t[:-1] + np.diff(t) / 2
            for c, width in self._shapes:
                if width > t[-1] - t[0]:
                    continue
                near = np.flatnonzero(abs(mid - c) <= 16 * width)
                # Rank by the exact Lorentzian area of each gap. Cap the
                # number of new probes per pole, even after repeated splits.
                angle = np.diff(np.arctan((t - c) / width))
                prominent = np.argsort(-angle[near], kind="stable")[:6]
                extra.append(mid[near[prominent]])
        refined = PoleGrid(self.period, self.poles, refined.edges, retained=np.concatenate(extra))
        # A tail panel can turn into two ordinary panels whose nine nodes
        # are all old. An audit needs new information on that interval too.
        new = np.setdiff1d(refined.offsets, self.offsets)
        counts, _ = np.histogram(new, bins=self.edges)
        stale = selected[counts[selected] == 0]
        if not len(stale):
            return refined
        extra = [_bisect(self.offsets[self.panels[j].section]) for j in stale]
        return PoleGrid(
            self.period, self.poles, refined.edges, retained=np.concatenate([refined.offsets, *extra])
        )


def integrate_cached(grid, samples):
    """Integrate {offset: (site charges, bond currents)} one panel at a time."""
    n, i, dn, di = [0.0] * 4
    peak, total, bond = [], [], []
    for p in grid.panels:
        # A dense pole cluster can contain hundreds of large site arrays.
        # Bound the temporary matrix while accumulating the complete panel defect.
        a, b = 0.0, 0.0
        offsets = grid.offsets[p.section]
        for start in range(0, len(offsets), 16):
            block = slice(start, start + 16)
            pairs = (samples[t] for t in offsets[block])
            charge, flux = map(np.stack, zip(*pairs, strict=True))
            if (
                charge.ndim != 2
                or not charge.shape[1]
                or flux.ndim != 2
                or flux.shape[1] < 2
                or not np.isrealobj(charge)
                or not np.isrealobj(flux)
                or not np.isfinite(charge).all()
                or not np.isfinite(flux).all()
            ):
                raise ValueError("expected finite real site charges and bond currents")
            n += p.weights[block] @ charge
            i += p.weights[block] @ flux
            a += p.defect[block] @ charge
            b += p.defect[block] @ flux
            del charge, flux
        dn += a
        di += b
        peak.append(abs(a).max())
        total.append(abs(a).sum())
        bond.append(abs(b).max())
    scores = np.maximum.reduce(
        [
            np.asarray(peak) / max(abs(n).max(), 1e-30),
            np.asarray(total) / max(abs(n).sum(), 1e-30),
            np.asarray(bond) / max(abs(i).max(), 1e-30),
        ]
    )
    return LadderIntegral(grid, n, i, dn, di, scores)


def _sample_missing(sample, cache, offsets, batch_size):
    missing = [t for t in offsets if t not in cache]
    while missing:
        count = min(len(missing), batch_size)
        if missing[0] == 0 and missing[count - 1] == 1:
            count -= 1
        batch = np.asarray(missing[:count])
        del missing[:count]
        n, i = sample(batch)
        cache.update(zip(batch, zip(n, i, strict=True), strict=True))


def _check_adjoint(result, stats, adjoint, samples, field_tol):
    seed = np.zeros_like(result.charge)
    seed[stats["peak_site"]] = 1.0
    row = np.asarray(adjoint(seed))
    if row.shape != seed.shape or not np.isrealobj(row) or not np.isfinite(row).all():
        raise ValueError("invalid Poisson adjoint")
    projected = [row @ samples[t][0] for t in result.grid.offsets]
    panels = result.grid.defects(projected)
    if not np.isclose(abs(panels.sum()), stats["field_change"], atol=1e-8, rtol=1e-4):
        raise ValueError("Poisson response and adjoint disagree")
    total = float(abs(panels).sum())
    stats["absolute_panel_sum"] = total
    stats["passed"] = stats["passed"] and total < field_tol
    if total:
        result.scores += abs(panels) / total * result.scores.max()


def adaptive_pole_ladders(
    sample,
    period,
    site_response,
    *,
    poles,
    initial_panels=8,
    initial_edges=None,
    max_panels=64,
    batch_size=16,
    field_tol=1e-4,
    current_tol=0.01,
    flux_atol=0.0,
    callback=None,
    site_adjoint=None,
    cache=None,
):
    """Integrate unweighted optical sums and audit using new samples on every panel.

    The callback sample(t) returns (charge, flux) with offsets along axis 0.
    A supplied cache maps offsets to those two rows for this fixed field only.
    Its endpoints represent distinct one-sided limits of the energy window.
    As in adaptive_ladders, passing the embedded test merely triggers an audit.
    """
    if (
        any(not isinstance(x, (int, np.integer)) for x in (initial_panels, max_panels, batch_size))
        or not 1 <= initial_panels <= max_panels
        or batch_size < 1
        or not np.isfinite([field_tol, current_tol, flux_atol]).all()
        or flux_atol < 0
        or field_tol <= 0
        or current_tol <= 0
    ):
        raise ValueError("invalid quadrature limits")
    edges = np.linspace(0, 1, initial_panels + 1) if initial_edges is None else initial_edges
    grid = PoleGrid(period, poles, edges)
    if len(grid.panels) > max_panels:
        raise ValueError("initial grid exceeds the panel limit")
    samples = {} if cache is None else cache
    history, previous = [], None
    while True:
        _sample_missing(sample, samples, grid.offsets, batch_size)
        result = integrate_cached(grid, samples)
        stats = result.check(
            site_response, field_tol=field_tol, current_tol=current_tol, flux_atol=flux_atol
        )
        if site_adjoint is not None:
            _check_adjoint(result, stats, site_adjoint, samples, field_tol)
        accepted = False
        if previous is not None:
            shift = np.asarray(site_response(result.charge - previous.charge))
            if shift.shape != result.charge.shape or not np.isfinite(shift).all():
                raise ValueError("invalid audit response")
            peak = float(abs(shift).max())
            current = result.relative_flux_error(result.flux - previous.flux, flux_atol=flux_atol)
            stats.update(audit_field=peak, audit_current=current)
            accepted = stats["passed"] and peak < field_tol and current < current_tol
        history.append(dict(offsets=len(grid.offsets), accepted=accepted, **stats))
        if callback is not None:
            callback(result, history[-1].copy())
        if accepted:
            return result, history
        previous = result if stats["passed"] else None
        panels = len(grid.panels)
        count = panels if previous is not None else min(max_panels - panels, (panels + 3) // 4)
        if count < 1 or panels + count > max_panels:
            raise RuntimeError(
                f"pole quadrature exhausted its budget before a passing audit: {history[-1]}"
            )
        grid = grid.refine(result.scores, count=count)
