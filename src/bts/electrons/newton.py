"""Low-rank Newton correction for a screened Anderson iteration."""
from time import perf_counter

import numpy as np


class ReducedNewton:
    """Add a few measured inverse directions to a linear screening operator.

    Build D from the right-preconditioned Krylov space at the first field,
    Y = J D, and keep the inverse fixed for this Anderson history. For each
    residual r the mixed step is D c + beta M (r - Y c). The fit includes
    both the physical and the screened residual. Start a new instance when
    the charge map changes. The caller must use the same mixing fraction beta.
    """

    def __init__(self, screen, jacobian, *, directions, fraction, previous=None):
        if not isinstance(directions, int) or directions < 1 or not 0 < fraction <= 1:
            raise ValueError("require a positive direction count and a mixing fraction in (0, 1]")
        self.screen = screen
        self.jacobian = jacobian
        self.directions = directions
        self.fraction = fraction
        self.previous = previous
        self.probes = 0
        self.seconds = 0.0
        self._fit = None
        self._built = False

    def _build(self, x, r, p, obs):
        directions, images, screened = [], [], []
        candidate = p.ravel()
        if self.previous is not None:
            # A secant between two full evaluations includes access relaxation.
            old_x, old_r = self.previous
            d = (x - old_x).ravel()
            y = (old_r - r).ravel()
            if not np.any(d) or not np.any(y):
                return
            self._project(r, p, [d], [y], [self.screen(x, y.reshape(r.shape), obs).ravel()])
            return
        jac = self.jacobian(x, obs)
        for _ in range(min(r.size, self.directions)):
            size = np.linalg.norm(candidate)
            for d in directions:
                candidate = candidate - (d @ candidate) * d
            norm = np.linalg.norm(candidate)
            if norm <= 1e-10 * size:
                break
            d = candidate / norm
            y = jac.matvec(d).ravel()
            self.probes += 1
            candidate = self.screen(x, y.reshape(r.shape), obs).ravel()
            if not np.isfinite(y).all() or not np.isfinite(candidate).all():
                raise ValueError("nonfinite Newton response")
            directions.append(d)
            images.append(y)
            screened.append(candidate)
        if directions:
            self._project(r, p, directions, images, screened)

    def _project(self, r, p, directions, images, screened):
        self._scale = np.linalg.norm(p) / np.linalg.norm(r)
        my = np.column_stack(screened)
        metric = np.vstack((self._scale * np.column_stack(images), my))
        self._fit = np.linalg.pinv(metric, rcond=1e-8)
        self._correction = np.column_stack(directions) / self.fraction - my

    def __call__(self, potential, residual, observables):
        p = self.screen(potential, residual, observables)
        if not self._built and np.any(p) and np.any(residual):
            start = perf_counter()
            self._build(potential, residual, p, observables)
            self._built = True
            self.seconds += perf_counter() - start
        if self._fit is None:
            return p
        c = self._fit @ np.r_[self._scale * residual.ravel(), p.ravel()]
        return p + (self._correction @ c).reshape(p.shape)
