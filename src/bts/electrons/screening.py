"""Nonlinear Poisson predictor for an atomistic NEGF fixed-point iteration."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, gmres, splu
from scipy.special import expit


class LocalCarriers:
    """QuaTrEx-style Fermi integral of order zero, anchored at the NEGF charge.

    The signed excess population excludes occupied-band polarization and doping.
    The local quasi-Fermi level is fixed during the inner Poisson iterations.
    """

    def __init__(self, mobile, kt):
        mobile = np.asarray(mobile, float)
        if (mobile.ndim != 1 or not mobile.size or not np.isfinite(mobile).all()
                or kt <= 0 or not np.isfinite(kt)):
            raise ValueError("expected finite mobile charge and positive thermal energy")
        self.kt = kt
        self.scale = max(np.max(np.abs(mobile)), 1e-6)
        self.sign = np.sign(mobile)
        self.level = np.full_like(mobile, -np.inf)
        np.log(np.expm1(abs(mobile) / self.scale), out=self.level, where=mobile != 0)

    def evaluate(self, shift):
        """Signed electrons and positive compressibility at energy shift in eV."""
        z = self.level - self.sign * shift / self.kt
        return self.sign * self.scale * np.logaddexp(0, z), (self.scale / self.kt) * expit(z)


class _ScreeningSolve:
    """Reuse a sparse factorization as the mobile Jacobian changes."""

    def __init__(self):
        self.inverse = None

    def __call__(self, jac, rhs):
        if self.inverse is not None:
            step, info = gmres(jac, rhs, M=self.inverse, rtol=1e-9, atol=1e-14, restart=15, maxiter=2)
            if info == 0:
                return step
        lu = splu(jac.tocsc(), permc_spec="MMD_AT_PLUS_A")
        self.inverse = LinearOperator(jac.shape, matvec=lu.solve, dtype=float)
        return lu.solve(rhs)


class NonlinearPredictor:
    """Compute a screened mixing direction without modifying the measured charge.

    The interpolation P maps free electrostatic unknowns to sites. The stiffness
    maps energy shifts in eV to electron counts. Deposition D defaults to P.T.
    The optional occupied term is the projected derivative -D @ dn_bound/dU.
    Keep one predictor for successive iterations of the same geometry.
    """

    def __init__(self, stiffness, interpolation, thermal_energy, *, deposition=None, occupied=None):
        p = self.p = csr_matrix(interpolation, dtype=float)
        n, k = p.shape
        self.kt = thermal_energy
        self.deposit = p.T if deposition is None else csr_matrix(deposition, dtype=float)
        self.occupied = csr_matrix((k, n)) if occupied is None else csr_matrix(occupied, dtype=float)
        stiffness = csr_matrix(stiffness, dtype=float)
        if (not k or not n or stiffness.shape != (k, k) or self.occupied.shape != (k, n)
                or self.deposit.shape != (k, n)):
            raise ValueError("incompatible screening grid and site map")
        if not all(np.isfinite(m.data).all() for m in (p, self.deposit, stiffness, self.occupied)):
            raise ValueError("screening operators must be finite")
        self.operator = stiffness + self.occupied @ p
        self._solve = _ScreeningSolve()
        self.iterations = 0

    def step(self, residual, mobile, *, tolerance=1e-7, limit=16):
        """Predict ΔU from the raw site energy residual and signed mobile population.

        Use excess electrons after removing the neutral and explicitly polarized
        populations. Doping and fixed charges belong only in the outer Poisson map.
        """
        self.iterations = 0
        residual, mobile = np.asarray(residual, float), np.asarray(mobile, float)
        p = self.p
        if (residual.shape != (p.shape[0],) or mobile.shape != residual.shape
                or not np.isfinite(residual).all() or not 0 < tolerance < np.inf
                or not isinstance(limit, (int, np.integer)) or limit < 1):
            raise ValueError("invalid site residual, population or screening tolerance")
        carriers = LocalCarriers(mobile, self.kt)
        # For x = r - P w, solve (L + B P) w = B r + D (n(0) - n(x)).
        rhs = self.occupied @ residual
        w, shift = np.zeros(p.shape[1]), np.zeros_like(residual)
        for iteration in range(1, limit + 1):
            self.iterations = iteration
            n, slope = carriers.evaluate(shift)
            defect = rhs - self.operator @ w + self.deposit @ (mobile - n)
            if iteration == 1:
                defect += self.deposit @ (slope * residual)
            jac = self.operator + self.deposit @ p.multiply(slope[:, None])
            w += self._solve(jac, defect)
            candidate = residual - p @ w
            if np.max(abs(candidate - shift)) < tolerance:
                return candidate
            shift = candidate
        raise RuntimeError("nonlinear screening did not converge")
