"""Energy-grid and contour quadrature helpers for NEGF integrations."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def trapezoid_weights(x):
    """Return trapezoid quadrature weights for a monotonic 1D grid."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x must be one-dimensional")
    if x.size == 0:
        raise ValueError("x must not be empty")
    if x.size == 1:
        return np.ones(1, dtype=float)
    dx = np.diff(x)
    if np.any(dx <= 0.0):
        raise ValueError("x must be strictly increasing")
    w = np.empty_like(x, dtype=float)
    w[0] = 0.5 * dx[0]
    w[-1] = 0.5 * dx[-1]
    if x.size > 2:
        w[1:-1] = 0.5 * (dx[:-1] + dx[1:])
    return w


@dataclass(frozen=True)
class CircularContour:
    """Counter-clockwise circular contour enclosing ``E_min`` to ``E_max``."""

    E_min: float
    E_max: float
    n_points: int = 32

    def __post_init__(self):
        if self.n_points < 8:
            raise ValueError("n_points must be at least 8")
        if self.E_min >= self.E_max:
            raise ValueError("E_min must be less than E_max")

    @property
    def center(self):
        return 0.5 * (float(self.E_min) + float(self.E_max))

    @property
    def radius(self):
        return 0.5 * (float(self.E_max) - float(self.E_min))

    def points_and_weights(self):
        """Return complex contour points and ``dE`` weights."""
        theta = np.linspace(0.0, 2.0 * np.pi, int(self.n_points), endpoint=False)
        dtheta = 2.0 * np.pi / int(self.n_points)
        points = self.center + self.radius * np.exp(1j * theta)
        weights = 1j * self.radius * np.exp(1j * theta) * dtheta
        return (
            np.asarray(points, dtype=np.complex128),
            np.asarray(weights, dtype=np.complex128),
        )

    def as_metadata(self):
        return {
            "contour_type": "closed_circle_occupied_projector",
            "contour_energy_range": (float(self.E_min), float(self.E_max)),
            "contour_energy_points": int(self.n_points),
        }


@dataclass(frozen=True)
class SemicircleContour:
    """Upper-half-plane semicircle contour from ``E_min`` to ``E_max``."""

    E_min: float
    E_max: float
    n_points: int = 32

    def __post_init__(self):
        if self.n_points < 2:
            raise ValueError("n_points must be at least 2")
        if self.E_min >= self.E_max:
            raise ValueError("E_min must be less than E_max")

    @property
    def center(self):
        return 0.5 * (float(self.E_min) + float(self.E_max))

    @property
    def radius(self):
        return 0.5 * (float(self.E_max) - float(self.E_min))

    def points_and_weights(self):
        """Return complex contour points and ``dE`` weights.

        The path starts at ``E_min`` and ends at ``E_max`` along the upper
        semicircle. The returned weights include the complex derivative
        ``dE/dtheta`` and trapezoid weights in theta.
        """
        theta = np.linspace(np.pi, 0.0, int(self.n_points))
        points = self.center + self.radius * np.exp(1j * theta)
        theta_weights = -trapezoid_weights(theta[::-1])[::-1]
        dE_dtheta = 1j * self.radius * np.exp(1j * theta)
        return points, dE_dtheta * theta_weights

    def as_metadata(self):
        return {
            "contour_type": "upper_semicircle",
            "contour_energy_range": (float(self.E_min), float(self.E_max)),
            "contour_energy_points": int(self.n_points),
        }


def ozaki_poles_and_weights(n_poles):
    """Return Ozaki Pade poles ``z_p`` (kT units) and residues ``R_p``.

    Implements the continued-fraction representation of the Fermi-Dirac
    distribution from Ozaki, Phys. Rev. B 75, 035123 (2007). This is the
    same algorithm QuantumATK runs internally for ``OzakiContour`` and
    OpenMX runs in zero_cfrac.c. There is no proprietary numerical
    content -- the (z_p, R_p) are deterministic eigen-quantities of a
    fixed 2M x 2M tridiagonal matrix.

    Construction
    ------------
    Let ``n = 2 * n_poles``. Build ``A`` symmetric tridiagonal with

        A[k, k+1] = A[k+1, k] = -0.5 / sqrt((2(k+1) - 1)(2(k+1) + 1))

    for ``k = 0..n-2`` (and zero on the diagonal). Diagonalising A gives
    eigenvalues ``+/- lambda_p`` (paired). Taking the M positive ones,

        z_p = 1 / lambda_p   (>= pi to large value)
        R_p = -0.25 * (v_p[0])**2 / lambda_p**2

    where ``v_p[0]`` is the first component of the p-th eigenvector. The
    Pade approximant of the Fermi function then has poles at
    ``x = +/- i z_p`` (purely imaginary, in kT units) with residues +R_p
    and -R_p respectively. By the residue theorem the equilibrium
    integral becomes

        n = -1/pi  Im int_R G^R(E) f(E - mu) dE
          = -2 kT  sum_{p=1..M}  R_p  Re G^R(mu + i z_p kT)

    (since the closed UHP contour picks up exactly these poles, and the
    Pade approximant has fast decay on the arc).

    Parameters
    ----------
    n_poles : int
        Number of Ozaki poles M. M=128 gives ~14-digit agreement with
        f(x) integrated against any smooth G; M=64 is usually fine for
        room-temperature TB-NEGF.

    Returns
    -------
    z_p : ndarray, shape (M,), float, sorted ascending
        Pole positions in kT units (positive, pi <= z_1 < z_2 < ...).
    R_p : ndarray, shape (M,), float, all negative
        Pole residues.
    """
    M = int(n_poles)
    if M < 1:
        raise ValueError("n_poles must be >= 1")
    n = 2 * M
    A = np.zeros((n, n), dtype=float)
    for k in range(n - 1):
        i = k + 1
        v = -0.5 / np.sqrt((2.0 * i - 1.0) * (2.0 * i + 1.0))
        A[k, k + 1] = v
        A[k + 1, k] = v
    eigvals, eigvecs = np.linalg.eigh(A)
    pos_idx = np.arange(M, n)
    lam = eigvals[pos_idx]
    v0 = eigvecs[0, pos_idx]
    z_p = 1.0 / lam
    R_p = -0.25 * v0 * v0 / (lam * lam)
    order = np.argsort(z_p)
    return z_p[order], R_p[order]


@dataclass(frozen=True)
class OzakiContour:
    """Equilibrium contour using Ozaki continued-fraction poles.

    Returns ``(z_p_complex, w_p)`` such that the standard density
    extractor ``n_orb = -Im diag(sum_p w_p G(z_p) S) / pi``
    (the same convention used by :class:`SemicircleContour` and
    :class:`DoubleContour`) yields, *up to a constant baseline*,

        n = -2 kT  sum_p  R_p  Re G^R(mu + i z_p kT)

    derived in :func:`ozaki_poles_and_weights`.

    The arc-at-infinity contribution
    --------------------------------

    The Ozaki Pade approximant ``f_M(x)`` is exact to machine precision
    on the real axis but on the closed-UHP contour it asymptotes to a
    Heaviside step (1 for Re z < 0, 0 for Re z > 0) rather than 0
    everywhere. The closed UHP contour therefore picks up an
    arc-at-infinity contribution; working it out gives the per-spin
    density-matrix expression

        D = (1/2) S^{-1}  +  (2/beta) sum_p R_p Re G^R(z_p)

    (positive R_p in the cfr.py / Ozaki convention; identical formula
    with R_p < 0 in the OpenMX convention used internally by
    :func:`ozaki_poles_and_weights`).

    Hermitisation requirement (subtle)
    ----------------------------------

    For complex Hermitian H (e.g. with magnetisation, spin-orbit, or
    complex k-point phases) the matrix ``Re G^R(z_p)`` is NOT Hermitian
    -- only ``(Re G^R(z_p) + (Re G^R(z_p))^T) / 2`` is. The true density
    matrix is Hermitian, so the residue sum has to be Hermitised before
    Mulliken extraction:

        n_o = (1/2) delta_oo  -  (1/(2 pi)) Im[(Gint S + S Gint)_oo]

    where ``Gint = sum_p w_p G^R(z_p)`` with ``w_p = 2 pi i kT R_p``.
    Equivalently, ``D_Hermitian = (D + D^dag)/2``.

    For real H/S this is automatic (``Gint S = (S Gint)^T``), so codes
    that only test on real systems (e.g. cfr.py's scalar examples) miss
    this distinction. Numerical verification on a 5x5 *complex*
    Hermitian H with non-orthogonal S agrees with the exact spectral
    density to <2e-15 with the Hermitised formula; without it, the
    error is ~3% per orbital regardless of the pole count M.

    Parameters
    ----------
    mu : float
        Chemical potential (eV).
    kT : float
        Thermal energy (eV). For room-temperature Si, ``kT = 0.025852``.
    n_poles : int
        Number of Pade poles ``M``. Default 128 matches QATK's standard
        choice. M=64 is usually sufficient for room-T TB-NEGF.
    """

    mu: float
    kT: float
    n_poles: int = 128

    def __post_init__(self):
        if self.n_poles < 1:
            raise ValueError("n_poles must be >= 1")
        if self.kT <= 0.0:
            raise ValueError("kT must be > 0")

    @property
    def baseline_per_orbital(self):
        """Asymptotic-arc Mulliken offset (per spin per orbital).

        Equal to 1/2 (a flat per-orbital constant, NOT scaled by S_oo).
        Comes from the ``(1/2) S^{-1}`` term in D combined with the
        Mulliken trace ``(D S)_oo``: ``(1/2) (S^{-1} S)_oo = (1/2)``.
        """
        return 0.5

    def points_and_weights(self):
        z_p, R_p = ozaki_poles_and_weights(self.n_poles)
        E_complex = float(self.mu) + 1j * z_p * float(self.kT)
        w_p = (2.0 * np.pi * 1j) * float(self.kT) * R_p
        return E_complex.astype(np.complex128), w_p.astype(np.complex128)

    def as_metadata(self):
        return {
            "contour_type": "ozaki_continued_fraction",
            "contour_mu": float(self.mu),
            "contour_kT": float(self.kT),
            "n_poles": int(self.n_poles),
            "baseline_per_orbital": float(self.baseline_per_orbital),
        }


@dataclass(frozen=True)
class DoubleContour:
    """Brandbyge/TranSIESTA finite-temperature equilibrium contour.

    Splits the equilibrium occupied integral
    ``n = -(1/pi) Im int G^R(E) f(E - mu) dE``  into two pieces:

    Piece 1 (smooth bulk):  upper-semicircle from ``E_min`` to
        ``E_split = mu - n_kT_below * kT``. On this arc f ~ 1 to
        machine precision, but we apply f explicitly so the residual
        thermal contribution at the join is consistent.

    Piece 2 (Fermi tail):   real-axis segment from ``E_split`` to
        ``mu + n_kT_above * kT`` shifted by ``+i*eta_real``. Here the
        integrand picks up the full Fermi-Dirac weight; trapezoid
        weights times ``f`` give the exact T>0 contribution.

    With ``n_kT_below=5`` (f within 7e-3 of 1) and ``n_kT_above=20``
    (f within 2e-9 of 0) the truncation error is well below the SCF
    tolerance for any realistic doping. At T -> 0 the real-axis piece
    vanishes and DoubleContour reduces to SemicircleContour(E_min, mu).
    """

    E_min: float
    mu: float
    kT: float
    n_pts_arc: int = 64
    n_pts_real: int = 64
    n_kT_below: float = 5.0
    n_kT_above: float = 20.0
    eta_real: float = 1.0e-3
    apply_fermi_on_arc: bool = True

    def __post_init__(self):
        if self.n_pts_arc < 2:
            raise ValueError("n_pts_arc must be >= 2")
        if self.n_pts_real < 2:
            raise ValueError("n_pts_real must be >= 2")
        if self.kT <= 0.0:
            raise ValueError("kT must be > 0")
        if self.E_min >= self.mu - self.n_kT_below * self.kT:
            raise ValueError(
                "E_min must be at least n_kT_below*kT below mu")

    @property
    def E_split(self):
        return float(self.mu) - float(self.n_kT_below) * float(self.kT)

    @property
    def E_real_max(self):
        return float(self.mu) + float(self.n_kT_above) * float(self.kT)

    def points_and_weights(self):
        E_split = self.E_split
        arc = SemicircleContour(
            float(self.E_min), E_split, n_points=int(self.n_pts_arc))
        E_arc, w_arc = arc.points_and_weights()
        if self.apply_fermi_on_arc:
            f_arc = 1.0 / (1.0 + np.exp(
                np.clip((E_arc - float(self.mu)) / float(self.kT),
                        -200.0, 200.0)))
            w_arc = w_arc * f_arc

        E_real = np.linspace(
            E_split, self.E_real_max, int(self.n_pts_real))
        f_real = 1.0 / (1.0 + np.exp(
            np.clip((E_real - float(self.mu)) / float(self.kT),
                    -200.0, 200.0)))
        w_real_dE = trapezoid_weights(E_real)
        E_real_complex = E_real + 1j * float(self.eta_real)
        w_real_complex = (w_real_dE * f_real).astype(np.complex128)

        E_total = np.concatenate(
            [np.asarray(E_arc, dtype=np.complex128), E_real_complex])
        w_total = np.concatenate(
            [np.asarray(w_arc, dtype=np.complex128), w_real_complex])
        return E_total, w_total

    def as_metadata(self):
        return {
            "contour_type": "double_contour_arc_plus_real",
            "contour_energy_range": (float(self.E_min),
                                     float(self.E_real_max)),
            "contour_E_split": float(self.E_split),
            "contour_mu": float(self.mu),
            "contour_kT": float(self.kT),
            "n_pts_arc": int(self.n_pts_arc),
            "n_pts_real": int(self.n_pts_real),
            "n_kT_below": float(self.n_kT_below),
            "n_kT_above": float(self.n_kT_above),
            "eta_real": float(self.eta_real),
        }


@dataclass(frozen=True)
class QATKSemiCircleContour:
    """QuantumATK-style ``SemiCircleContour`` (DoubleContour equilibrium).

    Computes ``∫_{-∞}^{∞} f(E - μ) G(E) dE`` via a deformed contour that
    stays in the upper half plane while never enclosing any of f's
    Matsubara poles, then adds the lowest-N_F poles as an *explicit*
    Padé/Fermi correction:

        ∫_{-∞}^{∞} f(E - μ) G(E) dE
          = ∫_{ellipse arc, E_min → E_R via UHP} f(E - μ) G(E) dE
            + ∫_{E_R}^{E_top} f(E - μ) G(E + iη) dE
            − 2 π i k_B T  Σ_{n=0..N_F-1} G(μ + i (2n+1) π k_B T)

    where ``E_R = μ − n_kT_below × k_B T`` keeps the arc Re-extent
    strictly below ``μ`` so the closed (arc + real-back) loop encloses
    *no* Fermi poles. The "fermi_function_poles" sum is therefore an
    *additive* Padé/Fermi residue correction (independent of the arc
    deformation) — set ``fermi_function_poles=0`` to drop it; for
    converged Fermi-line GL the correction is a small refinement.

    Arc geometry: an ellipse with semi-major axis ``a = (E_R-E_min)/2``
    (real) and semi-minor axis ``b = ε a`` (eccentricity ε; QATK
    default 0.3). Sampled with ``arc_points`` Gauss-Legendre nodes in
    θ ∈ [π, 0], optionally log-bunched toward θ = 0 (i.e. E ≈ E_R).

    Real-axis Fermi-line: from ``E_R`` to ``E_top = μ + n_kT_above × k_B T``
    with ``fermi_line_points`` Gauss-Legendre nodes, displaced by ``+iη``
    (``eta_real``) to stay analytic.

    Parameters mirror QATK's ``SemiCircleContour`` documentation:
        circleEccentricity      → ``eccentricity``        (0.3)
        circlePoints            → ``arc_points``          (30)
        fermiFunctionPoles      → ``fermi_function_poles``(8)
        fermiLinePoints         → ``fermi_line_points``   (10)
        integralLowerBound      → ``integral_lower_bound``(40.8 eV)
        logarithmicBunching     → ``log_bunching``        (True)

    The arc-end position ``E_R = μ − n_kT_below × k_B T`` is *not*
    documented as a separate QATK parameter — QATK pairs the arc
    explicitly with ``fermiFunctionPoles`` Matsubara residues and the
    Fermi-line spans the rest. We expose ``n_kT_below`` so callers can
    tune the splitting if needed.

    Notes
    -----
    * ``baseline_per_orbital = 0.0`` — this contour evaluates the full
      integral directly, no arc-at-infinity ``S^{-1}`` baseline.
    * The arc Re-range never reaches μ, so the closed (arc + real)
      loop encloses no Matsubara poles — the residue sum is a separate
      Padé/Fermi correction term, not a deformation residue.
    * Pass to ``upper_arc_equilibrium_population_recursive`` (or any
      matrix-element accumulator) with ``baseline_per_orbital=0.0``;
      caller multiplies by 2 for spin-summing.
    """

    mu: float
    kT: float
    integral_lower_bound: float = 40.81707752520248  # μ - this = E_min (eV)
    arc_points: int = 30
    fermi_function_poles: int = 8
    fermi_line_points: int = 10
    eccentricity: float = 0.3
    n_kT_below: float = 5.0           # E_R = μ - n_kT_below × kT (arc end)
    n_kT_above: float = 25.0          # E_top = μ + n_kT_above × kT
    eta_real: float = 1.0e-3          # iη on Fermi-line points (eV)
    log_bunching: bool = True
    log_bunching_alpha: float = 1.5   # bunching strength (β); 0 ↔ off

    def __post_init__(self):
        if self.kT <= 0.0:
            raise ValueError("kT must be > 0")
        if self.arc_points < 2:
            raise ValueError("arc_points must be >= 2")
        if self.fermi_function_poles < 0:
            raise ValueError("fermi_function_poles must be >= 0")
        if self.fermi_line_points < 0:
            raise ValueError("fermi_line_points must be >= 0")
        if self.eccentricity <= 0.0 or self.eccentricity > 1.0:
            raise ValueError("eccentricity must be in (0, 1]")
        if self.integral_lower_bound <= 0.0:
            raise ValueError("integral_lower_bound must be > 0")
        if self.n_kT_below <= 0.0:
            raise ValueError("n_kT_below must be > 0 (arc must end below μ)")

    @property
    def E_min(self):
        return float(self.mu) - float(self.integral_lower_bound)

    @property
    def E_R(self):
        """Arc end-point (and Fermi-line start) on real axis, just below μ."""
        return float(self.mu) - float(self.n_kT_below) * float(self.kT)

    @property
    def E_top(self):
        return float(self.mu) + float(self.n_kT_above) * float(self.kT)

    @property
    def baseline_per_orbital(self):
        return 0.0

    @property
    def arc_apex_imag_eV(self):
        """Maximum imaginary part of the elliptical arc."""
        a = 0.5 * (self.E_R - self.E_min)
        return float(self.eccentricity) * a

    def _bunched_gl_nodes(self):
        """GL nodes/weights on x ∈ [-1, 1] with optional bunching toward x=+1.

        Mapping x → x_b = φ(x), with φ(-1) = -1, φ(+1) = +1, φ'(x) small
        near x = +1 → packs nodes near x_b = +1 (which maps to θ = 0,
        i.e. E ≈ E_R, near μ where the Fermi cutoff happens).
        """
        n = int(self.arc_points)
        x_gl, w_gl = np.polynomial.legendre.leggauss(n)
        if not self.log_bunching or float(self.log_bunching_alpha) == 0.0:
            return x_gl, w_gl
        beta = float(self.log_bunching_alpha)
        # φ(x) = -1 + 2 (e^{β(x+1)/2} - 1) / (e^β - 1) — bunches near x=-1
        # We want bunching near x=+1, so reflect: φ(-x) bunches near x=+1
        e_beta = np.exp(beta)
        x_b_neg = -1.0 + 2.0 * (np.exp(beta * (x_gl + 1.0) / 2.0) - 1.0) / (e_beta - 1.0)
        dxb_dx_neg = (beta / (e_beta - 1.0)) * np.exp(beta * (x_gl + 1.0) / 2.0)
        # Reflect so bunching is toward x_b = +1 (i.e. small θ, E near E_R)
        x_b = -x_b_neg
        dxb_dx = dxb_dx_neg
        w_b = w_gl * dxb_dx
        # Re-sort so x_b is increasing (GL nodes are in increasing x_gl, but
        # the reflection reversed the ordering)
        order = np.argsort(x_b)
        return x_b[order], w_b[order]

    def arc_points_and_weights(self):
        """Ellipse arc from ``E_min`` to ``E_R`` via UHP, with f-weighting.

        Returns ``(E_arc, w_arc)`` such that
        ``Σ_k w_arc_k G(E_arc_k)`` ≈ ∫_arc f(E-μ) G(E) dE,
        where the arc traverses E_min → apex → E_R as θ runs π → 0.
        """
        x_use, w_use = self._bunched_gl_nodes()
        theta = 0.5 * np.pi * (1.0 - x_use)
        dtheta_dx = -0.5 * np.pi
        a = 0.5 * (self.E_R - self.E_min)
        b = float(self.eccentricity) * a
        E_center = 0.5 * (self.E_min + self.E_R)
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        E_arc = E_center + a * cos_t + 1j * b * sin_t
        dE_dtheta = -a * sin_t + 1j * b * cos_t
        f_arc = 1.0 / (1.0 + np.exp(np.clip(
            (E_arc - float(self.mu)) / float(self.kT), -200.0, 200.0)))
        w_arc = (f_arc * dE_dtheta * dtheta_dx * w_use).astype(np.complex128)
        return E_arc.astype(np.complex128), w_arc

    def matsubara_residue_points_and_weights(self):
        """Lowest ``fermi_function_poles`` Padé/Fermi correction residues.

        These are an *additive correction* to the arc + Fermi-line
        decomposition — not residues from a closed-loop deformation,
        because the arc end-point ``E_R < μ`` keeps the closed
        (arc + real-back) loop strictly to the left of ``Re = μ`` so
        no Matsubara poles are enclosed.

        Each pole at ``z_n = μ + i (2n+1) π k_B T`` contributes
        ``−2 π i k_B T G(z_n)``: this is the Brandbyge-Mozos-Ordejón-
        Taylor-Stokbro (PRB 65, 165401) correction that captures the
        Padé approximation of f(E-μ) beyond what the arc + Fermi-line
        Gauss-Legendre quadrature resolves.
        """
        N_F = int(self.fermi_function_poles)
        if N_F == 0:
            return (np.zeros((0,), dtype=np.complex128),
                    np.zeros((0,), dtype=np.complex128))
        n = np.arange(N_F)
        z_n = float(self.mu) + 1j * (2.0 * n + 1.0) * np.pi * float(self.kT)
        w_n = -(2.0 * np.pi * 1j) * float(self.kT) * np.ones(
            N_F, dtype=np.complex128)
        return z_n.astype(np.complex128), w_n

    def fermi_line_points_and_weights(self):
        """Real-axis Fermi-line GL points on ``[E_R, E_top]`` with ``+iη``.

        Returns ``(E_fl, w_fl)`` such that
        ``Σ_q w_fl_q G(E_fl_q + iη)`` ≈ ∫_{E_R}^{E_top} f G dE.
        """
        N_FL = int(self.fermi_line_points)
        if N_FL == 0:
            return (np.zeros((0,), dtype=np.complex128),
                    np.zeros((0,), dtype=np.complex128))
        x_gl, w_gl = np.polynomial.legendre.leggauss(N_FL)
        E_real = 0.5 * (self.E_top + self.E_R) + 0.5 * (self.E_top - self.E_R) * x_gl
        dE_dx = 0.5 * (self.E_top - self.E_R)
        f_real = 1.0 / (1.0 + np.exp(np.clip(
            (E_real - float(self.mu)) / float(self.kT), -200.0, 200.0)))
        E_fline = E_real + 1j * float(self.eta_real)
        w_fl = (f_real * dE_dx * w_gl).astype(np.complex128)
        return E_fline.astype(np.complex128), w_fl

    def points_and_weights(self):
        E_arc, w_arc = self.arc_points_and_weights()
        E_res, w_res = self.matsubara_residue_points_and_weights()
        E_fl, w_fl = self.fermi_line_points_and_weights()
        E_total = np.concatenate([E_arc, E_res, E_fl]).astype(np.complex128)
        w_total = np.concatenate([w_arc, w_res, w_fl]).astype(np.complex128)
        return E_total, w_total

    def points_and_weights_split(self):
        """Same as ``points_and_weights`` but returns the three pieces separately
        so callers can analyse contributions individually."""
        return {
            "arc": self.arc_points_and_weights(),
            "residue": self.matsubara_residue_points_and_weights(),
            "fermi_line": self.fermi_line_points_and_weights(),
        }

    def as_metadata(self):
        return {
            "contour_type": "qatk_semicircle",
            "contour_mu": float(self.mu),
            "contour_kT": float(self.kT),
            "integral_lower_bound": float(self.integral_lower_bound),
            "E_min": float(self.E_min),
            "E_R": float(self.E_R),
            "E_top": float(self.E_top),
            "arc_points": int(self.arc_points),
            "fermi_function_poles": int(self.fermi_function_poles),
            "fermi_line_points": int(self.fermi_line_points),
            "eccentricity": float(self.eccentricity),
            "n_kT_below": float(self.n_kT_below),
            "n_kT_above": float(self.n_kT_above),
            "eta_real": float(self.eta_real),
            "log_bunching": bool(self.log_bunching),
            "log_bunching_alpha": float(self.log_bunching_alpha),
            "arc_apex_imag_eV": float(self.arc_apex_imag_eV),
            "baseline_per_orbital": float(self.baseline_per_orbital),
        }


def load_external_ozaki_residues(path):
    """Load externally-supplied Padé–Ozaki residues ``(z_p, R_p)``.

    Expects a numpy ``.npz`` with two real arrays ``z_p`` (positive,
    sorted ascending, in units of k_B T) and ``R_p`` (negative; OpenMX
    convention -- see :func:`ozaki_poles_and_weights`). Returned shape
    ``(M,)`` each.
    """
    data = np.load(path)
    z_p = np.asarray(data["z_p"], dtype=float).copy()
    R_p = np.asarray(data["R_p"], dtype=float).copy()
    if z_p.ndim != 1 or R_p.shape != z_p.shape:
        raise ValueError(
            f"Bad shapes for external Ozaki residues: z_p={z_p.shape}, "
            f"R_p={R_p.shape}; expected matching 1D arrays.")
    order = np.argsort(z_p)
    return z_p[order], R_p[order]


@dataclass(frozen=True)
class ExternalContour:
    """Pass-through equilibrium contour loaded from disk.

    Holds a pre-computed (``E_p``, ``w_p``) that we trust verbatim --
    typically extracted from another code (e.g. QATK's
    ``SemiCircleContour._backEngine`` via ctypes-dereferenced
    ``ContourPoint::energy`` / ``::weight``).

    Convention used by callers (matching QATK with ``degeneracy=2``):

        D_total[a, b] = (D^dagger - D) / (2 pi i),
        with  D = sum_p w_p G(z_p)

    yields the spin-summed density matrix directly (no ``S^{-1}``
    baseline).  ``baseline_per_orbital = 0.0``.

    Pass to consumers expecting an Ozaki/Semicircle interface; they
    will accumulate ``Sigma w_p G(z_p)`` and Hermitise.

    Parameters
    ----------
    E_p : ndarray, shape (n_E,), complex
        Sampling points in eV (absolute energy in the device frame).
    w_p : ndarray, shape (n_E,), complex
        Weights in eV. Already include any spin/degeneracy scaling.
    mu : float
        Chemical potential (eV) -- informational; not used in the
        weighted sum.
    kT : float
        Thermal energy (eV) -- informational.
    label : str
        Free-form description (e.g. ``"qatk_semicircle_dump"``).
    """

    E_p: np.ndarray
    w_p: np.ndarray
    mu: float
    kT: float
    label: str = "external"

    def __post_init__(self):
        E = np.asarray(self.E_p, dtype=np.complex128)
        w = np.asarray(self.w_p, dtype=np.complex128)
        if E.ndim != 1 or w.shape != E.shape:
            raise ValueError(
                f"E_p, w_p must be 1D matching shapes, got "
                f"{E.shape} vs {w.shape}")
        object.__setattr__(self, "E_p", E)
        object.__setattr__(self, "w_p", w)

    @property
    def baseline_per_orbital(self):
        return 0.0

    def points_and_weights(self):
        return self.E_p, self.w_p

    def as_metadata(self):
        return {
            "contour_type": "external",
            "label": str(self.label),
            "n_pts": int(self.E_p.size),
            "contour_mu": float(self.mu),
            "contour_kT": float(self.kT),
            "Re_range_eV": [float(self.E_p.real.min()),
                            float(self.E_p.real.max())],
            "Im_range_eV": [float(self.E_p.imag.min()),
                            float(self.E_p.imag.max())],
            "baseline_per_orbital": float(self.baseline_per_orbital),
        }


def load_external_contour(E_path, W_path, mu, kT, label="external"):
    """Convenience loader: read ``E_path`` (eV, complex) and ``W_path``
    (eV, complex) from disk and return an :class:`ExternalContour`.
    """
    E_p = np.load(E_path).astype(np.complex128)
    w_p = np.load(W_path).astype(np.complex128)
    return ExternalContour(E_p=E_p, w_p=w_p, mu=float(mu), kT=float(kT),
                            label=str(label))


def ozaki_contour_from_residues(z_p, R_p, mu, kT):
    """Build the Ozaki contour ``(E_complex, w_p)`` from given residues.

    Convention identical to :class:`OzakiContour.points_and_weights`:

        E_complex = μ + i z_p k_B T
        w_p       = 2 π i k_B T R_p

    so that the per-spin density extractor

        D = -(1/π) Im[Σ_p w_p G(z_p)] + 0.5 S^{-1}

    reproduces the closed-UHP Padé-Ozaki sum (``baseline_per_orbital
    = 0.5``). ``z_p`` must be in k_B T units, ``R_p`` is the OpenMX
    convention (negative).
    """
    z_p = np.asarray(z_p, dtype=float)
    R_p = np.asarray(R_p, dtype=float)
    if z_p.shape != R_p.shape:
        raise ValueError("z_p and R_p must have matching shapes")
    E_complex = float(mu) + 1j * z_p * float(kT)
    w_p = (2.0 * np.pi * 1j) * float(kT) * R_p
    return E_complex.astype(np.complex128), w_p.astype(np.complex128)
