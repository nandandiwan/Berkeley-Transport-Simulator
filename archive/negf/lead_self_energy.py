"""Generic lead self-energy interpolation and cache helpers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d


@dataclass
class LeadSelfEnergyData:
    """Two-terminal lead self-energy stacks on a reference energy grid."""

    E_grid: np.ndarray
    sigma_L: np.ndarray
    sigma_R: np.ndarray

    def __post_init__(self):
        E_grid = np.asarray(self.E_grid, dtype=float)
        sigma_L = np.asarray(self.sigma_L, dtype=np.complex128)
        sigma_R = np.asarray(self.sigma_R, dtype=np.complex128)
        _validate_lead_self_energy_arrays(E_grid, sigma_L, sigma_R)
        self.E_grid = E_grid
        self.sigma_L = sigma_L
        self.sigma_R = sigma_R

    @property
    def n_energy(self):
        return int(self.E_grid.size)

    @property
    def n_lead(self):
        return int(self.sigma_L.shape[1])

    @property
    def supports_complex_energy(self):
        return False

    def sigma_fn(self):
        return build_two_terminal_sigma_fn(
            self.E_grid, self.sigma_L, self.sigma_R)

    def as_metadata(self):
        return {
            "lead_energy_points": self.n_energy,
            "lead_energy_range": (
                float(self.E_grid.min()), float(self.E_grid.max())),
            "lead_matrix_size": self.n_lead,
        }


@dataclass
class SanchoRubioLead:
    """Periodic semi-infinite lead model with optional overlap coupling."""

    H00: np.ndarray
    H01: np.ndarray
    H10: np.ndarray | None = None
    S00: np.ndarray | None = None
    S01: np.ndarray | None = None
    S10: np.ndarray | None = None
    eta: float = 1.0e-9
    max_iter: int = 200
    tol: float = 1.0e-12

    def __post_init__(self):
        H00 = np.asarray(self.H00, dtype=np.complex128)
        H01 = np.asarray(self.H01, dtype=np.complex128)
        if H00.ndim != 2 or H00.shape[0] != H00.shape[1]:
            raise ValueError("H00 must be a square matrix")
        if H01.shape != H00.shape:
            raise ValueError("H01 shape must match H00")

        n = H00.shape[0]
        H10 = (
            H01.conj().T
            if self.H10 is None
            else np.asarray(self.H10, dtype=np.complex128)
        )
        S00 = (
            np.eye(n, dtype=np.complex128)
            if self.S00 is None
            else np.asarray(self.S00, dtype=np.complex128)
        )
        S01 = (
            np.zeros_like(H01, dtype=np.complex128)
            if self.S01 is None
            else np.asarray(self.S01, dtype=np.complex128)
        )
        S10 = (
            S01.conj().T
            if self.S10 is None
            else np.asarray(self.S10, dtype=np.complex128)
        )
        if H10.shape != H00.shape:
            raise ValueError("H10 shape must match H00")
        if S00.shape != H00.shape:
            raise ValueError("S00 shape must match H00")
        if S01.shape != H01.shape:
            raise ValueError("S01 shape must match H01")
        if S10.shape != H10.shape:
            raise ValueError("S10 shape must match H10")
        if self.eta < 0.0:
            raise ValueError("eta must be nonnegative")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be positive")
        if self.tol <= 0.0:
            raise ValueError("tol must be positive")

        self.H00 = H00
        self.H01 = H01
        self.H10 = H10
        self.S00 = S00
        self.S01 = S01
        self.S10 = S10

    @property
    def n_lead(self):
        return int(self.H00.shape[0])

    def _retarded_energy(self, E):
        z = complex(E)
        if self.eta > 0.0 and z.imag < float(self.eta):
            z += 1j * (float(self.eta) - z.imag)
        return z

    def surface_greens_function(self, E):
        """Return surface Green's function at real or complex energy ``E``."""
        return surface_greens_function_sancho_rubio(
            self._retarded_energy(E),
            self.H00,
            self.H01,
            self.H10,
            self.S00,
            self.S01,
            self.S10,
            max_iter=self.max_iter,
            tol=self.tol,
        )

    def coupling_matrix(self, E):
        z = self._retarded_energy(E)
        return z * self.S01 - self.H01

    def self_energy(self, E, *, side="right"):
        """Return embedding self-energy for a lead attached on one side.

        ``side="right"`` uses ``tau g tau^dagger`` and ``side="left"`` uses
        ``tau^dagger g tau``. The distinction is the usual orientation of the
        device-to-lead coupling block.
        """
        z = self._retarded_energy(E)
        tau_forward = z * self.S01 - self.H01
        tau_backward = z * self.S10 - self.H10
        g_s = self.surface_greens_function(E)
        side_key = str(side).lower()
        if side_key == "right":
            return tau_forward @ g_s @ tau_backward
        if side_key == "left":
            return tau_backward @ g_s @ tau_forward
        raise ValueError("side must be 'left' or 'right'")

    def as_metadata(self):
        return {
            "lead_model": "sancho_rubio",
            "lead_matrix_size": self.n_lead,
            "lead_supports_complex_energy": True,
        }


@dataclass
class TwoTerminalSanchoRubioLeads:
    """Left/right Sancho-Rubio lead models with a common reference grid."""

    E_grid: np.ndarray
    left: SanchoRubioLead
    right: SanchoRubioLead

    def __post_init__(self):
        E_grid = np.asarray(self.E_grid, dtype=float)
        if E_grid.ndim != 1 or E_grid.size == 0:
            raise ValueError("E_grid must be a nonempty 1D array")
        self.E_grid = E_grid

    @property
    def n_lead(self):
        if self.left.n_lead != self.right.n_lead:
            raise ValueError("left/right lead sizes must match")
        return self.left.n_lead

    @property
    def supports_complex_energy(self):
        return True

    def sigma_fn(self):
        def sigma(E_query, lead="L"):
            lead_key = str(lead).upper()
            if np.ndim(E_query) > 0:
                return np.stack([sigma(E, lead_key) for E in E_query])
            if lead_key == "L":
                return self.left.self_energy(E_query, side="right")
            if lead_key == "R":
                return self.right.self_energy(E_query, side="right")
            raise ValueError("lead must be 'L' or 'R'")

        return sigma

    def as_metadata(self):
        meta = {
            "lead_energy_points": int(self.E_grid.size),
            "lead_energy_range": (
                float(self.E_grid.min()), float(self.E_grid.max())),
        }
        meta.update(self.left.as_metadata())
        return meta


def surface_greens_function_sancho_rubio(
    E,
    H00,
    H01,
    H10=None,
    S00=None,
    S01=None,
    S10=None,
    *,
    max_iter=200,
    tol=1.0e-12,
):
    """Return the surface Green's function for a periodic lead.

    The decimation is written in terms of the generalized inverse Green's
    operator ``K(E) = E S - H``, so it supports non-orthogonal bases and complex
    contour energies.
    """
    H00 = np.asarray(H00, dtype=np.complex128)
    H01 = np.asarray(H01, dtype=np.complex128)
    n = H00.shape[0]
    I = np.eye(n, dtype=np.complex128)
    H10 = H01.conj().T if H10 is None else np.asarray(H10, dtype=np.complex128)
    S00 = I if S00 is None else np.asarray(S00, dtype=np.complex128)
    S01 = np.zeros_like(H01) if S01 is None else np.asarray(S01, dtype=np.complex128)
    S10 = S01.conj().T if S10 is None else np.asarray(S10, dtype=np.complex128)

    if H00.shape != (n, n) or H01.shape != (n, n) or H10.shape != (n, n):
        raise ValueError("H00/H01/H10 must be square matrices of the same size")
    if S00.shape != H00.shape or S01.shape != H01.shape or S10.shape != H10.shape:
        raise ValueError("S00/S01/S10 shapes must match H00/H01/H10")

    z = complex(E)
    eps = z * S00 - H00
    eps_s = eps.copy()
    alpha = z * S01 - H01
    beta = z * S10 - H10

    for _ in range(int(max_iter)):
        g_bulk = np.linalg.solve(eps, I)
        alpha_g = alpha @ g_bulk
        beta_g = beta @ g_bulk
        alpha_g_beta = alpha_g @ beta
        beta_g_alpha = beta_g @ alpha

        eps_s = eps_s - alpha_g_beta
        eps = eps - alpha_g_beta - beta_g_alpha
        alpha = -alpha_g @ alpha
        beta = -beta_g @ beta
        if max(np.max(np.abs(alpha)), np.max(np.abs(beta))) < tol:
            break

    return np.linalg.solve(eps_s, I)


def _validate_lead_self_energy_arrays(E_grid, sigma_L, sigma_R):
    if E_grid.ndim != 1:
        raise ValueError("E_grid must be one-dimensional")
    if E_grid.size == 0:
        raise ValueError("E_grid must not be empty")
    if sigma_L.ndim != 3 or sigma_L.shape[1] != sigma_L.shape[2]:
        raise ValueError("sigma_L must have shape (n_E, n, n)")
    if sigma_R.ndim != 3 or sigma_R.shape[1] != sigma_R.shape[2]:
        raise ValueError("sigma_R must have shape (n_E, n, n)")
    if sigma_L.shape != sigma_R.shape:
        raise ValueError("sigma_L and sigma_R shapes must match")
    if sigma_L.shape[0] != E_grid.size:
        raise ValueError(
            "sigma stack first dimension must match E_grid length")


def load_lead_self_energy_npz(path):
    """Load generic two-terminal lead self-energy data from ``.npz``."""
    path = Path(path).resolve()
    with np.load(path) as data:
        keys = set(data.files)
        E_key = "E_grid" if "E_grid" in keys else "energy"
        if E_key not in keys:
            raise KeyError("lead self-energy npz must contain 'E_grid'")
        if "sigma_L" not in keys or "sigma_R" not in keys:
            raise KeyError(
                "lead self-energy npz must contain 'sigma_L' and 'sigma_R'")
        return LeadSelfEnergyData(
            E_grid=data[E_key],
            sigma_L=data["sigma_L"],
            sigma_R=data["sigma_R"],
        )


def load_lead_model_npz(path):
    """Load either a real-axis sigma cache or Sancho-Rubio lead model."""
    path = Path(path).resolve()
    with np.load(path) as data:
        keys = set(data.files)
    if {"sigma_L", "sigma_R"} <= keys:
        return load_lead_self_energy_npz(path)
    if {"H00_L", "H01_L", "H00_R", "H01_R"} <= keys:
        return load_sancho_rubio_leads_npz(path)
    raise KeyError(
        "lead npz must contain either sigma_L/sigma_R or "
        "H00_L/H01_L/H00_R/H01_R")


def save_lead_self_energy_npz(path, leads):
    """Save ``LeadSelfEnergyData`` using the generic cache keys."""
    path = Path(path)
    np.savez(
        path,
        E_grid=leads.E_grid,
        sigma_L=leads.sigma_L,
        sigma_R=leads.sigma_R,
    )


def load_sancho_rubio_leads_npz(path):
    """Load two-terminal Sancho-Rubio lead matrices from ``.npz``.

    Required keys are ``E_grid``, ``H00_L``, ``H01_L``, ``H00_R``, and
    ``H01_R``. Optional overlap keys are ``S00_L``, ``S01_L``, ``S00_R``, and
    ``S01_R``.
    """
    path = Path(path).resolve()
    with np.load(path) as data:
        keys = set(data.files)
        required = {"E_grid", "H00_L", "H01_L", "H00_R", "H01_R"}
        missing = sorted(required - keys)
        if missing:
            raise KeyError(
                f"Sancho-Rubio lead npz is missing required keys: {missing}")

        left = SanchoRubioLead(
            H00=data["H00_L"],
            H01=data["H01_L"],
            H10=data["H10_L"] if "H10_L" in keys else None,
            S00=data["S00_L"] if "S00_L" in keys else None,
            S01=data["S01_L"] if "S01_L" in keys else None,
            S10=data["S10_L"] if "S10_L" in keys else None,
        )
        right = SanchoRubioLead(
            H00=data["H00_R"],
            H01=data["H01_R"],
            H10=data["H10_R"] if "H10_R" in keys else None,
            S00=data["S00_R"] if "S00_R" in keys else None,
            S01=data["S01_R"] if "S01_R" in keys else None,
            S10=data["S10_R"] if "S10_R" in keys else None,
        )
        return TwoTerminalSanchoRubioLeads(data["E_grid"], left, right)


def save_sancho_rubio_leads_npz(path, leads):
    """Save ``TwoTerminalSanchoRubioLeads`` principal-layer matrices."""
    path = Path(path)
    np.savez(
        path,
        E_grid=leads.E_grid,
        H00_L=leads.left.H00,
        H01_L=leads.left.H01,
        H10_L=leads.left.H10,
        S00_L=leads.left.S00,
        S01_L=leads.left.S01,
        S10_L=leads.left.S10,
        H00_R=leads.right.H00,
        H01_R=leads.right.H01,
        H10_R=leads.right.H10,
        S00_R=leads.right.S00,
        S01_R=leads.right.S01,
        S10_R=leads.right.S10,
    )


def sancho_rubio_leads_from_device_blocks(E_grid, H_device, S_device, n_lead):
    """Build Sancho-Rubio leads from device endpoint blocks.

    For each lead, ``H01`` must point INTO the lead bulk (away from the
    device boundary). The Sancho-Rubio decimation produces the surface
    Green's function at PL_0 of a half-infinite lead extending in the
    direction of ``H01``, and the embedding formula in
    :meth:`SanchoRubioLead.self_energy` (with ``side='right'``) computes
    ``tau_forward @ g_s @ tau_backward``, which is the correct
    ``V_dev_to_lead @ g_s @ V_lead_to_dev`` regardless of which physical
    side of the device the lead attaches to.

    For the LEFT lead (lead extends in -x physically, away from device's
    PL_0), ``H01 = H_dev[n:2n, :n]`` is the "PL_1 -> PL_0" device block,
    which is ``H01_back`` (leftward) in a uniform bulk. For the RIGHT
    lead (lead extends in +x), ``H01 = H_dev[-2n:-n, -n:]`` is the
    "PL_{N-2} -> PL_{N-1}" block (rightward).

    A previous version of this function had the L/R H01 directions
    inverted (so SR was computing g_s for a lead extending the wrong way),
    which produced large NEGF density artifacts at the boundary atoms
    (~0.7 e/atom on the L side and ~1.5 e/atom on the R side at a
    pure-bulk benchmark). After this fix the boundary errors drop to
    < 1 me/atom.
    """
    E_grid = np.asarray(E_grid, dtype=float)
    H = np.asarray(H_device, dtype=np.complex128)
    S = np.asarray(S_device, dtype=np.complex128)
    n = int(n_lead)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError("H_device must be square")
    if S.shape != H.shape:
        raise ValueError("S_device shape must match H_device")
    if n <= 0 or 2 * n > H.shape[0]:
        raise ValueError("n_lead must be positive and fit at least two blocks")

    left = SanchoRubioLead(
        H00=H[:n, :n],
        H01=H[n:2 * n, :n],
        H10=H[:n, n:2 * n],
        S00=S[:n, :n],
        S01=S[n:2 * n, :n],
        S10=S[:n, n:2 * n],
    )
    right = SanchoRubioLead(
        H00=H[-n:, -n:],
        H01=H[-2 * n:-n, -n:],
        H10=H[-n:, -2 * n:-n],
        S00=S[-n:, -n:],
        S01=S[-2 * n:-n, -n:],
        S10=S[-n:, -2 * n:-n],
    )
    return TwoTerminalSanchoRubioLeads(E_grid, left, right)


def build_matrix_interpolator(E_ref, matrix_stack, *, kind="linear",
                              fill_value="extrapolate"):
    """Return a callable complex matrix interpolator over energy.

    ``matrix_stack`` is expected to have shape ``(n_E, n, n)``. The returned
    callable accepts a scalar or array of energies and mirrors scipy's shape
    behavior, returning ``(n, n)`` for scalar input and ``(n_query, n, n)`` for
    array input.
    """
    E_ref = np.asarray(E_ref, dtype=float)
    matrix_stack = np.asarray(matrix_stack, dtype=np.complex128)
    if E_ref.ndim != 1:
        raise ValueError("E_ref must be one-dimensional")
    if matrix_stack.shape[0] != E_ref.size:
        raise ValueError(
            "matrix_stack first dimension must match the energy grid length")

    f_re = interp1d(
        E_ref, np.real(matrix_stack), axis=0, kind=kind,
        bounds_error=False, fill_value=fill_value, assume_sorted=True)
    f_im = interp1d(
        E_ref, np.imag(matrix_stack), axis=0, kind=kind,
        bounds_error=False, fill_value=fill_value, assume_sorted=True)

    def interp(E_query):
        is_scalar = np.isscalar(E_query)
        E_arr_raw = np.atleast_1d(np.asarray(E_query))
        if np.iscomplexobj(E_arr_raw) and np.any(np.imag(E_arr_raw) != 0.0):
            raise ValueError(
                "real-axis self-energy interpolation does not support "
                "complex contour energies")
        E_arr = np.asarray(np.real(E_arr_raw), dtype=float)
        out = np.asarray(f_re(E_arr) + 1j * f_im(E_arr), dtype=np.complex128)
        return out[0] if is_scalar else out

    return interp


def build_two_terminal_sigma_fn(E_ref, sigma_L, sigma_R, *, kind="linear",
                                fill_value="extrapolate"):
    """Return ``sigma_fn(E, lead)`` from left/right self-energy stacks."""
    interp_L = build_matrix_interpolator(
        E_ref, sigma_L, kind=kind, fill_value=fill_value)
    interp_R = build_matrix_interpolator(
        E_ref, sigma_R, kind=kind, fill_value=fill_value)

    def sigma_fn(E_query, lead="L"):
        lead_key = str(lead).upper()
        if lead_key == "L":
            return interp_L(E_query)
        if lead_key == "R":
            return interp_R(E_query)
        raise ValueError("lead must be 'L' or 'R'")

    return sigma_fn


def build_sigma_cache(sigma_fn, E_grid, nL=None, energy_shift_L=0.0,
                      energy_shift_R=0.0):
    """Evaluate a two-terminal self-energy callable on an energy grid.

    ``energy_shift_L/R`` shift the query energy for biased contacts. This is the
    convention used by the QuantumATK nanowire cache:
    ``sigma_biased(E) = sigma_equilibrium(E + V_contact)``.
    """
    E_grid = np.asarray(E_grid)
    if E_grid.ndim != 1:
        raise ValueError("E_grid must be one-dimensional")
    if not np.issubdtype(E_grid.dtype, np.number):
        raise ValueError("E_grid must contain numeric energies")
    if nL is None:
        nL = sigma_fn(E_grid[0], lead="L").shape[0]

    n_E = E_grid.size
    SL = np.zeros((n_E, nL, nL), dtype=np.complex128)
    SR = np.zeros((n_E, nL, nL), dtype=np.complex128)
    for k, E in enumerate(E_grid):
        SL[k] = sigma_fn(E + energy_shift_L, lead="L")
        SR[k] = sigma_fn(E + energy_shift_R, lead="R")
    return SL, SR


def build_contour_sigma_cache(leads, contour_E, nL=None):
    """Evaluate lead self-energies on a complex contour grid."""
    if not getattr(leads, "supports_complex_energy", False):
        raise ValueError(
            "lead model does not support complex contour self-energies")
    return build_sigma_cache(leads.sigma_fn(), contour_E, nL=nL)
