"""QuantumATK-style lead-bulk SCF for non-orthogonal tight-binding leads.

Reproduces the periodic "RepeatedElectrode" lead calculation that ATK runs
before the device SCF: solve for the bulk-lead electrostatic potential
``phi_bulk`` such that the bulk lead density matches charge neutrality at
the device Fermi level.

Implementation: ``density_method`` selects the brentq density evaluator.
Default ``negf_ozaki`` uses Ozaki contour + Sancho-Rubio Sigma on a 2-PL
periodic segment (QATK ``GreensFunction``-style). Legacy ``band_sum`` uses
direct k-space Bloch diagonalization + Fermi sums (fast but ~85 mV high
on exported Si TB Vbi vs QATK when ``n0_neutral_per_atom=2.0``).

Returns:
    - ``phi_bulk_V``: the converged bulk-lead potential in volts (used as the
      Dirichlet contact value in the device Poisson problem).
    - ``n_bulk_orb`` / ``n_bulk_atom``: per-orbital and per-atom electron
      counts at the converged ``phi_bulk_V``.  These freeze the extension
      region during device SCF (electrode-constraint = ON).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.optimize import brentq

from lead_self_energy import SanchoRubioLead, surface_greens_function_sancho_rubio
from parallel_pool import clamp_workers, default_n_workers


# Process-local worker storage. The blocks are large enough that we want to
# avoid pickling them on every brentq energy point. They are sent ONCE during
# pool initialization and reused across all phi/E evaluations.
_WORKER_STATE: dict = {}


def _promote_to_kstack(M: np.ndarray) -> np.ndarray:
    """Return ``M`` as a (n_k, n, n) complex stack (Gamma-only -> n_k=1)."""
    M = np.asarray(M, dtype=np.complex128)
    if M.ndim == 2:
        return M[np.newaxis, :, :]
    if M.ndim == 3:
        return M
    raise ValueError(f"Expected 2D or 3D array, got ndim={M.ndim}")


def _init_density_worker(H00_k, H01_k, H10_k, S00_k, S01_k, S10_k,
                         kweights, mu_lead_eV, KT_eV, eta):
    _WORKER_STATE["H00_k"] = np.asarray(H00_k, dtype=np.complex128)
    _WORKER_STATE["H01_k"] = np.asarray(H01_k, dtype=np.complex128)
    _WORKER_STATE["H10_k"] = np.asarray(H10_k, dtype=np.complex128)
    _WORKER_STATE["S00_k"] = np.asarray(S00_k, dtype=np.complex128)
    _WORKER_STATE["S01_k"] = np.asarray(S01_k, dtype=np.complex128)
    _WORKER_STATE["S10_k"] = np.asarray(S10_k, dtype=np.complex128)
    _WORKER_STATE["kweights"] = np.asarray(kweights, dtype=float)
    _WORKER_STATE["mu"] = float(mu_lead_eV)
    _WORKER_STATE["KT"] = float(KT_eV)
    _WORKER_STATE["eta"] = float(eta)


def _density_kernel_at_E(args):
    """Per-(phi, E) integrand piece used inside ``_lead_orbital_density_at_phi``.

    Parameters
    ----------
    args : (phi_V, E)
        Lead potential shift in volts and the real-axis energy in eV.

    Returns
    -------
    contribution : np.ndarray
        ``sum_k w_k * rho_orb_k * f(E - mu)`` for this energy. Caller
        multiplies by the trapezoid weight ``dE``.
    """
    phi_V, E = args
    H00_k = _WORKER_STATE["H00_k"]
    H01_k = _WORKER_STATE["H01_k"]
    H10_k = _WORKER_STATE["H10_k"]
    S00_k = _WORKER_STATE["S00_k"]
    S01_k = _WORKER_STATE["S01_k"]
    S10_k = _WORKER_STATE["S10_k"]
    kweights = _WORKER_STATE["kweights"]
    z = E + 1j * _WORKER_STATE["eta"]

    n_orb = H00_k.shape[1]
    rho_orb = np.zeros(n_orb, dtype=float)
    for ik in range(H00_k.shape[0]):
        S00 = S00_k[ik]
        H00_shift = H00_k[ik] - phi_V * S00
        H01_shift = H01_k[ik] - phi_V * S01_k[ik]
        H10_shift = H10_k[ik] - phi_V * S10_k[ik]
        g_s = surface_greens_function_sancho_rubio(
            z, H00_shift, H01_shift,
            H10=H10_shift,
            S00=S00, S01=S01_k[ik], S10=S10_k[ik],
        )
        rho_orb += float(kweights[ik]) * (
            -np.imag(np.diag(g_s @ S00)) / np.pi)

    x = (E - _WORKER_STATE["mu"]) / _WORKER_STATE["KT"]
    if x > 200.0:
        f = 0.0
    elif x < -200.0:
        f = 1.0
    else:
        f = 1.0 / (1.0 + np.exp(x))
    return rho_orb * f


@dataclass
class LeadBulkSCFResult:
    """Converged bulk-lead state for one electrode.

    All energies are in eV; ``phi_bulk_V`` is in volts (numerically equal to
    the rigid eV shift applied to ``H00``).
    """

    side: str
    phi_bulk_V: float
    n_bulk_orb: np.ndarray
    n_bulk_atom: np.ndarray
    target_n_per_atom: float
    achieved_n_per_atom: float
    iters: int
    bracket: tuple[float, float]
    eta: float
    energy_window: tuple[float, float]
    n0_neutral_per_atom: float
    NdNa_per_atom: float
    # Per-orbital neutral (phi=0) bulk density. Used by the zero-phi /
    # doping_hartree_split convention to pin extension orbitals to the
    # *unshifted* bulk reference (the converged phi_bulk shift is meant
    # to be carried by the long-range Poisson dipole, not the bands).
    n_neutral_orb: np.ndarray | None = None

    def as_metadata(self) -> dict:
        return {
            "side": self.side,
            "phi_bulk_V": float(self.phi_bulk_V),
            "target_n_per_atom": float(self.target_n_per_atom),
            "achieved_n_per_atom": float(self.achieved_n_per_atom),
            "iters": int(self.iters),
            "bracket_V": tuple(float(b) for b in self.bracket),
            "eta_eV": float(self.eta),
            "energy_window_eV": tuple(float(e) for e in self.energy_window),
            "n0_neutral_per_atom": float(self.n0_neutral_per_atom),
            "NdNa_per_atom": float(self.NdNa_per_atom),
        }


def _atom_offsets_for(n_orb: int,
                      atom_offsets: Sequence[int] | None,
                      orbs_per_atom: int | None) -> np.ndarray:
    if atom_offsets is not None:
        offs = np.asarray(atom_offsets, dtype=int)
        if offs[0] != 0 or offs[-1] != n_orb:
            raise ValueError(
                "atom_offsets must start at 0 and end at n_orb")
        return offs
    if orbs_per_atom is None or orbs_per_atom <= 0:
        raise ValueError("Either atom_offsets or a positive orbs_per_atom is required")
    if n_orb % orbs_per_atom != 0:
        raise ValueError(
            f"n_orb={n_orb} not divisible by orbs_per_atom={orbs_per_atom}")
    n_atoms = n_orb // orbs_per_atom
    return np.arange(0, n_atoms * orbs_per_atom + 1, orbs_per_atom, dtype=int)


def _atom_block_sum(orb_array: np.ndarray, atom_offsets: np.ndarray) -> np.ndarray:
    """Sum orbital quantities into per-atom values."""
    offs = np.asarray(atom_offsets, dtype=int)
    n_atoms = len(offs) - 1
    out = np.empty(n_atoms, dtype=float)
    for i in range(n_atoms):
        out[i] = float(np.sum(orb_array[offs[i]:offs[i + 1]]))
    return out


def _trapezoid_weights(E_grid: np.ndarray) -> np.ndarray:
    n_E = E_grid.size
    dE = np.empty(n_E)
    dE[1:-1] = 0.5 * (E_grid[2:] - E_grid[:-2])
    dE[0] = 0.5 * (E_grid[1] - E_grid[0])
    dE[-1] = 0.5 * (E_grid[-1] - E_grid[-2])
    return dE


# ---------------------------------------------------------------------------
# ATK-style band-sum bulk lead density
# ---------------------------------------------------------------------------

def _bulk_lead_eigenpairs(
    *,
    H00_k: np.ndarray,
    H01_k: np.ndarray,
    S00_k: np.ndarray,
    S01_k: np.ndarray,
    kweights_xy: np.ndarray | None,
    n_kz: int,
):
    """Diagonalize the bulk Bloch Hamiltonian on a 3-D Monkhorst-Pack grid.

    Builds ``H(kx, ky, kz) = H00 + H01 e^{i 2 pi kz} + H01^H e^{-i 2 pi kz}``
    (and the matching ``S(kx, ky, kz)``) at each ``(kxy, kz)``, solves the
    generalized eigenvalue problem ``H psi = E S psi``, and caches the
    eigenvalues plus per-orbital Mulliken weights so the per-orbital density
    at any potential ``phi`` is a single Fermi-Dirac sum:

        N_mu(phi) = sum_k w_k * sum_n f(E_n(k) - mu - phi) W_n_mu(k)

    Parameters
    ----------
    H00_k, H01_k, S00_k, S01_k
        2D arrays (Gamma-only) or 3D ``(n_kxy, n_orb, n_orb)`` stacks for the
        on-site / inter-PL hopping blocks at each transverse k.
    kweights_xy
        Transverse k-grid weights (renormalized to sum to 1). ``None`` -> equal.
    n_kz
        Number of MP points along the transport (kz) direction.

    Returns
    -------
    E : (n_k_total, n_orb) float
    W : (n_k_total, n_orb, n_orb) float -- ``W[k, n, mu]`` Mulliken weight
        of orbital ``mu`` in band ``n`` at k-point ``k``.
    weights : (n_k_total,) float -- BZ weights summing to 1.
    """
    from scipy.linalg import eigh

    H00_k = _promote_to_kstack(H00_k)
    H01_k = _promote_to_kstack(H01_k)
    S00_k = _promote_to_kstack(S00_k)
    S01_k = _promote_to_kstack(S01_k)
    if not (H00_k.shape == H01_k.shape == S00_k.shape == S01_k.shape):
        raise ValueError(
            "H00, H01, S00, S01 stacks must all have the same shape")

    n_kxy, n_orb, _ = H00_k.shape
    if n_kz < 1:
        raise ValueError("n_kz must be >= 1")

    if kweights_xy is None:
        kweights_xy = np.full(n_kxy, 1.0 / n_kxy)
    else:
        kweights_xy = np.asarray(kweights_xy, dtype=float)
        if kweights_xy.shape != (n_kxy,):
            raise ValueError(
                f"kweights_xy shape {kweights_xy.shape} != (n_kxy={n_kxy},)")
        wsum = float(kweights_xy.sum())
        if wsum <= 0.0:
            raise ValueError("kweights_xy must sum to a positive value")
        kweights_xy = kweights_xy / wsum

    kz_frac = (np.arange(n_kz) + 0.5) / n_kz - 0.5
    n_k_total = n_kxy * n_kz
    E_all = np.empty((n_k_total, n_orb), dtype=float)
    W_all = np.empty((n_k_total, n_orb, n_orb), dtype=float)
    w_all = np.empty(n_k_total, dtype=float)

    for ikxy in range(n_kxy):
        H00 = H00_k[ikxy]
        H01 = H01_k[ikxy]
        S00 = S00_k[ikxy]
        S01 = S01_k[ikxy]
        H10 = np.conjugate(H01.T)
        S10 = np.conjugate(S01.T)
        for ikz, kzf in enumerate(kz_frac):
            phase = np.exp(2j * np.pi * float(kzf))
            H_k = H00 + H01 * phase + H10 * np.conj(phase)
            S_k = S00 + S01 * phase + S10 * np.conj(phase)
            # Hermitize to suppress accumulated round-off; both should be
            # exactly Hermitian for a physical lead.
            H_k = 0.5 * (H_k + np.conjugate(H_k.T))
            S_k = 0.5 * (S_k + np.conjugate(S_k.T))
            try:
                E_n, psi = eigh(H_k, S_k)
            except np.linalg.LinAlgError:
                # Tikhonov-regularize S in case of near-singularity.
                S_reg = S_k + 1.0e-10 * np.eye(n_orb)
                E_n, psi = eigh(H_k, S_reg)
            S_psi = S_k @ psi
            # W[mu, n] = Re[psi[mu, n] * conj((S psi)[mu, n])]
            W_mu_n = (psi * S_psi.conj()).real
            idx = ikxy * n_kz + ikz
            E_all[idx] = E_n
            W_all[idx] = W_mu_n.T  # (n_band, n_orb)
            w_all[idx] = float(kweights_xy[ikxy]) / float(n_kz)

    return E_all, W_all, w_all


def _bulk_density_at_phi(phi_V, *, E, W, kw, mu, KT):
    """Per-orbital Mulliken density at potential ``phi_V`` from cached
    eigenpairs ``(E, W, kw)`` produced by :func:`_bulk_lead_eigenpairs`.

    A positive ``phi_V`` shifts H by ``-phi*S`` (lowering all eigenvalues
    by ``phi``), so we equivalently shift the chemical potential argument
    of the Fermi function by ``-phi``.
    """
    x = (E - float(phi_V) - float(mu)) / float(KT)
    x_clipped = np.clip(x, -200.0, 200.0)
    f = 1.0 / (1.0 + np.exp(x_clipped))
    f = np.where(x > 200.0, 0.0, f)
    f = np.where(x < -200.0, 1.0, f)
    return np.einsum("k,kn,knm->m", kw, f, W)


# ---------------------------------------------------------------------------
# QATK-style NEGF contour density (Ozaki / SemiCircle + Sancho-Rubio Sigma)
# ---------------------------------------------------------------------------

def _promote_lead_block_stacks(
    H00, H01, S00, S01, H10=None, S10=None,
):
    """Return (H00, H01, H10, S00, S01, S10) as matching k-stacks."""
    H00_k = _promote_to_kstack(H00)
    H01_k = _promote_to_kstack(H01)
    S00_k = _promote_to_kstack(S00)
    S01_k = _promote_to_kstack(S01)
    if H10 is None:
        H10_k = np.conjugate(np.swapaxes(H01_k, -1, -2))
    else:
        H10_k = _promote_to_kstack(H10)
    if S10 is None:
        S10_k = np.conjugate(np.swapaxes(S01_k, -1, -2))
    else:
        S10_k = _promote_to_kstack(S10)
    if not (H00_k.shape == H01_k.shape == H10_k.shape
            == S00_k.shape == S01_k.shape == S10_k.shape):
        raise ValueError("lead block stacks must have matching shapes")
    return H00_k, H01_k, H10_k, S00_k, S01_k, S10_k


def _equilibrium_contour_for_method(
    method: str,
    *,
    mu_lead_eV: float,
    KT_eV: float,
    ozaki_n_poles: int = 64,
    semicircle_dump_dir: str | Path | None = None,
):
    """Return ``(contour_E, contour_W, baseline_per_orbital, hermitise)``."""
    method = str(method).lower()
    if method == "negf_ozaki":
        from energy_integration import OzakiContour
        oc = OzakiContour(mu=float(mu_lead_eV), kT=float(KT_eV),
                          n_poles=int(ozaki_n_poles))
        cE, cw = oc.points_and_weights()
        return cE, cw, float(oc.baseline_per_orbital), True
    if method in ("negf_semicircle", "negf_qatk_semicircle"):
        dump = Path(semicircle_dump_dir or "/tmp/qatk_semicircle_dump")
        cE = np.load(dump / "qatk_contour_E_eV.npy").astype(np.complex128)
        cw = np.load(dump / "qatk_contour_W_eV.npy").astype(np.complex128)
        return cE, cw, 0.0, True
    raise ValueError(
        f"unknown NEGF contour method {method!r}; expected "
        "'negf_ozaki' or 'negf_semicircle'")


def _build_two_pl_device(H00, H01, H10, S00, S01, S10, phi_V: float):
    """Two principal layers with a shared phi shift (bulk periodic segment)."""
    n = int(H00.shape[0])
    phi = float(phi_V)
    H00p = H00 - phi * S00
    H01p = H01 - phi * S01
    H10p = H10 - phi * S10
    H2 = np.zeros((2 * n, 2 * n), dtype=np.complex128)
    S2 = np.zeros((2 * n, 2 * n), dtype=np.complex128)
    H2[:n, :n] = H00p
    H2[n:, n:] = H00p
    H2[:n, n:] = H01p
    H2[n:, :n] = H10p
    S2[:n, :n] = S00
    S2[n:, n:] = S00
    S2[:n, n:] = S01
    S2[n:, :n] = S10
    return H2, S2, H00p, H01p, H10p, S00, S01, S10


def _build_n_pl_device(n_pl, H00, H01, H10, S00, S01, S10, phi_V: float):
    """``n_pl`` principal layers with a shared phi shift (bulk segment).

    The 2-PL form attaches Sigma_L to PL1 atom 0 and Sigma_R to PL2 atom -1,
    so every atom of PL1/PL2 is at most one short-range hop from an
    embedding-edge artifact. Using n_pl >= 3 and reading observables on the
    interior PL (index n_pl//2) keeps the Mulliken on bulk atoms only.
    """
    n_pl = int(n_pl)
    if n_pl < 2:
        raise ValueError("n_pl must be >= 2")
    n = int(H00.shape[0])
    phi = float(phi_V)
    H00p = H00 - phi * S00
    H01p = H01 - phi * S01
    H10p = H10 - phi * S10
    N = n_pl * n
    H_big = np.zeros((N, N), dtype=np.complex128)
    S_big = np.zeros((N, N), dtype=np.complex128)
    for i in range(n_pl):
        s = i * n
        e = s + n
        H_big[s:e, s:e] = H00p
        S_big[s:e, s:e] = S00
        if i + 1 < n_pl:
            sn = e
            en = e + n
            H_big[s:e, sn:en] = H01p
            H_big[sn:en, s:e] = H10p
            S_big[s:e, sn:en] = S01
            S_big[sn:en, s:e] = S10
    return H_big, S_big, H00p, H01p, H10p, S00, S01, S10


def _build_two_pl_device_phi_orb(
    H00, H01, H10, S00, S01, S10, phi_orb: np.ndarray,
):
    """Two principal layers with per-orbital ``H -= phi_orb * S`` (diag shift)."""
    n = int(H00.shape[0])
    phi_orb = np.asarray(phi_orb, dtype=np.float64)
    if phi_orb.shape != (n,):
        raise ValueError(
            f"phi_orb must have shape ({n},), got {phi_orb.shape}")
    phi2 = np.concatenate([phi_orb, phi_orb])
    H2 = np.zeros((2 * n, 2 * n), dtype=np.complex128)
    S2 = np.zeros((2 * n, 2 * n), dtype=np.complex128)
    H2[:n, :n] = H00
    H2[n:, n:] = H00
    H2[:n, n:] = H01
    H2[n:, :n] = H10
    S2[:n, :n] = S00
    S2[n:, n:] = S00
    S2[:n, n:] = S01
    S2[n:, :n] = S10
    diag = np.arange(2 * n)
    H2[diag, diag] -= phi2.astype(np.complex128)
    H00p = H00.copy()
    H00p[diag[:n], diag[:n]] -= phi_orb.astype(np.complex128)
    H01p = H01.copy()
    H10p = H10.copy()
    return H2, S2, H00p, H01p, H10p, S00, S01, S10


def _lead_sigma_arc_cache(lead: SanchoRubioLead, contour_E: np.ndarray):
    """Precompute left/right Sancho-Rubio Sigma on the contour."""
    n_p = int(np.asarray(contour_E).size)
    n_lead = lead.n_lead
    SL = np.zeros((n_p, n_lead, n_lead), dtype=np.complex128)
    SR = np.zeros((n_p, n_lead, n_lead), dtype=np.complex128)
    for ip, z in enumerate(np.asarray(contour_E, dtype=np.complex128)):
        SL[ip] = lead.self_energy(z, side="left")
        SR[ip] = lead.self_energy(z, side="right")
    return SL, SR


_LEAD_NEGF_K_STATE: dict = {}


def _init_lead_negf_k_worker(
    H00_k, H01_k, H10_k, S00_k, S01_k, S10_k,
    kweights, contour_E, contour_W, baseline_per_orbital, hermitise,
    n_pl_total=3,
):
    _LEAD_NEGF_K_STATE.clear()
    _LEAD_NEGF_K_STATE.update({
        "H00_k": np.asarray(H00_k, dtype=np.complex128),
        "H01_k": np.asarray(H01_k, dtype=np.complex128),
        "H10_k": np.asarray(H10_k, dtype=np.complex128),
        "S00_k": np.asarray(S00_k, dtype=np.complex128),
        "S01_k": np.asarray(S01_k, dtype=np.complex128),
        "S10_k": np.asarray(S10_k, dtype=np.complex128),
        "kweights": np.asarray(kweights, dtype=float),
        "contour_E": np.asarray(contour_E, dtype=np.complex128),
        "contour_W": np.asarray(contour_W, dtype=np.complex128),
        "baseline_per_orbital": float(baseline_per_orbital),
        "hermitise": bool(hermitise),
        "n_pl_total": int(n_pl_total),
    })


def _lead_negf_k_worker(args):
    from negf_si import upper_arc_equilibrium_population_recursive

    ik, phi_V = args
    s = _LEAD_NEGF_K_STATE
    ik = int(ik)
    phi_V = float(phi_V)
    H00_k = s["H00_k"][ik]
    H01_k = s["H01_k"][ik]
    H10_k = s["H10_k"][ik]
    S00_k = s["S00_k"][ik]
    S01_k = s["S01_k"][ik]
    S10_k = s["S10_k"][ik]
    n_pl_total = int(s.get("n_pl_total", 3))
    H_big, S_big, H00p, H01p, H10p, S00, S01, S10 = _build_n_pl_device(
        n_pl_total, H00_k, H01_k, H10_k, S00_k, S01_k, S10_k, phi_V)
    lead = SanchoRubioLead(
        H00=H00p, H01=H01p, H10=H10p,
        S00=S00, S01=S01, S10=S10,
        eta=0.0, max_iter=400, tol=1.0e-12)
    SL, SR = _lead_sigma_arc_cache(lead, s["contour_E"])
    _dummy_sigma = lambda *a, **kw: (_ for _ in ()).throw(  # noqa: E731
        RuntimeError("Sigma cache required"))
    n_orb_k = upper_arc_equilibrium_population_recursive(
        H_big, S_big,
        sigma_fn=_dummy_sigma,
        contour_E=s["contour_E"],
        contour_weights=s["contour_W"],
        eta=0.0,
        population_model="mulliken",
        SL_arc_cache=SL,
        SR_arc_cache=SR,
        hermitise=s["hermitise"],
        baseline_per_orbital=s["baseline_per_orbital"],
    )
    return float(s["kweights"][ik]) * n_orb_k


def _lead_negf_density_at_phi(
    phi_V: float,
    *,
    H00_k: np.ndarray,
    H01_k: np.ndarray,
    H10_k: np.ndarray,
    S00_k: np.ndarray,
    S01_k: np.ndarray,
    S10_k: np.ndarray,
    kweights: np.ndarray,
    contour_E: np.ndarray,
    contour_W: np.ndarray,
    baseline_per_orbital: float = 0.0,
    hermitise: bool = True,
    n_workers: int = 1,
    pool: ProcessPoolExecutor | None = None,
    n_pl_total: int = 3,
) -> np.ndarray:
    """Per-orbital Mulliken density of a periodic lead at ``phi_V``.

    Uses the same equilibrium contour + Sancho-Rubio embedding that QATK's
    ``GreensFunction`` path uses for electrode bulk SCF: an ``n_pl_total``-PL
    periodic segment with left/right Sigma from the phi-shifted lead,
    integrated via ``upper_arc_equilibrium_population_recursive``. The
    returned density is read from the *middle* PL (index ``n_pl_total // 2``),
    which is one full PL away from either Sigma so the Mulliken does not
    pick up an embedding-edge artifact. ``n_pl_total=3`` is the cheapest
    choice that gives a clean middle layer.
    """
    from negf_si import upper_arc_equilibrium_population_recursive

    H00_k = _promote_to_kstack(H00_k)
    H01_k = _promote_to_kstack(H01_k)
    H10_k = _promote_to_kstack(H10_k)
    S00_k = _promote_to_kstack(S00_k)
    S01_k = _promote_to_kstack(S01_k)
    S10_k = _promote_to_kstack(S10_k)
    kweights = np.asarray(kweights, dtype=float)
    n_k = H00_k.shape[0]
    if kweights.shape != (n_k,):
        raise ValueError(
            f"kweights shape {kweights.shape} does not match n_k={n_k}")
    wsum = float(kweights.sum())
    if wsum <= 0.0:
        raise ValueError("kweights must sum to a positive value")
    kweights = kweights / wsum

    n_pl_total = int(n_pl_total)
    if n_pl_total < 2:
        raise ValueError("n_pl_total must be >= 2")
    mid_idx = n_pl_total // 2
    n_lead = H00_k.shape[1]
    n_orb_acc = np.zeros(n_pl_total * n_lead, dtype=np.float64)
    nw = clamp_workers(n_workers, n_k)
    tasks = [(ik, float(phi_V)) for ik in range(n_k)]

    def _middle_pl(arr):
        return arr[mid_idx * n_lead:(mid_idx + 1) * n_lead]

    if pool is not None and nw > 1:
        for part in pool.map(_lead_negf_k_worker, tasks, chunksize=1):
            n_orb_acc += part
        return _middle_pl(n_orb_acc)

    if nw > 1:
        init_args = (
            H00_k, H01_k, H10_k, S00_k, S01_k, S10_k,
            kweights, contour_E, contour_W, baseline_per_orbital, hermitise,
            n_pl_total,
        )
        with ProcessPoolExecutor(
                max_workers=nw,
                initializer=_init_lead_negf_k_worker,
                initargs=init_args) as local_pool:
            for part in local_pool.map(_lead_negf_k_worker, tasks, chunksize=1):
                n_orb_acc += part
        return _middle_pl(n_orb_acc)

    _dummy_sigma = lambda *a, **kw: (_ for _ in ()).throw(  # noqa: E731
        RuntimeError("Sigma cache required"))

    for ik in range(n_k):
        H_big, S_big, H00p, H01p, H10p, S00, S01, S10 = _build_n_pl_device(
            n_pl_total,
            H00_k[ik], H01_k[ik], H10_k[ik],
            S00_k[ik], S01_k[ik], S10_k[ik], phi_V)
        lead = SanchoRubioLead(
            H00=H00p, H01=H01p, H10=H10p,
            S00=S00, S01=S01, S10=S10,
            eta=0.0, max_iter=400, tol=1.0e-12)
        SL, SR = _lead_sigma_arc_cache(lead, contour_E)
        n_orb_k = upper_arc_equilibrium_population_recursive(
            H_big, S_big,
            sigma_fn=_dummy_sigma,
            contour_E=contour_E,
            contour_weights=contour_W,
            eta=0.0,
            population_model="mulliken",
            SL_arc_cache=SL,
            SR_arc_cache=SR,
            hermitise=hermitise,
            baseline_per_orbital=float(baseline_per_orbital),
        )
        n_orb_acc += float(kweights[ik]) * n_orb_k
    return _middle_pl(n_orb_acc)


def lead_negf_density_at_phi_orb(
    phi_orb: np.ndarray,
    *,
    H00_k: np.ndarray,
    H01_k: np.ndarray,
    H10_k: np.ndarray,
    S00_k: np.ndarray,
    S01_k: np.ndarray,
    S10_k: np.ndarray,
    kweights: np.ndarray,
    contour_E: np.ndarray,
    contour_W: np.ndarray,
    baseline_per_orbital: float = 0.0,
    hermitise: bool = True,
    sigma_phi_orb: np.ndarray | None = None,
) -> np.ndarray:
    """Per-orbital Mulliken density with spatial ``phi_orb`` on one PL.

    The semi-infinite lead embedding (Sancho-Rubio Sigma) uses the mean
    ``phi_orb`` over the principal layer unless ``sigma_phi_orb`` is given.
    Returns populations on the **first** principal layer only (length n_lead).
    """
    from negf_si import upper_arc_equilibrium_population_recursive

    H00_k = _promote_to_kstack(H00_k)
    H01_k = _promote_to_kstack(H01_k)
    H10_k = _promote_to_kstack(H10_k)
    S00_k = _promote_to_kstack(S00_k)
    S01_k = _promote_to_kstack(S01_k)
    S10_k = _promote_to_kstack(S10_k)
    phi_orb = np.asarray(phi_orb, dtype=np.float64)
    n_lead = H00_k.shape[1]
    if phi_orb.shape != (n_lead,):
        raise ValueError(
            f"phi_orb must have shape ({n_lead},), got {phi_orb.shape}")
    if sigma_phi_orb is None:
        sigma_phi = float(np.mean(phi_orb))
        phi_sigma = np.full(n_lead, sigma_phi, dtype=np.float64)
    else:
        phi_sigma = np.asarray(sigma_phi_orb, dtype=np.float64)
        if phi_sigma.shape != (n_lead,):
            raise ValueError(
                f"sigma_phi_orb must have shape ({n_lead},), "
                f"got {phi_sigma.shape}")

    kweights = np.asarray(kweights, dtype=float)
    n_k = H00_k.shape[0]
    if kweights.shape != (n_k,):
        raise ValueError(
            f"kweights shape {kweights.shape} does not match n_k={n_k}")
    wsum = float(kweights.sum())
    if wsum <= 0.0:
        raise ValueError("kweights must sum to a positive value")
    kweights = kweights / wsum

    n_orb_acc = np.zeros(n_lead, dtype=np.float64)
    _dummy_sigma = lambda *a, **kw: (_ for _ in ()).throw(  # noqa: E731
        RuntimeError("Sigma cache required"))

    for ik in range(n_k):
        H2, S2, _, _, _, _, _, _ = _build_two_pl_device_phi_orb(
            H00_k[ik], H01_k[ik], H10_k[ik],
            S00_k[ik], S01_k[ik], S10_k[ik], phi_orb)
        H00p = H00_k[ik] - phi_sigma * S00_k[ik]
        H01p = H01_k[ik] - phi_sigma * S01_k[ik]
        H10p = H10_k[ik] - phi_sigma * S10_k[ik]
        lead = SanchoRubioLead(
            H00=H00p, H01=H01p, H10=H10p,
            S00=S00_k[ik], S01=S01_k[ik], S10=S10_k[ik],
            eta=0.0, max_iter=400, tol=1.0e-12)
        SL, SR = _lead_sigma_arc_cache(lead, contour_E)
        n_orb_k = upper_arc_equilibrium_population_recursive(
            H2, S2,
            sigma_fn=_dummy_sigma,
            contour_E=contour_E,
            contour_weights=contour_W,
            eta=0.0,
            population_model="mulliken",
            SL_arc_cache=SL,
            SR_arc_cache=SR,
            hermitise=hermitise,
            baseline_per_orbital=float(baseline_per_orbital),
        )
        n_orb_acc += float(kweights[ik]) * n_orb_k[:n_lead]
    return n_orb_acc


def lead_negf_dm_kstack_at_phi(
    phi_V: float,
    *,
    H00_k: np.ndarray,
    H01_k: np.ndarray,
    H10_k: np.ndarray,
    S00_k: np.ndarray,
    S01_k: np.ndarray,
    S10_k: np.ndarray,
    kweights: np.ndarray,
    contour_E: np.ndarray,
    contour_W: np.ndarray,
    baseline_per_orbital: float = 0.0,
    hermitise: bool = True,
    n_pl_total: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Equilibrium DM on the middle principal layer at fixed bulk ``phi_V``.

    Uses the same n-PL periodic segment + Sancho-Rubio Sigma path as
    :func:`_lead_negf_density_at_phi`, but returns the k-resolved spin-up
    density matrix ``P_k`` (middle PL block) in addition to the k-weighted
    Mulliken ``n_orb`` on that layer. The middle PL is one full PL away
    from either Sigma so the DM is free of embedding-edge artifacts.

    Returns
    -------
    n_orb_acc : (n_lead,)
        k-weighted Mulliken population on the middle PL (one spin).
    P_kstack : (n_k, n_lead, n_lead)
        Per-k equilibrium DM on the middle PL (one spin).
    """
    from negf_si import equilibrium_observables_one_k

    H00_k = _promote_to_kstack(H00_k)
    H01_k = _promote_to_kstack(H01_k)
    H10_k = _promote_to_kstack(H10_k)
    S00_k = _promote_to_kstack(S00_k)
    S01_k = _promote_to_kstack(S01_k)
    S10_k = _promote_to_kstack(S10_k)
    kweights = np.asarray(kweights, dtype=float)
    n_k = H00_k.shape[0]
    n_lead = int(H00_k.shape[1])
    if kweights.shape != (n_k,):
        raise ValueError(
            f"kweights shape {kweights.shape} does not match n_k={n_k}")
    wsum = float(kweights.sum())
    if wsum <= 0.0:
        raise ValueError("kweights must sum to a positive value")
    kweights = kweights / wsum

    n_pl_total = int(n_pl_total)
    if n_pl_total < 2:
        raise ValueError("n_pl_total must be >= 2")
    mid_idx = n_pl_total // 2
    m_lo = mid_idx * n_lead
    m_hi = m_lo + n_lead

    phi_V = float(phi_V)
    n_orb_acc = np.zeros(n_lead, dtype=np.float64)
    P_kstack = np.zeros((n_k, n_lead, n_lead), dtype=np.complex128)
    phi_zero = np.zeros(n_pl_total * n_lead, dtype=np.complex128)

    for ik in range(n_k):
        H_big, S_big, _, _, _, _, _, _ = _build_n_pl_device(
            n_pl_total,
            H00_k[ik], H01_k[ik], H10_k[ik],
            S00_k[ik], S01_k[ik], S10_k[ik], phi_V)
        H00p = H00_k[ik] - phi_V * S00_k[ik]
        H01p = H01_k[ik] - phi_V * S01_k[ik]
        H10p = H10_k[ik] - phi_V * S10_k[ik]
        lead = SanchoRubioLead(
            H00=H00p, H01=H01p, H10=H10p,
            S00=S00_k[ik], S01=S01_k[ik], S10=S10_k[ik],
            eta=0.0, max_iter=400, tol=1.0e-12)
        SL, SR = _lead_sigma_arc_cache(lead, contour_E)
        n_orb_k, P_k = equilibrium_observables_one_k(
            H_big, S_big, phi_zero, SL, SR, contour_E, contour_W,
            hermitise=hermitise,
            baseline_per_orbital=float(baseline_per_orbital))
        P_kstack[ik] = P_k[m_lo:m_hi, m_lo:m_hi]
        n_orb_acc += float(kweights[ik]) * n_orb_k[m_lo:m_hi]
    return n_orb_acc, P_kstack


def _lead_orbital_density_at_phi(
    phi_V: float,
    *,
    H00: np.ndarray,
    H01: np.ndarray,
    H10: np.ndarray,
    S00: np.ndarray,
    S01: np.ndarray,
    S10: np.ndarray,
    mu_lead_eV: float,
    KT_eV: float,
    E_grid: np.ndarray,
    eta: float,
    kweights: np.ndarray | None = None,
    pool: ProcessPoolExecutor | None = None,
) -> np.ndarray:
    """Per-orbital electron density of a periodic lead at potential ``phi_V``.

    The rigid eV shift applied to the lead Hamiltonian is exactly ``phi_V``
    (1 V == 1 eV), preserving the overlap structure: ``H00 -> H00 - phi_V S00``.

    Inputs may be 2D matrices (Gamma-only lead) or 3D stacks of shape
    ``(n_k, n_orb, n_orb)`` for a transverse-BZ k-grid; in the latter case
    ``kweights`` of shape ``(n_k,)`` is required and the density is the
    weighted k-sum.

    If ``pool`` is provided (a ``ProcessPoolExecutor`` initialized via
    ``_init_density_worker``), the energy quadrature is parallelized across
    workers. Otherwise the integration runs serially in the current process.
    """
    E_grid = np.asarray(E_grid, dtype=float)
    n_E = E_grid.size
    if n_E < 2:
        raise ValueError("E_grid must have at least two energies")
    dE = _trapezoid_weights(E_grid)

    H00_k = _promote_to_kstack(H00)
    H01_k = _promote_to_kstack(H01)
    H10_k = _promote_to_kstack(H10)
    S00_k = _promote_to_kstack(S00)
    S01_k = _promote_to_kstack(S01)
    S10_k = _promote_to_kstack(S10)
    n_k = H00_k.shape[0]
    if kweights is None:
        kweights = np.full(n_k, 1.0 / n_k)
    else:
        kweights = np.asarray(kweights, dtype=float)
        if kweights.shape != (n_k,):
            raise ValueError(
                f"kweights shape {kweights.shape} does not match n_k={n_k}")
    n_orb = H00_k.shape[1]

    if pool is not None:
        args = [(float(phi_V), float(E)) for E in E_grid]
        chunksize = max(1, n_E // (4 * (pool._max_workers or 1)))
        contribs = list(pool.map(_density_kernel_at_E, args, chunksize=chunksize))
        n_orb_total = np.zeros(n_orb, dtype=float)
        for i, c in enumerate(contribs):
            n_orb_total += dE[i] * c
        return n_orb_total

    n_orb_total = np.zeros(n_orb, dtype=float)
    for i, E in enumerate(E_grid):
        z = E + 1j * eta
        rho_orb_E = np.zeros(n_orb, dtype=float)
        for ik in range(n_k):
            S00 = S00_k[ik]
            H00_shift = H00_k[ik] - phi_V * S00
            H01_shift = H01_k[ik] - phi_V * S01_k[ik]
            H10_shift = H10_k[ik] - phi_V * S10_k[ik]
            g_s = surface_greens_function_sancho_rubio(
                z, H00_shift, H01_shift,
                H10=H10_shift, S00=S00, S01=S01_k[ik], S10=S10_k[ik],
            )
            rho_orb_E += float(kweights[ik]) * (
                -np.imag(np.diag(g_s @ S00)) / np.pi)
        x = (E - mu_lead_eV) / KT_eV
        if x > 200.0:
            f = 0.0
        elif x < -200.0:
            f = 1.0
        else:
            f = 1.0 / (1.0 + np.exp(x))
        n_orb_total += dE[i] * rho_orb_E * f
    return n_orb_total


def solve_lead_bulk_scf(
    *,
    H00: np.ndarray,
    S00: np.ndarray,
    H01: np.ndarray,
    S01: np.ndarray,
    NdNa_per_atom: float,
    mu_lead_eV: float,
    KT_eV: float = 0.025852,
    H10: np.ndarray | None = None,
    S10: np.ndarray | None = None,
    n0_neutral_per_atom: float | None = None,
    atom_offsets: Sequence[int] | None = None,
    orbs_per_atom: int | None = None,
    phi_bracket: tuple[float, float] = (-2.0, 2.0),
    xtol: float = 1.0e-4,
    side: str = "L",
    kweights: np.ndarray | None = None,
    n_kz: int = 64,
    density_method: str = "negf_ozaki",
    ozaki_n_poles: int = 64,
    semicircle_dump_dir: str | Path | None = None,
    # Accepted for backward compatibility with the old surface-GF path; the
    # band-sum approach has no real-axis grid or broadening parameter and
    # ignores them silently.
    E_grid: np.ndarray | None = None,
    eta: float | None = None,
    n_workers: int | None = None,
) -> LeadBulkSCFResult:
    """Solve a periodic lead's bulk SCF for the doping-consistent potential.

    ``density_method`` selects how bulk electron density is evaluated inside
    the brentq root finder:

    * ``'band_sum'`` -- analytic Fermi sum over bulk Bloch bands (fast;
      ~85 mV high on exported Si TB Vbi vs QATK).
    * ``'negf_ozaki'`` -- Ozaki contour + Sancho-Rubio Sigma on a 2-PL
      periodic segment (matches QATK ``GreensFunction`` electrode path).
    * ``'negf_semicircle'`` -- QATK production SemiCircle contour from
      ``semicircle_dump_dir`` (default ``/tmp/qatk_semicircle_dump``).

    For ``negf_*`` methods the density is computed on a two-principal-layer
    periodic segment with left/right lead self-energies; the brentq residual
    uses the first PL's per-atom Mulliken population (both PLs are equivalent
    in the bulk limit).

    ``n0_neutral_per_atom=None`` (default) self-calibrates the neutral
    reference from the per-orbital filling at ``phi=0``. This is the right
    choice ONLY when the lead Fermi level is inside the gap. For a heavily
    doped lead at bias the chemical potential typically lies *inside the
    band* of the canonical (intrinsic) lead Hamiltonian; in that case
    ``_density_at(phi=0, mu_lead)`` already gives a thermal-tail value
    different from 2.0 and the brentq lands on a thermal-tail root rather
    than the textbook band-bending root. Pass an explicit
    ``n0_neutral_per_atom`` (e.g. 2.0 for Bassani Si SP3D5* with 4 valence
    electrons / atom = 2 e/spin/atom) to anchor neutrality to the
    intrinsic insulator value, which makes the brentq root the correct
    band-bending phi independent of where mu_lead sits.

    Sign convention (electron potential):
        ``H_eff = H00 - phi_V * S00``: positive ``phi_V`` lowers electron
        states by ``phi_V``, so more states sit below ``mu_lead_eV``.
        Therefore donor doping -> phi_bulk > 0, acceptor -> phi_bulk < 0,
        matching the textbook PN-junction sign at equilibrium.
    """
    del E_grid, eta
    n_workers = default_n_workers(n_workers)

    method = str(density_method).lower()
    use_negf = method in ("negf_ozaki", "negf_semicircle", "negf_qatk_semicircle")

    H00_k, H01_k, H10_k, S00_k, S01_k, S10_k = _promote_lead_block_stacks(
        H00, H01, S00, S01, H10=H10, S10=S10)
    n_k = H00_k.shape[0]
    n_orb_pl = int(H00_k.shape[1])
    if kweights is None:
        kweights_arr = np.full(n_k, 1.0 / n_k)
    else:
        kweights_arr = np.asarray(kweights, dtype=float)
        if kweights_arr.shape != (n_k,):
            raise ValueError(
                f"kweights shape {kweights_arr.shape} does not match n_k={n_k}")

    E_kn = W_knm = kw_full = None
    contour_E = contour_W = baseline = hermitise = None
    offs = _atom_offsets_for(n_orb_pl, atom_offsets, orbs_per_atom)

    if use_negf:
        contour_E, contour_W, baseline, hermitise = (
            _equilibrium_contour_for_method(
                method,
                mu_lead_eV=mu_lead_eV,
                KT_eV=KT_eV,
                ozaki_n_poles=ozaki_n_poles,
                semicircle_dump_dir=semicircle_dump_dir,
            ))

        init_args = (
            H00_k, H01_k, H10_k, S00_k, S01_k, S10_k,
            kweights_arr, contour_E, contour_W, float(baseline), hermitise,
            3,
        )
        pool = ProcessPoolExecutor(
            max_workers=clamp_workers(n_workers, n_k),
            initializer=_init_lead_negf_k_worker,
            initargs=init_args,
        ) if n_workers > 1 else None

        def _density_at(phi_V):
            return _lead_negf_density_at_phi(
                float(phi_V),
                H00_k=H00_k, H01_k=H01_k, H10_k=H10_k,
                S00_k=S00_k, S01_k=S01_k, S10_k=S10_k,
                kweights=kweights_arr,
                contour_E=contour_E,
                contour_W=contour_W,
                baseline_per_orbital=float(baseline),
                hermitise=bool(hermitise),
                n_workers=n_workers,
                pool=pool,
            )[:n_orb_pl]

        try:
            if n0_neutral_per_atom is None:
                n_orb_neutral = _density_at(0.0)
                n_atom_neutral = _atom_block_sum(n_orb_neutral, offs)
                n0_neutral_per_atom = float(np.mean(n_atom_neutral))
            else:
                n_orb_neutral = _density_at(0.0)
                n0_self = float(np.mean(_atom_block_sum(n_orb_neutral, offs)))
                if abs(float(n0_neutral_per_atom) - n0_self) > 0.01:
                    import warnings
                    warnings.warn(
                        f"n0_neutral_per_atom={n0_neutral_per_atom:.4f} differs from "
                        f"NEGF self-calibrated n0={n0_self:.4f} at phi=0. For "
                        f"density_method={method!r}, omit n0_neutral_per_atom or set "
                        f"it to the self-calibrated value; hard-coding 2.0 collapses "
                        f"both electrode roots to the same phi.",
                        stacklevel=2,
                    )
            target_n_per_atom = (float(n0_neutral_per_atom)
                                 + 0.5 * float(NdNa_per_atom))

            iter_counter = {"calls": 0}

            def residual(phi_V: float) -> float:
                iter_counter["calls"] += 1
                n_orb_arr = _density_at(phi_V)
                return float(
                    np.mean(_atom_block_sum(n_orb_arr, offs)) - target_n_per_atom)

            phi_lo, phi_hi = float(phi_bracket[0]), float(phi_bracket[1])
            if phi_lo >= phi_hi:
                raise ValueError("phi_bracket must satisfy lo < hi")

            f_lo = residual(phi_lo)
            f_hi = residual(phi_hi)
            if f_lo * f_hi > 0.0:
                raise RuntimeError(
                    f"phi bracket [{phi_lo}, {phi_hi}] V does not bracket charge "
                    f"neutrality for NdNa={NdNa_per_atom:+.3e}/atom: "
                    f"residual_lo={f_lo:+.3e}, residual_hi={f_hi:+.3e}. "
                    "Widen the bracket or check that the lead Fermi level lies "
                    "inside the band envelope.")

            phi_bulk_V = brentq(residual, phi_lo, phi_hi, xtol=xtol)
            n_orb_final = _density_at(phi_bulk_V)
            n_atom_final = _atom_block_sum(n_orb_final, offs)
            achieved = float(np.mean(n_atom_final))
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

        ewin = (float(np.real(contour_E).min()),
                float(np.real(contour_E).max()))
        eta_out = 0.0

        return LeadBulkSCFResult(
            side=str(side),
            phi_bulk_V=float(phi_bulk_V),
            n_bulk_orb=n_orb_final,
            n_bulk_atom=n_atom_final,
            n_neutral_orb=n_orb_neutral,
            target_n_per_atom=target_n_per_atom,
            achieved_n_per_atom=achieved,
            iters=int(iter_counter["calls"]),
            bracket=(phi_lo, phi_hi),
            eta=eta_out,
            energy_window=ewin,
            n0_neutral_per_atom=float(n0_neutral_per_atom),
            NdNa_per_atom=float(NdNa_per_atom),
        )
    else:
        if method != "band_sum":
            raise ValueError(
                f"unknown density_method {density_method!r}; expected "
                "'band_sum', 'negf_ozaki', or 'negf_semicircle'")
        E_kn, W_knm, kw_full = _bulk_lead_eigenpairs(
            H00_k=H00_k, H01_k=H01_k, S00_k=S00_k, S01_k=S01_k,
            kweights_xy=kweights_arr, n_kz=int(n_kz),
        )

        def _density_at(phi_V):
            return _bulk_density_at_phi(
                float(phi_V), E=E_kn, W=W_knm, kw=kw_full,
                mu=float(mu_lead_eV), KT=float(KT_eV))

    if n0_neutral_per_atom is None:
        n_orb_neutral = _density_at(0.0)
        n_atom_neutral = _atom_block_sum(n_orb_neutral, offs)
        n0_neutral_per_atom = float(np.mean(n_atom_neutral))
    else:
        n_orb_neutral = _density_at(0.0)
        n0_self = float(np.mean(_atom_block_sum(n_orb_neutral, offs)))
        if use_negf and abs(float(n0_neutral_per_atom) - n0_self) > 0.01:
            import warnings
            warnings.warn(
                f"n0_neutral_per_atom={n0_neutral_per_atom:.4f} differs from "
                f"NEGF self-calibrated n0={n0_self:.4f} at phi=0. For "
                f"density_method={method!r}, omit n0_neutral_per_atom or set "
                f"it to the self-calibrated value; hard-coding 2.0 collapses "
                f"both electrode roots to the same phi.",
                stacklevel=2,
            )
    # Unit convention:
    #   * ``n0_neutral_per_atom`` and ``_atom_block_sum(...)`` are per-spin
    #     per-atom (the band-sum quadrature gives one spin component);
    #     for charge-neutral Si this is 2.0.
    #   * ``NdNa_per_atom`` from ``doping_profile_to_atoms`` is per-atom-
    #     total (electrons summed over both spins): 4e-4 per atom for
    #     2e19/cm^3 with the 20 A^3/atom unit cell.
    # The per-spin doped target therefore picks up N_doping/2: per-spin
    # n_doped = per-spin n_neutral + N_doping_total/2.
    target_n_per_atom = (float(n0_neutral_per_atom)
                         + 0.5 * float(NdNa_per_atom))

    iter_counter = {"calls": 0}

    def residual(phi_V: float) -> float:
        iter_counter["calls"] += 1
        n_orb_arr = _density_at(phi_V)
        return float(
            np.mean(_atom_block_sum(n_orb_arr, offs)) - target_n_per_atom)

    phi_lo, phi_hi = float(phi_bracket[0]), float(phi_bracket[1])
    if phi_lo >= phi_hi:
        raise ValueError("phi_bracket must satisfy lo < hi")

    f_lo = residual(phi_lo)
    f_hi = residual(phi_hi)
    if f_lo * f_hi > 0.0:
        raise RuntimeError(
            f"phi bracket [{phi_lo}, {phi_hi}] V does not bracket charge "
            f"neutrality for NdNa={NdNa_per_atom:+.3e}/atom: "
            f"residual_lo={f_lo:+.3e}, residual_hi={f_hi:+.3e}. "
            "Widen the bracket or check that the lead Fermi level lies "
            "inside the band envelope.")

    phi_bulk_V = brentq(residual, phi_lo, phi_hi, xtol=xtol)
    n_orb_final = _density_at(phi_bulk_V)
    n_atom_final = _atom_block_sum(n_orb_final, offs)
    achieved = float(np.mean(n_atom_final))

    if use_negf:
        ewin = (float(np.real(contour_E).min()),
                float(np.real(contour_E).max()))
        eta_out = 0.0
    else:
        ewin = (float(E_kn.min()), float(E_kn.max()))
        eta_out = 0.0

    return LeadBulkSCFResult(
        side=str(side),
        phi_bulk_V=float(phi_bulk_V),
        n_bulk_orb=n_orb_final,
        n_bulk_atom=n_atom_final,
        n_neutral_orb=n_orb_neutral,
        target_n_per_atom=target_n_per_atom,
        achieved_n_per_atom=achieved,
        iters=int(iter_counter["calls"]),
        bracket=(phi_lo, phi_hi),
        eta=eta_out,
        energy_window=ewin,
        n0_neutral_per_atom=float(n0_neutral_per_atom),
        NdNa_per_atom=float(NdNa_per_atom),
    )


def lead_blocks_from_principal_layers(
    H_left_block: np.ndarray,
    S_left_block: np.ndarray,
    H_right_block: np.ndarray,
    S_right_block: np.ndarray,
):
    """Split a doubled principal-layer block into (H00, H01) and (H10) pairs.

    The QuantumATK export ships ``H_left.npy`` of shape ``(2 n_lead, 2 n_lead)``
    where the first ``n_lead`` orbitals are one principal layer and the second
    ``n_lead`` orbitals are the next periodic image.  This helper returns the
    on-site/hopping blocks ready for ``solve_lead_bulk_scf``.
    """
    H_left_block = np.asarray(H_left_block, dtype=np.complex128)
    S_left_block = np.asarray(S_left_block, dtype=np.complex128)
    H_right_block = np.asarray(H_right_block, dtype=np.complex128)
    S_right_block = np.asarray(S_right_block, dtype=np.complex128)

    if H_left_block.shape != S_left_block.shape:
        raise ValueError("H_left and S_left must have the same shape")
    if H_right_block.shape != S_right_block.shape:
        raise ValueError("H_right and S_right must have the same shape")

    n_full = H_left_block.shape[0]
    if n_full % 2 != 0:
        raise ValueError(
            f"Principal-layer block has odd dimension {n_full}; expected even")
    n_lead = n_full // 2

    def _split(block):
        H00 = block[:n_lead, :n_lead]
        H01 = block[:n_lead, n_lead:]
        H10 = block[n_lead:, :n_lead]
        return H00, H01, H10

    H00_L, H01_L, H10_L = _split(H_left_block)
    S00_L, S01_L, S10_L = _split(S_left_block)
    H00_R, H01_R, H10_R = _split(H_right_block)
    S00_R, S01_R, S10_R = _split(S_right_block)
    return {
        "L": (H00_L, H01_L, H10_L, S00_L, S01_L, S10_L),
        "R": (H00_R, H01_R, H10_R, S00_R, S01_R, S10_R),
    }


def lead_blocks_from_device_endpoints(
    H_device: np.ndarray, S_device: np.ndarray, n_lead: int,
):
    """Slice principal-layer blocks from the first/last ``n_lead`` orbitals.

    Mirrors ``sancho_rubio_leads_from_device_blocks``: the left lead's H00 is
    the first ``n_lead`` orbitals of ``H_device``, with H01 the next
    off-diagonal block, and similarly on the right.

    Accepts both 2D arrays (single k-point or k-summed) and 3D stacks of
    shape ``(n_k, N, N)`` (transverse-BZ k-grid). In the latter case the
    returned block tensors carry a leading k-axis of the same length.
    """
    H_device = np.asarray(H_device, dtype=np.complex128)
    S_device = np.asarray(S_device, dtype=np.complex128)
    if H_device.shape != S_device.shape:
        raise ValueError("H_device and S_device must have the same shape")
    if H_device.ndim not in (2, 3):
        raise ValueError("H_device must be 2D or 3D (k-stack)")
    n = int(n_lead)
    n_total = H_device.shape[-1]
    if n <= 0 or 2 * n > n_total:
        raise ValueError("n_lead must be positive and at most half of N_orb")

    H00_L = H_device[..., :n, :n]
    H01_L = H_device[..., :n, n:2 * n]
    H10_L = H_device[..., n:2 * n, :n]
    S00_L = S_device[..., :n, :n]
    S01_L = S_device[..., :n, n:2 * n]
    S10_L = S_device[..., n:2 * n, :n]

    H00_R = H_device[..., -n:, -n:]
    H01_R = H_device[..., -n:, -2 * n:-n]
    H10_R = H_device[..., -2 * n:-n, -n:]
    S00_R = S_device[..., -n:, -n:]
    S01_R = S_device[..., -n:, -2 * n:-n]
    S10_R = S_device[..., -2 * n:-n, -n:]
    return {
        "L": (H00_L, H01_L, H10_L, S00_L, S01_L, S10_L),
        "R": (H00_R, H01_R, H10_R, S00_R, S01_R, S10_R),
    }
