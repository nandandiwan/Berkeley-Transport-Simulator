"""Lead Sigma cache builders for PN device SCF (no dolfinx dependency).

Methods
-------
* ``recursion`` — López–Sancho–Rubio with QATK ``RecursionSelfEnergy`` defaults
  (``tol=1e-13``, ``max_iter=400``). Same algorithm ATK documents as
  ``RecursionSelfEnergy``; typically within ~1e-3 of dumped QATK Σ per element.
* ``sancho`` — legacy alias (``tol=1e-12``).
* ``qatk_file`` — load ``qatk_sigma_{L,R}.npy`` from ``qatk_compute_sigma.py``
  (bit-exact vs that ATK run for the same contour + k-grid + lead H).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from lead_self_energy import SanchoRubioLead
from recursion_self_energy import (
    QATK_RECURSION_MAX_ITER,
    QATK_RECURSION_TOLERANCE,
    RecursionSelfEnergyLead,
)


def _promote_lead_blocks_for_sancho(blocks):
    """Unpack k-stacks and apply H01/H10 swap for Sancho/Recursion orientation.

    See ``silicon_pn_bias._build_berkeley_sigma_cache_contour`` for the
    convention: device export stores PL_0→PL_1 in ``H01``; ``SanchoRubioLead``
    expects coupling *into* the semi-infinite lead.
    """
    H00_k, H01_raw, H10_raw, S00_k, S01_raw, S10_raw = blocks
    H01_k = np.asarray(H10_raw, dtype=np.complex128)
    H10_k = np.asarray(H01_raw, dtype=np.complex128)
    S01_k = np.asarray(S10_raw, dtype=np.complex128)
    S10_k = np.asarray(S01_raw, dtype=np.complex128)
    H00_k = np.asarray(H00_k, dtype=np.complex128)
    S00_k = np.asarray(S00_k, dtype=np.complex128)
    return H00_k, H01_k, H10_k, S00_k, S01_k, S10_k


def build_recursion_sigma_cache(
    blocks,
    phi_bulk_V,
    contour_E,
    *,
    tol: float = QATK_RECURSION_TOLERANCE,
    max_iter: int = QATK_RECURSION_MAX_ITER,
    energy_shift_V: float = 0.0,
) -> np.ndarray:
    """QATK ``RecursionSelfEnergy``-compatible Σ at Ozaki/SemiCircle poles.

    When ``energy_shift_V`` is non-zero the lead Hamiltonian is built at
    ``phi_bulk_V`` (QATK bulk Hartree in the lead frame) but each pole is
    evaluated at ``z_pole + energy_shift_V``.  This implements the matched
    ``sigma(E + shift)`` convention used by QATK's biased contacts without
    rebuilding the HDF5 Σ cache when Berkeley's Dirichlet ``BC_L/R`` drifts
    from QATK's ``phi_L=0``, ``phi_R=Vbi`` gauge.
    """
    H00_k, H01_k, H10_k, S00_k, S01_k, S10_k = _promote_lead_blocks_for_sancho(
        blocks)
    n_k, n_lead, _ = H00_k.shape
    contour_E = np.asarray(contour_E, dtype=np.complex128)
    n_p = int(contour_E.size)
    sigma_arc = np.zeros((n_k, n_p, n_lead, n_lead), dtype=np.complex128)

    phi = float(phi_bulk_V)
    dE = float(energy_shift_V)
    H00_phi_k = H00_k - phi * S00_k
    H01_phi_k = H01_k - phi * S01_k
    H10_phi_k = H10_k - phi * S10_k

    for ik in range(n_k):
        lead = RecursionSelfEnergyLead(
            H00=H00_phi_k[ik], H01=H01_phi_k[ik], H10=H10_phi_k[ik],
            S00=S00_k[ik], S01=S01_k[ik], S10=S10_k[ik],
            eta=0.0, max_iter=max_iter, tol=tol,
        )
        for ip, z_pole in enumerate(contour_E):
            sigma_arc[ik, ip] = lead.self_energy(
                complex(z_pole) + dE, side="right")
    return sigma_arc


def qatk_gauge_sigma_shifts(
    BC_L_V: float,
    BC_R_V: float,
    Vbi_qatk_V: float,
) -> tuple[float, float, float, float]:
    """Return ``(phi_L_lead, shift_L, phi_R_lead, shift_R)`` for phi-matched Σ.

    QATK's HDF5 / exported lead blocks embed bulk Hartree at ``phi_L=0`` and
    ``phi_R=Vbi_qatk``.  Berkeley ``lead_bulk_scf`` places contacts at
    ``BC_L``, ``BC_R``.  The energy-shift convention keeps the lead H at the
    QATK bulk values and evaluates ``Sigma(z + BC - phi_QATK_bulk)``.
    """
    phi_L_lead = 0.0
    phi_R_lead = float(Vbi_qatk_V)
    shift_L = float(BC_L_V) - phi_L_lead
    shift_R = float(BC_R_V) - phi_R_lead
    return phi_L_lead, shift_L, phi_R_lead, shift_R


def build_phi_matched_sigma_caches(
    blocks_L,
    blocks_R,
    contour_E,
    BC_L_V: float,
    BC_R_V: float,
    Vbi_qatk_V: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Recursion Σ caches matched to Berkeley BCs in the QATK lead frame."""
    phi_L, dE_L, phi_R, dE_R = qatk_gauge_sigma_shifts(
        BC_L_V, BC_R_V, Vbi_qatk_V)
    qsigL = build_recursion_sigma_cache(
        blocks_L, phi_L, contour_E, energy_shift_V=dE_L)
    qsigR = build_recursion_sigma_cache(
        blocks_R, phi_R, contour_E, energy_shift_V=dE_R)
    return qsigL, qsigR


def build_berkeley_sigma_cache(blocks, phi_bulk_V, contour_E):
    """Legacy Sancho-Rubio cache (tol=1e-12). Prefer ``build_recursion_sigma_cache``."""
    H00_k, H01_k, H10_k, S00_k, S01_k, S10_k = _promote_lead_blocks_for_sancho(
        blocks)
    n_k, n_lead, _ = H00_k.shape
    n_p = int(np.asarray(contour_E).size)
    sigma_arc = np.zeros((n_k, n_p, n_lead, n_lead), dtype=np.complex128)
    phi = float(phi_bulk_V)
    H00_phi_k = H00_k - phi * S00_k
    H01_phi_k = H01_k - phi * S01_k
    H10_phi_k = H10_k - phi * S10_k
    for ik in range(n_k):
        lead = SanchoRubioLead(
            H00=H00_phi_k[ik], H01=H01_phi_k[ik], H10=H10_phi_k[ik],
            S00=S00_k[ik], S01=S01_k[ik], S10=S10_k[ik],
            eta=0.0, max_iter=400, tol=1.0e-12,
        )
        for ip, z_pole in enumerate(np.asarray(contour_E)):
            sigma_arc[ik, ip] = lead.self_energy(complex(z_pole), side="right")
    return sigma_arc


def load_qatk_sigma_cache(
    cache_dir: str | Path,
    contour_E: np.ndarray,
    *,
    atol: float = 1.0e-9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load ``qatk_sigma_{L,R}.npy`` and verify contour alignment.

    Returns ``(sigma_L, sigma_R, qE_loaded)`` with shapes
    ``(n_k, n_p, n_lead, n_lead)``.
    """
    cache_dir = Path(cache_dir)
    qsigL = np.load(cache_dir / "qatk_sigma_L.npy")
    qsigR = np.load(cache_dir / "qatk_sigma_R.npy")
    qE_path = cache_dir / "qatk_sigma_contour_E.npy"
    if not qE_path.is_file():
        raise FileNotFoundError(
            f"missing {qE_path}; run qatk_scripts/qatk_compute_sigma.py")
    qE = np.load(qE_path)
    cE = np.asarray(contour_E, dtype=np.complex128)
    if qsigL.shape[1] != cE.size:
        raise ValueError(
            f"QATK sigma pole count {qsigL.shape[1]} != contour {cE.size}")
    if not np.allclose(qE, cE, atol=atol):
        raise ValueError(
            "QATK sigma contour mismatch: reload cache at this contour or "
            "use --sigma-method recursion")
    return qsigL, qsigR, qE


def build_sigma_cache(
    blocks,
    phi_bulk_V,
    contour_E,
    *,
    method: str = "recursion",
    qatk_cache_dir: str | Path | None = None,
    side: str = "L",
) -> np.ndarray:
    """Build or load Σ for one lead.

    ``method``:
      * ``recursion`` / ``qatk_recursion`` — López–Sancho–Rubio, tol=1e-13
      * ``sancho`` / ``berkeley`` — legacy tol=1e-12
      * ``qatk_file`` — requires ``qatk_cache_dir`` (loads both sides; ``side``
        selects L or R from the same files)
    """
    tag = str(method).lower()
    if tag in ("qatk_file", "qatk", "qatk_dump"):
        if qatk_cache_dir is None:
            raise ValueError("qatk_cache_dir required for method=qatk_file")
        qsigL, qsigR, _ = load_qatk_sigma_cache(qatk_cache_dir, contour_E)
        return qsigL if str(side).upper().startswith("L") else qsigR
    if tag in ("sancho", "berkeley", "legacy"):
        return build_berkeley_sigma_cache(blocks, phi_bulk_V, contour_E)
    return build_recursion_sigma_cache(blocks, phi_bulk_V, contour_E)


def max_abs_sigma_diff(
    sigma_a: np.ndarray,
    sigma_b: np.ndarray,
) -> float:
    """Max |ΔΣ| over all k, poles, orbitals."""
    return float(np.max(np.abs(np.asarray(sigma_a) - np.asarray(sigma_b))))
