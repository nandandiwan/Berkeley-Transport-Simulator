"""NEGF density with overlap matrix S, for the QuantumATK Si nanowire.

Differences from the orthogonal negf_functions.negf_density:
  - overlap_matrix=S threaded into every rgf call
  - electrostatic coupling uses the gauge-correct form  H_eff = H - V0 * phi ⊙ S
    (the potential multiplies the overlap, not the identity, in a
    non-orthogonal basis)
  - lead self-energies are supplied per-energy by an interpolator
    (sigma_fn(E, lead)) rather than recomputed by Sancho-Rubio
  - Fermi level Ef is explicit (absolute energy from ATK)
"""
from __future__ import annotations
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from negf_functions import rgf, KT, V0, N_WORKERS, E_CHARGE, HBAR
from energy_integration import ozaki_poles_and_weights, trapezoid_weights
from lead_self_energy import build_sigma_cache
from dense_negf import (
    dense_retarded_green,
    embed_two_terminal_self_energies,
    mulliken_population_from_density_matrix,
    nonequilibrium_correction_real_axis,
)

# ====================================================================== #
#  per-energy worker                                                     #
# ====================================================================== #
_WS = {}


def _init_worker_si(H, S, eta, SL_cache, SR_cache, population_model,
                    density_mode):
    _WS["H"] = H
    _WS["S"] = S
    _WS["eta"] = eta
    _WS["SL"] = SL_cache
    _WS["SR"] = SR_cache
    _WS["population_model"] = population_model
    _WS["density_mode"] = density_mode


def _lesser_population_diag(G_lesser_diag, G_lesser_offdiag, G_lesser_blocks, S):
    """Return Mulliken-like population density from G< blocks.

    The RGF interface returns diagonal blocks and lower off-diagonal blocks
    G<_{i+1,i}. For the Hermitian density matrix P = -i G</(2pi), the upper
    block is P_{i,i+1} = P_{i+1,i}^dagger.
    """
    if not G_lesser_blocks:
        return np.real(-1j * G_lesser_diag / (2 * np.pi))

    block_size = G_lesser_blocks[0].shape[0]
    n_blocks = len(G_lesser_blocks)
    out = np.zeros(n_blocks * block_size, dtype=float)
    P_diag = [(-1j / (2 * np.pi)) * block for block in G_lesser_blocks]
    P_lower = [(-1j / (2 * np.pi)) * block for block in G_lesser_offdiag]

    for i in range(n_blocks):
        s = i * block_size
        e = s + block_size
        accum = P_diag[i] @ S[s:e, s:e]
        if i > 0:
            s_prev = s - block_size
            accum += P_lower[i - 1] @ S[s_prev:s, s:e]
        if i + 1 < n_blocks:
            s_next = e
            e_next = e + block_size
            P_upper = P_lower[i].conj().T
            accum += P_upper @ S[s_next:e_next, s:e]
        out[s:e] = np.real(np.diag(accum))
    return out


def _block_offsets(n_orb, block_size):
    block_size = int(block_size)
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if int(n_orb) % block_size != 0:
        raise ValueError("n_orb must be divisible by block_size")
    return np.arange(0, int(n_orb) + block_size, block_size, dtype=int)


def _rgf_tridiagonal_blocks(A_diag, A_upper, A_lower):
    """Nearest-neighbour blocks of ``inv(A)`` for block-tridiagonal ``A`` via RGF.

    Returns ``(diag, upper, lower)`` block lists identical (to ~1e-10) to a dense
    ``A.inverse()`` sliced on its tridiagonal, but in O(n_blocks · block^3) instead
    of O(n_orb^3) — the block-Thomas / recursive Green's function.  ``A_upper[i]`` is
    the ``(i, i+1)`` block, ``A_lower[i]`` the ``(i+1, i)`` block.

    Only the block-diagonal and first off-diagonals of ``inv(A)`` are produced; that
    is exactly what the ``Gint @ S`` Mulliken contraction consumes.  Replaces the
    dense per-pole ``pairwise_inverse_cpp`` (Eigen ``A.inverse()`` on the full matrix),
    ~1000x faster per contour pole.  See [[negf-density-slow-dense-inverse]].
    """
    n = len(A_diag)
    A_diag = [np.ascontiguousarray(b, dtype=np.complex128) for b in A_diag]
    A_upper = [np.ascontiguousarray(b, dtype=np.complex128) for b in A_upper]
    A_lower = [np.ascontiguousarray(b, dtype=np.complex128) for b in A_lower]
    if n == 1:
        return [np.linalg.inv(A_diag[0])], [], []

    # Right-connected recursion: gR[i] = inv(A_ii - A_{i,i+1} gR_{i+1} A_{i+1,i}).
    gR = [None] * n
    gR[n - 1] = np.linalg.inv(A_diag[n - 1])
    for i in range(n - 2, -1, -1):
        gR[i] = np.linalg.inv(
            A_diag[i] - A_upper[i] @ gR[i + 1] @ A_lower[i])

    # Left-to-right sweep for the FULL diagonal blocks + nearest off-diagonals.
    # gL is the left-connected block; G_ii closes it with the right-connected gR.
    diag = [None] * n
    upper = [None] * (n - 1)
    lower = [None] * (n - 1)
    gL_prev = None  # left-connected gL[i-1]
    for i in range(n):
        left = (A_lower[i - 1] @ gL_prev @ A_upper[i - 1]
                if i > 0 else 0.0)
        right = (A_upper[i] @ gR[i + 1] @ A_lower[i]
                 if i < n - 1 else 0.0)
        diag[i] = np.linalg.inv(A_diag[i] - left - right)
        # advance the left-connected gL for the next block (no right coupling)
        gL_prev = np.linalg.inv(A_diag[i] - left) if i < n - 1 else gL_prev
    for i in range(n - 1):
        upper[i] = -diag[i] @ A_upper[i] @ gR[i + 1]
        lower[i] = -gR[i + 1] @ A_lower[i] @ diag[i]
    return diag, upper, lower


def _retarded_partial_inverse_blocks(E, H, S, sigL, sigR, eta=0.0):
    """Return block diagonal/nearest-neighbor blocks of ``G(E)``."""
    H = np.asarray(H, dtype=np.complex128)
    S = np.asarray(S, dtype=np.complex128)
    n_orb = H.shape[0]
    block_size = int(sigL.shape[0])
    offsets = _block_offsets(n_orb, block_size)
    z = complex(E)
    if float(eta) > 0.0 and z.imag < float(eta):
        z += 1j * (float(eta) - z.imag)

    A_diag = []
    A_upper = []
    A_lower = []
    n_blocks = len(offsets) - 1
    for i in range(n_blocks):
        s = offsets[i]
        e = offsets[i + 1]
        block = z * S[s:e, s:e] - H[s:e, s:e]
        if i == 0:
            block = block - sigL
        if i == n_blocks - 1:
            block = block - sigR
        A_diag.append(block)
        if i + 1 < n_blocks:
            sn = offsets[i + 1]
            en = offsets[i + 2]
            A_upper.append(z * S[s:e, sn:en] - H[s:e, sn:en])
            A_lower.append(z * S[sn:en, s:e] - H[sn:en, s:e])

    # Block-Thomas RGF for the nearest-neighbour blocks of inv(A) — ~16x faster
    # per pole than the old pairwise_inverse_cpp, which densely inverted the full
    # n_orb x n_orb matrix. Validated to ~3e-14 vs the C-ext on device data; only
    # the tridiagonal blocks are needed for the Gint @ S Mulliken contraction.
    # See [[negf-density-slow-dense-inverse]].
    diag, upper, lower = _rgf_tridiagonal_blocks(A_diag, A_upper, A_lower)
    return list(diag), list(upper), list(lower)


def _extract_tridiagonal_blocks_from_green(G, block_size: int):
    """Nearest-PL diagonal / upper / lower blocks of a dense ``G`` matrix."""
    G = np.asarray(G, dtype=np.complex128)
    n_orb = G.shape[0]
    block_size = int(block_size)
    n_blocks = n_orb // block_size
    diag = []
    upper = []
    lower = []
    for i in range(n_blocks):
        s = i * block_size
        e = s + block_size
        diag.append(G[s:e, s:e].copy())
        if i + 1 < n_blocks:
            sn = e
            en = e + block_size
            upper.append(G[s:e, sn:en].copy())
            lower.append(G[sn:en, s:e].copy())
    return diag, upper, lower


def accumulate_weighted_green_on_contour(
    H,
    S,
    sigma_fn,
    contour_E,
    contour_weights,
    *,
    eta: float = 0.0,
    SL_arc_cache=None,
    SR_arc_cache=None,
    representation: str = "dense",
):
    """Return ``M = sum_p w_p G^R(z_p)`` on an equilibrium contour.

    Parameters
    ----------
    representation : ``"dense"`` or ``"tridiagonal"``
        ``"dense"`` (default): full ``(n_orb, n_orb)`` matrix.  Required for
        equilibrium density-matrix arc assembly because ``G^R`` of a
        block-tridiagonal ``(zS - H - Sigma)`` is generally **not**
        block-tridiagonal — long-range ``G_{ij}`` with ``|i-j|>1`` PL are
        nonzero and contribute to ``(M† - M)``.

        ``"tridiagonal"``: accumulate only PL-diagonal and nearest-neighbour
        blocks (via :func:`pairwise_partial_inverse`).  Faster and sufficient
        for the block ``Gint @ S`` Mulliken extractor, but omits long-range
        ``G`` entries when a dense ``M`` is assembled.
    """
    if representation not in {"dense", "tridiagonal"}:
        raise ValueError("representation must be 'dense' or 'tridiagonal'")

    contour_E = np.asarray(contour_E, dtype=np.complex128)
    contour_weights = np.asarray(contour_weights, dtype=np.complex128)
    if contour_E.shape != contour_weights.shape:
        raise ValueError("contour_E and contour_weights must have the same shape")
    if contour_E.size == 0:
        raise ValueError("contour_E must not be empty")

    H = np.asarray(H, dtype=np.complex128)
    S = np.asarray(S, dtype=np.complex128)
    n_orb = H.shape[0]
    use_cache = SL_arc_cache is not None and SR_arc_cache is not None
    if use_cache:
        if (SL_arc_cache.shape[0] != contour_E.size
                or SR_arc_cache.shape[0] != contour_E.size):
            raise ValueError(
                f"SL/SR_arc_cache shape[0]={SL_arc_cache.shape[0]} must match "
                f"contour_E.size={contour_E.size}")
        block_size = int(SL_arc_cache.shape[-1])
    else:
        sig0 = sigma_fn(contour_E[0], "L")
        block_size = int(sig0.shape[0])

    if representation == "tridiagonal":
        Gint_diag = [np.zeros((block_size, block_size), dtype=np.complex128)
                     for _ in range(n_orb // block_size)]
        Gint_upper = [np.zeros((block_size, block_size), dtype=np.complex128)
                      for _ in range(max(0, n_orb // block_size - 1))]
        Gint_lower = [np.zeros((block_size, block_size), dtype=np.complex128)
                      for _ in range(max(0, n_orb // block_size - 1))]
        for idx, (z, w) in enumerate(zip(contour_E, contour_weights)):
            if use_cache:
                sigL = SL_arc_cache[idx]
                sigR = SR_arc_cache[idx]
            else:
                sigL = sigma_fn(z, "L")
                sigR = sigma_fn(z, "R")
            diag, upper, lower = _retarded_partial_inverse_blocks(
                z, H, S, sigL, sigR, eta=eta)
            for i, block in enumerate(diag):
                Gint_diag[i] += w * block
            for i, block in enumerate(upper):
                Gint_upper[i] += w * block
            for i, block in enumerate(lower):
                Gint_lower[i] += w * block
        M = assemble_block_tridiagonal(
            Gint_diag, Gint_upper, Gint_lower,
            n_orb=n_orb, block_size=block_size)
        return M

    M = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for idx, (z, w) in enumerate(zip(contour_E, contour_weights)):
        if use_cache:
            sigL = SL_arc_cache[idx]
            sigR = SR_arc_cache[idx]
        else:
            sigL = sigma_fn(z, "L")
            sigR = sigma_fn(z, "R")
        G = dense_retarded_green(z, H, S, sigL, sigR, eta=eta)
        M += w * G
    return M


def _mulliken_population_from_block_density(diagonal, upper, lower, S):
    """Return ``Re diag(D S)`` from block-tridiagonal density blocks."""
    S = np.asarray(S, dtype=np.complex128)
    block_size = diagonal[0].shape[0]
    n_blocks = len(diagonal)
    out = np.zeros(n_blocks * block_size, dtype=float)
    for i in range(n_blocks):
        s = i * block_size
        e = s + block_size
        accum = diagonal[i] @ S[s:e, s:e]
        if i > 0:
            sp = s - block_size
            accum += lower[i - 1] @ S[sp:s, s:e]
        if i + 1 < n_blocks:
            sn = e
            en = e + block_size
            accum += upper[i] @ S[sn:en, s:e]
        out[s:e] = np.real(np.diag(accum))
    return out


def _diagonal_population_from_block_density(diagonal):
    return np.real(np.concatenate([np.diag(block) for block in diagonal]))


def _mulliken_population_from_block_integral(
    diagonal, upper, lower, S, hermitise=False
):
    """Return ``-Im diag((int G dz) S) / pi`` from block integrals.

    When ``hermitise=True``, returns ``-Im diag((Gint S + S Gint) / 2) / pi``
    instead. This matters for contours whose ``Gint`` accumulates
    ``G^R(z_p)`` at *complex* energies ``z_p`` (e.g. the Ozaki contour),
    because then ``Gint`` is generally non-Hermitian even though the
    true density matrix is. Without Hermitisation, the per-orbital
    Mulliken charge for *complex* H (k-point phases, magnetisation,
    spin-orbit) carries a systematic ~3% redistribution error that does
    not vanish with the pole count. For real H/S the two answers are
    identical and ``hermitise=False`` is fine.
    """
    S = np.asarray(S, dtype=np.complex128)
    block_size = diagonal[0].shape[0]
    n_blocks = len(diagonal)
    out = np.zeros(n_blocks * block_size, dtype=float)
    for i in range(n_blocks):
        s = i * block_size
        e = s + block_size
        # (Gint S)_block_diag[i]
        gs = diagonal[i] @ S[s:e, s:e]
        if i > 0:
            sp = s - block_size
            gs = gs + lower[i - 1] @ S[sp:s, s:e]
        if i + 1 < n_blocks:
            sn = e
            en = e + block_size
            gs = gs + upper[i] @ S[sn:en, s:e]
        if hermitise:
            # (S Gint)_block_diag[i]
            sg = S[s:e, s:e] @ diagonal[i]
            if i > 0:
                sp = s - block_size
                sg = sg + S[s:e, sp:s] @ upper[i - 1]
            if i + 1 < n_blocks:
                sn = e
                en = e + block_size
                sg = sg + S[s:e, sn:en] @ lower[i]
            accum = 0.5 * (gs + sg)
        else:
            accum = gs
        out[s:e] = -np.imag(np.diag(accum)) / np.pi
    return out


def _diagonal_population_from_block_integral(diagonal):
    return -np.imag(np.concatenate([np.diag(block) for block in diagonal])) / np.pi


def integrate_retarded_green_on_contour(
    H,
    S,
    sigma_fn,
    contour_E,
    contour_weights,
    *,
    eta=0.0,
    SL_arc_cache=None,
    SR_arc_cache=None,
):
    """Contour-integrate retarded ``G^R`` blockwise (PL = Sigma attachment width).

    Returns ``(Gint_diag, Gint_upper, Gint_lower, block_size)`` where each
    list entry is a PL-sized complex block and ``Gint = sum_p w_p G^R(z_p)``.

    **Note:** the returned blocks are the *nearest-neighbour* (block-
    tridiagonal) part of each ``G^R(z_p)``.  The inverse of a block-
    tridiagonal matrix is generally dense, so long-range ``G_{ij}`` (more
    than one PL apart) are omitted here.  That is intentional for the fast
    block ``Gint @ S`` Mulliken path.  For equilibrium **density-matrix**
    arc assembly use :func:`accumulate_weighted_green_on_contour` with
    ``representation="dense"`` instead.
    """
    contour_E = np.asarray(contour_E, dtype=np.complex128)
    contour_weights = np.asarray(contour_weights, dtype=np.complex128)
    if contour_E.shape != contour_weights.shape:
        raise ValueError("contour_E and contour_weights must have the same shape")
    if contour_E.size == 0:
        raise ValueError("contour_E must not be empty")

    use_cache = SL_arc_cache is not None and SR_arc_cache is not None
    if use_cache:
        if (SL_arc_cache.shape[0] != contour_E.size
                or SR_arc_cache.shape[0] != contour_E.size):
            raise ValueError(
                f"SL/SR_arc_cache shape[0]={SL_arc_cache.shape[0]} must match "
                f"contour_E.size={contour_E.size}")
        sig0 = SL_arc_cache[0]
    else:
        sig0 = sigma_fn(contour_E[0], "L")
    block_size = int(sig0.shape[0])
    n_orb = int(np.asarray(H).shape[0])
    n_blocks = n_orb // block_size
    Gint_diag = [np.zeros((block_size, block_size), dtype=np.complex128)
                 for _ in range(n_blocks)]
    Gint_upper = [np.zeros((block_size, block_size), dtype=np.complex128)
                  for _ in range(max(0, n_blocks - 1))]
    Gint_lower = [np.zeros((block_size, block_size), dtype=np.complex128)
                  for _ in range(max(0, n_blocks - 1))]

    for idx, (z, dz) in enumerate(zip(contour_E, contour_weights)):
        if use_cache:
            sigL = SL_arc_cache[idx]
            sigR = SR_arc_cache[idx]
        else:
            sigL = sigma_fn(z, "L")
            sigR = sigma_fn(z, "R")
        diag, upper, lower = _retarded_partial_inverse_blocks(
            z, H, S, sigL, sigR, eta=eta)
        for i, block in enumerate(diag):
            Gint_diag[i] += dz * block
        for i, block in enumerate(upper):
            Gint_upper[i] += dz * block
        for i, block in enumerate(lower):
            Gint_lower[i] += dz * block
    return Gint_diag, Gint_upper, Gint_lower, block_size


def assemble_block_tridiagonal(
    diag_blocks,
    upper_blocks,
    lower_blocks,
    *,
    n_orb: int,
    block_size: int,
) -> np.ndarray:
    """Expand PL block lists into a dense block-tridiagonal ``Gint`` matrix."""
    n_blocks = len(diag_blocks)
    Gint = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for i in range(n_blocks):
        s = i * block_size
        e = s + block_size
        Gint[s:e, s:e] = diag_blocks[i]
        if i + 1 < n_blocks:
            sn = e
            en = e + block_size
            Gint[s:e, sn:en] = upper_blocks[i]
            Gint[sn:en, s:e] = lower_blocks[i]
    return Gint


def accumulate_block_density_integral_on_contour(
    H,
    S,
    sigma_fn,
    contour_E,
    contour_weights,
    *,
    eta: float = 0.0,
    SL_arc_cache=None,
    SR_arc_cache=None,
):
    """Block-RGF contour integral ``D += w_p G(z_p) / (2 pi i)`` per PL block.

    Same pole loop as :func:`contour_equilibrium_population_recursive`, but
    returns the block lists instead of Mulliken ``Re diag(D S)``.
    """
    contour_E = np.asarray(contour_E, dtype=np.complex128)
    contour_weights = np.asarray(contour_weights, dtype=np.complex128)
    if contour_E.shape != contour_weights.shape:
        raise ValueError("contour_E and contour_weights must have the same shape")
    if contour_E.size == 0:
        raise ValueError("contour_E must not be empty")

    H = np.asarray(H, dtype=np.complex128)
    S = np.asarray(S, dtype=np.complex128)
    n_orb = H.shape[0]
    use_cache = SL_arc_cache is not None and SR_arc_cache is not None
    if use_cache:
        if (SL_arc_cache.shape[0] != contour_E.size
                or SR_arc_cache.shape[0] != contour_E.size):
            raise ValueError(
                f"SL/SR_arc_cache shape[0]={SL_arc_cache.shape[0]} must match "
                f"contour_E.size={contour_E.size}")
        block_size = int(SL_arc_cache.shape[-1])
    else:
        sig0 = sigma_fn(contour_E[0], "L")
        block_size = int(sig0.shape[0])

    n_blocks = n_orb // block_size
    D_diag = [np.zeros((block_size, block_size), dtype=np.complex128)
              for _ in range(n_blocks)]
    D_upper = [np.zeros((block_size, block_size), dtype=np.complex128)
               for _ in range(max(0, n_blocks - 1))]
    D_lower = [np.zeros((block_size, block_size), dtype=np.complex128)
               for _ in range(max(0, n_blocks - 1))]

    for idx, (z, w) in enumerate(zip(contour_E, contour_weights)):
        if use_cache:
            sigL = SL_arc_cache[idx]
            sigR = SR_arc_cache[idx]
        else:
            sigL = sigma_fn(z, "L")
            sigR = sigma_fn(z, "R")
        diag, upper, lower = _retarded_partial_inverse_blocks(
            z, H, S, sigL, sigR, eta=eta)
        factor = w / (2.0j * np.pi)
        for i, block in enumerate(diag):
            D_diag[i] += factor * block
        for i, block in enumerate(upper):
            D_upper[i] += factor * block
        for i, block in enumerate(lower):
            D_lower[i] += factor * block
    return D_diag, D_upper, D_lower, block_size


def equilibrium_density_matrix_from_block_integral(
    H,
    S,
    sigma_fn,
    contour_E,
    contour_weights,
    *,
    eta: float = 0.0,
    SL_arc_cache=None,
    SR_arc_cache=None,
    convention: str = "arc_from_M",
) -> np.ndarray:
    """Equilibrium DM from PL block-RGF contour integration.

    ``convention`` selects how block accumulators are turned into ``P``:

    ``arc_from_M``
        ``M = Σ w_p G`` on the block-tridiagonal support (same ``G`` blocks
        as :func:`integrate_retarded_green_on_contour`), then spin-summed
        ``(M† - M) / (πi) + S⁻¹``.

    ``G_integral``
        Per-spin ``D = Σ w_p G / (2πi)`` on block support (same as
        :func:`contour_equilibrium_population_recursive``), assembled and
        spin-summed as ``2 D + S⁻¹``.

    ``G_antisym``
        Spin-summed ``(D - D†) + S⁻¹`` from the block ``D`` integrals.
    """
    if convention not in {"arc_from_M", "G_integral", "G_antisym"}:
        raise ValueError(
            "convention must be 'arc_from_M', 'G_integral', or 'G_antisym'")

    H = np.asarray(H, dtype=np.complex128)
    S = np.asarray(S, dtype=np.complex128)
    n_orb = H.shape[0]
    Sinv = np.linalg.solve(S, np.eye(n_orb, dtype=np.complex128))

    if convention == "arc_from_M":
        gint_diag, gint_upper, gint_lower, block_size = (
            integrate_retarded_green_on_contour(
                H, S, sigma_fn, contour_E, contour_weights,
                eta=eta, SL_arc_cache=SL_arc_cache, SR_arc_cache=SR_arc_cache))
        M = assemble_block_tridiagonal(
            gint_diag, gint_upper, gint_lower,
            n_orb=n_orb, block_size=block_size)
        return (M.conj().T - M) / (np.pi * 1j) + Sinv

    D_diag, D_upper, D_lower, block_size = (
        accumulate_block_density_integral_on_contour(
            H, S, sigma_fn, contour_E, contour_weights,
            eta=eta, SL_arc_cache=SL_arc_cache, SR_arc_cache=SR_arc_cache))
    D = assemble_block_tridiagonal(
        D_diag, D_upper, D_lower, n_orb=n_orb, block_size=block_size)
    if convention == "G_integral":
        return 2.0 * D + Sinv
    return (D - D.conj().T) + Sinv


def equilibrium_density_matrix_from_arc(
    H,
    S,
    sigma_fn,
    contour_E,
    contour_weights,
    *,
    eta: float = 0.0,
    SL_arc_cache=None,
    SR_arc_cache=None,
    representation: str = "dense",
) -> np.ndarray:
    """Equilibrium DM on an Ozaki upper arc: ``(M^H - M) / (2 pi i)``.

    ``M = sum_p w_p G^R(z_p)`` includes long-range ``G`` blocks when
    ``representation="dense"`` (default).  Use ``representation="tridiagonal"``
    only for regression against the legacy block-tridiagonal approximation.
    """
    M = accumulate_weighted_green_on_contour(
        H, S, sigma_fn, contour_E, contour_weights,
        eta=eta, SL_arc_cache=SL_arc_cache, SR_arc_cache=SR_arc_cache,
        representation=representation)
    return (M.conj().T - M) / (2.0 * np.pi * 1j)


def overlap_support_mask(S, *, tol: float = 1e-12) -> np.ndarray:
    """Boolean mask of orbital pairs with nonzero overlap (OpenMX PAO support)."""
    return np.abs(np.asarray(S, dtype=np.complex128)) > float(tol)


def apply_overlap_support_mask(M, S, *, tol: float = 1e-12) -> np.ndarray:
    """Zero matrix elements where ``|S_ij|`` is below ``tol``."""
    out = np.zeros_like(M, dtype=np.complex128)
    mask = overlap_support_mask(S, tol=tol)
    out[mask] = np.asarray(M, dtype=np.complex128)[mask]
    return out


def _interp_sigma_by_imag_energy(z, contour_E, sigL_stack, sigR_stack):
    """Linear interpolation of lead ``Sigma`` along ``Im(z)`` on the contour."""
    contour_E = np.asarray(contour_E, dtype=np.complex128)
    sigL_stack = np.asarray(sigL_stack, dtype=np.complex128)
    sigR_stack = np.asarray(sigR_stack, dtype=np.complex128)
    im = np.imag(contour_E)
    zim = float(np.imag(z))
    if zim <= im[0]:
        return sigL_stack[0], sigR_stack[0]
    if zim >= im[-1]:
        return sigL_stack[-1], sigR_stack[-1]
    j = int(np.searchsorted(im, zim))
    t = (zim - im[j - 1]) / max(im[j] - im[j - 1], 1e-30)
    sL = (1.0 - t) * sigL_stack[j - 1] + t * sigL_stack[j]
    sR = (1.0 - t) * sigR_stack[j - 1] + t * sigR_stack[j]
    return sL, sR


def openmx_zeroth_moment_green(
    H,
    S,
    sigma_fn,
    contour_E,
    *,
    eta: float = 0.0,
    SL_arc_cache=None,
    SR_arc_cache=None,
    R_eV: float = 1e4,
) -> np.ndarray:
    """Return ``μ⁽⁰⁾ = iR·G^C(iR)`` (OpenMX PRB 81, Eq. 26)."""
    z = 1j * float(R_eV)
    if SL_arc_cache is not None and SR_arc_cache is not None:
        sigL, sigR = _interp_sigma_by_imag_energy(
            z, contour_E, SL_arc_cache, SR_arc_cache)
    else:
        sigL = sigma_fn(z, "L")
        sigR = sigma_fn(z, "R")
    G = dense_retarded_green(z, H, S, sigL, sigR, eta=eta)
    return z * G


def _lead_broadening_matrix(n_orb: int, sigma_lead: np.ndarray, *, side: str) -> np.ndarray:
    """Embed lead ``Γ = i(Σ − Σ†)`` on the left or right PL block."""
    sigma_lead = np.asarray(sigma_lead, dtype=np.complex128)
    n_lead = int(sigma_lead.shape[0])
    Gamma = np.zeros((n_orb, n_orb), dtype=np.complex128)
    block = 1j * (sigma_lead - sigma_lead.conj().T)
    side_key = str(side).upper()
    if side_key == "L":
        Gamma[:n_lead, :n_lead] = block
    elif side_key == "R":
        Gamma[-n_lead:, -n_lead:] = block
    else:
        raise ValueError("side must be 'L' or 'R'")
    return Gamma


def spin_summed_equilibrium_density_matrix(
    arc_per_spin: np.ndarray,
    S,
    *,
    mask_arc_by_overlap: bool = False,
    overlap_tol: float = 1e-12,
) -> np.ndarray:
    """Spin-summed equilibrium ``P = 2·arc_per_spin + S⁻¹``."""
    S = np.asarray(S, dtype=np.complex128)
    n_orb = S.shape[0]
    Sinv = np.linalg.solve(S, np.eye(n_orb, dtype=np.complex128))
    arc = np.asarray(arc_per_spin, dtype=np.complex128)
    if mask_arc_by_overlap:
        arc = apply_overlap_support_mask(arc, S, tol=overlap_tol)
    return 2.0 * arc + Sinv


def equilibrium_density_matrix_from_overlap_masked_arc(
    H,
    S,
    sigma_fn,
    contour_E,
    contour_weights,
    *,
    eta: float = 0.0,
    SL_arc_cache=None,
    SR_arc_cache=None,
    representation: str = "dense",
    overlap_tol: float = 1e-12,
) -> np.ndarray:
    """Ozaki arc DM with OpenMX overlap-supported arc (``|S_ij| > tol`` only)."""
    arc_spin = equilibrium_density_matrix_from_arc(
        H, S, sigma_fn, contour_E, contour_weights,
        eta=eta, SL_arc_cache=SL_arc_cache, SR_arc_cache=SR_arc_cache,
        representation=representation)
    return spin_summed_equilibrium_density_matrix(
        arc_spin, S, mask_arc_by_overlap=True, overlap_tol=overlap_tol)


def equilibrium_density_matrix_from_openmx_ozaki_poles(
    H,
    S,
    sigma_fn,
    contour_E,
    contour_weights,
    *,
    eta: float = 0.0,
    SL_arc_cache=None,
    SR_arc_cache=None,
    mu0_R_eV: float = 1e4,
    mu0: np.ndarray | None = None,
    mu0_fraction: float = 0.25,
    include_S_inverse: bool = True,
) -> np.ndarray:
    """OpenMX / Ozaki PRB 75 Eq. (13) pole sum plus optional μ⁽⁰⁾ (PRB 81 Eq. 26).

    Spin-summed::

        P = 2·[μ₀_fraction·μ⁽⁰⁾ + Im(−4iβ Σ_p R_p G(z_p))] + S⁻¹

  where ``μ⁽⁰⁾ = iR·G(iR)`` unless ``mu0`` is supplied explicitly.
    """
    H = np.asarray(H, dtype=np.complex128)
    S = np.asarray(S, dtype=np.complex128)
    contour_E = np.asarray(contour_E, dtype=np.complex128)
    contour_weights = np.asarray(contour_weights, dtype=np.complex128)
    n_orb = H.shape[0]
    n_poles = contour_E.size
    if n_poles == 0:
        raise ValueError("contour_E must not be empty")

    _, R_p = ozaki_poles_and_weights(n_poles)
    beta = 1.0 / KT
    use_cache = SL_arc_cache is not None and SR_arc_cache is not None
    acc = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for ip in range(n_poles):
        if use_cache:
            sigL = SL_arc_cache[ip]
            sigR = SR_arc_cache[ip]
        else:
            sigL = sigma_fn(contour_E[ip], "L")
            sigR = sigma_fn(contour_E[ip], "R")
        G = dense_retarded_green(
            contour_E[ip], H, S, sigL, sigR, eta=eta)
        acc += G * float(R_p[ip])

    poles_part = np.imag(-4.0j * beta * acc).astype(np.complex128)
    if mu0 is None:
        mu0 = openmx_zeroth_moment_green(
            H, S, sigma_fn, contour_E, eta=eta,
            SL_arc_cache=SL_arc_cache, SR_arc_cache=SR_arc_cache,
            R_eV=mu0_R_eV)
    else:
        mu0 = np.asarray(mu0, dtype=np.complex128)
    arc_spin = float(mu0_fraction) * mu0 + poles_part
    if include_S_inverse:
        return spin_summed_equilibrium_density_matrix(arc_spin, S)
    return 2.0 * arc_spin


def hamiltonian_atom_block_support_mask(
    H,
    *,
    opa: int = 10,
    tol: float = 1e-12,
) -> np.ndarray:
    """Boolean mask: True on ``opa×opa`` atom blocks where ``‖H_block‖ > tol``."""
    H = np.asarray(H, dtype=np.complex128)
    n_orb = H.shape[0]
    if n_orb % opa:
        raise ValueError("H side length must be divisible by opa")
    nat = n_orb // opa
    mask = np.zeros((n_orb, n_orb), dtype=bool)
    for ia in range(nat):
        for ja in range(nat):
            r0, c0 = ia * opa, ja * opa
            if np.linalg.norm(H[r0:r0 + opa, c0:c0 + opa]) > tol:
                mask[r0:r0 + opa, c0:c0 + opa] = True
    return mask


def openmx_union_support_mask(
    H,
    S,
    *,
    opa: int = 10,
    overlap_tol: float = 1e-12,
    h_tol: float = 1e-12,
) -> np.ndarray:
    """OpenMX PAO support: nonzero overlap **or** Hamiltonian-coupled pairs."""
    return overlap_support_mask(S, tol=overlap_tol) | hamiltonian_atom_block_support_mask(
        H, opa=opa, tol=h_tol)


def apply_matrix_support_mask(M, mask: np.ndarray) -> np.ndarray:
    """Zero ``M_ij`` where ``mask_ij`` is False."""
    out = np.zeros_like(M, dtype=np.complex128)
    mask = np.asarray(mask, dtype=bool)
    M = np.asarray(M, dtype=np.complex128)
    out[mask] = M[mask]
    return out


def intrinsic_regions_by_pl(
    n_orb: int,
    n_pl: int,
    ext_pl: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split orbitals into left extension | scattering | right extension by PL count."""
    bs = n_orb // n_pl
    ext_orb = int(ext_pl) * bs
    left = np.arange(0, ext_orb, dtype=int)
    right = np.arange(n_orb - ext_orb, n_orb, dtype=int)
    scatter = np.arange(ext_orb, n_orb - ext_orb, dtype=int)
    return left, scatter, right


def openmx_spill_in_arc_mask(
    n_orb: int,
    H: np.ndarray,
    left_orb: np.ndarray,
    scatter_orb: np.ndarray,
    right_orb: np.ndarray,
    *,
    opa: int = 10,
    h_tol: float = 1e-12,
) -> np.ndarray:
    """OpenMX charge-partition analogue for **arc** blocks (Stradi / Ozaki PRB 81).

    Keeps:

    * ``n_cc`` — scattering×scattering blocks with ``H ≠ 0``
    * ``n_sc`` — all cross extension↔scattering blocks (spill-in coupling)
    * ``n_ss`` — extension×extension blocks with ``H ≠ 0`` only

    Zeros long-range extension↔extension and extension↔wrong-side blocks.
    """
    hmask = hamiltonian_atom_block_support_mask(H, opa=opa, tol=h_tol)
    mask = np.zeros((n_orb, n_orb), dtype=bool)
    L = np.asarray(left_orb, dtype=int)
    C = np.asarray(scatter_orb, dtype=int)
    R = np.asarray(right_orb, dtype=int)

    if C.size:
        mask[np.ix_(C, C)] = hmask[np.ix_(C, C)]
    for a, b in ((L, C), (C, L), (C, R), (R, C)):
        if a.size and b.size:
            mask[np.ix_(a, b)] = True
    if L.size:
        mask[np.ix_(L, L)] = hmask[np.ix_(L, L)]
    if R.size:
        mask[np.ix_(R, R)] = hmask[np.ix_(R, R)]
    return mask


def equilibrium_density_matrix_openmx_assembly(
    H,
    S,
    sigma_fn,
    contour_E,
    contour_weights,
    *,
    eta: float = 0.0,
    SL_arc_cache=None,
    SR_arc_cache=None,
    representation: str = "dense",
    support: str = "none",
    spill_in: str = "none",
    mu0: np.ndarray | None = None,
    mu0_compute: bool = False,
    mu0_fraction: float = 0.25,
    mu0_R_eV: float = 1e4,
    overlap_tol: float = 1e-12,
    h_tol: float = 1e-12,
    ext_pl: int = 4,
    left_orb: np.ndarray | None = None,
    scatter_orb: np.ndarray | None = None,
    right_orb: np.ndarray | None = None,
) -> np.ndarray:
    """Equilibrium DM combining OpenMX-style support, μ⁽⁰⁾, and spill-in masking.

    Parameters
    ----------
    support
        ``none`` — dense arc (Berkeley default).
        ``overlap`` — keep arc only where ``|S_ij| > overlap_tol``.
        ``hamiltonian`` — keep arc only on atom blocks with ``‖H_block‖ > h_tol``.
        ``openmx`` — union of overlap and Hamiltonian supports.
    spill_in
        ``none`` — no regional mask.
        ``openmx`` — apply :func:`openmx_spill_in_arc_mask` after ``support``.
    mu0
        If provided, add ``mu0_fraction · μ⁽⁰⁾`` to the per-spin arc before spin
        summation.  Pass explicit array from QATK export or Berkeley
        :func:`openmx_zeroth_moment_green`.
    mu0_compute
        When True and ``mu0`` is None, evaluate ``μ⁽⁰⁾ = iR·G(iR)`` at
        ``mu0_R_eV`` and add ``mu0_fraction`` of it.
    """
    if support not in {"none", "overlap", "hamiltonian", "openmx"}:
        raise ValueError(
            "support must be 'none', 'overlap', 'hamiltonian', or 'openmx'")
    if spill_in not in {"none", "openmx"}:
        raise ValueError("spill_in must be 'none' or 'openmx'")

    H = np.asarray(H, dtype=np.complex128)
    S = np.asarray(S, dtype=np.complex128)
    n_orb = H.shape[0]

    arc_spin = equilibrium_density_matrix_from_arc(
        H, S, sigma_fn, contour_E, contour_weights,
        eta=eta, SL_arc_cache=SL_arc_cache, SR_arc_cache=SR_arc_cache,
        representation=representation)

    if mu0 is not None:
        arc_spin = arc_spin + float(mu0_fraction) * np.asarray(mu0, dtype=np.complex128)
    elif mu0_compute:
        mu0_arr = openmx_zeroth_moment_green(
            H, S, sigma_fn, contour_E, eta=eta,
            SL_arc_cache=SL_arc_cache, SR_arc_cache=SR_arc_cache,
            R_eV=mu0_R_eV)
        arc_spin = arc_spin + float(mu0_fraction) * mu0_arr

    if support == "overlap":
        smask = overlap_support_mask(S, tol=overlap_tol)
        arc_spin = apply_matrix_support_mask(arc_spin, smask)
    elif support == "hamiltonian":
        smask = hamiltonian_atom_block_support_mask(H, tol=h_tol)
        arc_spin = apply_matrix_support_mask(arc_spin, smask)
    elif support == "openmx":
        smask = openmx_union_support_mask(
            H, S, overlap_tol=overlap_tol, h_tol=h_tol)
        arc_spin = apply_matrix_support_mask(arc_spin, smask)

    if spill_in == "openmx":
        if left_orb is None or scatter_orb is None or right_orb is None:
            n_pl = 13 if n_orb == 1040 else max(2, n_orb // 80)
            left_orb, scatter_orb, right_orb = intrinsic_regions_by_pl(
                n_orb, n_pl, ext_pl)
        spill_mask = openmx_spill_in_arc_mask(
            n_orb, H, left_orb, scatter_orb, right_orb, h_tol=h_tol)
        arc_spin = apply_matrix_support_mask(arc_spin, spill_mask)

    return spin_summed_equilibrium_density_matrix(arc_spin, S)


def equilibrium_density_matrix_from_lead_split(
    H,
    S,
    sigma_fn,
    contour_E,
    contour_weights,
    *,
    eta: float = 0.0,
    SL_arc_cache=None,
    SR_arc_cache=None,
    spectral_factor: str = "2pi",
) -> np.ndarray:
    """Equilibrium DM from ``D^L + D^R`` with ``ρ^s = G Γ^s G† / (2π)`` on the contour.

    At ``μ_L = μ_R`` the Ozaki weights in ``contour_weights`` already encode the
    Fermi occupation.  Each pole contributes

        ρ^L(z_p) = G(z_p) Γ^L(z_p) G(z_p)† / factor
        ρ^R(z_p) = G(z_p) Γ^R(z_p) G(z_p)† / factor

    with ``Γ^s = i(Σ^s − Σ^{s†})`` embedded on the lead block.

    ``spectral_factor`` selects ``factor``:

    ``2pi`` — ``2π`` (QATK manual / Meir–Wingreen spectral density convention)
    ``2pii`` — ``2πi`` (contour residue bookkeeping)
    """
    if spectral_factor not in {"2pi", "2pii"}:
        raise ValueError("spectral_factor must be '2pi' or '2pii'")

    H = np.asarray(H, dtype=np.complex128)
    S = np.asarray(S, dtype=np.complex128)
    contour_E = np.asarray(contour_E, dtype=np.complex128)
    contour_weights = np.asarray(contour_weights, dtype=np.complex128)
    if contour_E.shape != contour_weights.shape:
        raise ValueError("contour_E and contour_weights must have the same shape")
    n_orb = H.shape[0]
    use_cache = SL_arc_cache is not None and SR_arc_cache is not None
    if use_cache:
        n_lead = int(SL_arc_cache.shape[-1])
    else:
        sig0 = sigma_fn(contour_E[0], "L")
        n_lead = int(sig0.shape[0])

    denom = 2.0 * np.pi if spectral_factor == "2pi" else 2.0 * np.pi * 1j
    D_spin = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for ip, (z, w) in enumerate(zip(contour_E, contour_weights)):
        if use_cache:
            sigL = SL_arc_cache[ip]
            sigR = SR_arc_cache[ip]
        else:
            sigL = sigma_fn(z, "L")
            sigR = sigma_fn(z, "R")
        G = dense_retarded_green(z, H, S, sigL, sigR, eta=eta)
        Gamma_L = _lead_broadening_matrix(n_orb, sigL, side="L")
        Gamma_R = _lead_broadening_matrix(n_orb, sigR, side="R")
        rho_L = G @ Gamma_L @ G.conj().T / denom
        rho_R = G @ Gamma_R @ G.conj().T / denom
        D_spin += w * (rho_L + rho_R)
    return spin_summed_equilibrium_density_matrix(D_spin, S)


def equilibrium_density_matrix_from_green_stack(
    G_stack: np.ndarray,
    contour_weights: np.ndarray,
    S,
) -> np.ndarray:
    """Spin-summed ``P`` from a precomputed retarded ``G(z_p)`` stack and Ozaki weights."""
    G_stack = np.asarray(G_stack, dtype=np.complex128)
    contour_weights = np.asarray(contour_weights, dtype=np.complex128)
    M = np.zeros_like(G_stack[0], dtype=np.complex128)
    for G, w in zip(G_stack, contour_weights):
        M += w * G
    arc_spin = (M.conj().T - M) / (2.0 * np.pi * 1j)
    return spin_summed_equilibrium_density_matrix(arc_spin, S)


def equilibrium_observables_one_k(
    H,
    S,
    phi_shift_orb,
    qsigL_k,
    qsigR_k,
    contour_E,
    contour_weights,
    *,
    hermitise: bool = True,
    baseline_per_orbital: float = 0.0,
    eta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """One k-point Ozaki contour: Mulliken ``n_orb`` and equilibrium ``P_k``.

    Uses cached lead ``Sigma`` on the contour and block-wise C++ inversion.
    """
    H = np.asarray(H, dtype=np.complex128).copy()
    diag = np.arange(H.shape[0])
    H[diag, diag] -= np.asarray(phi_shift_orb, dtype=np.complex128)
    S = np.asarray(S, dtype=np.complex128)
    sigma_fn = lambda *a, **kw: (_ for _ in ()).throw(
        RuntimeError("Sigma cache required"))
    Gint_diag, Gint_upper, Gint_lower, block_size = (
        integrate_retarded_green_on_contour(
            H, S, sigma_fn, contour_E, contour_weights, eta=eta,
            SL_arc_cache=qsigL_k, SR_arc_cache=qsigR_k))
    n_orb = _mulliken_population_from_block_integral(
        Gint_diag, Gint_upper, Gint_lower, S, hermitise=hermitise)
    if baseline_per_orbital:
        n_orb = n_orb + float(baseline_per_orbital)
    M = accumulate_weighted_green_on_contour(
        H, S, sigma_fn, contour_E, contour_weights, eta=eta,
        SL_arc_cache=qsigL_k, SR_arc_cache=qsigR_k,
        representation="dense")
    P_k = (M.conj().T - M) / (2.0 * np.pi * 1j)
    return n_orb, P_k


def kweighted_equilibrium_observables(
    H_kstack,
    S_kstack,
    kweights,
    phi_shift_orb,
    qsigL,
    qsigR,
    contour_E,
    contour_weights,
    *,
    hermitise: bool = True,
    baseline_per_orbital: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """k-weighted Mulliken ``n_orb`` and DM ``P`` in a single k-loop."""
    H_kstack = np.asarray(H_kstack, dtype=np.complex128)
    S_kstack = np.asarray(S_kstack, dtype=np.complex128)
    kweights = np.asarray(kweights, dtype=np.float64)
    phi_shift_orb = np.asarray(phi_shift_orb, dtype=np.complex128)
    n_k, n_orb, _ = H_kstack.shape
    n_orb_acc = np.zeros(n_orb, dtype=np.float64)
    P_acc = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for ik in range(n_k):
        n_k_orb, P_k = equilibrium_observables_one_k(
            H_kstack[ik], S_kstack[ik], phi_shift_orb,
            qsigL[ik], qsigR[ik], contour_E, contour_weights,
            hermitise=hermitise, baseline_per_orbital=baseline_per_orbital)
        w = float(kweights[ik])
        n_orb_acc += w * n_k_orb
        P_acc += w * P_k
    return n_orb_acc, P_acc


def kweighted_equilibrium_density_matrix(
    H_kstack,
    S_kstack,
    kweights,
    phi_shift_orb,
    qsigL,
    qsigR,
    contour_E,
    contour_weights,
) -> np.ndarray:
    """k-weighted equilibrium DM for bare ``H_bare(k) - phi_shift``."""
    _, P_acc = kweighted_equilibrium_observables(
        H_kstack, S_kstack, kweights, phi_shift_orb, qsigL, qsigR,
        contour_E, contour_weights)
    return P_acc


def mulliken_from_density_matrix(P, S, *, orbs_per_atom: int = 10) -> np.ndarray:
    """Per-atom electron count from spin-summed DM (QATK convention)."""
    P = np.asarray(P, dtype=np.complex128)
    S = np.asarray(S, dtype=np.complex128)
    n_orb = np.real(np.diag(P @ S))
    opa = int(orbs_per_atom)
    return n_orb.reshape(-1, opa).sum(axis=1)


def mulliken_atom_from_kweighted_dm(
    P_kstack,
    S_kstack,
    kweights,
    *,
    orbs_per_atom: int = 10,
) -> np.ndarray:
    """Per-atom Mulliken from k-resolved DM stack."""
    P_kstack = np.asarray(P_kstack, dtype=np.complex128)
    S_kstack = np.asarray(S_kstack, dtype=np.complex128)
    kweights = np.asarray(kweights, dtype=np.float64)
    n_k, n_orb, _ = P_kstack.shape
    opa = int(orbs_per_atom)
    n_orb_acc = np.zeros(n_orb, dtype=np.float64)
    for ik in range(n_k):
        n_orb_acc += float(kweights[ik]) * np.real(
            np.diag(P_kstack[ik] @ S_kstack[ik]))
    return n_orb_acc.reshape(-1, opa).sum(axis=1)


def mulliken_from_green_integral(
    Gint: np.ndarray,
    S: np.ndarray,
    *,
    hermitise: bool = False,
) -> np.ndarray:
    """Per-orbital Mulliken population from ``-Im diag((Gint S)_herm) / pi``.

    Full matrix multiply includes all spill-in cross-blocks (``D_LC`` etc.)
    within the block-tridiagonal Green's function support.
    """
    S = np.asarray(S, dtype=np.complex128)
    Gint = np.asarray(Gint, dtype=np.complex128)
    gs = Gint @ S
    if hermitise:
        sg = S @ Gint
        gs = 0.5 * (gs + sg)
    return -np.imag(np.diag(gs)) / np.pi


def mulliken_cc_only_from_green_integral(
    Gint: np.ndarray,
    S: np.ndarray,
    scatter_orb: np.ndarray,
    *,
    hermitise: bool = False,
) -> np.ndarray:
    """Mulliken using only the scattering-region orbital subset (no spill-in).

    Legacy diagnostic: zeros extension orbitals. Prefer
    :func:`mulliken_intra_lcr_from_green_integral` for spill-in reports.
    """
    scatter_orb = np.asarray(scatter_orb, dtype=int)
    G_sc = Gint[np.ix_(scatter_orb, scatter_orb)]
    S_sc = S[np.ix_(scatter_orb, scatter_orb)]
    n_sc = mulliken_from_green_integral(G_sc, S_sc, hermitise=hermitise)
    n_orb = np.zeros(Gint.shape[0], dtype=np.float64)
    n_orb[scatter_orb] = n_sc
    return n_orb


def mulliken_intra_lcr_from_green_integral(
    Gint: np.ndarray,
    S: np.ndarray,
    parts,
    *,
    hermitise: bool = False,
) -> np.ndarray:
    """Mulliken with cross L|C|R blocks of ``Gint`` zeroed (intra-region only).

    ``n_full - n_intra`` is the spill-in charge from electrode|bulk coupling
    (Stradi et al., PRB 93, 155302), not the entire extension occupancy.
    """
    Gint = np.asarray(Gint, dtype=np.complex128)
    G0 = np.zeros_like(Gint)
    for idx in (
        parts.left_extension_orb,
        parts.scattering_orb,
        parts.right_extension_orb,
    ):
        idx = np.asarray(idx, dtype=int)
        if idx.size:
            G0[np.ix_(idx, idx)] = Gint[np.ix_(idx, idx)]
    return mulliken_from_green_integral(G0, S, hermitise=hermitise)


def contour_equilibrium_population_recursive(
    H,
    S,
    sigma_fn,
    contour_E,
    contour_weights,
    *,
    eta=0.0,
    population_model="mulliken",
):
    """Return orbital population from a block-recursive contour integral."""
    contour_E = np.asarray(contour_E, dtype=np.complex128)
    contour_weights = np.asarray(contour_weights, dtype=np.complex128)
    if contour_E.shape != contour_weights.shape:
        raise ValueError("contour_E and contour_weights must have the same shape")
    if contour_E.size == 0:
        raise ValueError("contour_E must not be empty")
    eta_eff = float(max(float(eta), 0.0))

    sig0 = sigma_fn(contour_E[0], "L")
    n_orb = np.asarray(H).shape[0]
    block_size = int(sig0.shape[0])
    n_blocks = n_orb // block_size
    D_diag = [np.zeros((block_size, block_size), dtype=np.complex128)
              for _ in range(n_blocks)]
    D_upper = [np.zeros((block_size, block_size), dtype=np.complex128)
               for _ in range(max(0, n_blocks - 1))]
    D_lower = [np.zeros((block_size, block_size), dtype=np.complex128)
               for _ in range(max(0, n_blocks - 1))]

    for z, dz in zip(contour_E, contour_weights):
        sigL = sigma_fn(z, "L")
        sigR = sigma_fn(z, "R")
        diag, upper, lower = _retarded_partial_inverse_blocks(
            z, H, S, sigL, sigR, eta=eta)
        for i, block in enumerate(diag):
            D_diag[i] += dz * block / (2j * np.pi)
        for i, block in enumerate(upper):
            D_upper[i] += dz * block / (2j * np.pi)
        for i, block in enumerate(lower):
            D_lower[i] += dz * block / (2j * np.pi)

    if population_model == "mulliken":
        return _mulliken_population_from_block_density(
            D_diag, D_upper, D_lower, S)
    if population_model == "diagonal":
        return _diagonal_population_from_block_density(D_diag)
    raise ValueError("population_model must be 'mulliken' or 'diagonal'")


def finite_temperature_equilibrium_population(
    H,
    S,
    sigma_fn,
    E_min,
    E_max,
    mu,
    *,
    n_points=201,
    eta=1e-3,
    population_model="mulliken",
    return_jacobian=False,
    SL_cache=None,
    SR_cache=None,
    fermi_window_points=64,
    fermi_window_kT=15.0,
):
    """Finite-temperature equilibrium density via real-axis integration.

    Uses the *retarded* Green's function with a Fermi-weighted uniform
    quadrature grid:

        n_a = integral [ -Im (G^r(E) S)_aa / pi ] f(E) dE

    Earlier versions of this routine used the lesser Green's function from
    each lead (``G^r Gamma_L G^a + G^r Gamma_R G^a``), which misses the
    spectral weight of states that are weakly coupled to the leads but
    broadened by the artificial ``eta``. For the present non-orthogonal
    Si NEGF we observed that the lesser-GF formula recovers only ~70% of
    the valence-band density compared with the retarded-GF formula
    (which matches the bulk-lead Sancho-Rubio surface-GF density to
    ~1%). The retarded-GF formula is the correct equilibrium-density
    quadrature when both leads share the same Fermi level.

    If ``return_jacobian=True``, also returns the per-orbital Gummel Jacobian
    J_eq = integral of A * (-df/dE) * V0 dE, which measures the sensitivity
    of the equilibrium density to the electrostatic potential.

    .. note::
       The integrand A(E) * (-df/dE) is sharply peaked at ``mu`` with FWHM
       ~3.5 kT. The bulk ``n_points`` grid spans the full Fermi sea (often
       several eV) and badly under-samples this peak; running the J quadrature
       on that grid systematically returns 1e-4 .. 1e-5 of the true value
       (the integrand is flagged at ~1 grid point inside the Fermi window).
       Therefore J is computed on a *separate* dense grid spanning
       ``[mu - fermi_window_kT * kT, mu + fermi_window_kT * kT]`` with
       ``fermi_window_points`` quadrature samples that call ``sigma_fn``
       directly. ``fermi_window_kT=15`` captures >99.99% of (-df/dE).

    If ``SL_cache`` and ``SR_cache`` are provided (shape [n_points, nL, nL]),
    they are used directly instead of calling ``sigma_fn`` at each point on
    the bulk grid. The Fermi-window pass always calls ``sigma_fn`` because
    its grid is generally distinct from the cache grid.
    """
    H = np.asarray(H, dtype=np.complex128)
    S = np.asarray(S, dtype=np.complex128)
    n_orb = H.shape[0]
    kT = KT
    half_width = float(fermi_window_kT) * kT

    # The integrand A(E) * f(E) is smooth far below mu but has a
    # sharp Fermi-Dirac step (width ~kT) near mu. Trapezoidal on the
    # bulk uniform grid with dE >> kT introduces large quadrature
    # noise in this window, which propagates into noisy ``n`` between
    # SCF iterations and destabilizes the Newton-Poisson step.
    #
    # We build a *merged* grid that:
    #   - keeps the bulk uniform grid OUTSIDE +/- half_width of mu
    #     (cache hit when ``SL_cache``/``SR_cache`` are provided);
    #   - replaces the bulk grid INSIDE the window by a dense uniform
    #     sub-grid with ``fermi_window_points`` samples; ``sigma_fn``
    #     is called fresh on these points.
    # The two segments are spliced at ``mu +/- half_width`` so the
    # merged grid is contiguous and trapezoidal weights along it
    # correctly approximate integration over [E_min, E_max].
    E_pts = np.linspace(float(E_min), float(E_max), int(n_points))
    win_lo = float(mu) - half_width
    win_hi = float(mu) + half_width
    bulk_outside_mask = (E_pts < win_lo) | (E_pts > win_hi)
    bulk_outside_idx = np.where(bulk_outside_mask)[0]

    fw_lo = max(float(E_min), win_lo)
    fw_hi = min(float(E_max), win_hi)
    if fw_hi > fw_lo:
        fw_E = np.linspace(fw_lo, fw_hi, int(fermi_window_points))
    else:
        fw_E = np.zeros(0, dtype=float)

    # Tag each merged-grid point with its source (bulk-cache idx or fw-idx).
    bulk_E_outside = E_pts[bulk_outside_idx]
    bulk_below = bulk_outside_idx[bulk_E_outside < win_lo]
    bulk_above = bulk_outside_idx[bulk_E_outside > win_hi]
    merged_E = np.concatenate([
        E_pts[bulk_below],
        fw_E,
        E_pts[bulk_above],
    ])
    # Tag arrays parallel to merged_E: source ('cache' or 'fw') and the
    # corresponding cache index when 'cache'.
    merged_src = (
        ["cache"] * len(bulk_below)
        + ["fw"] * len(fw_E)
        + ["cache"] * len(bulk_above)
    )
    merged_cache_idx = list(bulk_below) + [-1] * len(fw_E) + list(bulk_above)
    merged_dE = trapezoid_weights(merged_E)

    have_cache = SL_cache is not None and SR_cache is not None
    n_t = np.zeros(n_orb, dtype=float)
    J_t = np.zeros(n_orb, dtype=float) if return_jacobian else None
    for k, E in enumerate(merged_E):
        E_f = float(E)
        if merged_src[k] == "cache" and have_cache:
            sigL = SL_cache[merged_cache_idx[k]]
            sigR = SR_cache[merged_cache_idx[k]]
        else:
            sigL = sigma_fn(E_f, "L")
            sigR = sigma_fn(E_f, "R")
        Gd, Gu, Gl = _retarded_partial_inverse_blocks(
            E_f, H, S, sigL, sigR, eta=eta)
        if population_model == "mulliken":
            A = _mulliken_population_from_block_integral(Gd, Gu, Gl, S)
        else:
            A = _diagonal_population_from_block_integral(Gd)
        fE = 1.0 / (1.0 + np.exp(np.clip((E_f - mu) / kT, -200, 200)))
        n_t += A * fE * merged_dE[k]
        if return_jacobian and (win_lo <= E_f <= win_hi):
            x = np.clip((E_f - mu) / (2 * kT), -100, 100)
            minus_dfdE = 1.0 / (4 * kT) / np.cosh(x)**2
            J_t += A * minus_dfdE * V0 * merged_dE[k]

    if return_jacobian:
        return n_t, J_t
    return n_t


def upper_arc_equilibrium_population_recursive(
    H,
    S,
    sigma_fn,
    contour_E,
    contour_weights,
    *,
    eta=0.0,
    population_model="mulliken",
    SL_arc_cache=None,
    SR_arc_cache=None,
    hermitise=False,
    baseline_per_orbital=0.0,
):
    """Return occupied population from an upper-half-plane contour arc.

    For the retarded Green's function, the occupied zero-temperature real-axis
    integral over ``[E_min, mu]`` can be deformed to the upper semicircle:
    ``n = -Im int_C G(z) dz / pi``. This keeps all self-energy evaluations in
    the analytic upper half-plane, unlike a closed retarded contour around the
    contacted device.

    ``SL_arc_cache``/``SR_arc_cache`` (optional, shape ``(n_pts, n_lead, n_lead)``)
    pre-evaluated lead self-energies at ``contour_E[i]`` -- when provided these
    skip the per-iteration Sancho-Rubio rebuild, which is the dominant cost
    in equilibrium SCF.

    Uses a full ``Gint @ S`` Mulliken contraction so spill-in cross-blocks
    (``D_LC``, ``D_CR``, …) are included (QATK / Stradi PRB 93, 155302).
    """
    if population_model not in {"mulliken", "diagonal"}:
        raise ValueError("population_model must be 'mulliken' or 'diagonal'")

    Gint_diag, Gint_upper, Gint_lower, block_size = (
        integrate_retarded_green_on_contour(
            H, S, sigma_fn, contour_E, contour_weights,
            eta=eta, SL_arc_cache=SL_arc_cache, SR_arc_cache=SR_arc_cache))

    if population_model == "mulliken":
        n_orb = np.asarray(H).shape[0]
        Gint = assemble_block_tridiagonal(
            Gint_diag, Gint_upper, Gint_lower,
            n_orb=n_orb, block_size=block_size)
        n_orb = mulliken_from_green_integral(Gint, S, hermitise=hermitise)
    else:
        n_orb = _diagonal_population_from_block_integral(Gint_diag)
    if baseline_per_orbital != 0.0:
        n_orb = n_orb + float(baseline_per_orbital)
    return n_orb


def _density_one_si(args):
    """Per-energy spectral density with overlap. Equilibrium (single mu=Ef)
    since there is no bias split in the no-doping case; generalize with
    mu_L/mu_R if you add bias."""
    k, E, mu_L, mu_R, mu_ref = args
    H = _WS["H"]; S = _WS["S"]; eta = _WS["eta"]
    sigL = _WS["SL"][k]; sigR = _WS["SR"][k]
    population_model = _WS["population_model"]
    density_mode = _WS["density_mode"]

    # lesser GF from each lead (overlap-aware)
    _, Glt_L, off_L, _, _, _, blocks_L = rgf(
        E, H, sigL, sigR,
        compute_lesser=True, occ_left=1.0, occ_right=0.0,
        overlap_matrix=S, eta=eta, return_diag=True, return_gamma=True,
        return_trace=True)
    _, Glt_R, off_R, _, _, _, blocks_R = rgf(
        E, H, sigL, sigR,
        compute_lesser=True, occ_left=0.0, occ_right=1.0,
        overlap_matrix=S, eta=eta, return_diag=True, return_gamma=True,
        return_trace=True)

    if population_model == "mulliken":
        A_L = _lesser_population_diag(Glt_L, off_L, blocks_L, S)
        A_R = _lesser_population_diag(Glt_R, off_R, blocks_R, S)
    else:
        A_L = np.real(-1j * Glt_L / (2 * np.pi))
        A_R = np.real(-1j * Glt_R / (2 * np.pi))
    A = A_L + A_R

    fL = 1.0 / (1.0 + np.exp(np.clip((E - mu_L)/KT, -200, 200)))
    fR = 1.0 / (1.0 + np.exp(np.clip((E - mu_R)/KT, -200, 200)))
    f_ref = 1.0 / (1.0 + np.exp(np.clip((E - mu_ref)/KT, -200, 200)))

    dn = A_L * (fL - f_ref) + A_R * (fR - f_ref)
    if density_mode == "full":
        n_E = A * f_ref + dn
        p_E = A * (1 - f_ref) - dn
    elif density_mode == "delta_reference":
        n_E = dn
        p_E = -dn
    else:
        raise ValueError(
            "density_mode must be 'full' or 'delta_reference'")

    # LDOS-based Jacobian: d(n-p)/dphi ≈ -2 A df/dE  (per orbital, in V0 units)
    x = np.clip((E - mu_ref) / (2*KT), -100, 100)
    minus_dfdE = 1.0 / (4*KT) / np.cosh(x)**2
    J_E = 2 * A * minus_dfdE * V0
    return n_E, p_E, A, J_E


def negf_density_si(phi_orb, mu_L, mu_R, SL_cache, SR_cache,
                     H_dev, S_dev, E_grid, eta,
                     n_workers=N_WORKERS, verbose=True,
                     population_model="mulliken",
                     density_mode="full",
                     mu_ref=None):
    """Overlap-aware NEGF density on the full device.

    phi_orb: per-orbital electrostatic potential (length N_orb), in V0 units.
    SL_cache, SR_cache: (n_E, nL, nL) lead self-energies, embedded full-size
                        inside the rgf (it places them in the corner blocks).
    H_dev, S_dev: full device Hamiltonian and overlap (N_orb × N_orb).

    Electrostatic coupling (gauge-correct, non-orthogonal):
        H_eff = H_dev - V0 * (phi_orb ⊙ S_dev)
    i.e. each matrix element H_ij is shifted by -V0 * 0.5(phi_i + phi_j) S_ij.
    We use the symmetric form  -V0/2 (D S + S D) with D = diag(phi_orb).

    density_mode:
        ``"full"`` returns the full real-axis density on ``E_grid``.
        ``"delta_reference"`` returns only the left/right nonequilibrium
        correction relative to ``mu_ref``. The caller should add this
        correction to a neutral/reference density before building the Poisson
        source.

    mu_ref:
        Chemical potential used as the density reference. If omitted, the
        lower contact chemical potential is used for backwards compatibility.
        For a neutral fixed background computed at zero-bias ``Ef``, pass
        ``mu_ref=Ef``.

    Returns per-orbital n, p, J, A arrays of length N_orb. In
    ``"delta_reference"`` mode, n and p are corrections, not absolute counts.
    """
    if population_model not in {"mulliken", "diagonal"}:
        raise ValueError("population_model must be 'mulliken' or 'diagonal'")
    if density_mode not in {"full", "delta_reference"}:
        raise ValueError("density_mode must be 'full' or 'delta_reference'")

    N = H_dev.shape[0]
    if mu_ref is None:
        mu_ref = min(mu_L, mu_R)
    mu_ref = float(mu_ref)

    D = phi_orb.astype(complex)
    # symmetric potential coupling: (D S + S D)/2, elementwise via broadcasting
    # (D S)_ij = phi_i S_ij ; (S D)_ij = S_ij phi_j  -> average
    DS = (D[:, None] * S_dev + S_dev * D[None, :]) * 0.5
    H_eff = H_dev - V0 * DS

    args = [(k, E_grid[k], mu_L, mu_R, mu_ref) for k in range(len(E_grid))]
    dE = trapezoid_weights(E_grid)
    n_t = np.zeros(N); p_t = np.zeros(N); A_t = np.zeros(N); J_t = np.zeros(N)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_workers,
                              initializer=_init_worker_si,
                              initargs=(H_eff, S_dev, eta, SL_cache, SR_cache,
                                        population_model, density_mode)) as ex:
        for k, (n_E, p_E, A_E, J_E) in enumerate(ex.map(_density_one_si, args)):
            n_t += n_E * dE[k]; p_t += p_E * dE[k]
            A_t += A_E * dE[k]; J_t += J_E * dE[k]
    if verbose:
        label = "dn" if density_mode == "delta_reference" else "n"
        print(f"  NEGF(Si): {len(E_grid)} E-pts in {time.time()-t0:.1f}s  "
              f"<A>={A_t.mean():.3f} sum({label})={n_t.sum():.2f} "
              f"sum(p)={p_t.sum():.2f}")
    return n_t, p_t, J_t, A_t


def effective_hamiltonian_with_potential(H_dev, S_dev, phi_orb):
    """Return overlap-consistent ``H - V0/2 (Phi S + S Phi)``."""
    D = np.asarray(phi_orb, dtype=np.complex128)
    DS = (D[:, None] * S_dev + S_dev * D[None, :]) * 0.5
    return np.asarray(H_dev, dtype=np.complex128) - V0 * DS


def _pick_contour_correction(mu_ref, mu_L, mu_R):
    if abs(float(mu_ref) - float(mu_L)) <= abs(float(mu_ref) - float(mu_R)):
        return float(mu_L), float(mu_R), "R"
    return float(mu_R), float(mu_L), "L"


def negf_density_si_contour(
    phi_orb,
    mu_L,
    mu_R,
    sigma_fn,
    H_dev,
    S_dev,
    E_window,
    eta,
    *,
    contour_center,
    contour_radius,
    contour_points=96,
    contour_E=None,
    contour_weights=None,
    population_model="mulliken",
    mu_ref=None,
    energy_shift_L=0.0,
    energy_shift_R=0.0,
    equilibrium_method="upper_arc",
    verbose=True,
    n_workers=1,
    **kwargs,
):
    """Block-recursive contour-equilibrium plus real-axis correction.

    This is the Brandbyge/TranSIESTA density split:
    ``D = D_eq(z contour) + Delta D_real``. The returned ``n`` is an absolute
    orbital population, not a correction to be added to the neutral reference.

    Parameters
    ----------
    equilibrium_method : {"upper_arc", "real_axis"}
        How to compute the equilibrium occupied population. ``"upper_arc"``
        (default) integrates ``G^r(z) dz`` along the upper-half-plane
        semicircle from ``E_min`` to ``mu_ref`` and is the physically correct
        and numerically smooth choice (it samples ``sigma_fn`` far from the
        real axis where the GF is regular). ``"real_axis"`` keeps the legacy
        Fermi-weighted real-axis quadrature for backward compatibility; with
        small ``eta`` it severely undersamples eigenvalue peaks and produces
        per-atom Mulliken oscillation.
    """
    if population_model not in {"mulliken", "diagonal"}:
        raise ValueError("population_model must be 'mulliken' or 'diagonal'")
    if equilibrium_method not in {"upper_arc", "real_axis"}:
        raise ValueError(
            "equilibrium_method must be 'upper_arc' or 'real_axis'")
    if mu_ref is None:
        mu_ref = min(mu_L, mu_R)

    H_eff = effective_hamiltonian_with_potential(H_dev, S_dev, phi_orb)
    S_dev = np.asarray(S_dev, dtype=np.complex128)

    def shifted_sigma(E, lead="L"):
        lead_key = str(lead).upper()
        if lead_key == "L":
            return sigma_fn(E + energy_shift_L, lead="L")
        if lead_key == "R":
            return sigma_fn(E + energy_shift_R, lead="R")
        raise ValueError("lead must be 'L' or 'R'")

    if contour_E is None or contour_weights is None:
        from energy_integration import SemicircleContour
        if contour_center is None or contour_radius is None:
            raise ValueError(
                "contour_center and contour_radius are required when "
                "contour_E/contour_weights are not supplied")
        contour = SemicircleContour(
            float(contour_center) - float(contour_radius),
            float(contour_center) + float(contour_radius),
            n_points=contour_points)
        contour_E, contour_weights = contour.points_and_weights()
    contour_E_np = np.asarray(contour_E, dtype=np.complex128)
    contour_E_min = float(np.min(np.real(contour_E_np)))
    contour_E_max = float(np.max(np.real(contour_E_np)))
    eq_n_points = max(int(contour_points), 32)

    eq_SL = kwargs.get("eq_SL_cache")
    eq_SR = kwargs.get("eq_SR_cache")
    if eq_SL is None or eq_SR is None:
        eq_E_pts = np.linspace(contour_E_min, contour_E_max, eq_n_points)
        nL_eq = int(sigma_fn(eq_E_pts[0] + energy_shift_L, "L").shape[0])
        eq_SL = np.zeros((eq_n_points, nL_eq, nL_eq), dtype=np.complex128)
        eq_SR = np.zeros((eq_n_points, nL_eq, nL_eq), dtype=np.complex128)
        for k, E in enumerate(eq_E_pts):
            eq_SL[k] = sigma_fn(E + energy_shift_L, lead="L")
            eq_SR[k] = sigma_fn(E + energy_shift_R, lead="R")

    # The Jacobian J = dn/d(phi orbital) under a uniform Fermi-window
    # response. We always compute it via the dense Fermi-window real-axis
    # quadrature inside ``finite_temperature_equilibrium_population`` (the
    # window is narrow, ~15 kT, and well-resolved even with small eta).
    # When equilibrium_method == "real_axis" we use the same call to also
    # provide ``n_eq``; when "upper_arc" we discard ``_n_real`` and replace
    # ``n_eq`` with the smooth upper-arc occupied-density integral.
    _n_real, J_eq = finite_temperature_equilibrium_population(
        H_eff,
        S_dev,
        shifted_sigma,
        contour_E_min,
        contour_E_max,
        mu_ref,
        n_points=eq_n_points,
        eta=eta,
        population_model=population_model,
        return_jacobian=True,
        SL_cache=eq_SL,
        SR_cache=eq_SR,
    )
    if equilibrium_method == "upper_arc":
        # The occupied-density upper-arc runs from E_min up to mu_ref
        # along the upper semicircle. We rebuild the contour here (the
        # caller-supplied ``contour_E``/``contour_weights`` may span
        # ``[E_min, E_max]`` for legacy reasons; we always want the
        # arc to terminate at mu_ref so its integral equals the exact
        # zero-temperature occupied count).
        from energy_integration import SemicircleContour
        eq_arc = SemicircleContour(
            float(contour_E_min), float(mu_ref), n_points=eq_n_points)
        eq_arc_E, eq_arc_w = eq_arc.points_and_weights()
        # Optional pre-evaluated upper-arc Sigma cache (per-k SCF speedup):
        # pass-through from caller via kwargs. Cache must have been built
        # at exactly these eq_arc_E points (with the same energy_shift).
        SL_arc = kwargs.get("arc_SL_cache")
        SR_arc = kwargs.get("arc_SR_cache")
        n_eq = upper_arc_equilibrium_population_recursive(
            H_eff,
            S_dev,
            shifted_sigma,
            eq_arc_E,
            eq_arc_w,
            eta=0.0,
            population_model=population_model,
            SL_arc_cache=SL_arc,
            SR_arc_cache=SR_arc,
        )
    else:
        n_eq = _n_real

    noneq_SL = kwargs.get("noneq_SL_cache")
    noneq_SR = kwargs.get("noneq_SR_cache")
    if noneq_SL is None or noneq_SR is None:
        noneq_SL, noneq_SR = build_sigma_cache(
            sigma_fn,
            E_window,
            nL=int(sigma_fn(E_window[0], "L").shape[0]),
            energy_shift_L=energy_shift_L,
            energy_shift_R=energy_shift_R,
        )
    dn_orb, _, J_noneq, A_t = negf_density_si(
        phi_orb,
        mu_L,
        mu_R,
        noneq_SL,
        noneq_SR,
        H_dev,
        S_dev,
        E_window,
        eta,
        n_workers=n_workers,
        verbose=False,
        population_model=population_model,
        density_mode="delta_reference",
        mu_ref=mu_ref,
    )
    n_t = n_eq + dn_orb
    p_t = np.zeros_like(n_t)
    # Use J_eq only -- it is now resolved with a dense Fermi-window
    # quadrature in finite_temperature_equilibrium_population. J_noneq
    # comes from a coarse bulk grid (~3 kT spacing) and adds large
    # quadrature noise that destabilizes the SCF Newton step. For
    # equilibrium (mu_L == mu_R == mu_ref) J_noneq's analytical
    # contribution is small anyway because the dn correction itself
    # vanishes; the dominant J is J_eq.
    J_t = J_eq

    if verbose:
        print(
            f"  NEGF(Si contour, eq={equilibrium_method}): "
            f"{eq_n_points} eq pts + {len(E_window)} noneq pts  "
            f"sum(n)={n_t.sum():.2f}")
    return n_t, p_t, J_t, A_t


def _fermi(E, mu):
    return 1.0 / (1.0 + np.exp(np.clip((E - mu) / KT, -200, 200)))


def _transport_one_si(args):
    k, E, mu_L, mu_R = args
    H = _WS["H"]; S = _WS["S"]; eta = _WS["eta"]
    sigL = _WS["SL"][k]; sigR = _WS["SR"][k]
    _, _, _, Gamma_L, Gamma_R, G_1N = rgf(
        E, H, sigL, sigR,
        compute_lesser=False,
        overlap_matrix=S,
        eta=eta,
        return_diag=False,
        return_gamma=True,
        return_g_trans=True,
    )
    T_E = float(np.real(np.trace(Gamma_L @ G_1N @ Gamma_R @ G_1N.conj().T)))
    f_window = _fermi(E, mu_L) - _fermi(E, mu_R)
    return T_E, T_E * f_window


def negf_transport_si(phi_orb, mu_L, mu_R, SL_cache, SR_cache,
                       H_dev, S_dev, E_grid, eta,
                       n_workers=N_WORKERS, verbose=True):
    """Compute overlap-aware Landauer transmission/current after SCF.

    Returns ``(current_A, T_E, I_integrand)`` where ``I_integrand`` is
    ``T(E) * (f_L - f_R)`` on the supplied eV grid. The current uses the
    spin-degenerate prefactor ``2 q^2 / h`` for an eV energy integral.
    """
    D = phi_orb.astype(complex)
    DS = (D[:, None] * S_dev + S_dev * D[None, :]) * 0.5
    H_eff = H_dev - V0 * DS

    args = [(k, E_grid[k], mu_L, mu_R) for k in range(len(E_grid))]
    T_E = np.zeros(len(E_grid), dtype=np.float64)
    I_integrand = np.zeros(len(E_grid), dtype=np.float64)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_workers,
                              initializer=_init_worker_si,
                              initargs=(H_eff, S_dev, eta, SL_cache, SR_cache,
                                        "mulliken", "full")) as ex:
        for k, (T_val, I_val) in enumerate(ex.map(_transport_one_si, args)):
            T_E[k] = max(float(T_val), 0.0)
            I_integrand[k] = float(I_val)

    dE = np.gradient(E_grid)
    prefactor = E_CHARGE**2 / (np.pi * HBAR)
    current_A = float(prefactor * np.sum(I_integrand * dE))
    if verbose:
        print(f"  transport(Si): {len(E_grid)} E-pts in {time.time()-t0:.1f}s  "
              f"I={current_A:.4e} A  <T>={T_E.mean():.3e} maxT={T_E.max():.3e}")
    return current_A, T_E, I_integrand


def _transport_one_si_full(args):
    k, E, mu_L, mu_R = args
    H = _WS["H"]; S = _WS["S"]; eta = _WS["eta"]
    sigL = _WS["SL"][k]; sigR = _WS["SR"][k]
    G = dense_retarded_green(
        E, H, S, sigma_L=sigL, sigma_R=sigR, eta=eta)
    Sigma_L = embed_two_terminal_self_energies(H.shape[0], sigL, np.zeros((0, 0)))
    Sigma_R = embed_two_terminal_self_energies(H.shape[0], np.zeros((0, 0)), sigR)
    Gamma_L = 1j * (Sigma_L - Sigma_L.conj().T)
    Gamma_R = 1j * (Sigma_R - Sigma_R.conj().T)
    T_E = float(np.real(np.trace(Gamma_L @ G @ Gamma_R @ G.conj().T)))
    f_window = _fermi(E, mu_L) - _fermi(E, mu_R)
    return T_E, T_E * f_window


def negf_transport_si_full_inversion(phi_orb, mu_L, mu_R, SL_cache, SR_cache,
                                      H_dev, S_dev, E_grid, eta,
                                      n_workers=N_WORKERS, verbose=True):
    """Compute Landauer transmission/current using full dense inversion.

    This is slower than the recursive Green's-function path, but it evaluates
    the textbook full-device expression ``Tr[Gamma_L G Gamma_R G^dagger]`` and
    is useful for notebook validation/IV sweeps.
    """
    D = phi_orb.astype(complex)
    DS = (D[:, None] * S_dev + S_dev * D[None, :]) * 0.5
    H_eff = H_dev - V0 * DS

    args = [(k, E_grid[k], mu_L, mu_R) for k in range(len(E_grid))]
    T_E = np.zeros(len(E_grid), dtype=np.float64)
    I_integrand = np.zeros(len(E_grid), dtype=np.float64)

    t0 = time.time()
    if n_workers == 1:
        _init_worker_si(H_eff, S_dev, eta, SL_cache, SR_cache, "mulliken", "full")
        iterator = map(_transport_one_si_full, args)
        for k, (T_val, I_val) in enumerate(iterator):
            T_E[k] = max(float(T_val), 0.0)
            I_integrand[k] = float(I_val)
    else:
        with ProcessPoolExecutor(max_workers=n_workers,
                                  initializer=_init_worker_si,
                                  initargs=(H_eff, S_dev, eta, SL_cache, SR_cache,
                                            "mulliken", "full")) as ex:
            for k, (T_val, I_val) in enumerate(ex.map(_transport_one_si_full, args)):
                T_E[k] = max(float(T_val), 0.0)
                I_integrand[k] = float(I_val)

    dE = np.gradient(E_grid)
    prefactor = E_CHARGE**2 / (np.pi * HBAR)
    current_A = float(prefactor * np.sum(I_integrand * dE))
    if verbose:
        print(f"  transport-full(Si): {len(E_grid)} E-pts in {time.time()-t0:.1f}s  "
              f"I={current_A:.4e} A  <T>={T_E.mean():.3e} maxT={T_E.max():.3e}")
    return current_A, T_E, I_integrand


def equivalent_bulk_device_dm(
    P_arc_kstack: np.ndarray,
    D_bulk_L_kstack: np.ndarray,
    D_bulk_R_kstack: np.ndarray,
    z_atom: np.ndarray,
    z_junction: float,
    *,
    pl_orb: int = 80,
    orbs_per_atom: int = 10,
    junction_half_pl: int = 0,
) -> np.ndarray:
    """QATK equivalent-bulk device density matrix (two-probe boundary DM).

    Reproduces QATK's ``calculateDensityMatrix`` construction for a doped two-probe
    device *given the converged Hamiltonian*, without a Poisson solve.  Verified on
    ``TB_pn_junction_2e19_ozakiM64``: QATK's device DM follows the isolated
    **doped bulk-electrode** DM in *every* principal layer (max|QATK − bulk| ≤ 1e-3
    per orbital across all 13 PLs), because at 2e19 the depletion width is sub-atomic
    so the device is quasi-neutral bulk end-to-end.  The only region where the device
    genuinely departs from bulk is the metallurgical-junction PL (the depletion dip),
    which the electronic contour ("arc") captures to <0.01 me.

    Construction:

      * every principal layer is filled with the tiled bulk-electrode DM of its side
        (``D_bulk_L`` for ``z < z_junction``, ``D_bulk_R`` otherwise) — this is the
        equivalent-bulk boundary condition that injects the majority-carrier density
        ``4 + NdNa`` the finite-device arc misses at the contacts;
      * the junction PL (± ``junction_half_pl`` neighbours) is overwritten with the
        arc block, supplying the smooth depletion transition.

    On ``TB_pn_junction_2e19_ozakiM64`` vs QATK Mulliken this gives max|Δn| = 0.051
    me/atom (arc-only 0.344, tiled-bulk-only 0.774) and matches QATK's k-summed DM
    diagonal 10x better than the arc (L2 0.024 vs 0.249).  The residual 0.05 me is the
    terminal-atom open-surface relaxation (QATK's edge atom relaxes from bulk −0.40 me
    to −0.35 me): a genuine device-surface effect, neither pure-bulk nor pure-arc.

    Parameters
    ----------
    P_arc_kstack : ndarray, shape (n_k, n_orb, n_orb)
        Berkeley electronic contour ("arc") DM per k (contour of the converged H).
    D_bulk_L_kstack, D_bulk_R_kstack : ndarray, shape (n_k, m, m)
        Isolated doped bulk-electrode equilibrium DMs (unit-cell block, ``m | pl_orb``);
        tiled block-diagonally to fill a principal layer.
    z_atom : ndarray, shape (n_atoms,)
        Per-atom transport-axis coordinate (orbital order), monotonically increasing.
    z_junction : float
        Metallurgical p/n junction coordinate (same units as ``z_atom``).
    pl_orb : int
        Orbitals per principal layer (80 = 8 atoms for the Si sp3d5s* set).
    orbs_per_atom : int
        Orbitals per atom (10 for Si sp3d5s*).
    junction_half_pl : int
        Extra principal layers on each side of the junction PL that also take the arc.

    Returns
    -------
    P_dev_kstack : ndarray, shape (n_k, n_orb, n_orb)
        Equivalent-bulk device DM per k.
    """
    P_arc = np.asarray(P_arc_kstack, dtype=np.complex128)
    DL = np.asarray(D_bulk_L_kstack, dtype=np.complex128)
    DR = np.asarray(D_bulk_R_kstack, dtype=np.complex128)
    z = np.asarray(z_atom, dtype=float)
    n_k, n_orb, _ = P_arc.shape
    if n_orb % pl_orb:
        raise ValueError(f"n_orb {n_orb} not divisible by pl_orb {pl_orb}")
    n_pl = n_orb // pl_orb
    m = DL.shape[-1]
    if pl_orb % m:
        raise ValueError(f"pl_orb {pl_orb} not divisible by bulk unit {m}")
    reps = pl_orb // m
    if z.shape[0] != n_orb // int(orbs_per_atom):
        raise ValueError("z_atom length must equal n_orb / orbs_per_atom")

    def _tile(blk_k):
        out = np.zeros((n_k, pl_orb, pl_orb), dtype=np.complex128)
        for r in range(reps):
            sl = slice(r * m, (r + 1) * m)
            out[:, sl, sl] = blk_k
        return out

    tiledL = _tile(DL)
    tiledR = _tile(DR)

    z_pl = z.reshape(n_pl, pl_orb // int(orbs_per_atom)).mean(axis=1)
    j_pl = int(np.argmin(np.abs(z_pl - float(z_junction))))

    P_dev = np.zeros_like(P_arc)
    for pl in range(n_pl):
        sl = slice(pl * pl_orb, (pl + 1) * pl_orb)
        if abs(pl - j_pl) <= int(junction_half_pl):
            P_dev[:, sl, sl] = P_arc[:, sl, sl]
        else:
            P_dev[:, sl, sl] = tiledL[:] if z_pl[pl] < float(z_junction) else tiledR[:]
    return P_dev


def equivalent_bulk_full_dm(
    P_arc_kstack: np.ndarray,
    P_ref_kstack: np.ndarray,
    n_diag_target_atom: np.ndarray,
    *,
    pl_orb: int = 80,
    orbs_per_atom: int = 10,
    ref_pl: int | None = None,
    ref_pl_p: int | None = None,
    ref_pl_n: int | None = None,
    own_pls: tuple = (),
    n_offset: int = 2,
) -> np.ndarray:
    """QATK full (non-PSD) two-probe device DM = arc + tiled bulk coherence + n(z).

    Reconstructs QATK's exported ``calculateDensityMatrix`` — a non-PSD real-space
    empirical-TB object, see [[full-dm-offdiag-is-qatk-construction]] — from the PSD
    physical arc projector plus a *single bulk-uniform coherence block* replicated
    across every principal layer, with the diagonal set to the equivalent-bulk n(z).

    Structure proven on ``TB_pn_junction_2e19_ozakiM64`` (k-summed): the correction
    ``Δ = P_QATK − P_arc`` is Hermitian, traceless, and translationally uniform,
    confined to H's neighbour range — on-site PL block ‖Δ₀₀‖=0.641, NN ‖Δ₀₁‖=0.273,
    2nd-neighbour ~0.01, ~0 beyond — and identical on the p and n sides (‖p−n‖≈7e-4).
    Its large entries are off-diagonal orbital coherence (bulk intra-atom
    redistribution, ~0 per atom); the small correlated *per-atom* part is the ±0.34 me
    dopant ramp, supplied separately by the equivalent-bulk n(z).

    Construction:
      1. tile the on-site / NN / 2nd-neighbour coherence blocks of
         ``Δ = P_ref − P_arc`` taken from one interior layer ``ref_pl`` across all PLs;
      2. add to the arc (base projector);
      3. shift each atom's 10-orbital diagonal so its Mulliken equals
         ``n_diag_target_atom`` (the equivalent-bulk carrier density, see
         :func:`equivalent_bulk_device_dm`).

    Result vs QATK's full DM: ‖P − P_QATK‖_F = 0.019 (arc 2.67, 140x), occupation
    spectrum reproduced *exactly* (eig [−0.142, 2.027], 205 negative eigenvalues =
    QATK), and n(z) to 0.051 me. The residual 0.019 is the small PL-to-PL
    non-uniformity of Δ (single reference block); use per-region references to reduce.

    Circularity note: for a *predictive* build (no QATK DM), pass a ``P_ref_kstack``
    whose interior coherence equals the isolated bulk-electrode Δ (80-orb bulk DM with
    intra-PL + NN coupling — not yet dumped; the 40-orb block-diagonal tile in
    :func:`equivalent_bulk_device_dm` lacks the coupling). Passing QATK's own DM as
    ``P_ref`` demonstrates the *structure* (one interior block reproduces all 13 PLs
    incl. both contacts to 0.019), which is the scientific claim.

    Parameters
    ----------
    P_arc_kstack : ndarray, shape (n_k, n_orb, n_orb)
        Berkeley Ozaki-contour arc DM per k (PSD physical projector).
    P_ref_kstack : ndarray, shape (n_k, n_orb, n_orb)
        Reference DM whose interior supplies the bulk coherence Δ (QATK's DM for the
        structural demonstration; a bulk-computed DM for a predictive build).
    n_diag_target_atom : ndarray, shape (n_atoms,)
        Per-atom Mulliken to impose on the diagonal (equivalent-bulk n(z)).
    pl_orb, orbs_per_atom : int
        Orbitals per principal layer (80) and per atom (10).
    ref_pl : int, optional
        Single interior PL to source ONE coherence block tiled everywhere (the
        "one bulk block reproduces all" claim). Overrides ref_pl_p/ref_pl_n.
    ref_pl_p, ref_pl_n : int, optional
        Separate interior bulk references for the p (i < junction) and n halves
        (default n_pl//4, 3*n_pl//4). The coherence drifts weakly with the built-in
        potential, so per-half refs beat a single central ref.
    own_pls : tuple of int
        PLs that use their OWN coherence block instead of the bulk reference — for
        the contacts and junction, whose local environment (open boundary, potential
        kink) differs from bulk. Device-specific; drives the residual toward the floor.
    n_offset : int
        Highest PL neighbour offset to tile (2 = on-site + NN + 2nd).

    Match ladder on ``TB_pn_junction_2e19_ozakiM64`` (‖P−P_QATK‖, arc baseline
    k-summed 2.67 / per-k 7.73; all reproduce the exact spectrum eig[−0.142,2.027],
    205 neg, and n(z) to 0.051 me):
      * single interior ref .......... k-summed 0.0101, per-k 0.0289 (265x)
      * interior p/n refs + boundary
        own-blocks (contacts+junction)  k-summed 0.0039, per-k 0.0106 (685x)

    Returns
    -------
    P_dev_kstack : ndarray, shape (n_k, n_orb, n_orb)
        Full non-PSD device DM per k.
    """
    P_arc = np.asarray(P_arc_kstack, dtype=np.complex128)
    P_ref = np.asarray(P_ref_kstack, dtype=np.complex128)
    n_k, n_orb, _ = P_arc.shape
    if n_orb % pl_orb:
        raise ValueError(f"n_orb {n_orb} not divisible by pl_orb {pl_orb}")
    n_pl = n_orb // pl_orb
    opa = int(orbs_per_atom)
    n_atoms = n_orb // opa
    n_diag = np.asarray(n_diag_target_atom, dtype=float)
    if n_diag.shape[0] != n_atoms:
        raise ValueError("n_diag_target_atom length must equal n_orb / orbs_per_atom")
    # Interior bulk reference PLs. A single ``ref_pl`` tiles one block everywhere
    # (the "one bulk block reproduces all" claim). Separate p/n interior refs +
    # ``own_pls`` (contacts, junction) capture the weak environment dependence of the
    # coherence at the boundaries, driving the residual lower.
    if ref_pl_p is None:
        ref_pl_p = ref_pl if ref_pl is not None else n_pl // 4
    if ref_pl_n is None:
        ref_pl_n = ref_pl if ref_pl is not None else (3 * n_pl) // 4
    for r in (ref_pl_p, ref_pl_n):
        if not (0 < r < n_pl - 1):
            raise ValueError("reference PLs must be interior (need both NN neighbours)")
    own = set(int(p) for p in own_pls)
    j_pl = (ref_pl_p + ref_pl_n) // 2                    # approx junction PL

    D_ref = P_ref - P_arc

    def _blk(M, i, j):
        return M[:, i * pl_orb:(i + 1) * pl_orb, j * pl_orb:(j + 1) * pl_orb].copy()

    def _ref_for(i):
        return ref_pl_p if i < j_pl else ref_pl_n

    def coh_block(i, o):
        """Coherence block for row-PL ``i`` at offset ``o``: own block if ``i`` (or its
        offset partner) is a boundary/junction PL, else the interior bulk reference."""
        if i in own or (i + o) in own:
            return _blk(D_ref, i, i + o)
        r = _ref_for(i)
        return _blk(D_ref, r, r + o)

    P_dev = P_arc.copy()
    for o in range(int(n_offset) + 1):
        for i in range(n_pl - o):
            blk = coh_block(i, o)
            r = slice(i * pl_orb, (i + 1) * pl_orb)
            c = slice((i + o) * pl_orb, (i + o + 1) * pl_orb)
            P_dev[:, r, c] += blk
            if o > 0:
                P_dev[:, c, r] += blk.conj().transpose(0, 2, 1)

    # set each atom's diagonal Mulliken to the equivalent-bulk target (per k, S≈I)
    di = np.arange(n_orb)
    cur = np.real(P_dev[:, di, di]).reshape(n_k, n_atoms, opa).sum(axis=2)
    shift = (n_diag[None, :] - cur) / opa           # (n_k, n_atoms)
    P_dev[:, di, di] += np.repeat(shift, opa, axis=1)
    return P_dev
