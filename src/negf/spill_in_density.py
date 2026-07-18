"""QATK-style equilibrium Mulliken charge with spill-in (Stradi PRB 93, 155302).

QuantumATK reports per-orbital Mulliken charge as ``Re diag(P @ S)`` where the
device density matrix ``P`` includes cross-region blocks (``D_LC``, ``D_CR``,
…). The block-tridiagonal contraction in :func:`atk_mulliken_orbital_from_gint`
includes those spill-in terms explicitly.

    On the Berkeley Ozaki contour, the equilibrium ``P`` is represented as

    n_orb = -Im diag(Gint @ S) / pi  +  baseline_per_orbital

    (with optional Hermitisation at complex ``k``), **not** ``Re diag(D @ S)`` with
    ``D = integral G/(2 pi i)`` — Ozaki weights are set up for the former.

    The block ``Gint @ S`` path uses nearest-PL ``G`` blocks only (fast).  The
    equilibrium density-matrix arc uses the **dense** contour ``M = sum w_p G(z_p)``
    via :func:`negf_si.accumulate_weighted_green_on_contour`.  Transport ``G^<`` is
    computed by a separate recursive block propagator (:func:`negf_functions.rgf`),
    not the tridiagonal ``G`` extract used here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dense_negf import mulliken_population_from_density_matrix
from negf_si import (
    _mulliken_population_from_block_density,
    _mulliken_population_from_block_integral,
    assemble_block_tridiagonal,
    integrate_retarded_green_on_contour,
    mulliken_cc_only_from_green_integral,
)
from si_data import DeviceCentralRegionPartitions


@dataclass(frozen=True)
class SpillInReport:
    """Per-region spill-in diagnostics (milli-electrons per atom)."""

    n_full_atom: np.ndarray
    n_cc_only_atom: np.ndarray  # scattering D_CC submatrix only (no spill-in)
    spill_me_atom: np.ndarray
    max_spill_L_ext_me: float
    max_spill_R_ext_me: float
    max_spill_scatter_me: float


def atk_mulliken_orbital_from_gint(
    gint_diag,
    gint_upper,
    gint_lower,
    S,
    *,
    hermitise: bool = False,
) -> np.ndarray:
    """QATK Mulliken with spill-in: block ``Gint @ S`` contraction.

    Equivalent to ``Re diag(P @ S)`` when ``P`` is the equilibrium density
    matrix; on the Ozaki arc this matches ``-Im diag(Gint @ S) / pi``.
    """
    return _mulliken_population_from_block_integral(
        gint_diag, gint_upper, gint_lower, S, hermitise=hermitise)


def atk_mulliken_orbital_from_dm_blocks(
    D_diag,
    D_upper,
    D_lower,
    S,
    *,
    block_size: int,
    n_orb: int,
    scatter_orb=None,
    include_spill_in: bool = True,
) -> np.ndarray:
    """``Re diag(D @ S)`` from block-tridiagonal density-matrix blocks.

    Use when ``D`` is a converged density matrix (e.g. QATK export), not for
    the Ozaki ``G/(2 pi i)`` integral with :class:`OzakiContour` weights.
    """
    S = np.asarray(S, dtype=np.complex128)
    if include_spill_in:
        return _mulliken_population_from_block_density(
            D_diag, D_upper, D_lower, S)

    scatter_orb = np.asarray(scatter_orb, dtype=int)
    if scatter_orb.size == 0:
        raise ValueError("scatter_orb required when include_spill_in=False")
    D = assemble_block_tridiagonal(
        D_diag, D_upper, D_lower, n_orb=n_orb, block_size=block_size)
    idx = scatter_orb
    n_sc = mulliken_population_from_density_matrix(
        D[np.ix_(idx, idx)], S[np.ix_(idx, idx)])
    n_orb_out = np.zeros(n_orb, dtype=np.float64)
    n_orb_out[idx] = n_sc
    return n_orb_out


def _orbital_to_atom_spin(n_orb: np.ndarray, orbs_per_atom: int, spin: float = 2.0):
    opa = int(orbs_per_atom)
    return spin * np.asarray(n_orb, dtype=np.float64).reshape(-1, opa).sum(axis=1)


def equilibrium_mulliken_with_spill_in(
    H,
    S,
    sigma_fn,
    contour_E,
    contour_weights,
    parts: DeviceCentralRegionPartitions,
    *,
    eta: float = 0.0,
    SL_arc_cache=None,
    SR_arc_cache=None,
    hermitise: bool = True,
    baseline_per_orbital: float = 0.0,
    orbs_per_atom: int,
    return_report: bool = False,
):
    """Equilibrium Mulliken charge per orbital (QATK spill-in contraction).

    Returns per-spin orbital populations ``n_orb``. Caller multiplies by 2
    for spin-degenerate Si and sums to atoms.
    """
    S = np.asarray(S, dtype=np.complex128)
    n_orb = int(np.asarray(H).shape[0])

    gint_diag, gint_upper, gint_lower, block_size = (
        integrate_retarded_green_on_contour(
            H, S, sigma_fn, contour_E, contour_weights,
            eta=eta, SL_arc_cache=SL_arc_cache, SR_arc_cache=SR_arc_cache))

    n_orb_full = atk_mulliken_orbital_from_gint(
        gint_diag, gint_upper, gint_lower, S, hermitise=hermitise)
    if baseline_per_orbital != 0.0:
        n_orb_full = n_orb_full + float(baseline_per_orbital)

    if not return_report:
        return n_orb_full

    Gint = assemble_block_tridiagonal(
        gint_diag, gint_upper, gint_lower,
        n_orb=n_orb, block_size=block_size)
    n_orb_cc = mulliken_cc_only_from_green_integral(
        Gint, S, parts.scattering_orb, hermitise=hermitise)
    if baseline_per_orbital != 0.0:
        n_orb_cc = n_orb_cc + float(baseline_per_orbital)

    n_full_atom = _orbital_to_atom_spin(n_orb_full, orbs_per_atom)
    n_cc_atom = _orbital_to_atom_spin(n_orb_cc, orbs_per_atom)
    spill_me = (n_full_atom - n_cc_atom) * 1e3

    def _max_abs(idx):
        idx = np.asarray(idx, dtype=int)
        return float(np.max(np.abs(spill_me[idx]))) if idx.size else 0.0

    report = SpillInReport(
        n_full_atom=n_full_atom,
        n_cc_only_atom=n_cc_atom,
        spill_me_atom=spill_me,
        max_spill_L_ext_me=_max_abs(parts.left_extension_atoms),
        max_spill_R_ext_me=_max_abs(parts.right_extension_atoms),
        max_spill_scatter_me=_max_abs(parts.scattering_atoms),
    )
    return n_orb_full, report


# Shared read-only arrays for the fork-based per-k process pool (inherited via
# copy-on-write; set in negf_kstack_density_with_spill_in before the pool forks).
_SPILL_SHARED = None


def _spill_k_worker(ik):
    """Per-k spill-in density, reading the fork-inherited _SPILL_SHARED globals."""
    s = _SPILL_SHARED
    H = s["H"][ik].copy()
    H[s["diag"], s["diag"]] -= s["dphi"]
    _sig = lambda *a, **kw: (_ for _ in ()).throw(
        RuntimeError("Sigma cache required for spill-in path"))
    return equilibrium_mulliken_with_spill_in(
        H, s["Sk"][ik], _sig, s["cE"], s["cw"], s["parts"],
        SL_arc_cache=s["qL"][ik], SR_arc_cache=s["qR"][ik],
        hermitise=s["herm"], baseline_per_orbital=s["base"],
        orbs_per_atom=s["opa"], return_report=s["report"])


def negf_kstack_density_with_spill_in(
    H_dev_k,
    S_dev_k,
    delta_phi_orb,
    qsigL,
    qsigR,
    contour_E,
    contour_weights,
    kweights,
    parts: DeviceCentralRegionPartitions,
    *,
    orbs_per_atom: int,
    baseline_per_orbital: float = 0.0,
    hermitise: bool = True,
    return_report: bool = False,
    n_workers: int = 1,
):
    """k-weighted device density with QATK-style spill-in Mulliken.

    ``n_workers`` > 1 parallelizes the (independent) per-k contour solves with a
    thread pool; numpy linalg releases the GIL, so this scales on multicore even
    with serial BLAS. Keep per-thread BLAS threads modest to avoid
    oversubscription (e.g. OMP_NUM_THREADS ~ cores / n_workers)."""
    H_dev_k = np.asarray(H_dev_k, dtype=np.complex128)
    S_dev_k = np.asarray(S_dev_k, dtype=np.complex128)
    kweights = np.asarray(kweights, dtype=np.float64)
    delta_phi_orb = np.asarray(delta_phi_orb, dtype=np.complex128)
    n_k = H_dev_k.shape[0]
    n_orb = H_dev_k.shape[1]
    acc = np.zeros(n_orb, dtype=np.float64)
    n_full_k = None
    n_cc_k = None

    sigma_fn = lambda *a, **kw: (_ for _ in ()).throw(
        RuntimeError("Sigma cache required for spill-in path"))

    diag = np.arange(n_orb)

    def _solve_k(ik):
        H = H_dev_k[ik].copy()
        H[diag, diag] -= delta_phi_orb
        return equilibrium_mulliken_with_spill_in(
            H, S_dev_k[ik], sigma_fn,
            contour_E, contour_weights, parts,
            SL_arc_cache=qsigL[ik], SR_arc_cache=qsigR[ik],
            hermitise=hermitise,
            baseline_per_orbital=baseline_per_orbital,
            orbs_per_atom=orbs_per_atom,
            return_report=return_report,
        )

    if int(n_workers) > 1 and n_k > 1:
        # The per-k contour RGF is GIL-bound (many small block solves), so
        # threads don't parallelize -- use PROCESSES. fork lets workers inherit
        # the large fixed arrays via copy-on-write (module global), so only the
        # int index is pickled per task and the small per-k result comes back.
        import multiprocessing as _mp
        from concurrent.futures import ProcessPoolExecutor
        global _SPILL_SHARED
        _SPILL_SHARED = dict(
            H=H_dev_k, Sk=S_dev_k, dphi=delta_phi_orb, diag=diag,
            qL=qsigL, qR=qsigR, cE=contour_E, cw=contour_weights, parts=parts,
            herm=hermitise, base=baseline_per_orbital, opa=orbs_per_atom,
            report=return_report)
        ctx = _mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=int(n_workers),
                                 mp_context=ctx) as ex:
            outs = list(ex.map(_spill_k_worker, range(n_k)))
        _SPILL_SHARED = None
    else:
        outs = [_solve_k(ik) for ik in range(n_k)]

    for ik in range(n_k):
        out = outs[ik]
        if return_report:
            n_orb_k, report_k = out
            wf = float(kweights[ik])
            if n_full_k is None:
                n_full_k = wf * report_k.n_full_atom
                n_cc_k = wf * report_k.n_cc_only_atom
            else:
                n_full_k += wf * report_k.n_full_atom
                n_cc_k += wf * report_k.n_cc_only_atom
        else:
            n_orb_k = out
        acc += float(kweights[ik]) * n_orb_k

    if return_report:
        spill_me = (n_full_k - n_cc_k) * 1e3

        def _max_abs(idx):
            idx = np.asarray(idx, dtype=int)
            return float(np.max(np.abs(spill_me[idx]))) if idx.size else 0.0

        report_last = SpillInReport(
            n_full_atom=n_full_k,
            n_cc_only_atom=n_cc_k,
            spill_me_atom=spill_me,
            max_spill_L_ext_me=_max_abs(parts.left_extension_atoms),
            max_spill_R_ext_me=_max_abs(parts.right_extension_atoms),
            max_spill_scatter_me=_max_abs(parts.scattering_atoms),
        )
        return acc, report_last
    return acc
