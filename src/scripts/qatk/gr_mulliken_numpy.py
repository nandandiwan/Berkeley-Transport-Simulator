# -*- coding: utf-8 -*-
"""Pure-numpy G^R block extraction and Ozaki Mulliken (no Berkeley imports).

Used by ``qatk_GR_block_mulliken_export.py`` (atkpython) and Berkeley probes.
"""
from __future__ import absolute_import

import numpy as np

HARTREE_TO_EV = 27.211386245988


def green_manual(z, H, S, sL, sR, n_lead):
    """Dense retarded G^R(z) = (zS - H - Σ)^{-1}."""
    n = H.shape[0]
    A = complex(z) * S - H
    A[:n_lead, :n_lead] -= sL
    A[-n_lead:, -n_lead:] -= sR
    return np.linalg.inv(A)


def extract_nn_pl_blocks(G, block_size, n_orb):
    """Nearest-neighbour PL blocks from a dense G matrix."""
    bs = int(block_size)
    n_blocks = n_orb // bs
    diag, upper, lower = [], [], []
    for i in range(n_blocks):
        s, e = i * bs, (i + 1) * bs
        diag.append(np.asarray(G[s:e, s:e], dtype=np.complex128))
        if i + 1 < n_blocks:
            sn, en = e, e + bs
            upper.append(np.asarray(G[s:e, sn:en], dtype=np.complex128))
            lower.append(np.asarray(G[sn:en, s:e], dtype=np.complex128))
    return diag, upper, lower


def assemble_block_tridiagonal(diag_blocks, upper_blocks, lower_blocks,
                               *, n_orb, block_size):
    """Expand PL block lists to a dense block-tridiagonal matrix."""
    bs = int(block_size)
    n_blocks = len(diag_blocks)
    G = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for i in range(n_blocks):
        s, e = i * bs, (i + 1) * bs
        G[s:e, s:e] = diag_blocks[i]
        if i + 1 < n_blocks:
            sn, en = e, e + bs
            G[s:e, sn:en] = upper_blocks[i]
            G[sn:en, s:e] = lower_blocks[i]
    return G


def accumulate_gint_from_stack(G_stack, contour_W):
    """Gint = sum_p w_p G(z_p)."""
    G_stack = np.asarray(G_stack, dtype=np.complex128)
    cw = np.asarray(contour_W, dtype=np.complex128)
    Gint = np.zeros_like(G_stack[0], dtype=np.complex128)
    for G, w in zip(G_stack, cw):
        Gint += w * G
    return Gint


def accumulate_gint_blocks_from_stack(G_stack, contour_W, block_size, n_orb):
    """Gint as NN PL block lists."""
    G_stack = np.asarray(G_stack, dtype=np.complex128)
    cw = np.asarray(contour_W, dtype=np.complex128)
    bs = int(block_size)
    n_blocks = n_orb // bs
    Gd = [np.zeros((bs, bs), dtype=np.complex128) for _ in range(n_blocks)]
    Gu = [np.zeros((bs, bs), dtype=np.complex128) for _ in range(n_blocks - 1)]
    Gl = [np.zeros((bs, bs), dtype=np.complex128) for _ in range(n_blocks - 1)]
    for G, w in zip(G_stack, cw):
        d, u, l = extract_nn_pl_blocks(G, bs, n_orb)
        for i, blk in enumerate(d):
            Gd[i] += w * blk
        for i, blk in enumerate(u):
            Gu[i] += w * blk
        for i, blk in enumerate(l):
            Gl[i] += w * blk
    return Gd, Gu, Gl


def mulliken_orbital_from_gint(Gint, S, *, hermitise=True, baseline=0.5):
    """Per-spin orbital Mulliken from Gint: -Im diag((Gint S)_herm)/pi + baseline."""
    S = np.asarray(S, dtype=np.complex128)
    Gint = np.asarray(Gint, dtype=np.complex128)
    gs = Gint @ S
    if hermitise:
        gs = 0.5 * (gs + S @ Gint)
    return -np.imag(np.diag(gs)) / np.pi + float(baseline)


def mulliken_orbital_from_gint_blocks(diag, upper, lower, S, *,
                                      n_orb, block_size,
                                      hermitise=True, baseline=0.5):
    """Block spill-in Mulliken from NN PL blocks of Gint."""
    Gint = assemble_block_tridiagonal(
        diag, upper, lower, n_orb=int(n_orb), block_size=int(block_size))
    return mulliken_orbital_from_gint(
        Gint, S, hermitise=hermitise, baseline=baseline)


def mulliken_atom_from_orbital(n_orb_per_spin, orbs_per_atom=10):
    """Spin-degenerate Si: 2 x per-spin orbital -> per atom."""
    opa = int(orbs_per_atom)
    return (2.0 * np.asarray(n_orb_per_spin, dtype=np.float64)
            ).reshape(-1, opa).sum(axis=1)


def mulliken_atom_from_P(P, S, orbs_per_atom=10):
    """QATK kstack reference: spin-summed Re diag(P @ S)."""
    opa = int(orbs_per_atom)
    n_orb = np.real(np.diag(P @ S))
    return n_orb.reshape(-1, opa).sum(axis=1)


def apply_H_shift(Hk, shift):
    """H_eff = H_k - shift (scalar or per-orbital)."""
    H = np.asarray(Hk, dtype=np.complex128).copy()
    d = np.arange(H.shape[0])
    H[d, d] -= np.asarray(shift, dtype=np.complex128)
    return H
