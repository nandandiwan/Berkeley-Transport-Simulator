"""Nested mode spaces for nonperiodic, real block-tridiagonal devices."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, svd

from .spatial import BiasChain


@dataclass(frozen=True)
class LayerModes:
    """Restriction of local eigenstates to one slice, in its parent coordinates."""

    vectors: np.ndarray
    weights: np.ndarray

    def rotation(self, cutoff):
        if not 0 <= cutoff < 1:
            raise ValueError("expected a relative cutoff in [0, 1)")
        if cutoff == 0:
            return None
        keep = self.weights >= cutoff
        if not keep.any() or keep.sum() == len(self.vectors):
            return None
        return self.vectors[:, keep]


def local_modes(chain, index, bounds, *, radius=2, active_tol=1e-5):
    """Solve an open neighborhood with the actual onsite and hopping blocks.

    Protect the active interval first. Keep a separately adjustable span of
    lower states to limit artificial levels in the gap after projection.
    """
    lo, hi = bounds
    if not np.isfinite(bounds).all() or lo >= hi or not 0 < active_tol < 1:
        raise ValueError("invalid local spectral window or tolerance")
    if not 0 < index < len(chain.onsite) - 1 or not isinstance(radius, int) or radius < 1:
        raise ValueError("expected an interior slice and positive radius")
    start = max(0, index - radius)
    stop = min(len(chain.onsite), index + radius + 1)
    blocks = chain.onsite[start:stop]
    links = chain.links[start : stop - 1]
    if any(np.iscomplexobj(a) for a in (*blocks, *links)):
        raise ValueError("local real mode construction needs real operators")
    cuts = np.r_[0, np.cumsum([len(h) for h in blocks])]
    h = np.zeros((cuts[-1], cuts[-1]), dtype=np.result_type(*blocks, *links, float), order="F")
    for block, a, b in zip(blocks, cuts[:-1], cuts[1:]):
        h[a:b, a:b] = block
    for j, w in enumerate(links):
        a, b, c = cuts[j : j + 3]
        if w.shape != (b - a, c - b):
            raise ValueError("incompatible hopping dimensions")
        h[a:b, b:c], h[b:c, a:b] = w, w.T
    # The occupied window is broad. Divide and conquer avoids iterating over many eigenpairs.
    levels, states = eigh(h, driver="evd", overwrite_a=True)
    end = np.searchsorted(levels, hi, side="right")
    levels, states = levels[:end], states[:, :end]
    a, b = cuts[index - start : index - start + 2]
    split = np.searchsorted(levels, lo)
    active, s, _ = svd(states[a:b, split:], full_matrices=False)
    active = active[:, s >= active_tol]
    deep = states[a:b, :split].copy()
    for _ in range(2):
        deep -= active @ (active.T @ deep)
    other, t, _ = svd(deep, full_matrices=False)
    keep = t > 1e-9
    return LayerModes(
        np.column_stack([active, other[:, keep]]),
        np.r_[np.ones(active.shape[1]), t[keep]],
    )


def project_layers(chain, rotations):
    """Apply QᵢᵀHᵢQᵢ and QᵢᵀWᵢQᵢ₊₁, keeping both lead interfaces unchanged."""
    rotations = tuple(rotations)
    if chain.rotations is not None or len(rotations) != len(chain.onsite):
        raise ValueError("expected one rotation per parent slice")
    if rotations[0] is not None or rotations[-1] is not None:
        raise ValueError("contact cells must stay in the lead basis")
    onsite, links = [], []
    for i, (q, h) in enumerate(zip(rotations, chain.onsite)):
        if q is not None:
            if (
                q.ndim != 2
                or len(q) != len(h)
                or not q.shape[1]
                or np.iscomplexobj(q)
                or not np.allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-8, rtol=0)
            ):
                raise ValueError(f"invalid real orthonormal rotation at layer {i}")
        onsite.append(h if q is None else q.T @ h @ q)
        if i:
            w, left = chain.links[i - 1], rotations[i - 1]
            if left is not None:
                w = left.T @ w
            links.append(w if q is None else w @ q)
    return BiasChain(onsite, links, chain.narrow, chain.projectors, rotations)
