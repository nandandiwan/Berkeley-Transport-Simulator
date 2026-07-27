"""Shared process-pool helpers for k / energy parallel NEGF workloads."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

MAX_N_WORKERS = 32
DEFAULT_N_WORKERS = min(16, MAX_N_WORKERS)


def _clamp_requested(n: int | None) -> int:
    if n is None:
        return DEFAULT_N_WORKERS
    return max(1, min(int(n), MAX_N_WORKERS))


def default_transport_workers(requested: int | None = None) -> int:
    """Default worker count for Caroli T(E) and similar energy-parallel jobs."""
    if requested is not None:
        return _clamp_requested(requested)
    for key in ("TRANSPORT_N_WORKERS", "NEGF_N_WORKERS"):
        env = os.environ.get(key)
        if env is not None:
            return _clamp_requested(int(env))
    return DEFAULT_N_WORKERS


def default_n_workers(requested: int | None = None) -> int:
    if requested is not None:
        return _clamp_requested(requested)
    env = os.environ.get("NEGF_N_WORKERS")
    if env is not None:
        return _clamp_requested(int(env))
    return DEFAULT_N_WORKERS


def clamp_workers(n_workers: int, n_tasks: int) -> int:
    return max(1, min(_clamp_requested(n_workers), max(1, int(n_tasks))))


def make_pool(n_workers: int, n_tasks: int) -> ProcessPoolExecutor | None:
    nw = clamp_workers(n_workers, n_tasks)
    if nw <= 1:
        return None
    return ProcessPoolExecutor(max_workers=nw)
