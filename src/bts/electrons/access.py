"""Scattering minus coherent charge for a device with two coherent extensions."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from mmap import mmap
from multiprocessing import get_context
from dataclasses import dataclass

import numpy as np

from .._runtime import single_threaded_blas
from ..greens.real_axis import _advance
from ..greens.recursion import broadening, keldysh
from .scattering import SCBA


@dataclass
class ChargeCorrection:
    density: list | None
    difference: list | None
    coherent: SCBA
    contacts: tuple
    site_spectrum: np.ndarray | None = None


def _propagate(indices, transfer, gr, density, occupation, result):
    """Propagate changes of spectral weight and of excess injection separately."""
    excess = density - 1j*occupation*(gr-gr.conj().T)
    path = None
    for i in indices:
        path = transfer[i] if path is None else transfer[i] @ path
        transfer[i] = None
        # Both retarded paths are reciprocal. Only the advanced path is conjugated.
        imag = (path @ gr @ path.T).imag
        change = (path @ excess @ path.conj().T).real - occupation*(imag+imag.T)
        if result[i] is None:
            result[i] = change
        else:
            result[i] += change


def _current(g, gl, gamma, f):
    return np.einsum("ij,ji->", gamma, 1j*(f*(g-g.conj().T)+gl)).real


def _interior(sc, a, b, j, left, right):
    sl = slice(j, j+1)
    sr = [np.zeros((1,k,k), complex) for k in sc.ranks[a:b]]
    lesser = [np.zeros_like(x) for x in sr]
    for i, site in enumerate(sc.sites[a:b], a):
        if sc.sig_r[i] is not None:
            sr[i-a] += site.embed(sc.sig_r[i][sl])
            lesser[i-a] += site.embed(sc.sig_l[i][sl])
    l, r = broadening(left), broadening(right)
    sr[0] += left
    sr[-1] += right
    lesser[0] += 1j*sc.fL[j]*l
    lesser[-1] += 1j*sc.fR[j]*r
    g, gl, bonds = keldysh(sc.E[sl], sc.hs[a:b], sc.links[a:b-1], sr, lesser)
    sc.iL[j] = _current(g[0][0], gl[0][0], l, sc.fL[j])
    sc.iR[j] = _current(g[-1][0], gl[-1][0], r, sc.fR[j])
    sc.J[:a,j] = sc.iL[j]
    sc.J[a:b-1,j] = bonds[:,0]
    sc.J[b-1:,j] = -sc.iR[j]
    for i, (ret, les) in enumerate(zip(g, gl), a):
        sc.lesser_trace[i-a,j] = les[0].trace().imag
        sc.spectral_trace[i-a,j] = -2*ret[0].trace().imag
        if (site := sc.sites[i]) is not None:
            sc.loc_r[i][sl] = site.local(ret)
            sc.loc_l[i][sl] = site.local(les)
    return g, gl


def _shared(shape, dtype=float):
    n = int(np.prod(shape))*np.dtype(dtype).itemsize
    return np.ndarray(shape, dtype, buffer=mmap(-1, n))


def _set_sweep(function):
    # Fork inherits the read-only Hamiltonian. Only energy indices go over the pipe.
    global _worker_sweep
    _worker_sweep = function


def _run_sweep(job):
    _worker_sweep(job)


@single_threaded_blas
def paired_charge(sc, start, stop, *, processes=False, site_chain=None, site_groups=None):
    """Compute the real density change and populate sc's local Born data and currents.

    Use real site projectors and a reciprocal chain with all scattering in
    [start, stop). Spectral traces are evaluated only in that interval.
    The two contacts returned here are the embedded retarded self-energies.

    With a real BiasChain, project each energy immediately and return
    site_spectrum[energy, site] in particles per spin per eV. It includes
    1/(2*pi). Apply energy weights, degeneracy and particle sign separately.
    In this mode density and difference are None and odd strides are allowed.
    For site_groups=G, sum nodes j % G before projecting each of the G rows.
    Set G to the optical stride when weights are constant along each ladder.
    """
    a, b = start, stop
    ne = len(sc.E)
    grouped = site_groups is not None
    if grouped:
        if (site_chain is None or isinstance(site_groups, bool) or
                not isinstance(site_groups, (int, np.integer)) or not 1 <= site_groups <= ne):
            raise ValueError("site_groups requires site_chain and one to len(E) groups")
        site_groups = int(site_groups)
        if sc.ladder_weights is not None and site_groups % len(sc.ladder_weights):
            raise ValueError("site_groups would mix distinct phonon ladder offsets")
    ladder = {}
    if getattr(sc, "ladder_period", None) is not None:
        if site_chain is None:
            raise ValueError("nonuniform ladders require site_chain and explicit energy weights")
        ladder = dict(ladder_period=sc.ladder_period, ladder_weights=sc.ladder_weights)
    if site_chain is None and sc.shift % 2:
        raise ValueError("integrated block differences require an even phonon stride")
    if (not 0 < a < b < sc.n or sc.interfaces
            or any(x is not None for x in sc.sites[:a]+sc.sites[b:])
            or any(x is not None for s in (sc.sig_r, sc.sig_l) for x in s[:a]+s[b:])):
        raise ValueError("need coherent extensions and local scattering")
    if site_chain is not None:
        keys = np.asarray(site_chain.narrow)
        if (tuple(site_chain.ranks) != sc.ranks or keys.shape != (sc.n,)
                or keys.dtype.kind not in "iu" or keys.min() < 0 or keys.max() >= len(site_chain.projectors)
                or any(np.iscomplexobj(p) for p in site_chain.projectors)
                or (site_chain.rotations is not None
                    and any(np.iscomplexobj(q) for q in site_chain.rotations))):
            raise ValueError("need matching layer ranks and real site projectors and rotations")
    if (any(np.iscomplexobj(x) for x in sc.hs+sc.links)
            or any(not np.allclose(x,x.T,atol=1e-11,rtol=1e-11) for x in sc.hs)
            or any(np.max(abs(x-x.T)) > 2e-8*max(1.,np.max(abs(x)))
                   for end in (sc.sL, sc.sR) for x in end)):
        raise ValueError("paired charge requires real hopping and reciprocal contacts")
    bare = SCBA(sc.hs, sc.links, sc.sL, sc.sR, [None]*sc.n, sc.E,
                sc.mu_left, sc.mu_right, sc.kt, **ladder)
    workers = min(sc.workers, site_groups if grouped else ne)
    processes = processes and workers > 1
    allocate = _shared if processes else np.zeros
    for solver in (bare, sc):
        solver.lesser_trace = allocate((b-a,ne))
        solver.spectral_trace = allocate((b-a,ne))
        if processes:
            solver.iL, solver.iR = allocate((2, ne))
            solver.J = allocate((sc.n-1,ne))
    for i, site in enumerate(sc.sites[a:b], a):
        if site is not None:
            sc.loc_r[i] = allocate((ne, site.count, site.size, site.size), complex)
            sc.loc_l[i] = allocate(sc.loc_r[i].shape, complex)
    left, right = [allocate((ne,k,k), complex) for k in (sc.ranks[a],sc.ranks[b-1])]
    source, drain = range(a), range(sc.n-1,b-1,-1)

    if site_chain is None:
        offsets = np.cumsum([0, *(k*k for k in sc.ranks)])
        partial = allocate((workers, 2, offsets[-1]))
    else:
        count = sum(len(site_chain.projectors[i]) for i in site_chain.narrow)
        spectrum = allocate((site_groups if grouped else ne, count))

    def sweep(job):
        key, indices = job
        if grouped:
            # A job owns a complete ladder and is the only writer of its projected row.
            result = [np.zeros((k,k)) for k in sc.ranks]
        elif site_chain is None:
            sums = [[row[i:i+k*k].reshape(k,k) for i,k in zip(offsets, sc.ranks)]
                    for row in partial[key]]
        for j in indices:
            transfer = [None]*sc.n
            for end, contact, cells in ((left,sc.sL,source), (right,sc.sR,drain)):
                _, end[j] = _advance(sc.E[j], sc.hs, sc.links, contact[j], cells,
                                     transfer, retain_last=True)
            g, gl = _interior(sc, a, b, j, left[j], right[j])
            g0, gl0 = _interior(bare, a, b, j, left[j], right[j])
            if not grouped:
                result = sums[j%2] if site_chain is None else [None]*sc.n
            for i in range(b-a):
                change = gl[i][0].imag - gl0[i][0].imag
                if result[a+i] is None:
                    result[a+i] = change
                else:
                    result[a+i] += change
            for i, cells, f in ((0, source, sc.fL[j]), (-1, drain, sc.fR[j])):
                _propagate(cells[::-1], transfer, g[i][0]-g0[i][0],
                           -1j*(gl[i][0]-gl0[i][0]), f, result)
            if site_chain is not None and not grouped:
                np.divide(site_chain.sites(result).ravel(), 2*np.pi, out=spectrum[j])
                del result
        if grouped:
            np.divide(site_chain.sites(result).ravel(), 2*np.pi, out=spectrum[key])

    if grouped:
        jobs = ((i, range(i, ne, site_groups)) for i in range(site_groups))
    else:
        jobs = enumerate(np.array_split(np.arange(ne), workers))
    if processes:
        with ProcessPoolExecutor(workers, mp_context=get_context("fork"),
                                 initializer=_set_sweep, initargs=(sweep,)) as pool:
            list(pool.map(_run_sweep, jobs))
    elif workers > 1:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(sweep, jobs))
    else:
        for job in jobs:
            sweep(job)
    if site_chain is not None:
        return ChargeCorrection(None, None, bare, (left,right), spectrum)
    even, odd = partial.sum(axis=0)
    weight = sc.de/(2*np.pi)

    def blocks(data):
        return [data[i:i+k*k].reshape(k,k) for i,k in zip(offsets, sc.ranks)]

    return ChargeCorrection(blocks(weight*(even+odd)), blocks(weight*(even-odd)),
                            bare, (left,right))
