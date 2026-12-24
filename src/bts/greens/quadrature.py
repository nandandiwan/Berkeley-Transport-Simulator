"""Error-controlled real-axis integration of site populations and current."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import minimize_scalar
from scipy.special import roots_legendre

from .contour import fermi


def band_thresholds(h, w, low, high):
    """Locate reservoir band extrema to split the injection integral at channel openings."""
    def bands(k):
        phase = np.exp(1j*k)
        return np.linalg.eigvalsh(h + w*phase + w.conj().T*phase.conjugate())

    k = np.linspace(-np.pi, np.pi, 65)
    spectrum = np.array([bands(q) for q in k])
    edges = list(spectrum[0]) + list(spectrum[len(k)//2])
    for i in range(1, len(k)-1):
        left, center, right = spectrum[i-1:i+2]
        extrema = ((center-left)*(right-center) < 0)
        nearby = (np.minimum.reduce([left, center, right]) <= high) & (np.maximum.reduce([left, center, right]) >= low)
        for j in np.flatnonzero(extrema & nearby):
            sign = 1 if center[j] < left[j] else -1
            fit = minimize_scalar(lambda q: sign*bands(q)[j], bounds=k[[i-1, i+1]],
                                  method="bounded", options={"xatol": 1e-11})
            edges.append(sign*fit.fun)
    return [float(e) for e in edges if low < e < high]


def threshold_grid(mu_left, mu_right, kt, tail, order, thresholds):
    """Fixed Gauss rule for a predictor, regularized at the bulk band edges."""
    low, high = min(mu_left, mu_right)-tail*kt, max(mu_left, mu_right)+tail*kt
    knots = np.sort(np.r_[np.linspace(low, high, 13), thresholds(low, high)])
    knots = knots[np.r_[True, np.diff(knots) > 1e-12]]
    knots[-1] = high
    nodes, weights = roots_legendre(order)
    angles = (1+nodes)*np.pi/2
    width = np.diff(knots)[:, None]
    energies = (knots[:-1, None]+width*np.sin(.5*angles)**2).ravel()
    weights = (width*(np.pi/4)*weights*np.sin(angles)).ravel()
    occupations = fermi(energies, mu_right, kt)-fermi(energies, mu_left, kt)
    return energies, weights*occupations/(2*np.pi)


def bias_integral(spectral, mu_left, mu_right, kt, *, tolerance, workers=1,
                  tail=None, population_bound=1., transmission_bound=1., intervals=32, limit=10000,
                  thresholds=None):
    """Integrate ``(site G Gamma_R G+, transmission)`` from ``spectral(E)``.

    The caller includes spin degeneracy in the site spectrum, not transmission.
    The absolute error target is in electrons/site (and eV for the current integral).
    With no explicit ``tail``, spectral-weight and channel-count bounds put the
    omitted thermal tails below one tenth of the requested tolerance. Their bounds
    are reported separately from quadrature error; neither controls finite eta.
    ``population_bound`` includes spin and all rows of a site; ``transmission_bound``
    is the maximum number of propagating channels per spin.
    """
    if not np.isfinite(tolerance) or tolerance <= 0 or intervals < 1 or limit < intervals:
        raise ValueError("positive tolerance and 1 <= intervals <= limit are required")
    bounds = np.array([population_bound, 2*kt*transmission_bound], float)
    if not np.isfinite(bounds).all() or np.any(bounds <= 0):
        raise ValueError("positive spectral-weight and transmission bounds are required")
    if tail is None:
        tail = max(12., float(np.log(10*bounds.max()/tolerance)))
    if not np.isfinite(tail) or tail <= 0:
        raise ValueError("tail must be positive and finite")
    low, high = min(mu_left, mu_right)-tail*kt, max(mu_left, mu_right)+tail*kt

    def integrand(energy):
        sites, transmission = spectral(energy)
        difference = float(fermi(energy, mu_right, kt)-fermi(energy, mu_left, kt))
        return np.r_[np.asarray(sites).ravel()*difference/(2*np.pi), -transmission*difference]

    domain = low, high
    splits = np.linspace(low, high, intervals+1)[1:-1]
    function = integrand
    if thresholds is not None:
        knots = np.sort(np.r_[low, splits, thresholds(low, high), high])
        knots = knots[np.r_[True, np.diff(knots) > 1e-13]]
        knots[-1] = high
        domain = 0., float(len(knots)-1)
        splits = np.arange(1, len(knots)-1)

        def function(t):
            i = min(int(t), len(knots)-2)
            angle = np.pi*(t-i)
            width = knots[i+1]-knots[i]
            energy = knots[i] + width*np.sin(.5*angle)**2
            return (.5*np.pi*width*np.sin(angle))*integrand(energy)

    pool = ThreadPoolExecutor(min(int(workers), 32)) if workers > 1 else nullcontext(None)
    with pool as executor:
        value, error, info = quad_vec(
            function, *domain, epsabs=tolerance, epsrel=0., norm="max",
            points=splits, limit=limit,
            workers=executor.map if executor is not None else 1,
            cache_size=32*1024**2, full_output=True)
    if not info.success or not np.isfinite(error) or not np.all(np.isfinite(value)):
        raise RuntimeError(f"bias charge integration failed: {info.message}; error {error:.3e}")
    report = dict(error=float(error), tolerance=float(tolerance), evaluations=int(info.neval),
                  intervals=len(info.intervals), tail_kT=float(tail),
                  tail_charge_bound=float(bounds[0]*np.exp(-tail)),
                  tail_current_bound_eV=float(bounds[1]*np.exp(-tail)))
    return value[:-1], float(value[-1]), report
