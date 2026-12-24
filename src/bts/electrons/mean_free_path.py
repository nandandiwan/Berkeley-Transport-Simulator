"""Low-field effective backscattering lengths from matched resistance series."""
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class LengthFit:
    slope_ohm_per_nm: float
    intercept_ohm: float
    r_squared: float
    inverse_nm: float
    length_nm: float | None


@dataclass(frozen=True)
class MeanFreePaths:
    phonon: LengthFit
    added: dict[str, LengthFit]
    total: LengthFit | None
    nonadditivity_per_nm: float | None


def mean_free_paths(lengths_nm, *, ballistic_ohm, clean_ohm, phonon_ohm,
                    added_ohm=None, total_ohm=None, min_r_squared=.95, max_clean_drift=.01):
    """Fit paired low-field resistance differences at fixed carrier density.

    Supply one resistance per length, in the same order for every series.
    Average resistances over matched disorder realizations first. Use the
    ideal mode resistance h/(q² M_eff), with spin included in M_eff, for
    ballistic_ohm. It excludes junction, access and metal resistances.

    added_ohm maps each mechanism to the resistance with that mechanism
    AND phonons. The phonon background follows the partial-mobility idea
    of Niquet et al. (arXiv:1310.1704). total_ohm includes all mechanisms.
    Nonadditivity is the signed total inverse length minus the sum of the
    partial inverse lengths. A nonpositive or poorly linear slope yields
    length_nm=None. Signed slopes remain available for diagnosis.
    """
    def positive_vector(values, name):
        x = np.asarray(values)
        if (x.ndim != 1 or x.dtype.kind not in "fiu" or not np.isfinite(x).all()
                or (x <= 0).any()):
            raise ValueError(f"{name} must be a vector of finite positive values")
        return x.astype(float, copy=False)

    length = positive_vector(lengths_nm, "lengths_nm")
    if len(length) < 3 or np.any(np.diff(length) <= 0):
        raise ValueError("need at least three strictly increasing channel lengths")
    scalars = ballistic_ohm, min_r_squared, max_clean_drift
    if (any(not isinstance(x, Real) or isinstance(x, bool) or not np.isfinite(x) for x in scalars)
            or ballistic_ohm <= 0 or not 0 <= min_r_squared <= 1 or max_clean_drift < 0):
        raise ValueError("invalid ballistic mode resistance or fit thresholds")
    if added_ohm is not None and not isinstance(added_ohm, Mapping):
        raise ValueError("added_ohm must map each mechanism to a resistance series")

    def series(values, name):
        r = positive_vector(values, name)
        if r.shape != length.shape:
            raise ValueError(f"need one {name} resistance per length")
        return r

    clean = series(clean_ohm, "clean")
    if np.ptp(clean) > max_clean_drift*ballistic_ohm:
        raise ValueError("clean resistance varies too much with channel length")
    phonon = series(phonon_ohm, "phonon")
    dx = length - length.mean()

    def fit(delta):
        dy = delta - delta.mean()
        slope = float((dx @ dy) / (dx @ dx))
        residual = dy - slope*dx
        r2 = 1 - float((residual @ residual) / (dy @ dy)) if dy.any() else 0.
        inverse = float(slope / ballistic_ohm)
        path = 1 / inverse if inverse > 0 and r2 >= min_r_squared else None
        return LengthFit(slope, float(delta.mean() - slope*length.mean()), r2, inverse, path)

    ph = fit(phonon - clean)
    added = {name: fit(series(r, name) - phonon) for name, r in (added_ohm or {}).items()}
    total = fit(series(total_ohm, "total") - clean) if total_ohm is not None else None
    mismatch = None
    if total is not None and added:
        mismatch = total.inverse_nm - ph.inverse_nm - sum(x.inverse_nm for x in added.values())
    return MeanFreePaths(ph, added, total, mismatch)
