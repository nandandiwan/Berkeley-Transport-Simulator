"""Ohmic drops outside the simulated semiconductor reservoirs."""
from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq


@dataclass(frozen=True)
class TerminalPoint:
    vgs_V: float
    vds_V: float
    intrinsic_vgs_V: float
    intrinsic_vds_V: float
    current_A: float
    contact_power_W: float


@dataclass(frozen=True)
class MetalContacts:
    """Per-device series resistances. Positive current enters the drain.

    Include only the resistance outside the transport domain. Each gate and
    drain voltage is referenced to the corresponding source. Gate current is zero.
    """
    source_ohm: float
    drain_ohm: float

    def __post_init__(self):
        if not all(isfinite(r) and r >= 0 for r in (self.source_ohm, self.drain_ohm)):
            raise ValueError("contact resistances must be finite and nonnegative")

    @classmethod
    def normalized(cls, source_ohm_um, drain_ohm_um, *, normalization_nm):
        """Convert each measured R × width using the measurement's width convention."""
        if not isfinite(normalization_nm) or normalization_nm <= 0:
            raise ValueError("a positive normalization length in nm is required")
        return cls(source_ohm_um * 1e3 / normalization_nm, drain_ohm_um * 1e3 / normalization_nm)

    @classmethod
    def uniform_area(cls, rho_ohm_cm2, source_nm2, drain_nm2):
        """Uniform vertical injection. Excludes current crowding and semiconductor access."""
        if not all(isfinite(a) and a > 0 for a in (source_nm2, drain_nm2)):
            raise ValueError("need positive contact areas")
        return cls(rho_ohm_cm2 * 1e14 / source_nm2, rho_ohm_cm2 * 1e14 / drain_nm2)

    @property
    def total_ohm(self):
        return self.source_ohm + self.drain_ohm

    def conductance(self, intrinsic_S):
        """Small-signal conductance at zero drain bias."""
        g = np.asarray(intrinsic_S, float)
        if np.any(g < 0) or not np.isfinite(g).all():
            raise ValueError("invalid intrinsic conductance")
        return g / (1 + g * self.total_ohm)

    def intrinsic_bias(self, vgs, vds, current):
        return vgs - current * self.source_ohm, vds - current * self.total_ohm

    def external_bias(self, vgs, vds, current_A):
        """Map intrinsic points to external voltages without interpolation."""
        vg, vd, current = np.broadcast_arrays(vgs, vds, current_A)
        if not np.isfinite([vg, vd, current]).all():
            raise ValueError("nonfinite IV point")
        return vg + current * self.source_ohm, vd + current * self.total_ohm

    def external_point(self, vgs, vds, current):
        """Map one computed intrinsic sample to terminal voltages and interface power."""
        gate, drain = self.external_bias(vgs, vds, current)
        return TerminalPoint(float(gate), float(drain), vgs, vds, current, current**2 * self.total_ohm)

    def solve(self, vgs, vds, intrinsic_current, *, atol_A=1e-15):
        """Solve at specified external bias for a passive two-terminal current law.

        intrinsic_current(Vgs_internal, Vds_internal) returns signed amperes.
        For a bounded IV table use terminal_current or pmos_current.
        """
        if not all(map(isfinite, (vgs, vds, atol_A))) or atol_A <= 0:
            raise ValueError("expected finite voltages and a positive current tolerance")
        if self.total_ohm == 0:
            return self.external_point(vgs, vds, intrinsic_current(vgs, vds))

        def residual(i):
            return i - float(intrinsic_current(*self.intrinsic_bias(vgs, vds, i)))

        if vds == 0:
            current = 0.
        else:
            a, b = sorted((0., vds / self.total_ohm))
            current = brentq(residual, a, b, xtol=atol_A)
        gi, di = self.intrinsic_bias(vgs, vds, current)
        return TerminalPoint(vgs, vds, gi, di, current, current**2 * self.total_ohm)

    def pmos_current(self, vgs, vds, gates, drains, currents_A):
        """pMOS table in ascending signed voltage with negative drain currents."""
        return -self.terminal_current(-vgs, -vds, -np.asarray(gates)[::-1],
                                      -np.asarray(drains)[::-1], -np.asarray(currents_A)[::-1, ::-1])

    def terminal_current(self, vgs, vds, gates, drains, currents_A):
        """Solve on a monotone nMOS I[gate, drain] table without extrapolating."""
        x, y, z = (np.asarray(a, float) for a in (gates, drains, currents_A))
        if (x.ndim != 1 or y.ndim != 1 or min(x.size, y.size) < 2
                or z.shape != (x.size, y.size) or not all(np.isfinite(a).all() for a in (x, y, z))
                or np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0)
                or np.any(np.diff(z, axis=0) < 0) or np.any(np.diff(z, axis=1) < 0)
                or y[0] < 0 or np.any(z < 0)):
            raise ValueError("need a finite monotone positive nFET current surface")
        if not x[0] <= vgs <= x[-1] or not y[0] <= vds <= y[-1]:
            raise ValueError("external bias outside the supplied surface")
        iv = RegularGridInterpolator((x, y), z)
        limit = float(iv((vgs, vds)))
        if self.total_ohm == 0 or limit == 0:
            return limit
        limit = min(limit, (vds - y[0]) / self.total_ohm)
        if self.source_ohm:
            limit = min(limit, (vgs - x[0]) / self.source_ohm)

        def residual(i):
            vg, vd = self.intrinsic_bias(vgs, vds, i)
            return i - float(iv((max(x[0], vg), max(y[0], vd))))

        if residual(limit) < 0:
            raise ValueError("extend intrinsic gate or drain coverage to include contact drops")
        return brentq(residual, 0., limit, xtol=1e-20)
