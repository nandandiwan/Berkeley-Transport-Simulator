"""Contact and bias bookkeeping for two-terminal NEGF devices."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TwoTerminalBias:
    """Electrostatic/contact state for a two-terminal device.

    Voltages are in volts/eV-per-electron units. ``potential_scale_V`` converts
    voltages to the normalized Poisson variable used by the FEM solver.
    """

    Ef: float
    V_bias: float
    convention: str
    potential_scale_V: float
    V_L: float
    V_R: float
    mu_L: float
    mu_R: float
    energy_shift_L: float
    energy_shift_R: float

    @property
    def BC_L(self):
        return self.V_L / self.potential_scale_V

    @property
    def BC_R(self):
        return self.V_R / self.potential_scale_V

    @property
    def contact_voltages(self):
        return (self.V_L, self.V_R)

    @property
    def self_energy_shifts(self):
        return (self.energy_shift_L, self.energy_shift_R)

    def as_metadata(self):
        return {
            "Ef": self.Ef,
            "V_bias": self.V_bias,
            "mu_L": self.mu_L,
            "mu_R": self.mu_R,
            "bias_convention": self.convention,
            "contact_voltages": self.contact_voltages,
            "self_energy_shifts": self.self_energy_shifts,
        }


def setup_two_terminal_bias(Ef, V_bias, convention="right_drop",
                            potential_scale_V=1.0):
    """Return contact voltages, chemical potentials, and self-energy shifts.

    Conventions:

    - ``right_drop``: left contact at 0 V, right contact at +V.
    - ``right_raise``: left contact at 0 V, right contact at -V.
    - ``symmetric_drop``: left contact at -V/2, right contact at +V/2.

    Chemical potentials follow ``mu = Ef - V_contact``. The self-energy cache is
    queried at ``E + V_contact``, matching the gauge convention used by the
    QuantumATK nanowire cache.
    """
    Ef = float(Ef)
    V_bias = float(V_bias)
    potential_scale_V = float(potential_scale_V)
    if potential_scale_V == 0.0:
        raise ValueError("potential_scale_V must be nonzero")

    if convention == "right_drop":
        V_L, V_R = 0.0, V_bias
    elif convention == "right_raise":
        V_L, V_R = 0.0, -V_bias
    elif convention == "symmetric_drop":
        V_L, V_R = -0.5 * V_bias, 0.5 * V_bias
    else:
        raise ValueError(
            "bias convention must be 'right_drop', 'right_raise', or "
            "'symmetric_drop'")

    return TwoTerminalBias(
        Ef=Ef,
        V_bias=V_bias,
        convention=convention,
        potential_scale_V=potential_scale_V,
        V_L=V_L,
        V_R=V_R,
        mu_L=Ef - V_L,
        mu_R=Ef - V_R,
        energy_shift_L=V_L,
        energy_shift_R=V_R,
    )
