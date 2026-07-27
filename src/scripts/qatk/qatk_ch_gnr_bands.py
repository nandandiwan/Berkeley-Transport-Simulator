# -*- coding: utf-8 -*-
"""Real carbon-hydrogen armchair GNR: band-gap check (QATK Extended Huckel).

Genuine tight-binding graphene: Cerda's Extended-Huckel parametrization fit to
graphite (CerdaHuckelParameters.Carbon_graphite_Basis) + hydrogen edge
passivation (Hydrogen_C2H4_Basis). Multi-orbital, NON-orthogonal (S != I).
Armchair ribbon (Na=7 dimer lines) -> semiconducting gap from edge confinement,
no Dirac cones. This confirms the model+geometry+calculator give a gap before we
build the PN device.

Run:  atkpython scripts/qatk/qatk_ch_gnr_bands.py
"""
import sys
import numpy as np
from QuantumATK import *

NA = 7
A_CC = 1.42
VAC = 15.0
_A = np.sqrt(3.0) * A_CC          # zigzag period (width y)
_T = 3.0 * A_CC                   # armchair period (transport z, periodic)


def _period_atoms():
    basis = [(0.0, 0.0), (0.0, A_CC), (_A / 2, 1.5 * A_CC), (_A / 2, 2.5 * A_CC)]
    pts = []
    for iy in range(int(np.ceil(NA / 2.0))):
        for (y, z) in basis:
            pts.append((y + iy * _A, z))
    pts = np.array(pts)
    ys = np.unique(np.round(pts[:, 0], 4))
    keep = set(ys[:NA].tolist())
    return np.array([p for p in pts if round(p[0], 4) in keep])


yz = _period_atoms()
y0 = yz[:, 0].min()
width = yz[:, 0].max() - y0
LX, LY, LZ = VAC, width + VAC, _T
# centre ribbon in x,y vacuum; z periodic
coords = np.array([[VAC / 2.0, y - y0 + VAC / 2.0, z] for (y, z) in yz])
lattice = UnitCell([LX, 0, 0] * Angstrom, [0, LY, 0] * Angstrom, [0, 0, LZ] * Angstrom)

carbon_ribbon = BulkConfiguration(
    bravais_lattice=lattice, elements=[Carbon] * len(coords),
    cartesian_coordinates=coords * Angstrom)

# passivate dangling edge bonds with hydrogen (periodic along z -> only y-edges)
sel = [True] * len(coords)
try:
    ribbon = passivate(carbon_ribbon, sel)
except Exception as exc:
    if processIsMaster():
        print("passivate() failed:", exc)
    raise
n_atom = len(ribbon.elements())
n_h = sum(1 for e in ribbon.elements() if e == Hydrogen)
if processIsMaster():
    print("=== real C-H armchair GNR (Cerda graphite Huckel) ===")
    print("  carbons=%d  hydrogens=%d  total=%d" % (len(coords), n_h, n_atom))
    sys.stdout.flush()

carbon = CerdaHuckelParameters.Carbon_graphite_Basis
hydrogen = CerdaHuckelParameters.Hydrogen_C2H4_Basis
calc = HuckelCalculator(
    basis_set=[carbon, hydrogen],
    numerical_accuracy_parameters=NumericalAccuracyParameters(
        k_point_sampling=MonkhorstPackGrid(1, 1, 15)))
ribbon.setCalculator(calc)
ribbon.update()

try:
    ef = float(calc.fermiLevel().inUnitsOf(eV))
except Exception:
    ef = 0.0
if processIsMaster():
    print("  Fermi level = %.4f eV" % ef)
    sys.stdout.flush()

bs = Bandstructure(configuration=ribbon, route=['G', 'Z'], points_per_segment=101)
E = np.array(bs.evaluate().inUnitsOf(eV))     # (n_k, n_bands)

if processIsMaster():
    below = E[E < ef]
    above = E[E >= ef]
    vmax = below.max() if below.size else float("nan")
    cmin = above.min() if above.size else float("nan")
    print("  bands shape:", E.shape)
    print("  valence max = %+.4f eV   conduction min = %+.4f eV" % (vmax, cmin))
    print("  >>> BAND GAP = %.4f eV" % (cmin - vmax))
    # where along G->Z is the gap smallest
    perk = np.array([E[k][E[k] >= ef].min() - E[k][E[k] < ef].max()
                     if (E[k] >= ef).any() and (E[k] < ef).any() else np.nan
                     for k in range(E.shape[0])])
    kmin = int(np.nanargmin(perk))
    print("  min direct gap %.4f eV at k-index %d/%d (0=Gamma, %d=Z)"
          % (np.nanmin(perk), kmin, E.shape[0] - 1, E.shape[0] - 1))
