# -*- coding: utf-8 -*-
"""Gap check for the 'gapped graphene' 2D honeycomb (staggered-sublattice model).

Real graphene is a Dirac semimetal (zero gap). To get a clean semiconducting 2D
honeycomb for PN-junction transport WITHOUT Dirac-cone subtleties, we break the
A/B sublattice symmetry with a staggered on-site potential +/-DELTA -> a gap of
2*DELTA opens at K and the Dirac cones become ordinary parabolic band edges.

Single pz-proxy orbital per site (angular_momenta=[0]), hop t=2.7 eV, the two
sublattices carried by two element labels (Boron = +DELTA, Nitrogen = -DELTA)
because QATK Slater-Koster on-sites are per element. occupations=[1] each so the
lower (valence) band is filled and Ef sits in the gap -> a real semiconductor.

This just confirms the band gap == 2*DELTA at K before we build the device.
Run:  atkpython scripts/qatk/qatk_gapped_graphene_bands.py [DELTA_eV]
"""
import sys
import numpy as np
from QuantumATK import *

A_CC = 1.42
HOP_EV = 2.7
VAC = 15.0
DELTA = 0.5
for _a in sys.argv[1:]:
    try:
        DELTA = float(_a)
    except ValueError:
        pass

_A = np.sqrt(3.0) * A_CC                      # honeycomb lattice constant

# primitive 2D honeycomb: hexagonal in-plane a1,a2 (60 deg) + vacuum a3
a1 = np.array([_A, 0.0, 0.0])
a2 = np.array([_A * 0.5, _A * np.sqrt(3.0) / 2.0, 0.0])
a3 = np.array([0.0, 0.0, VAC])
lattice = UnitCell(a1 * Angstrom, a2 * Angstrom, a3 * Angstrom)

# A at origin, B at (a1+a2)/3  ->  |A-B| = a_cc, plane centred in the vacuum
posA = np.array([0.0, 0.0, VAC / 2.0])
posB = (a1 + a2) / 3.0 + np.array([0.0, 0.0, VAC / 2.0])
coords = np.array([posA, posB])

bulk = BulkConfiguration(bravais_lattice=lattice,
                         elements=[Boron, Nitrogen],
                         cartesian_coordinates=coords * Angstrom)

b_onsite = SlaterKosterOnsiteParameters(
    element=Boron, angular_momenta=[0], occupations=[1],
    ionization_potential=[+DELTA * eV], onsite_hartree_shift=ATK_U(Boron, ['2p']))
n_onsite = SlaterKosterOnsiteParameters(
    element=Nitrogen, angular_momenta=[0], occupations=[1],
    ionization_potential=[-DELTA * eV], onsite_hartree_shift=ATK_U(Nitrogen, ['2p']))
basis_set = SlaterKosterTable(
    boron_nitrogen_sss=[(1.35 * Ang, HOP_EV * eV),
                        (A_CC * Ang, HOP_EV * eV),
                        (1.50 * Ang, HOP_EV * eV)],
    boron=b_onsite, nitrogen=n_onsite)

calc = SemiEmpiricalCalculator(
    hamiltonian_parametrization=SlaterKosterHamiltonianParametrization(
        basis_set=basis_set),
    numerical_accuracy_parameters=NumericalAccuracyParameters(
        k_point_sampling=MonkhorstPackGrid(9, 9, 1)))   # a1,a2 periodic; a3 vacuum
bulk.setCalculator(calc)
bulk.update()

if processIsMaster():
    print("=== gapped-graphene bulk (DELTA=%.3f eV, expect gap 2*DELTA=%.3f eV) ==="
          % (DELTA, 2 * DELTA))
    try:
        ef = float(calc.fermiLevel().inUnitsOf(eV))
    except Exception:
        ef = float("nan")
    print("  Fermi level = %.4f eV" % ef)
    sys.stdout.flush()

# Band structure along G-M-K-G (K = Dirac point where the gap lives)
bs = Bandstructure(configuration=bulk, route=['G', 'M', 'K', 'G'],
                   points_per_segment=61)
E = np.array(bs.evaluate().inUnitsOf(eV))          # (n_k, n_bands)

if processIsMaster():
    nb = E.shape[1]
    val = E[:, :nb // 2].max()          # top of valence (2 atoms -> 2 bands, 1 full)
    con = E[:, nb // 2:].min()          # bottom of conduction
    print("  bands shape:", E.shape)
    print("  valence max = %+.4f eV   conduction min = %+.4f eV" % (val, con))
    print("  >>> BAND GAP = %.4f eV   (target 2*DELTA = %.4f eV)" % (con - val, 2 * DELTA))
    # per-k gap between the two middle bands -> where the gap is smallest
    kgap = (E[:, nb // 2] - E[:, nb // 2 - 1])
    print("  min direct gap over route = %.4f eV at k-index %d/%d"
          % (kgap.min(), int(kgap.argmin()), len(kgap)))
