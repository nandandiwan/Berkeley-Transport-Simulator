# -*- coding: utf-8 -*-
"""Probe calculateDensityMatrix signature."""
from __future__ import absolute_import
import sys
from NanoLanguage import *

print("calculateDensityMatrix:")
print(type(calculateDensityMatrix).__name__)
print(calculateDensityMatrix.__doc__)
print()
print("DensityMatrix object attrs:")
print(sorted(a for a in dir(DensityMatrixVariable) if not a.startswith("_")))
print()
print("ElectronDensity:")
print(sorted(a for a in dir(ElectronDensity) if not a.startswith("_")))
print()
print("MullikenPopulation attrs:")
print(sorted(a for a in dir(MullikenPopulation) if not a.startswith("_")))
