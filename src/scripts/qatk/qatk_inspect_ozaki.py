# -*- coding: utf-8 -*-
"""Probe QATK's OzakiContour API to discover the public/private way of
extracting the pole positions and weights it uses internally.

We try a battery of possible accessors so we don't have to guess: we
print every public attribute, every method, the full nlinfo dict, and
attempt a few likely getter names. Output goes to stdout so the parent
Python can capture it.
"""
from __future__ import absolute_import

import sys

import numpy as np
from NanoLanguage import *


def _safe(label, fn):
    try:
        result = fn()
        print("  OK  %s -> %r" % (label, result))
    except Exception as exc:
        print("  --  %s -> %s" % (label, type(exc).__name__))


def main():
    print("=" * 60)
    print("QATK OzakiContour introspection")
    print("=" * 60)

    oc = OzakiContour(number_of_poles=8)
    print("type: %s" % type(oc).__name__)

    print("\nPublic attributes:")
    for name in sorted(dir(oc)):
        if name.startswith("_"):
            continue
        try:
            value = getattr(oc, name)
        except Exception as exc:
            print("  %s -> ERR(%s)" % (name, type(exc).__name__))
            continue
        if callable(value):
            print("  %s()  callable" % name)
        else:
            print("  %s = %r" % (name, value))

    print("\nMethod attempts:")
    _safe("oc.numberOfPoles()", oc.numberOfPoles)
    _safe("oc.nlinfo()", oc.nlinfo)
    for name in [
        "polesAndWeights", "poles_and_weights", "pointsAndWeights",
        "points_and_weights", "contourPoints", "contour_points",
        "complexPoints", "complex_points", "weights", "points",
        "fermiPoles", "fermi_poles", "fermiPolesAndWeights",
        "ozakiPoles", "evaluate", "calculate",
    ]:
        if hasattr(oc, name):
            attr = getattr(oc, name)
            if callable(attr):
                _safe("oc.%s()" % name, attr)

    # Try low-level computation via QATK utilities if exposed
    print("\nTrying low-level utilities:")
    for mod_name in ["ATKExecutables.NL.GreensFunction.OzakiContour",
                      "NL.GreensFunction.OzakiContour",
                      "NL.GreensFunctionMethods"]:
        try:
            __import__(mod_name)
            print("  module %s loaded" % mod_name)
            mod = sys.modules[mod_name]
            print("    attrs:", [a for a in dir(mod) if not a.startswith("_")])
        except Exception as exc:
            print("  module %s NOT loadable: %s" % (mod_name, exc))

    print("\nDone.")


if __name__ == "__main__":
    sys.exit(main() or 0)
