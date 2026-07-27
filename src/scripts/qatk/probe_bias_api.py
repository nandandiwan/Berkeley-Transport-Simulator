# -*- coding: utf-8 -*-
"""Probe what bias-application API spellings exist in this QATK version.

Run with:
    atkpython qatk_scripts/probe_bias_api.py

Strategy:
  1. Walk the class hierarchies of ``DeviceConfiguration`` and
     ``DeviceSemiEmpiricalCalculator`` and list every voltage/bias-related
     method or attribute (no instantiation needed).
  2. Load an existing equilibrium device from the V=0 HDF5 we already
     have on disk and attempt to apply +0.1 V via every plausible
     setter, with read-back verification, so we can confirm which
     spelling is functional in this QATK build.
"""
import os
import sys
from NanoLanguage import *

V_PROBE = 0.1
EXISTING_HDF5 = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "Device_Silicon_alpha_100_2e19.hdf5",
)


def _list_voltage_attrs_class(cls):
    print("=" * 78)
    print("Voltage/bias-related attributes on class %s" % cls.__name__)
    print("=" * 78)
    keys = ["voltage", "Voltage", "bias", "Bias",
            "electrode", "Electrode", "source", "Source",
            "drain", "Drain"]
    seen = set()
    bases = list(cls.__mro__)
    for base in bases:
        for name in sorted(vars(base).keys()):
            if any(k in name for k in keys) and name not in seen:
                seen.add(name)
                attr = getattr(cls, name, None)
                kind = "method" if callable(attr) else "attr"
                print("  [%s.%s]  %s  %s"
                      % (base.__module__, base.__name__,
                         kind.ljust(8), name))
    if not seen:
        print("  (no matches)")


def _list_voltage_attrs_instance(obj, label):
    print("=" * 78)
    print("Voltage/bias-related attributes on instance %s (%s):"
          % (label, type(obj).__name__))
    print("=" * 78)
    keys = ["voltage", "Voltage", "bias", "Bias",
            "electrode", "Electrode", "source", "Source",
            "drain", "Drain"]
    names = sorted(set(dir(obj)))
    found = False
    for name in names:
        if any(k in name for k in keys):
            found = True
            attr = getattr(obj, name, None)
            kind = "method" if callable(attr) else "attr"
            print("  %s  %s" % (kind.ljust(8), name))
    if not found:
        print("  (no matches)")


def _try_setters_and_readback(device, calc):
    Volt_obj = Volt
    setters = [
        ("device.setSourceDrainVoltage(V*Volt)",
         lambda V: device.setSourceDrainVoltage(V * Volt_obj)),
        ("device.setElectrodeVoltages([0,V]*Volt)",
         lambda V: device.setElectrodeVoltages(
             [0.0 * Volt_obj, V * Volt_obj])),
        ("calc.setElectrodeVoltages([0,V]*Volt)",
         lambda V: calc.setElectrodeVoltages(
             [0.0 * Volt_obj, V * Volt_obj])),
        ("calc.setBias(V*Volt)",
         lambda V: calc.setBias(V * Volt_obj)),
        ("device.setBias(V*Volt)",
         lambda V: device.setBias(V * Volt_obj)),
    ]
    getters = [
        ("device.sourceDrainVoltage()",
         lambda: device.sourceDrainVoltage()),
        ("device.electrodeVoltages()",
         lambda: device.electrodeVoltages()),
        ("calc.electrodeVoltages()",
         lambda: calc.electrodeVoltages()),
        ("calc._electrodeVoltages()",
         lambda: calc._electrodeVoltages()),
        ("device.bias()",
         lambda: device.bias()),
        ("calc.bias()",
         lambda: calc.bias()),
    ]

    print("=" * 78)
    print("Applying %+.3f V via every plausible setter; reading back."
          % V_PROBE)
    print("=" * 78)
    for sname, sfn in setters:
        print("\n  setter: %s" % sname)
        try:
            sfn(V_PROBE)
            print("    -> OK (no exception)")
        except AttributeError as exc:
            print("    -> AttributeError (method missing): %s" % exc)
            continue
        except Exception as exc:
            print("    -> FAIL: %s: %s" % (type(exc).__name__, exc))
            continue
        for gname, gfn in getters:
            try:
                v = gfn()
            except AttributeError:
                continue
            except Exception as exc:
                print("       %-42s -> FAIL: %s: %s"
                      % (gname, type(exc).__name__, exc))
                continue
            if isinstance(v, (list, tuple)):
                parts = []
                for x in v:
                    try:
                        parts.append("%+.6f V"
                                     % float(x.inUnitsOf(Volt_obj)))
                    except Exception:
                        parts.append(repr(x))
                print("       %-42s -> [%s]"
                      % (gname, ", ".join(parts)))
            else:
                try:
                    vv = float(v.inUnitsOf(Volt_obj))
                    print("       %-42s -> %+.6f V" % (gname, vv))
                except Exception:
                    print("       %-42s -> %r" % (gname, v))


def main():
    print("\n[STEP 1]  Class-level introspection (no instantiation)")
    _list_voltage_attrs_class(DeviceConfiguration)
    _list_voltage_attrs_class(DeviceSemiEmpiricalCalculator)

    print("\n[STEP 2]  Instance-level introspection (load existing HDF5)")
    if not os.path.exists(EXISTING_HDF5):
        print("  No HDF5 found at %s; skipping instance probe." % EXISTING_HDF5)
        return
    devices = nlread(EXISTING_HDF5, DeviceConfiguration)
    if not devices:
        print("  No DeviceConfiguration in %s; skipping." % EXISTING_HDF5)
        return
    device = devices[-1]
    try:
        calc = device.calculator()
    except Exception:
        calc = None
    if calc is None:
        calcs = nlread(EXISTING_HDF5, DeviceSemiEmpiricalCalculator)
        if calcs:
            calc = calcs[-1]
            device.setCalculator(calc)
    print("  loaded device : %s" % type(device).__name__)
    print("  loaded calc   : %s" % (type(calc).__name__ if calc else "None"))

    _list_voltage_attrs_instance(device, "device")
    if calc is not None:
        _list_voltage_attrs_instance(calc, "calculator")

    if calc is not None:
        _try_setters_and_readback(device, calc)


main()
