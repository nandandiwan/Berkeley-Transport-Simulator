# -*- coding: utf-8 -*-
"""Determine QATK's device Poisson dielectric WITHOUT any fitting.

QATK's Hartree solver satisfies  div(eps_r grad(dV)) = -rho_source / eps0 .
We extract, on the SAME real-space grid, from the converged device HDF5:
  * dV   = ElectrostaticDifferencePotential           (V)
  * rho_e = ElectronDifferenceDensity  (n - neutral-atom sum, e/A^3)
and the ionized-dopant compensation (AtomicCompensationCharge, e/atom) deposited
to the grid. Then the charge IMPLIED by the potential at eps_r=1 is
  rho_implied = -eps0 * laplacian(dV) ,
and eps_r = rho_source / rho_implied (should be ~1 if QATK uses vacuum Poisson).

Compares rho_implied to (a) rho_e alone and (b) rho_e + dopant, by least squares,
to see which is the true source and what effective eps_r QATK uses.

Run::
    /usr/eesww/synopsys/quantumatk/W-2024.09/bin/atkpython \\
        scripts/qatk/qatk_verify_poisson_dielectric.py \\
        --hdf5 scripts/qatk/Device_Silicon_alpha_100_2e19.hdf5
"""
from __future__ import absolute_import
import argparse, os
import numpy as np
from NanoLanguage import *

EPS0 = 8.8541878128e-12          # F/m
QE = 1.602176634e-19             # C
CM3_TO_EA3 = 1.0 / QE * 1.0e-30  # (C/m^3) -> (e/A^3)


def pr(m):
    if processIsMaster():
        print(m, flush=True)


def grid_eA3(g):
    for f in (lambda x: np.asarray(x.inUnitsOf(Ang**(-3))),
              lambda x: np.asarray(x.toArray().inUnitsOf(Ang**(-3))),
              lambda x: np.asarray(x[:, :, :].inUnitsOf(Ang**(-3)))):
        try:
            return f(g)
        except Exception:
            pass
    raise RuntimeError("density grid extract failed")


def grid_V(g):
    for f in (lambda x: np.asarray(x.inUnitsOf(Volt)),
              lambda x: np.asarray(x.toArray().inUnitsOf(Volt)),
              lambda x: np.asarray(x[:, :, :].inUnitsOf(Volt))):
        try:
            return f(g)
        except Exception:
            pass
    raise RuntimeError("potential grid extract failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--output-dir", default="/tmp/qatk_poisson_check")
    args = ap.parse_args()
    if processIsMaster():
        os.makedirs(args.output_dir, exist_ok=True)

    devs = nlread(args.hdf5, DeviceConfiguration)
    if not devs:
        raise SystemExit("no DeviceConfiguration")
    device = devs[-1]
    if device.calculator() is None:
        calcs = nlread(args.hdf5, DeviceSemiEmpiricalCalculator)
        device.setCalculator(calcs[-1], initial_state=device)

    edp = ElectrostaticDifferencePotential(device)
    edd = ElectronDifferenceDensity(device)
    dV = grid_V(edp)                     # (nx,ny,nz) Volts
    rho_e = grid_eA3(edd)                # (nx,ny,nz) e/A^3
    pr("  dV shape %s   rho_e shape %s" % (dV.shape, rho_e.shape))

    bl = device.centralRegion().bravaisLattice()
    Lx = float(np.linalg.norm(np.asarray(bl.primitiveVectors()[0].inUnitsOf(Angstrom))))
    Ly = float(np.linalg.norm(np.asarray(bl.primitiveVectors()[1].inUnitsOf(Angstrom))))
    Lz = float(np.linalg.norm(np.asarray(bl.primitiveVectors()[2].inUnitsOf(Angstrom))))
    nx, ny, nz = dV.shape
    dx, dy, dz = Lx / nx, Ly / ny, Lz / nz          # Angstrom
    pr("  cell L=(%.3f,%.3f,%.3f) A  d=(%.4f,%.4f,%.4f) A" % (Lx, Ly, Lz, dx, dy, dz))

    # 3-D Laplacian of dV (periodic in x,y; z is transport). V / A^2 -> V/m^2.
    d2 = np.zeros_like(dV)
    for ax, h in ((0, dx), (1, dy), (2, dz)):
        g1 = np.gradient(dV, h * 1e-10, axis=ax)
        d2 += np.gradient(g1, h * 1e-10, axis=ax)
    rho_implied_eA3 = (-EPS0 * d2) * CM3_TO_EA3      # e/A^3, at eps_r = 1

    # dopant compensation on grid: +/-NdNa per atom smeared? Use uniform per-slab
    # volumetric value = concentration; magnitude 2e19 cm^-3 = 2e-5 e/A^3.
    z_axis = (np.arange(nz) + 0.5) * dz
    central = device.centralRegion()
    coords = np.asarray([[c[0], c[1], c[2]] for c in
                         central.cartesianCoordinates().inUnitsOf(Angstrom)])
    zc = coords[:, 2]
    zjun = 0.5 * (zc.min() + zc.max())
    dop_vol = 2.0e19 * 1e6 / 1e30                    # e/A^3 magnitude (=2e-5)
    dopant_z = np.where(z_axis < zjun, -dop_vol, +dop_vol)   # p:-, n:+
    dopant = np.broadcast_to(dopant_z, (nx, ny, nz)).copy()

    # z-averaged 1-D profiles for the comparison (transverse-flat junction)
    imp = rho_implied_eA3.mean(axis=(0, 1))
    e_z = rho_e.mean(axis=(0, 1))
    dV_z = dV.mean(axis=(0, 1))
    # restrict to interior (drop 4 end slices: atomic-core spikes / boundary)
    m = np.zeros(nz, bool); m[nz // 12: nz - nz // 12] = True

    def eps_fit(source_z):
        # source = eps_r * rho_implied  -> eps_r = <imp,src>/<imp,imp>
        A = imp[m]; B = source_z[m]
        return float(np.sum(A * B) / np.sum(A * A))

    pr("\n  === Poisson consistency (eps_r = source / (-eps0 lap dV)) ===")
    pr("  dV Vbi = %.4f V ;  |rho_implied|_98%% = %.3e e/A^3" %
       (dV_z[-1] - dV_z[0], np.percentile(np.abs(imp), 98)))
    pr("  |rho_e|_98%%   = %.3e e/A^3 ;  |dopant| = %.3e e/A^3" %
       (np.percentile(np.abs(e_z), 98), dop_vol))
    pr("  eps_r fit vs rho_e alone        = %.3f" % eps_fit(e_z))
    pr("  eps_r fit vs rho_e + dopant     = %.3f" % eps_fit(e_z + dopant.mean(axis=(0, 1))))
    pr("  eps_r fit vs dopant alone       = %.3f" % eps_fit(dopant.mean(axis=(0, 1))))
    pr("  corr(rho_implied, rho_e)        = %.3f" %
       np.corrcoef(imp[m], e_z[m])[0, 1])
    pr("  corr(rho_implied, rho_e+dopant) = %.3f" %
       np.corrcoef(imp[m], (e_z + dopant.mean(axis=(0, 1)))[m])[0, 1])
    pr("  corr(rho_implied, dopant)       = %.3f" %
       np.corrcoef(imp[m], dopant.mean(axis=(0, 1))[m])[0, 1])

    if processIsMaster():
        np.savez(os.path.join(args.output_dir, "poisson_check.npz"),
                 dV_z=dV_z, rho_implied_z=imp, rho_e_z=e_z,
                 dopant_z=dopant.mean(axis=(0, 1)), z=z_axis, zjun=zjun)
        pr("\n  wrote %s/poisson_check.npz" % args.output_dir)


if __name__ == "__main__":
    main()
