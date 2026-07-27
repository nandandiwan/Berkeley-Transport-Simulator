# -*- coding: utf-8 -*-
"""Single-state QATK export to settle the PN contact-density discrepancy.

Loads the *converged* device HDF5 (NO re-SCF) and exports, from one identical
state, the quantities needed to decide whether Berkeley's contact screening is
natural (H_A: QATK takes the extension density from the electrode calc) or a
Berkeley arc bug (H_B: QATK's device GF itself gives flat contacts):

  * live ``calculateDensityMatrix`` per-k  -> diagonal Mulliken n(z)
  * ``MullikenPopulation`` API             -> QATK's published n(z)
  * electrode / electrode-extension lengths (confirm the flat-region width)
  * Fermi level, k-points/weights

DECISIVE COMPARISON (printed):
  - if live calculateDensityMatrix DIAG **screens** at the contact (matches
    Berkeley arc) but MullikenPopulation is **flat** -> QATK substitutes the
    electrode density (H_A); Berkeley screening is natural.
  - if live calculateDensityMatrix DIAG is **flat** (matches MullikenPopulation)
    -> QATK's device GF gives flat contacts (H_B); Berkeley arc over-screens.

Run:
  /usr/eesww/synopsys/quantumatk/V-2023.12/bin/atkpython \
    scripts/qatk/qatk_export_costate_dm.py \
    --hdf5 scripts/qatk/Device_Silicon_alpha_100_2e19.hdf5 \
    --ref-dir data/TB_pn_junction_2e19_ozakiM64 \
    --output-dir data/TB_pn_junction_2e19_costate
"""
from __future__ import absolute_import

import argparse
import json
import os
import sys
import time

import numpy as np
from NanoLanguage import *

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from qatk_pn_ozaki_scf import _extract_density_matrix_kstack  # noqa: E402

OPA = 10


def _master_print(*a):
    if processIsMaster():
        print(*a)
        sys.stdout.flush()


def _load_device(hdf5):
    devices = nlread(hdf5, DeviceConfiguration)
    if not devices:
        raise SystemExit("no DeviceConfiguration in %s" % hdf5)
    device = devices[-1]
    if device.calculator() is None:
        for cls in (DeviceSemiEmpiricalCalculator, DeviceLCAOCalculator):
            calcs = nlread(hdf5, cls)
            if calcs:
                device.setCalculator(calcs[-1], initial_state=device)
                break
    if device.calculator() is None:
        raise SystemExit("no calculator on %s" % hdf5)
    return device


def _mulliken_api_per_orbital(device):
    mp = MullikenPopulation(device)
    for getter in (lambda m: np.asarray(m.orbitals(spin=Spin.Sum), dtype=float),
                   lambda m: np.asarray(m.orbitals(), dtype=float)):
        try:
            return getter(mp)
        except Exception:
            continue
    raise RuntimeError("MullikenPopulation.orbitals() failed")


def _electrode_info(device):
    info = {}
    # Electrode lengths along transport (C direction)
    for name, fn in [
        ("electrode_lengths_Ang",
         lambda d: [float(L.inUnitsOf(Angstrom)) for L in d.electrodeLengths()]),
        ("n_electrodes", lambda d: int(len(d.electrodes()))),
    ]:
        try:
            info[name] = fn(device)
        except Exception as exc:
            info[name + "_error"] = str(exc)
    # Per-electrode atom counts + the central-region extension length, if exposed
    try:
        els = device.electrodes()
        info["electrode_n_atoms"] = [int(len(e.elements())) for e in els]
    except Exception as exc:
        info["electrode_n_atoms_error"] = str(exc)
    # equivalent bulk / electrode-extension length is often on the calculator's
    # numerical accuracy parameters or the device geometry
    try:
        cr = device.centralRegion()
        info["central_n_atoms"] = int(len(cr.elements()))
    except Exception as exc:
        info["central_n_atoms_error"] = str(exc)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--ref-dir", required=True,
                    help="dir with kpoints_xy.npy / kweights_xy.npy")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args(argv)

    _master_print("=" * 64)
    _master_print("QATK single-state co-export (no re-SCF)")
    _master_print("=" * 64)

    device = _load_device(args.hdf5)
    _master_print("  loaded %s; calc=%s"
                  % (args.hdf5, type(device.calculator()).__name__))

    try:
        Ef = float(device.calculator().fermiLevel().inUnitsOf(eV))
    except Exception:
        Ef = float("nan")
    _master_print("  Fermi level = %.6f eV" % Ef)

    einfo = _electrode_info(device)
    _master_print("  electrode info: %s" % json.dumps(einfo))

    kxy = np.load(os.path.join(args.ref_dir, "kpoints_xy.npy"))
    kw = np.load(os.path.join(args.ref_dir, "kweights_xy.npy")).astype(float)
    kw = kw / kw.sum()
    if kxy.shape[1] == 2:
        kpts = np.concatenate([kxy, np.zeros((kxy.shape[0], 1))], axis=1)
    else:
        kpts = kxy
    n_k = kpts.shape[0]
    _master_print("  k-points: %d" % n_k)

    # --- live calculateDensityMatrix per-k (NO update) ---
    _master_print("\n  running live calculateDensityMatrix per-k ...")
    t0 = time.time()
    P_live, S_live, _, _, _ = _extract_density_matrix_kstack(device, kpts, kw)
    _master_print("  done in %.1f s; P_live shape %s"
                  % (time.time() - t0, str(P_live.shape)))

    n_orb = P_live.shape[1]
    n_at = n_orb // OPA

    # k-weighted diagonal Mulliken of the live device-GF density matrix
    n_live = np.zeros(n_orb)
    for ik in range(n_k):
        n_live += kw[ik] * np.real(np.diag(P_live[ik] @ S_live[ik]))
    n_live_atom = n_live.reshape(n_at, OPA).sum(1)

    # MullikenPopulation API (QATK published)
    api_orb = _mulliken_api_per_orbital(device)
    api_atom = (api_orb.reshape(n_at, OPA).sum(1)
                if api_orb.size == n_orb else api_orb)

    if processIsMaster():
        os.makedirs(args.output_dir, exist_ok=True)
        np.save(os.path.join(args.output_dir, "P_live_kstack.npy"), P_live)
        np.save(os.path.join(args.output_dir, "S_live_kstack.npy"), S_live)
        np.save(os.path.join(args.output_dir, "n_live_diag_per_atom.npy"),
                n_live_atom)
        np.save(os.path.join(args.output_dir, "mulliken_api_per_atom.npy"),
                api_atom)
        with open(os.path.join(args.output_dir, "costate_meta.json"), "w") as f:
            json.dump({"hdf5": os.path.abspath(args.hdf5),
                       "fermi_level_eV": Ef, "n_k": int(n_k),
                       "electrode_info": einfo}, f, indent=2)

        # PSD check on the live DM
        w0 = np.linalg.eigvalsh(0.5 * (P_live[0] + P_live[0].conj().T))
        print("\n  live calculateDensityMatrix[0] occupations: "
              "[%.4f, %.4f]  #neg=%d #>2=%d  (PSD valid: %s)"
              % (w0.min(), w0.max(), int((w0 < -1e-3).sum()),
                 int((w0 > 2.001).sum()),
                 bool(w0.min() > -1e-3 and w0.max() < 2.001)))

        print("\n  DECISIVE: contact n(z) - 4 (me/atom), first 8 atoms")
        print("    live calculateDensityMatrix diag : %s"
              % np.round((n_live_atom[:8] - 4) * 1e3, 3))
        print("    MullikenPopulation API           : %s"
              % np.round((api_atom[:8] - 4) * 1e3, 3))
        d = np.abs(n_live_atom - api_atom) * 1e3
        print("    max |live_diag - API| over all atoms = %.3f me  "
              "(at atom %d)" % (d.max(), int(d.argmax())))
        print("    contact (atoms 0-7) max |live - API|  = %.3f me"
              % np.abs(d[:8]).max())
        print("\n  INTERPRETATION:")
        if np.abs(d[:8]).max() > 0.05:
            print("    live DM diag DIFFERS from API at contacts -> QATK's "
                  "published n(z) is NOT its device-GF DM diagonal:")
            print("    => H_A: QATK substitutes electrode density; Berkeley "
                  "screening is natural.")
        else:
            print("    live DM diag MATCHES API at contacts -> QATK's device "
                  "GF itself gives the (flat) published n(z):")
            print("    => H_B: Berkeley arc over-screens; investigate the arc, "
                  "do NOT substitute.")
        print("\n  wrote -> %s" % args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
