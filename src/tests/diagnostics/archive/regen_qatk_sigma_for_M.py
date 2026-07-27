"""
Generate the inputs needed to re-run qatk_compute_sigma.py for an
Ozaki contour with a given pole count M.

Outputs (Berkeley side, written under /tmp/sigma_M<M>/inputs/):
    contour_E.npy  : (M,) complex (in eV)  the gauge-shifted poles
                                            cE_centered - Vbi/2
    kpoints.npy    : (n_k, 3) the same MP grid used by H_dev_k

Then prints the recommended QATK invocation:

    /usr/eesww/synopsys/quantumatk/V-2023.12/bin/atkpython \
        qatk_scripts/qatk_compute_sigma.py \
        --hdf5 qatk_scripts/Device_Silicon_alpha_100_2e19.hdf5 \
        --contour-npy /tmp/sigma_M<M>/inputs/contour_E.npy \
        --kpoints-npy /tmp/sigma_M<M>/inputs/kpoints.npy \
        --output-dir /tmp/sigma_M<M>/run

After running QATK, the cache will be at /tmp/sigma_M<M>/run/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from energy_integration import OzakiContour
from negf_functions import KT
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"


def make_contour(M: int, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)
    phi_qatk = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    Vbi = float(phi_qatk[-8:].mean() - phi_qatk[:8].mean())

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=M)
    cE, cw = oc.points_and_weights()
    cE_shift = cE - 0.5 * Vbi
    cE_shift = np.asarray(cE_shift, dtype=np.complex128)

    np.save(out_dir / "contour_E.npy", cE_shift)
    print(f"  wrote {out_dir/'contour_E.npy'}  shape={cE_shift.shape}")

    kpts = np.load(DATA_DIR / "kpoints_xy.npy")
    np.save(out_dir / "kpoints.npy", kpts)
    print(f"  wrote {out_dir/'kpoints.npy'}     shape={kpts.shape}")

    print(f"  Ef = {Ef:+.6f} eV, Vbi = {Vbi:+.6f} V")
    print(f"  M = {M} poles, baseline_per_orbital = {oc.baseline_per_orbital}")
    print(f"  cE.real range: [{cE.real.min():+.4f}, {cE.real.max():+.4f}] eV")
    print(f"  cE.imag range: [{cE.imag.min():+.4f}, {cE.imag.max():+.4f}] eV")
    print(f"  cE_shift.real range: [{cE_shift.real.min():+.4f}, "
          f"{cE_shift.real.max():+.4f}] eV")

    return {"M": M, "Ef": Ef, "Vbi": Vbi}


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("M", type=int, help="Pole count (e.g. 128, 256)")
    args = p.parse_args()

    out_dir = Path(f"/tmp/sigma_M{args.M}/inputs")
    info = make_contour(args.M, out_dir)
    print(f"\nNext step: run QATK Sigma computation:")
    print(f"  /usr/eesww/synopsys/quantumatk/V-2023.12/bin/atkpython \\")
    print(f"    qatk_scripts/qatk_compute_sigma.py \\")
    print(f"    --hdf5 qatk_scripts/Device_Silicon_alpha_100_2e19.hdf5 \\")
    print(f"    --contour-npy {out_dir}/contour_E.npy \\")
    print(f"    --kpoints-npy {out_dir}/kpoints.npy \\")
    print(f"    --output-dir /tmp/sigma_M{args.M}/run")


if __name__ == "__main__":
    main()
