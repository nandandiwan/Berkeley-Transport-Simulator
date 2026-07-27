"""Generate QATK Sigma cache at Berkeley's DoubleContour points.

DoubleContour = Brandbyge/TranSIESTA/QATK style:
   * Upper-half-plane semicircle from E_min .. E_split = mu - n_kT_below*kT
     (smooth bulk).
   * Real axis from E_split to mu + n_kT_above*kT, weighted by f(E-mu)
     (Fermi tail).

Output cE has shape (n_pts_arc + n_pts_real,) complex (gauge-shifted by
-Vbi/2 so the cached QATK Sigma can be used with centered-gauge H_eff).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from energy_integration import DoubleContour
from negf_functions import KT
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--n-arc", type=int, default=48)
    p.add_argument("--n-real", type=int, default=32)
    p.add_argument("--n-kT-below", type=float, default=5.0)
    p.add_argument("--n-kT-above", type=float, default=20.0)
    p.add_argument("--E-min-eV", type=float, default=None,
                   help="Lower contour bound in eV (default: Ef - 30 eV)")
    p.add_argument("--eta-real", type=float, default=1e-3)
    p.add_argument("--out-dir", type=str, default="/tmp/sigma_dc/inputs")
    p.add_argument("--apply-fermi-on-arc", action="store_true",
                   help="Apply f(E-mu) explicitly on arc (default: False).")
    args = p.parse_args()

    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)
    phi_q = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    Vbi = float(phi_q[-8:].mean() - phi_q[:8].mean())
    E_min = float(args.E_min_eV) if args.E_min_eV is not None else Ef - 30.0

    dc = DoubleContour(
        E_min=E_min, mu=Ef, kT=KT,
        n_pts_arc=int(args.n_arc),
        n_pts_real=int(args.n_real),
        n_kT_below=float(args.n_kT_below),
        n_kT_above=float(args.n_kT_above),
        eta_real=float(args.eta_real),
        apply_fermi_on_arc=bool(args.apply_fermi_on_arc),
    )
    cE, cw = dc.points_and_weights()
    cE_shift = cE - 0.5 * Vbi
    cE_shift = np.asarray(cE_shift, dtype=np.complex128)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "contour_E.npy", cE_shift)
    np.save(out_dir / "contour_weights.npy",
            np.asarray(cw, dtype=np.complex128))
    np.save(out_dir / "contour_meta.npy",
            np.array([Ef, Vbi, E_min, KT,
                      args.n_arc, args.n_real,
                      args.n_kT_below, args.n_kT_above,
                      args.eta_real]))
    kpts = np.load(DATA_DIR / "kpoints_xy.npy")
    np.save(out_dir / "kpoints.npy", kpts)

    print(f"  Wrote {out_dir}/contour_E.npy   shape={cE_shift.shape}")
    print(f"  cE_shift.real range: [{cE_shift.real.min():+.3e}, "
          f"{cE_shift.real.max():+.3e}] eV")
    print(f"  cE_shift.imag range: [{cE_shift.imag.min():+.3e}, "
          f"{cE_shift.imag.max():+.3e}] eV")
    print(f"  arc piece:  {args.n_arc} pts on semicircle E_min={E_min:.3f} eV "
          f".. E_split={Ef - args.n_kT_below*KT:.3f} eV")
    print(f"  real piece: {args.n_real} pts from E_split to "
          f"{Ef + args.n_kT_above*KT:.3f} eV (Fermi-weighted)")
    print(f"  Total contour pts: {cE.size}")
    print(f"  E_F = {Ef:+.6f} eV, Vbi = {Vbi:+.6f} V")

    print(f"\nNext step: run QATK Sigma at these points:")
    out_dir_run = Path(str(out_dir).replace('/inputs', '/run'))
    print(f"  /usr/eesww/synopsys/quantumatk/V-2023.12/bin/atkpython \\")
    print(f"    qatk_scripts/qatk_compute_sigma.py \\")
    print(f"    --hdf5 qatk_scripts/Device_Silicon_alpha_100_results.hdf5 \\")
    print(f"    --contour-npy {out_dir}/contour_E.npy \\")
    print(f"    --kpoints-npy {out_dir}/kpoints.npy \\")
    print(f"    --output-dir {out_dir_run}")


if __name__ == "__main__":
    main()
