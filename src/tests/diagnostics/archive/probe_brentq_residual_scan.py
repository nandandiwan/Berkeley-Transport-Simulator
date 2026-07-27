#!/usr/bin/env python3
"""Scan brentq residual vs phi for L electrode at +0.1V bias."""
from __future__ import annotations

import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE))

os.environ.pop("NEGF_N_WORKERS", None)

import numpy as np
from si_data import load_pn_junction_data, lead_principal_layer_blocks_kresolved
from lead_bulk_scf import solve_lead_bulk_scf, _atom_offsets_for, _lead_negf_density_at_phi
from lead_bulk_scf import _equilibrium_contour_for_method, _promote_lead_block_stacks
from lead_bulk_scf import _atom_block_sum, _bulk_density_at_phi, _bulk_lead_eigenpairs

DATA = _HERE.parent / "DFT_data" / "TB_pn_junction_2e19_Vbias_p0p1000V"
REF_L = -0.06459


def residual_curve(method: str, n0: float | None, n_kz: int = 64):
    data = load_pn_junction_data(DATA)
    kres = lead_principal_layer_blocks_kresolved(data)
    blocks_dict, kw = kres
    H00, H01, H10, S00, S01, S10 = blocks_dict["L"]
    NdNa = float(data.metadata["doping_compensation_per_atom"]["p_type"])
    mu = float(data.metadata["fermi_level_left_eV"])
    n_orb = int(H00.shape[0])
    offs = _atom_offsets_for(n_orb, None, 10)

    if method == "negf_ozaki":
        H00_k, H01_k, H10_k, S00_k, S01_k, S10_k = _promote_lead_block_stacks(
            H00, H01, S00, S01, H10=H10, S10=S10)
        cE, cW, baseline, herm = _equilibrium_contour_for_method(
            "negf_ozaki", mu_lead_eV=mu, KT_eV=0.025852)

        def dens(phi):
            n = _lead_negf_density_at_phi(
                phi, H00_k=H00_k, H01_k=H01_k, H10_k=H10_k,
                S00_k=S00_k, S01_k=S01_k, S10_k=S10_k,
                kweights=kw, contour_E=cE, contour_W=cW,
                baseline_per_orbital=baseline, hermitise=herm, n_workers=1)
            return float(np.mean(_atom_block_sum(n[:n_orb], offs)))
    else:
        H00_k, H01_k, H10_k, S00_k, S01_k, S10_k = _promote_lead_block_stacks(
            H00, H01, S00, S01, H10=H10, S10=S10)
        E_kn, W_knm, kw_full = _bulk_lead_eigenpairs(
            H00_k=H00_k, H01_k=H01_k, S00_k=S00_k, S01_k=S01_k,
            kweights_xy=kw, n_kz=n_kz)

        def dens(phi):
            n = _bulk_density_at_phi(phi, E=E_kn, W=W_knm, kw=kw_full, mu=mu, KT=0.025852)
            return float(np.mean(_atom_block_sum(n, offs)))

    if n0 is None:
        n0 = dens(0.0)
    target = n0 + 0.5 * NdNa
    phis = np.linspace(-2.0, 2.0, 81)
    res = np.array([dens(p) - target for p in phis])
    roots = []
    for i in range(len(phis) - 1):
        if res[i] * res[i + 1] <= 0:
            roots.append(0.5 * (phis[i] + phis[i + 1]))
    return phis, res, target, n0, roots


def main():
    print(f"Reference phi_L = {REF_L:+.5f} V\n")
    for method in ("negf_ozaki", "band_sum"):
        for n0 in (2.0, None):
            phis, res, target, n0_eff, roots = residual_curve(method, n0)
            print(f"=== {method}  n0={'auto' if n0 is None else n0:.4f} ===")
            print(f"  n0_eff={n0_eff:.6f}  target={target:.6f}")
            print(f"  sign changes (approx roots): {[f'{r:+.3f}' for r in roots]}")
            near_ref = min(phis, key=lambda p: abs(p - REF_L))
            print(f"  residual@{near_ref:+.3f}V = {res[np.argmin(np.abs(phis-near_ref))]:+.3e}")
            # brentq actual
            H00, H01, H10, S00, S01, S10 = lead_principal_layer_blocks_kresolved(
                load_pn_junction_data(DATA))[0]["L"]
            data = load_pn_junction_data(DATA)
            _, kw = lead_principal_layer_blocks_kresolved(data)
            kw = lead_principal_layer_blocks_kresolved(data)[1]
            try:
                r = solve_lead_bulk_scf(
                    H00=H00, S00=S00, H01=H01, S01=S01, H10=H10, S10=S10,
                    NdNa_per_atom=float(data.metadata["doping_compensation_per_atom"]["p_type"]),
                    mu_lead_eV=float(data.metadata["fermi_level_left_eV"]),
                    kweights=kw, side="L", orbs_per_atom=10,
                    n0_neutral_per_atom=n0, density_method=method,
                    n_workers=1, phi_bracket=(-2, 2))
                print(f"  brentq phi = {r.phi_bulk_V:+.5f} V  (iters={r.iters})")
            except Exception as e:
                print(f"  brentq FAILED: {e}")
            print()


if __name__ == "__main__":
    main()
