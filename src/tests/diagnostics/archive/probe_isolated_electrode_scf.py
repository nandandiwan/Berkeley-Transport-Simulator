"""Validate isolated electrode Poisson+NEGF SCF vs QATK reference Vbi.

Run:
    PYTHONPATH=device_sims:. python \\
        device_sims/diagnostics/probe_isolated_electrode_scf.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from isolated_electrode_scf import solve_isolated_electrode_pair_vbi
from lead_bulk_scf import solve_lead_bulk_scf
from si_data import lead_principal_layer_blocks_kresolved, load_pn_junction_data

DATA = ROOT / "data" / "TB_pn_junction_2e19"
PURE = Path("/tmp/qatk_lead_principal")


def main():
    data = load_pn_junction_data(str(DATA))
    Ef = float(data.fermi_level_eV)
    phi_q = np.load(DATA / "phi_qatk_atom_V.npy")
    Vbi_qatk = float(phi_q[-8:].mean() - phi_q[:8].mean())
    blocks, kw = lead_principal_layer_blocks_kresolved(data)
    H00, H01, _, S00, S01, _ = blocks["L"]
    NdNa_L = float(data.metadata["doping_compensation_per_atom"]["p_type"])
    NdNa_R = float(data.metadata["doping_compensation_per_atom"]["n_type"])

    print("=" * 72)
    print("Isolated electrode Poisson+NEGF SCF vs QATK")
    print("=" * 72)
    print(f"  QATK Vbi           : {Vbi_qatk*1000:+.1f} mV")
    print(f"  QATK phi_L (ext)   : {phi_q[:8].mean()*1000:+.1f} mV")
    print(f"  QATK phi_R (ext)   : {phi_q[-8:].mean()*1000:+.1f} mV")
    print()

    kw_common = dict(
        ozaki_n_poles=64, max_iter=30, tol_phi=2e-3, charge_tol=2e-3,
        mix=0.3, density_mix=0.3, max_phi_step=0.15,
    )

    t0 = time.time()
    iso = solve_isolated_electrode_pair_vbi(
        data=data, Ef=Ef, blocks=blocks, kweights=kw,
        pure_bulk_dir=PURE if PURE.is_dir() else None,
        density_method="negf_ozaki",
        **kw_common,
    )
    print(f"  Isolated electrode (per-side equiv. bulk, L pinned 0) ({time.time()-t0:.0f} s):")
    print(f"    phi_L (pin)      = {iso['phi_bulk_L_V']*1000:+7.1f} mV")
    print(f"    phi_R (gauge)    = {iso['phi_bulk_R_V']*1000:+7.1f} mV")
    print(f"    phi_L (raw iso)  = {iso['phi_isolated_L_V']*1000:+7.1f} mV")
    print(f"    phi_R (raw iso)  = {iso['phi_isolated_R_V']*1000:+7.1f} mV")
    print(f"    Vbi              = {iso['Vbi_V']*1000:+7.1f} mV")
    print(f"    gap vs QATK      = {(iso['Vbi_V']-Vbi_qatk)*1000:+6.1f} mV")
    print()

    t0 = time.time()
    rL = solve_lead_bulk_scf(
        H00=H00, S00=S00, H01=H01, S01=S01,
        NdNa_per_atom=NdNa_L, mu_lead_eV=Ef, kweights=kw,
        side="L", orbs_per_atom=10, density_method="negf_ozaki",
        ozaki_n_poles=64, xtol=1e-3)
    rR = solve_lead_bulk_scf(
        H00=H00, S00=S00, H01=H01, S01=S01,
        NdNa_per_atom=NdNa_R, mu_lead_eV=Ef, kweights=kw,
        side="R", orbs_per_atom=10, density_method="negf_ozaki",
        ozaki_n_poles=64, xtol=1e-3)
    Vbi_b = rR.phi_bulk_V - rL.phi_bulk_V
    print(f"  Scalar NEGF brentq ({time.time()-t0:.0f} s):")
    print(f"    phi_L = {rL.phi_bulk_V*1000:+7.1f} mV")
    print(f"    phi_R = {rR.phi_bulk_V*1000:+7.1f} mV")
    print(f"    Vbi   = {Vbi_b*1000:+7.1f} mV")
    print(f"    gap   = {(Vbi_b-Vbi_qatk)*1000:+6.1f} mV")


if __name__ == "__main__":
    main()
