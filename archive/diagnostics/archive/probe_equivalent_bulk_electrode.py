"""Compare lead-bulk brentq on device-exported H vs QATK pure-bulk electrode H.

QATK's ``RepeatedElectrode`` runs an isolated periodic bulk SCF
(Poisson + GreensFunction contour) before the device calculation. The
exported ``H_left_kstack`` includes a ~3 mV central-region Hartree tail;
``qatk_dump_pure_lead_H.py`` / ``/tmp/qatk_lead_principal`` holds the
translation-invariant pure-bulk principal-cell Hamiltonian from that
isolated electrode run.

Run:
    PYTHONPATH=device_sims:. python \\
        device_sims/diagnostics/probe_equivalent_bulk_electrode.py

This probe does NOT re-run QATK; it compares Berkeley brentq on:
  (A) canonical L-H from the device export (current default)
  (B) pure-bulk L-H from ``/tmp/qatk_lead_principal``
  (C) pure-bulk R-H (should match L at equilibrium bulk Si)

with both ``band_sum`` and ``negf_ozaki`` density methods.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from isolated_electrode_scf import (
    default_electrode_density_method,
    solve_isolated_electrode_pair_vbi,
)
from lead_bulk_scf import solve_lead_bulk_scf
from si_data import lead_principal_layer_blocks_kresolved, load_pn_junction_data

DATA = ROOT / "data" / "TB_pn_junction_2e19"
PURE = Path("/tmp/qatk_lead_principal")


def _blocks_from_pure_dump(side: str):
    """Load QATK pure-bulk principal-cell blocks (H00, V01), not 2PL slices."""
    tag = "L" if side.upper().startswith("L") else "R"
    H00 = np.load(PURE / f"H_lead_{tag}_kstack.npy")
    H01 = np.load(PURE / f"V_lead_{tag}_kstack.npy")
    S00 = np.load(PURE / f"S_lead_{tag}_kstack.npy")
    S01 = np.load(PURE / f"SV_lead_{tag}_kstack.npy")
    kw = np.load(PURE / "kpoints_xy.npy")
    if kw.ndim == 2:
        kw = np.full(kw.shape[0], 1.0 / kw.shape[0])
    H10 = np.conjugate(np.swapaxes(H01, -1, -2))
    S10 = np.conjugate(np.swapaxes(S01, -1, -2))
    return {"L": (H00, H01, H10, S00, S01, S10)}, kw


def _vbi_pair(H00, H01, S00, S01, *, NdNa_L, NdNa_R, Ef, kw, density_method,
              n0_neutral):
    common = dict(
        H00=H00, S00=S00, H01=H01, S01=S01,
        mu_lead_eV=Ef, kweights=kw, orbs_per_atom=10,
        phi_bracket=(-2.0, 2.0), xtol=1.0e-3,
        density_method=density_method,
    )
    if density_method == "band_sum":
        common["n_kz"] = 64
        common["n0_neutral_per_atom"] = n0_neutral
    else:
        common["ozaki_n_poles"] = 64
        if n0_neutral is not None:
            common["n0_neutral_per_atom"] = n0_neutral
    rL = solve_lead_bulk_scf(NdNa_per_atom=NdNa_L, side="L", **common)
    rR = solve_lead_bulk_scf(NdNa_per_atom=NdNa_R, side="R", **common)
    Vbi = rR.phi_bulk_V - rL.phi_bulk_V
    return rL, rR, Vbi


def _hamiltonian_delta(H_a, H_b, kw):
    """Weighted Frobenius max |dH| over k."""
    d = 0.0
    for ik in range(H_a.shape[0]):
        d = max(d, float(np.max(np.abs(H_a[ik] - H_b[ik]))))
    return d


def main():
    if not PURE.is_dir():
        raise SystemExit(
            f"Pure-bulk dump missing at {PURE}. Run qatk_dump_pure_lead_H.py "
            "inside QATK first.")

    data = load_pn_junction_data(str(DATA))
    Ef = float(data.fermi_level_eV)
    NdNa_L = float(data.metadata["doping_compensation_per_atom"]["p_type"])
    NdNa_R = float(data.metadata["doping_compensation_per_atom"]["n_type"])
    phi_q = np.load(DATA / "phi_qatk_atom_V.npy")
    Vbi_qatk = float(phi_q[-8:].mean() - phi_q[:8].mean())

    dev_blocks, dev_kw = lead_principal_layer_blocks_kresolved(data)
    pure_L_blocks, pure_kw = _blocks_from_pure_dump("L")
    pure_R_blocks, _ = _blocks_from_pure_dump("R")

    H00_dev, H01_dev, _, S00_dev, S01_dev, _ = dev_blocks["L"]
    H00_pure_L, H01_pure_L, _, S00_pure_L, S01_pure_L, _ = pure_L_blocks["L"]
    H00_pure_R, H01_pure_R, _, S00_pure_R, S01_pure_R, _ = pure_R_blocks["L"]

    print("=" * 72)
    print("Equivalent bulk electrode comparison (Berkeley brentq)")
    print("=" * 72)
    print(f"  QATK device Vbi     : {Vbi_qatk*1000:+.1f} mV")
    print(f"  |H_dev - H_pure_L|  : {_hamiltonian_delta(H00_dev, H00_pure_L, dev_kw)*1000:.3f} mV (H00 max)")
    print(f"  |H_pure_L - H_pure_R| H00: {_hamiltonian_delta(H00_pure_L, H00_pure_R, pure_kw)*1000:.3f} mV")
    print()

    cases = [
        ("device-export L-H", H00_dev, H01_dev, S00_dev, S01_dev, dev_kw),
        ("pure-bulk L-H", H00_pure_L, H01_pure_L, S00_pure_L, S01_pure_L, pure_kw),
        ("pure-bulk R-H", H00_pure_R, H01_pure_R, S00_pure_R, S01_pure_R, pure_kw),
    ]

    for density_method, n0 in [("band_sum", 2.0), ("negf_ozaki", None)]:
        print(f"--- density_method={density_method} "
              f"n0={'2.0' if n0 is not None else 'self-cal'} ---")
        for label, H00, H01, S00, S01, kw in cases:
            rL, rR, Vbi = _vbi_pair(
                H00, H01, S00, S01,
                NdNa_L=NdNa_L, NdNa_R=NdNa_R, Ef=Ef, kw=kw,
                density_method=density_method, n0_neutral=n0)
            gap = (Vbi - Vbi_qatk) * 1000
            print(f"  {label:22s}  phi_L={rL.phi_bulk_V*1000:+7.1f} mV  "
                  f"phi_R={rR.phi_bulk_V*1000:+7.1f} mV  "
                  f"Vbi={Vbi*1000:+7.1f} mV  gap={gap:+6.1f} mV  "
                  f"n0={rL.n0_neutral_per_atom:.4f}")
        print()

    print("Notes:")
    print("  * band_sum + n0=2.0 on device H recovers Vbi ~ +1196 mV (+85 mV vs QATK).")
    print("  * negf_ozaki needs self-calibrated n0 (~1.953/spin); rigid phi brentq")
    print("    then gives Vbi ~ NdNa-driven split only (~tens of mV), because QATK's")
    print("    +1110 mV contact phi comes from 3D Poisson + compensation charge, not")
    print("    a uniform H shift. Full QATK equivalence needs isolated electrode")
    print("    Poisson+NEGF SCF (RepeatedElectrode), not scalar phi brentq alone.")
    print()

    print("--- isolated electrode (QATK RepeatedElectrode / equivalent bulk) ---")
    iso = solve_isolated_electrode_pair_vbi(
        data=data, Ef=Ef, blocks=dev_blocks, kweights=dev_kw,
        pure_bulk_dir=PURE,
        density_method="negf_ozaki",
        ozaki_n_poles=64,
        tol_phi=1e-3,
        verbose=True,
    )
    gap = (iso["Vbi_V"] - Vbi_qatk) * 1000
    print(f"  per-side pure-bulk H, Ozaki, phi_L pin=0:")
    print(f"    phi_R = {iso['phi_bulk_R_V']*1000:+7.1f} mV  "
          f"Vbi = {iso['Vbi_V']*1000:+7.1f} mV  gap = {gap:+6.1f} mV")
    print(f"  (default contour when auto: {default_electrode_density_method()})")


if __name__ == "__main__":
    main()
