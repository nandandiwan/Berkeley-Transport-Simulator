"""Milestone B: equilibrium NEGF-Poisson loop on the INTRINSIC device.

The intrinsic (undoped) two-probe at equilibrium is a trivial fixed point --
phi(z)=0 flat, n=4.0 e/atom uniform (QATK Mulliken std ~2e-12). So this
milestone is a LOOP-STABILITY / plumbing check on the closed NEGF<->Poisson
iteration, not a spatial-structure test (that is Milestone C, finite bias).

It reuses the validated ``BareHEquilibriumSCF`` driver. Since ``intrinsic_qatk``
has no QATK contour Sigma, we synthesise the contour Sigma cache with Berkeley's
own Sancho-Rubio leads (validated in Milestone A) on the driver's OzakiContour,
assemble a working data dir in the layout the driver expects, then run:

  Stage 1 (poisson_mode='flat'): density at fixed phi=phi_ref -> must reproduce
           Milestone A (n=4.0, exact) THROUGH the official driver (validates the
           Sigma-cache + driver integration).
  Stage 2 (poisson_mode='berkeley'): close the Poisson loop -> must converge
           (residual -> 0) and keep n=4.0 matching QATK (the stability check).

Run (negf_env -- has numpy/scipy/dolfinx/pymetis for the FEM-Poisson loop;
the kwant env lacks dolfinx so poisson_mode='berkeley' fails there):
    ~/.conda/envs/negf_env/bin/python tests/diagnostics/probe_intrinsic_scf.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Cap BLAS threads before numpy (see probe_intrinsic_density) -- avoids the
# 112-core oversubscription that slows the contour RGF.
_THREADS = os.environ.get("THREADS", "16")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)

import numpy as np

_SRC = Path(__file__).resolve().parents[2]
for p in (_SRC, _SRC / "negf", _SRC / "poisson"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from energy_integration import OzakiContour                       # noqa: E402
from lead_self_energy import sancho_rubio_leads_from_device_blocks  # noqa: E402
from negf_functions import KT                                     # noqa: E402

REF = _SRC / "tests" / "diagnostics" / "intrinsic_qatk"
GEOM = _SRC / "data" / "TB_pn_junction_2e19"          # shared geometry
WORK = _SRC / "data" / "TB_pn_junction_0_scf_work"    # assembled intrinsic dir
EF = 0.5786711606          # intrinsic Fermi level (QATK ChemicalPotential)
PL = 80
N_POLES = 64


def assemble_working_dir():
    """Build the bare-H + Sancho-Rubio contour-Sigma dataset the driver wants."""
    WORK.mkdir(parents=True, exist_ok=True)
    H = np.load(REF / "H_device_kstack_DM.npy").astype(np.complex128)
    S = np.load(REF / "S_device_kstack_DM.npy").astype(np.complex128)
    kpts = np.load(REF / "kpoints_xy.npy")
    kw = np.load(REF / "kweights_xy.npy")
    nk = H.shape[0]

    oc = OzakiContour(mu=EF, kT=KT, n_poles=N_POLES)
    cE, cw = oc.points_and_weights()
    nl = PL
    qsigL = np.zeros((nk, cE.size, nl, nl), dtype=np.complex128)
    qsigR = np.zeros((nk, cE.size, nl, nl), dtype=np.complex128)
    for ik in range(nk):
        leads = sancho_rubio_leads_from_device_blocks(cE, H[ik], S[ik], PL)
        for ip, z in enumerate(cE):
            qsigL[ik, ip] = leads.left.self_energy(z, side="right")
            qsigR[ik, ip] = leads.right.self_energy(z, side="right")
        if ik % 4 == 0:
            print(f"  Sigma cache k {ik+1}/{nk}")

    # Intrinsic bare H ~= converged H at V=0 (phi~0); use H_DM as bare.
    np.save(WORK / "H_bare_kstack.npy", H)
    np.save(WORK / "S_bare_kstack.npy", S)
    np.save(WORK / "kpoints_xy.npy", kpts)
    np.save(WORK / "kweights_xy.npy", kw)
    np.save(WORK / "qatk_sigma_L.npy", qsigL)
    np.save(WORK / "qatk_sigma_R.npy", qsigR)
    np.save(WORK / "qatk_sigma_contour_E.npy", cE)
    (WORK / "metadata.json").write_text(json.dumps({
        "fermi_level_eV": EF, "doping_concentration_cm3": 0.0,
        "orbs_per_atom": 10, "note": "intrinsic SCF work dir (Milestone B)"}))
    print(f"assembled {WORK.name}: Sigma cache {qsigL.shape}, Ef={EF}")


def run_stage(poisson_mode, max_iter):
    from bare_h_equilibrium_scf import (BareHEquilibriumSCF,
                                        BareHEquilibriumSCFConfig)
    cfg = BareHEquilibriumSCFConfig(
        data_dir=WORK, reference_dir=REF, sigma_dir=WORK, geometry_dir=GEOM,
        concentration_cm3=0.0, poisson_mode=poisson_mode,
        max_iter=max_iter, verbose=True)
    result = BareHEquilibriumSCF(cfg).run()
    n_qatk = np.load(REF / "mulliken_qatk_per_atom.npy")
    dn = (result.n_atom - n_qatk) * 1e3
    print(f"[{poisson_mode}] n total={result.n_atom.sum():.4f}  "
          f"max|dn|={np.max(np.abs(dn)):.4f} me  rms={np.sqrt(np.mean(dn**2)):.4f} me")
    return result


def main():
    assemble_working_dir()
    print("=== Stage 1: poisson_mode=flat (density at fixed phi) ===")
    run_stage("flat", max_iter=1)
    print("=== Stage 2: poisson_mode=berkeley (closed loop) ===")
    run_stage("berkeley", max_iter=12)


if __name__ == "__main__":
    main()
