#!/usr/bin/env python3
"""Identify the gauge of QATK's cached Sigma_L/Sigma_R.

Builds Berkeley Sancho-Rubio Sigma at several lead-bulk potentials and
reports ||Sancho(phi) - QATK|| / ||QATK|| at k=0 over the contour. The
phi that minimises the residual is QATK's gauge for that lead.
"""
from __future__ import annotations

import numpy as np

import tests._paths  # noqa: F401

from energy_integration import OzakiContour
from lead_self_energy import SanchoRubioLead
from negf_functions import KT
from si_data import lead_principal_layer_blocks_kresolved, load_pn_junction_data

D = tests._paths.DATA_DIR


def sancho_arc_one_k(blocks_side, ik, phi, contour_E):
    H00, H01_raw, H10_raw, S00, S01_raw, S10 = blocks_side
    # SanchoRubioLead expects H01 INTO the lead (swap raw 01<->10).
    H01 = np.asarray(H10_raw[ik], np.complex128)
    H10 = np.asarray(H01_raw[ik], np.complex128)
    S01 = np.asarray(S10[ik], np.complex128)
    S10v = np.asarray(S01_raw[ik], np.complex128)
    H00v = np.asarray(H00[ik], np.complex128)
    S00v = np.asarray(S00[ik], np.complex128)
    H00p = H00v - phi * S00v
    H01p = H01 - phi * S01
    H10p = H10 - phi * S10v
    lead = SanchoRubioLead(H00=H00p, H01=H01p, H10=H10p,
                           S00=S00v, S01=S01, S10=S10v,
                           eta=0.0, max_iter=400, tol=1.0e-12)
    out = np.zeros((contour_E.size, H00v.shape[0], H00v.shape[0]),
                   dtype=np.complex128)
    for ip, z in enumerate(contour_E):
        out[ip] = lead.self_energy(complex(z), side="right")
    return out


def main():
    data = load_pn_junction_data(str(D))
    kres = lead_principal_layer_blocks_kresolved(data)
    blocks, _kw = kres
    oc = OzakiContour(mu=float(data.fermi_level_eV), kT=KT, n_poles=64)
    cE, _cw = oc.points_and_weights()
    phi_q = np.load(D / "phi_qatk_atom_V.npy")
    Vbi = float(phi_q[-8:].mean() - phi_q[:8].mean())
    qsigL = np.load(D / "qatk_sigma_L.npy")
    qsigR = np.load(D / "qatk_sigma_R.npy")

    ik = 0
    print(f"  Vbi={Vbi:+.4f}  k-index={ik}  contour pts={cE.size}")
    for side, blk, qsig in (("L", blocks["L"], qsigL),
                            ("R", blocks["R"], qsigR)):
        q = qsig[ik]
        qn = np.linalg.norm(q)
        print(f"\n  --- Sigma_{side}  (||QATK||={qn:.3e}) ---")
        for phi in (0.0, +Vbi, -Vbi, +0.5 * Vbi, -0.5 * Vbi):
            s = sancho_arc_one_k(blk, ik, phi, cE)
            rel = np.linalg.norm(s - q) / qn
            print(f"    phi={phi:+.4f} V  ->  ||Sancho-QATK||/||QATK|| = {rel:.4f}")


if __name__ == "__main__":
    main()
