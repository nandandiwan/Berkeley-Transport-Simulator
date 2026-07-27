"""Verify Berkeley RGF block-diagonal G^R against full matrix inversion.

The forward-pass audit shows Berkeley NEGF P(k) at QATK exact phi has a
0.37 me/atom and ~9 me/orbital residual vs QATK's stored P(k).  We need
to know whether this residual comes from:

  (a) RGF/partial-inverse numerics (different from full inversion)
  (b) Contour formula (Ozaki M=64 vs QATK SemiCircleContour)
  (c) Sigma application (centered-gauge shift, sign convention)

This probe isolates (a):  for a SINGLE k-point and a SINGLE contour
energy point, compute G^R diagonal via:

    G_RGF  : Berkeley's RGF (`_retarded_partial_inverse_blocks`)
    G_full : np.linalg.inv((z * S - H - Sigma_L - Sigma_R)) [full]

Compare the diagonals.  If they agree to <1e-10 relative, RGF is fine
and the 9 me/orb residual is from contour/Sigma -- (b) or (c).  If they
disagree, RGF is the culprit.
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
from negf_si import _retarded_partial_inverse_blocks
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
SHIFT_DIR = Path("/tmp/qatk_sigma_centered_shift/run")


def main():
    print("=" * 78)
    print("RGF block-diagonal G vs full matrix inversion G")
    print("=" * 78)

    data = load_pn_junction_data(DATA_DIR)
    Ef = float(data.fermi_level_eV)
    opa = int(data.orbs_per_atom or 10)

    H_dev_k = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev_k = np.load(DATA_DIR / "S_device_kstack.npy")
    qsigL = np.load(SHIFT_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(SHIFT_DIR / "qatk_sigma_R.npy")
    phi_qatk_atom = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    Vbi = float(phi_qatk_atom[-8:].mean() - phi_qatk_atom[:8].mean())

    n_orb = H_dev_k.shape[1]
    n_lead = qsigL.shape[-1]
    n_blocks = n_orb // n_lead
    print(f"  n_orb={n_orb}, n_lead={n_lead}, n_blocks={n_blocks}")

    phi_orb_qatk_V = np.repeat(phi_qatk_atom, opa)
    phi_orb_cen = (phi_orb_qatk_V - 0.5 * Vbi).astype(np.complex128)

    # Pick a contour energy from Berkeley Ozaki M=64
    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()

    # Test multiple k-points and contour points to be thorough
    n_k = H_dev_k.shape[0]
    test_iks = [0, 5, n_k // 2, n_k - 1]
    test_ips = [0, 16, 32, 48, 63]    # span low/mid/high contour Im

    print(f"\n  Testing {len(test_iks)} k-points x {len(test_ips)} contour pts")
    print(f"  {'ik':>3s} {'ip':>3s} {'E':>22s} {'max|G_RGF-G_full|/|G_full|':>26s} "
          f"{'max|G_RGF.diag-G_full.diag|':>30s}")

    max_rel_full = 0.0
    max_abs_diag = 0.0
    for ik in test_iks:
        H = H_dev_k[ik].astype(np.complex128).copy()
        diag = np.arange(H.shape[0])
        H[diag, diag] -= phi_orb_cen
        S = np.asarray(S_dev_k[ik], dtype=np.complex128)
        for ip in test_ips:
            z = cE[ip]
            sL = qsigL[ik, ip]
            sR = qsigR[ik, ip]
            # ---- Berkeley RGF ----
            diag_blocks_rgf, _, _ = _retarded_partial_inverse_blocks(
                z, H, S, sL, sR, eta=0.0)
            G_rgf_diag = np.zeros(n_orb, dtype=np.complex128)
            for i, blk in enumerate(diag_blocks_rgf):
                s = i * n_lead
                e = s + n_lead
                G_rgf_diag[s:e] = np.diag(blk)

            # ---- Full inversion ----
            zS_minus_H = (z * S - H).astype(np.complex128)
            # subtract Sigma in lead blocks
            zS_minus_H[:n_lead, :n_lead] -= sL
            zS_minus_H[-n_lead:, -n_lead:] -= sR
            G_full = np.linalg.inv(zS_minus_H)
            G_full_diag = np.diag(G_full)

            err_diag = G_rgf_diag - G_full_diag
            rel_diag = np.abs(err_diag).max() / (np.abs(G_full_diag).max() + 1e-30)
            abs_diag = np.abs(err_diag).max()
            max_rel_full = max(max_rel_full, rel_diag)
            max_abs_diag = max(max_abs_diag, abs_diag)
            print(f"  {ik:>3d} {ip:>3d} ({z.real:+.4f},{z.imag:+.6f}) "
                  f"  rel: {rel_diag:.4e}    abs: {abs_diag:.4e}")

    print(f"\n  GLOBAL: max relative error in G.diag = {max_rel_full:.4e}")
    print(f"  GLOBAL: max absolute error in G.diag = {max_abs_diag:.4e}")
    if max_rel_full < 1e-10:
        print("  -> RGF block-diagonal IS bit-exact (to numerical roundoff).")
        print("     The 9 me/orb residual is from CONTOUR or SIGMA, not RGF.")
    else:
        print(f"  -> RGF block-diagonal HAS a residual (rel {max_rel_full:.2e}).")
        print(f"     This explains some/all of the 9 me/orb residual.")


if __name__ == "__main__":
    main()
