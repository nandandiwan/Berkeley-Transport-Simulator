"""Forward-pass test of the Berkeley NEGF on the REAL C-H armchair GNR device.

Given QATK's converged non-orthogonal H_device / S_device (Hoffmann Extended
Huckel, C=4 orb + H=1 orb, S != I), build the equilibrium density with
Berkeley's own recursion (Sancho-Rubio) lead physics and check the per-atom
Mulliken reproduces QATK.  No Poisson (given-H test).

NON-ORTHOGONAL LEADS NEED TWO CORRECTIONS vs the orthogonal (S01=0) arc
(both derived+validated 2026-07-22 against an extended-chain closed reference;
without them the contacts are wrong by ~0.6 e/atom and ~30 e total):

1. Closure matrix, not S^-1:  tau(z) = z*S01 - H01 makes Sigma(z) grow ~ z, so
   G(z) -> C_inf/z with C_inf != S^-1 near the contacts.  P = 2*arc + C_inf,
   C_inf = z_big * G(z_big) evaluated at z_big = mu + i*1e6 eV.

2. Device<->lead Mulliken spill-in:  for boundary atoms, n_i includes
   Re[(P_dl S_ld)_ii] cross terms outside the device block.  Per pole,
   G_dl = -G_dd A_dl g_lead  (A = zS - H; NOTE the minus sign -- Sigma hides it
   because it has two coupling factors), integrated with the same Ozaki weights
   plus its own closure  C_dl = -z_big G_dd A_dl g_lead |_{z_big}.

Result (validated): vs extended-chain exact reference rms 0.007 me (max 0.04);
vs QATK Mulliken rms 0.09 me -- QATK reproduced at contour precision.

Run:  PYTHONPATH=src:src/negf:src/poisson \
        ~/.conda/envs/negf_env/bin/python simulations/gnr_equilibrium/ch_gnr_forward_pass.py \
        [--sigma qatk|sancho_rubio]
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np

from energy_integration import OzakiContour
from negf_functions import KT
from recursion_self_energy import RecursionSelfEnergyLead

_SRC = Path(__file__).resolve().parents[2]
DATA = _SRC / "data" / "TB_ch_gnr_pn_0.004"
Z_BIG_IM = 1.0e6  # eV; closure evaluation point mu + i*Z_BIG_IM


def _blk(M, i, j, b):
    return M[i * b:(i + 1) * b, j * b:(j + 1) * b]


def build_leads(H, S, b):
    """Promoted-block recursion leads (same convention as pn_sigma_cache)."""
    nb = H.shape[0] // b
    leadL = RecursionSelfEnergyLead(
        H00=_blk(H, 0, 0, b), H01=_blk(H, 1, 0, b), H10=_blk(H, 0, 1, b),
        S00=_blk(S, 0, 0, b), S01=_blk(S, 1, 0, b), S10=_blk(S, 0, 1, b),
        eta=0.0, max_iter=400, tol=1e-13)
    leadR = RecursionSelfEnergyLead(
        H00=_blk(H, nb - 1, nb - 1, b), H01=_blk(H, nb - 2, nb - 1, b),
        H10=_blk(H, nb - 1, nb - 2, b),
        S00=_blk(S, nb - 1, nb - 1, b), S01=_blk(S, nb - 2, nb - 1, b),
        S10=_blk(S, nb - 1, nb - 2, b),
        eta=0.0, max_iter=400, tol=1e-13)
    return leadL, leadR


def nonorthogonal_equilibrium_mulliken(H, S, b, cE, cw, *, qatk_sigma=None,
                                       mu=0.0, verbose=True):
    """Spin-summed per-orbital Mulliken with C_inf closure + lead spill-in.

    ``qatk_sigma``: optional (SL, SR) stacks to use instead of the recursion
    Sigma inside the device solve (the surface g for the spill terms is always
    Berkeley's recursion -- QATK does not export g).
    """
    N = H.shape[0]
    nb = N // b
    leadL, leadR = build_leads(H, S, b)
    tauL_f = lambda z: z * _blk(S, 1, 0, b) - _blk(H, 1, 0, b)
    tauR_f = lambda z: z * _blk(S, nb - 2, nb - 1, b) - _blk(H, nb - 2, nb - 1, b)

    M = np.zeros((N, N), complex)
    MblL = np.zeros((b, b), complex); MlbL = np.zeros((b, b), complex)
    MblR = np.zeros((b, b), complex); MlbR = np.zeros((b, b), complex)
    eye = np.eye(N)
    for ip, z in enumerate(cE):
        if qatk_sigma is not None:
            sL, sR = qatk_sigma[0][ip], qatk_sigma[1][ip]
        else:
            sL = leadL.self_energy(z, side="right")
            sR = leadR.self_energy(z, side="right")
        A = z * S - H
        A[:b, :b] -= sL
        A[-b:, -b:] -= sR
        G = np.linalg.solve(A, eye)
        M += cw[ip] * G
        gL = leadL.surface_greens_function(z)
        gR = leadR.surface_greens_function(z)
        # G_dl = -G_dd A_dl g   (A_dl = z S_dl - H_dl = tau_f)
        MblL += cw[ip] * (-G[:b, :b] @ tauL_f(z) @ gL)
        MlbL += cw[ip] * (-gL @ tauL_f(np.conj(z)).conj().T @ G[:b, :b])
        MblR += cw[ip] * (-G[-b:, -b:] @ tauR_f(z) @ gR)
        MlbR += cw[ip] * (-gR @ tauR_f(np.conj(z)).conj().T @ G[-b:, -b:])
    arc = (M.conj().T - M) / (2j * np.pi)

    # closures at z_big (Sigma grows ~ z, so C_inf != S^-1 near contacts)
    zb = mu + 1j * Z_BIG_IM
    sLb = leadL.self_energy(zb, side="right")
    sRb = leadR.self_energy(zb, side="right")
    A = zb * S - H
    A[:b, :b] -= sLb
    A[-b:, -b:] -= sRb
    Gb = np.linalg.inv(A)
    Cinf = zb * Gb
    Cinf = 0.5 * (Cinf + Cinf.conj().T)
    gLb = leadL.surface_greens_function(zb)
    gRb = leadR.surface_greens_function(zb)
    CblL = -zb * (Gb[:b, :b] @ tauL_f(zb) @ gLb)
    CblR = -zb * (Gb[-b:, -b:] @ tauR_f(zb) @ gRb)

    P = 2 * arc + Cinf
    # NOTE: the minus of G_dl is already inside M/C above.
    PblL = ((MlbL.conj().T - MblL) / (1j * np.pi)) + CblL
    PblR = ((MlbR.conj().T - MblR) / (1j * np.pi)) + CblR

    n_orb = np.real(np.diag(P @ S)).copy()
    n_orb[:b] += np.real(np.diag(PblL @ _blk(S, 0, 1, b)))
    n_orb[-b:] += np.real(np.diag(PblR @ _blk(S, nb - 1, nb - 2, b)))
    return n_orb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma", choices=["qatk", "sancho_rubio"],
                    default="sancho_rubio")
    args = ap.parse_args()
    meta = json.loads((DATA / "metadata.json").read_text())
    Ef = float(meta["fermi_level_eV"])
    block = int(meta["n_lead_orbitals"])
    H = np.load(DATA / "H_device.npy").astype(np.complex128)
    S = np.load(DATA / "S_device.npy").astype(np.complex128)
    mq = np.load(DATA / "mulliken_qatk_per_atom.npy").astype(float)
    opa = np.load(DATA / "orbs_per_atom.npy").astype(int)
    Z = np.load(DATA / "atomic_numbers.npy")
    z = np.load(DATA / "central_coords_angstrom.npy")[:, 2]
    N = H.shape[0]
    print(f"device: N_orb={N}  block={block}  atoms={len(opa)} "
          f"(C={int((Z == 6).sum())} H={int((Z == 1).sum())})  Ef={Ef:.4f} eV")
    print(f"non-orthogonal: max|S-I| = {np.abs(S - np.eye(N)).max():.3e}")

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()

    qs = None
    if args.sigma == "qatk":
        SL = np.load(DATA / "qatk_sigma_L.npy").astype(np.complex128)
        SR = np.load(DATA / "qatk_sigma_R.npy").astype(np.complex128)
        if SL.ndim == 4:
            SL, SR = SL[0], SR[0]
        qs = (SL, SR)
    print(f"[sigma={args.sigma}] running corrected non-orthogonal arc ...")

    n_orb = nonorthogonal_equilibrium_mulliken(H, S, block, cE, cw,
                                               qatk_sigma=qs, mu=Ef)
    off = np.concatenate([[0], np.cumsum(opa)])
    n_atom = np.array([n_orb[off[a]:off[a + 1]].sum() for a in range(len(opa))])

    err = (n_atom - mq) * 1e3
    C = Z == 6
    interior = np.arange(36, len(opa) - 36)
    contact = np.r_[0:36, len(opa) - 36:len(opa)]
    print("\n" + "=" * 64)
    print("Berkeley NEGF forward pass vs QATK Mulliken (real C-H GNR)")
    print("=" * 64)
    print(f"  total electrons: Berkeley={n_atom.sum():.5f}  QATK={mq.sum():.5f}")
    print(f"  per-atom rms={np.sqrt((err**2).mean()):.4f} me  max={np.abs(err).max():.4f} me")
    print(f"  interior rms={np.sqrt((err[interior]**2).mean()):.4f} me | "
          f"contact rms={np.sqrt((err[contact]**2).mean()):.4f} me "
          f"max={np.abs(err[contact]).max():.4f} me")
    print(f"  carbons rms={np.sqrt((err[C]**2).mean()):.4f} me  "
          f"hydrogens rms={np.sqrt((err[~C]**2).mean()):.4f} me")
    ok = np.abs(err).max() < 1.0
    print(f"  PASS (<1 me/atom everywhere): {ok}")
    outdir = Path(__file__).resolve().parent / "plots"
    outdir.mkdir(exist_ok=True)
    np.savez(outdir / "ch_gnr_forward_pass.npz",
             z=z, n_berkeley=n_atom, n_qatk=mq, Z=Z)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
