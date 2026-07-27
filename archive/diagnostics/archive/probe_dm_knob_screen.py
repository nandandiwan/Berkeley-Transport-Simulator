#!/usr/bin/env python3
"""Screen knobs that might reduce Berkeley vs QATK per-k orbital DM error."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import tests._paths  # noqa: F401

from energy_integration import OzakiContour, ozaki_poles_and_weights
from negf_functions import KT
from tests.diagnostics.probe_dm_block_structure import build_DM_one_k

ROOT = tests._paths.ROOT
DEFAULT_DIR = ROOT / "tests" / "diagnostics" / "intrinsic_qatk"
OPA = 10


def _kweighted_orb_max(P_stack, P_ref, S_k, kw):
    n_k = P_stack.shape[0]
    n_orb = P_stack.shape[1]
    Pw = np.zeros((n_orb, n_orb), dtype=np.complex128)
    Sw = np.zeros((n_orb, n_orb), dtype=np.complex128)
    Pq = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for ik in range(n_k):
        w = float(kw[ik])
        Pw += w * P_stack[ik]
        Sw += w * S_k[ik]
        Pq += w * P_ref[ik]
    d = np.real(np.diag((Pw - Pq) @ Sw)) * 1e3
    return float(np.max(np.abs(d)))


def _per_k_p_orb(P_stack, P_ref, S_k, ik):
    d = np.real(np.diag((P_stack[ik] - P_ref[ik]) @ S_k[ik])) * 1e3
    return d.reshape(-1, OPA)[0, 1:4]


def _build_variant(H, S, SL, SR, cE, cw, n_lead, mode="std", eta=0.0):
    n_orb = H.shape[0]
    I = np.eye(n_orb, dtype=np.complex128)
    M = np.zeros((n_orb, n_orb), dtype=np.complex128)
    Gs = []
    for ie, (z, w) in enumerate(zip(cE, cw)):
        Sig = np.zeros((n_orb, n_orb), dtype=np.complex128)
        Sig[:n_lead, :n_lead] = SL[ie]
        Sig[-n_lead:, -n_lead:] = SR[ie]
        G = np.linalg.solve((z + 1j * eta) * S - H - Sig, I)
        Gs.append(G)
        M += w * G
    Sinv = np.linalg.solve(S, I)
    if mode == "std":
        Dps = (M.conj().T - M) / (2.0 * np.pi * 1j)
    elif mode == "herm_ms":
        MS = M @ S
        SM = S @ M
        Dps = (-np.imag(0.5 * (MS + SM)) / np.pi).astype(np.complex128)
    elif mode == "no_herm":
        Dps = (-np.imag(M) / np.pi).astype(np.complex128)
    elif mode == "sym_re":
        _, R_p = ozaki_poles_and_weights(cE.size)
        acc = np.zeros((n_orb, n_orb), dtype=np.float64)
        for ie, G in enumerate(Gs):
            acc += float(R_p[ie]) * np.real(G)
        Dps = (KT * (acc + acc.T)).astype(np.complex128)
    else:
        raise ValueError(mode)
    return 2.0 * (Dps + 0.5 * Sinv)


def main():
    d = DEFAULT_DIR.resolve()
    H_k = np.load(d / "H_device_kstack_DM.npy")
    S_k = np.load(d / "S_device_kstack_DM.npy")
    P_q = np.load(d / "density_matrix_kstack.npy")
    qsigL = np.load(d / "qatk_sigma_L.npy")
    qsigR = np.load(d / "qatk_sigma_R.npy")
    kw = np.load(d / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()
    meta = json.loads((d / "metadata.json").read_text())
    Ef = float(meta.get("fermi_level_eV", 0.5786711605941421))
    n_k, n_orb, _ = H_k.shape
    n_lead = int(qsigL.shape[2])

    print("=" * 72)
    print("DM knob screen (intrinsic_qatk)")
    print("=" * 72)

    for Mpoles in (64, 128):
        oc = OzakiContour(mu=Ef, kT=KT, n_poles=Mpoles)
        cE, cw = oc.points_and_weights()
        nE = cE.size
        print(f"\n--- Ozaki M={Mpoles} ---")
        for mode in ("std", "herm_ms", "no_herm", "sym_re"):
            Pstack = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)
            for ik in range(n_k):
                Pstack[ik] = _build_variant(
                    H_k[ik], S_k[ik], qsigL[ik, :nE], qsigR[ik, :nE],
                    cE, cw, n_lead, mode=mode)
            kwmax = _kweighted_orb_max(Pstack, P_q, S_k, kw)
            k0p = _per_k_p_orb(Pstack, P_q, S_k, 0)
            k5p = _per_k_p_orb(Pstack, P_q, S_k, 5)
            print(f"  {mode:8s} kw_max={kwmax:7.3f} me  "
                  f"k0_p=[{k0p[0]:+.1f},{k0p[1]:+.1f},{k0p[2]:+.1f}]  "
                  f"k5_p=[{k5p[0]:+.1f},{k5p[1]:+.1f},{k5p[2]:+.1f}]")

    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    print("\n--- eta sweep (std arc) ---")
    for eta in (0.0, 1e-6, 1e-4, 1e-3):
        Pstack = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)
        for ik in range(n_k):
            Pstack[ik] = _build_variant(
                H_k[ik], S_k[ik], qsigL[ik], qsigR[ik],
                cE, cw, n_lead, mode="std", eta=eta)
        print(f"  eta={eta:g}  kw_max={_kweighted_orb_max(Pstack, P_q, S_k, kw):.3f} me")

    print("\n--- mu shift ---")
    for dmu in (-1e-3, 0.0, 1e-3, 1e-2):
        oc = OzakiContour(mu=Ef + dmu, kT=KT, n_poles=64)
        cE, cw = oc.points_and_weights()
        Pstack = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)
        for ik in range(n_k):
            Pstack[ik], _ = build_DM_one_k(
                H_k[ik], S_k[ik], qsigL[ik], qsigR[ik],
                cE, cw, n_lead=n_lead, hermitise=True)
        print(f"  dmu={dmu:+.4f}  kw_max={_kweighted_orb_max(Pstack, P_q, S_k, kw):.3f} me")

    # Per-k only metric (no BZ cancellation)
    Pstack, _ = build_DM_one_k(
        H_k[0], S_k[0], qsigL[0], qsigR[0], cE, cw, n_lead=n_lead, hermitise=True)
    print("\n--- per-k error (no k-averaging) ---")
    for ik in (0, 5, 9, 15):
        Pk, _ = build_DM_one_k(
            H_k[ik], S_k[ik], qsigL[ik], qsigR[ik],
            cE, cw, n_lead=n_lead, hermitise=True)
        p = _per_k_p_orb(np.array([Pk]), np.array([P_q[ik]]), np.array([S_k[ik]]), 0)
        print(f"  k={ik:2d}  max|d|_p = {np.max(np.abs(p)):.1f} me  px,py,pz={p}")


if __name__ == "__main__":
    main()
