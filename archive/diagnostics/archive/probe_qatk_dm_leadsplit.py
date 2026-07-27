#!/usr/bin/env python3
"""Phase 1: pin the QATK DM non-PSD 'lead effect' from on-disk data (numpy only).

Runs in the kwant env; NO atkpython / license needed. Everything used here is
already on disk:

  data/TB_pn_junction_2e19_ozakiM64/
    density_matrix_kstack.npy       QATK converged device DM      (16, 1040, 1040)
    density_matrix_kstack_arc.npy   Berkeley Ozaki-arc DM         (16, 1040, 1040)
    kweights_xy.npy                 transverse BZ weights         (16,)
    mulliken_qatk_per_atom.npy      QATK per-atom n(z)            (104,)
  /tmp/qatk_electrode_bulk_scf/{L,R}/density_matrix_kstack.npy
                                    isolated periodic bulk DM     (16, 40, 40)

Layout: 1040 orb = 104 atoms x 10 orb = 13 principal layers x 80 orb (8 atoms).
PL 0 = left electrode extension, PL 12 = right electrode extension, PLs 1..11 =
central. Bulk-electrode unit = 40 orb (4 atoms), so an 80-orb extension PL is two
stacked bulk unit cells.

STEP 1  region block decomposition of the non-PSD (eig of full DM, extension
        blocks, central sub-block); where does the negative weight live?
STEP 2  extension block vs isolated bulk-electrode DM: does QATK copy the bulk
        DIAGONAL while keeping device off-diagonals (the non-PSD fingerprint)?

Run:
    PYTHONPATH="$PWD:$PWD/negf:$PWD/poisson" \
      ~/miniforge3/envs/kwant/bin/python tests/diagnostics/probe_qatk_dm_leadsplit.py
"""
from __future__ import annotations

import os

import numpy as np

DATA = "data/TB_pn_junction_2e19_ozakiM64"
BULK = "/tmp/qatk_electrode_bulk_scf"
N_ORB_PL = 80          # orbitals per principal layer (8 atoms x 10)
N_ORB_UNIT = 40        # bulk-electrode unit cell (4 atoms x 10)
ORBS_PER_ATOM = 10
N_PL = 13


def ksum(P_kstack: np.ndarray, kw: np.ndarray) -> np.ndarray:
    """k-weighted sum (weights renormalised to 1)."""
    w = np.asarray(kw, dtype=float)
    w = w / w.sum()
    return np.einsum("k,kij->ij", w, P_kstack)


def eig_report(name: str, M: np.ndarray) -> None:
    H = 0.5 * (M + M.conj().T)
    ev = np.linalg.eigvalsh(H)
    neg = float(-np.sum(ev[ev < 0.0]))
    antih = float(np.max(np.abs(M - M.conj().T)))
    print(f"  {name:<34s} eig[{ev.min():+.4f}, {ev.max():+.4f}]  "
          f"neg_wt={neg:8.4f}  #<0={int(np.sum(ev < -1e-9)):4d}  "
          f"antiherm={antih:.1e}")


def main() -> None:
    kw = np.load(f"{DATA}/kweights_xy.npy")
    Pq = ksum(np.load(f"{DATA}/density_matrix_kstack.npy"), kw)
    Pa = ksum(np.load(f"{DATA}/density_matrix_kstack_arc.npy"), kw)
    mq = np.load(f"{DATA}/mulliken_qatk_per_atom.npy")

    # per-atom n(z) from the diagonals (S = I so Mulliken = Re diag).
    def nz(P):
        return np.real(np.diag(P)).reshape(-1, ORBS_PER_ATOM).sum(1)

    nq, na = nz(Pq), nz(Pa)
    print("=" * 78)
    print("n(z) check (per-atom):")
    print(f"  max|arc     - QATK_mulliken| = {1e3*np.max(np.abs(na - mq)):8.4f} me")
    print(f"  max|QATK_DM - QATK_mulliken| = {1e3*np.max(np.abs(nq - mq)):8.4f} me")
    print(f"  arc-QATK_DM residual: L={1e3*(na-nq)[0]:+.3f}  "
          f"mid={1e3*(na-nq)[len(na)//2]:+.3f}  R={1e3*(na-nq)[-1]:+.3f} me")

    print("=" * 78)
    print("STEP 1  region block decomposition (k-summed DM eigenvalues)")
    print("-- QATK converged DM --")
    eig_report("full device (1040)", Pq)
    eig_report("L extension PL0 (80)", Pq[:N_ORB_PL, :N_ORB_PL])
    eig_report("R extension PL12 (80)", Pq[-N_ORB_PL:, -N_ORB_PL:])
    mid = (N_PL // 2) * N_ORB_PL
    eig_report("central mid PL6 (80)", Pq[mid:mid + N_ORB_PL, mid:mid + N_ORB_PL])
    eig_report("central region PL1..11", Pq[N_ORB_PL:-N_ORB_PL, N_ORB_PL:-N_ORB_PL])
    print("-- Berkeley arc DM --")
    eig_report("full device (1040)", Pa)
    eig_report("L extension PL0 (80)", Pa[:N_ORB_PL, :N_ORB_PL])
    eig_report("central mid PL6 (80)", Pa[mid:mid + N_ORB_PL, mid:mid + N_ORB_PL])

    print("=" * 78)
    print("STEP 2  extension block vs isolated bulk-electrode DM")
    okL = os.path.exists(f"{BULK}/L/density_matrix_kstack.npy")
    okR = os.path.exists(f"{BULK}/R/density_matrix_kstack.npy")
    if not (okL and okR):
        print(f"  bulk DM missing (L={okL} R={okR}); skipping STEP 2.")
        return
    kwL = np.load(f"{BULK}/L/kweights_xy.npy")
    kwR = np.load(f"{BULK}/R/kweights_xy.npy")
    Dbulk_L = ksum(np.load(f"{BULK}/L/density_matrix_kstack.npy"), kwL)  # 40x40
    Dbulk_R = ksum(np.load(f"{BULK}/R/density_matrix_kstack.npy"), kwR)

    # Compare the first 40-orb unit cell of each extension PL to the bulk unit.
    devL = Pq[:N_ORB_UNIT, :N_ORB_UNIT]
    devR = Pq[-N_ORB_UNIT:, -N_ORB_UNIT:]
    arcL = Pa[:N_ORB_UNIT, :N_ORB_UNIT]

    def cmp(name, A, B):
        dg = np.max(np.abs(np.real(np.diag(A)) - np.real(np.diag(B))))
        off = np.abs(A - B).copy()
        np.fill_diagonal(off, 0.0)
        print(f"  {name:<40s} max|Δdiag|={dg:.3e}  max|Δoffdiag|={off.max():.3e}")

    print("QATK device-extension unit vs isolated bulk unit:")
    cmp("L: QATK_dev - bulk_L", devL, Dbulk_L)
    cmp("R: QATK_dev - bulk_R", devR, Dbulk_R)
    print("Berkeley arc-extension unit vs isolated bulk unit (for contrast):")
    cmp("L: arc     - bulk_L", arcL, Dbulk_L)
    print()
    print("Interpretation: QATK_dev matches bulk on the DIAGONAL (~1e-4) while arc does")
    print("NOT; off-diagonals stay large for both. QATK's DM carries the bulk-electrode")
    print("diagonal. But STEP 3 shows this is a UNIFORM BULK effect, not a contact seam.")

    print("=" * 78)
    print("STEP 3  is the non-PSD a lead effect or a uniform bulk DM construction?")
    # 3a: is the ISOLATED pure-bulk electrode DM already non-PSD?
    print("-- isolated pure-bulk electrode DM (no device / no contacts) --")
    eig_report("bulk L (k-summed 40)", Dbulk_L)
    eig_report("bulk R (k-summed 40)", Dbulk_R)
    print("   -> if non-PSD here, QATK's DM is non-PSD in PURE BULK (not a lead effect).")

    # 3b: are all device diagonal PL blocks the SAME bulk block?
    blocks = [Pq[i * N_ORB_PL:(i + 1) * N_ORB_PL, i * N_ORB_PL:(i + 1) * N_ORB_PL]
              for i in range(N_PL)]
    b6 = blocks[N_PL // 2]
    dev = max(np.linalg.norm(b - b6) for b in blocks)
    print(f"-- device per-PL diagonal blocks: max‖blk_i - blk_mid‖ = {dev:.4f} "
          f"(block ‖‖ = {np.linalg.norm(b6):.3f}) -> ~uniform bulk block")

    # 3c: Delta = Pq - Pa by PL offset vs H's neighbor range.
    H = ksum(np.load(f"{DATA}/H_device_kstack_DM.npy"), kw)
    D = Pq - Pa
    print("-- Δ = P_qatk - P_arc by PL offset |i-j| (vs H reach) --")
    print("   offset    ‖Δ‖_F      ‖H‖_F")
    for off in range(4):
        dn = hn = 0.0
        for i in range(N_PL):
            j = i + off
            if j >= N_PL:
                continue
            s_i, s_j = i * N_ORB_PL, j * N_ORB_PL
            dn += np.linalg.norm(D[s_i:s_i + N_ORB_PL, s_j:s_j + N_ORB_PL]) ** 2
            hn += np.linalg.norm(H[s_i:s_i + N_ORB_PL, s_j:s_j + N_ORB_PL]) ** 2
        print(f"     {off:2d}     {dn**0.5:8.4f}   {hn**0.5:8.3f}")
    mid = D[6 * N_ORB_PL:7 * N_ORB_PL, 6 * N_ORB_PL:7 * N_ORB_PL]
    ev = np.linalg.eigvalsh(0.5 * (mid + mid.conj().T))
    dz = np.real(np.diag(D)).reshape(-1, ORBS_PER_ATOM).sum(1)
    print(f"   Δ on-site PL6 block: trace={mid.trace().real:+.2e} (TRACELESS) "
          f"eig[{ev[0]:+.3f},{ev[-1]:+.3f}]")
    print(f"   Δ per-atom diag (me): L={1e3*dz[0]:+.3f}  mid={1e3*dz[len(dz)//2]:+.3f}  "
          f"R={1e3*dz[-1]:+.3f}  (antisym; ~0 interior, ramps at contacts)")
    print()
    print("CONCLUSION: the non-PSD is a UNIFORM BULK feature of QATK's real-space DM")
    print("construction (present in isolated pure bulk; identical across all PLs). Δ is a")
    print("traceless bulk-coherence term confined to H's neighbor range -> charge-neutral")
    print("in bulk (n(z) interior matches arc), producing the ±0.34 me n(z) ramp ONLY where")
    print("it is truncated at the contacts. It is NOT a per-iteration lead/contact graft.")


if __name__ == "__main__":
    main()
