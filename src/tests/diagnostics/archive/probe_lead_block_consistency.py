"""Per-k diagnostic: compare device's lead block against ATK's electrode H/S.

For QATK/SIESTA-style consistency the device's first n_lead orbitals
*must* be the same atoms in the same configuration as the periodic
electrode used for lead-bulk SCF. This script does the comparison
per transverse k-point (the gamma-summed comparison done previously
might have hidden phase cancellations).

If the per-k blocks match exactly, the off-diagonal coupling between
the lead block and the rest of the device must equal H_left's PL-PL
coupling H01_L for the QATK invariant to hold.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "DFT_data/TB_pn_junction_2e19"

H_dev_k = np.load(DATA / "H_device_kstack.npy")       # (n_k, N, N) complex
S_dev_k = np.load(DATA / "S_device_kstack.npy")
H_left_k = np.load(DATA / "H_left_kstack.npy")        # (n_k, n_lead, n_lead)
H_right_k = np.load(DATA / "H_right_kstack.npy")
kw = np.load(DATA / "kweights_xy.npy").astype(float)

import json
meta = json.load(open(DATA / "metadata.json"))
n_lead = int(meta["n_lead_orbitals"])
opa = int(meta.get("orbs_per_atom", 10))
n_k = H_dev_k.shape[0]
N = H_dev_k.shape[1]
print(f"n_k={n_k}  N_dev={N}  n_lead={n_lead}  opa={opa}")

print(f"H_left_kstack shape: {H_left_k.shape}  "
      f"(2-PL block; PL size = {H_left_k.shape[-1]//2})")
nPL = H_left_k.shape[-1] // 2

H00_L_atk_k = H_left_k[:, :nPL, :nPL]
H01_L_atk_k = H_left_k[:, :nPL, nPL:2*nPL]
H00_R_atk_k = H_right_k[:, :nPL, :nPL]
H01_R_atk_k = H_right_k[:, :nPL, nPL:2*nPL]

print("\nPer-k: H_device[:nPL,:nPL](k) vs H00_L_atk(k)")
print(f"{'k':>3s} {'kw':>8s} {'max|d|':>12s} {'rms|d|':>12s} {'fro_dev':>10s}")
for k in range(n_k):
    diff = H_dev_k[k, :nPL, :nPL] - H00_L_atk_k[k]
    fro = np.linalg.norm(H_dev_k[k, :nPL, :nPL])
    print(f"{k:>3d} {kw[k]:8.5f} {np.max(np.abs(diff)):12.3e} "
          f"{np.sqrt(np.mean(np.abs(diff)**2)):12.3e} "
          f"{fro:10.2f}")

print("\nPer-k: H_device[-nPL:,-nPL:](k) vs H00_R_atk(k)")
for k in range(n_k):
    diff = H_dev_k[k, -nPL:, -nPL:] - H00_R_atk_k[k]
    fro = np.linalg.norm(H_dev_k[k, -nPL:, -nPL:])
    print(f"{k:>3d} {kw[k]:8.5f} {np.max(np.abs(diff)):12.3e} "
          f"{np.sqrt(np.mean(np.abs(diff)**2)):12.3e} "
          f"{fro:10.2f}")

print("\nPer-k: H_device[:nPL, nPL:2*nPL](k) vs H01_L_atk(k)  (PL-PL coupling)")
for k in range(n_k):
    diff = H_dev_k[k, :nPL, nPL:2*nPL] - H01_L_atk_k[k]
    fro = np.linalg.norm(H_dev_k[k, :nPL, nPL:2*nPL])
    fro_atk = np.linalg.norm(H01_L_atk_k[k])
    print(f"{k:>3d} {kw[k]:8.5f} {np.max(np.abs(diff)):12.3e} "
          f"{np.sqrt(np.mean(np.abs(diff)**2)):12.3e} "
          f"{fro:10.2f}  (atk fro={fro_atk:.2f})")

print("\nDoes the device's first 2 PLs repeat (extension is bulk)?")
print(f"{'k':>3s} {'kw':>8s} {'||PL1-PL0||_max':>16s} "
      f"{'||cpl1-cpl0||_max':>17s}")
for k in range(n_k):
    PL0 = H_dev_k[k, :nPL, :nPL]
    PL1 = H_dev_k[k, nPL:2*nPL, nPL:2*nPL]
    cpl0 = H_dev_k[k, :nPL, nPL:2*nPL]
    cpl1 = H_dev_k[k, nPL:2*nPL, 2*nPL:3*nPL]
    print(f"{k:>3d} {kw[k]:8.5f} "
          f"{np.max(np.abs(PL1-PL0)):16.3e} "
          f"{np.max(np.abs(cpl1-cpl0)):17.3e}")
