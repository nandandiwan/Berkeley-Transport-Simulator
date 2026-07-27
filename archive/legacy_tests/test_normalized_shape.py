#!/usr/bin/env python3
"""Test 4: Normalize phi to [0,1] and overlay Berkeley vs QATK.

Isolates whether shape difference is just V_bi scaling or a genuine
profile difference.
"""
from __future__ import annotations
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from si_data import load_pn_junction_data

DATA = (_HERE.parent / "DFT_data" / "TB_pn_junction_2e19").resolve()
PLOTS_DIR = _HERE / "plots"
PLOTS_DIR.mkdir(exist_ok=True)


def main():
    print("=" * 60)
    print("TEST 4: Normalized Shape Comparison")
    print("=" * 60)

    data = load_pn_junction_data(DATA)
    contact_axis = data.contact_axis
    coords_all = np.asarray(data.coords_all, dtype=float)
    z_all = coords_all[:, contact_axis]
    order = np.argsort(z_all)
    z_sorted = z_all[order]

    # Normalize z to [0, 1]
    z_norm = (z_sorted - z_sorted[0]) / (z_sorted[-1] - z_sorted[0])

    # Load QATK phi
    phi_q = np.load(DATA / "phi_qatk_atom_V.npy")[order]
    mulliken_q = np.load(DATA / "mulliken_qatk_per_atom.npy")[order]

    # Load Berkeley's latest SCF state
    state = np.load(_HERE / "plots" / "iters" / "latest_state.npz", allow_pickle=True)
    phi_us = np.asarray(state["phi_atom_V"])[order]
    n_us_perspin = np.asarray(state["n_atom"])[order]

    # Normalize phi to [0, 1] range
    phi_q_min, phi_q_max = phi_q.min(), phi_q.max()
    phi_q_norm = (phi_q - phi_q_min) / (phi_q_max - phi_q_min)

    phi_us_min, phi_us_max = phi_us.min(), phi_us.max()
    phi_us_norm = (phi_us - phi_us_min) / (phi_us_max - phi_us_min)

    # Similarly normalize n(z) to [0, 1]
    nq = mulliken_q - 4.0  # delta-n from neutral
    nus = 2 * n_us_perspin - 4.0  # total delta-n from neutral

    nq_min, nq_max = nq.min(), nq.max()
    nq_norm = (nq - nq_min) / (nq_max - nq_min + 1e-30)

    nus_min, nus_max = nus.min(), nus.max()
    nus_norm = (nus - nus_min) / (nus_max - nus_min + 1e-30)

    # Print key numbers
    print(f"\nQATK: V_bi = {phi_q_max - phi_q_min:.4f} V")
    print(f"Berkeley: V_bi = {phi_us_max - phi_us_min:.4f} V")
    print(f"Ratio: {(phi_us_max - phi_us_min) / (phi_q_max - phi_q_min):.4f}")
    print(f"\nQATK: n range = [{nq_min:.6e}, {nq_max:.6e}]")
    print(f"Berkeley: n range = [{nus_min:.6e}, {nus_max:.6e}]")

    # Shape difference metric
    shape_diff_phi = np.sqrt(np.mean((phi_us_norm - phi_q_norm)**2))
    shape_diff_n = np.sqrt(np.mean((nus_norm - nq_norm)**2))
    print(f"\nNormalized shape RMS difference:")
    print(f"  phi(z): {shape_diff_phi:.4f}")
    print(f"  n(z):   {shape_diff_n:.4f}")

    # Classical depletion width estimate
    eps_si = 11.7 * 8.854e-12  # F/m
    q = 1.6e-19
    N_d = 2e19 * 1e6  # /m^3
    Vbi_berk = phi_us_max - phi_us_min
    Vbi_qatk = phi_q_max - phi_q_min
    W_berk = np.sqrt(2 * eps_si * Vbi_berk / (q * N_d)) * 1e10  # Angstrom
    W_qatk = np.sqrt(2 * eps_si * Vbi_qatk / (q * N_d)) * 1e10
    device_length = z_sorted[-1] - z_sorted[0]
    print(f"\nClassical depletion width (symmetric PN):")
    print(f"  Berkeley: W = {W_berk:.1f} A ({W_berk/device_length*100:.0f}% of device)")
    print(f"  QATK:     W = {W_qatk:.1f} A ({W_qatk/device_length*100:.0f}% of device)")
    print(f"  Device length: {device_length:.1f} A")

    # Plotting
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Top left: raw phi comparison
    axes[0, 0].plot(z_sorted, phi_q - phi_q.min(), "C3.-", ms=3, label="QATK")
    axes[0, 0].plot(z_sorted, phi_us - phi_us.min(), "C0.-", ms=3, label="Berkeley")
    axes[0, 0].set_ylabel("phi (V), shifted to min=0")
    axes[0, 0].set_title("Raw phi(z)")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Top right: normalized phi
    axes[0, 1].plot(z_norm, phi_q_norm, "C3.-", ms=3, label="QATK (normalized)")
    axes[0, 1].plot(z_norm, phi_us_norm, "C0.-", ms=3, label="Berkeley (normalized)")
    axes[0, 1].set_ylabel("phi normalized [0,1]")
    axes[0, 1].set_title("Normalized phi(z) - Shape Comparison")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # Bottom left: normalized n
    axes[1, 0].plot(z_norm, nq_norm, "C3.-", ms=3, label="QATK (normalized)")
    axes[1, 0].plot(z_norm, nus_norm, "C0.-", ms=3, label="Berkeley (normalized)")
    axes[1, 0].set_xlabel("z (normalized)")
    axes[1, 0].set_ylabel("n-4 normalized [0,1]")
    axes[1, 0].set_title("Normalized n(z) - Shape Comparison")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # Bottom right: shape difference
    axes[1, 1].plot(z_norm, phi_us_norm - phi_q_norm, "C0.-", ms=3, label="phi shape diff")
    axes[1, 1].plot(z_norm, nus_norm - nq_norm, "C2.-", ms=3, label="n shape diff")
    axes[1, 1].axhline(0, color="k", lw=0.5)
    axes[1, 1].set_xlabel("z (normalized)")
    axes[1, 1].set_ylabel("Normalized difference")
    axes[1, 1].set_title(f"Shape Difference (RMS: phi={shape_diff_phi:.3f}, n={shape_diff_n:.3f})")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    fig.tight_layout()
    out = PLOTS_DIR / "test4_normalized_shape.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"\nPlot saved: {out}")

    # Conclusion
    print(f"\n{'='*60}")
    print("CONCLUSION:")
    if shape_diff_phi < 0.05:
        print(f"  phi shapes match well (RMS={shape_diff_phi:.4f})")
        print("  -> Difference is mostly V_bi scaling, not a fundamentally wrong profile.")
    else:
        print(f"  phi shapes differ significantly (RMS={shape_diff_phi:.4f})")
        print("  -> The profile shape itself is wrong, not just V_bi scaling.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
