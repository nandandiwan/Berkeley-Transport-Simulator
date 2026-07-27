#!/usr/bin/env python3
"""Visualise QATK-style central-region partitions with ``plt.spy`` on H / S.

Partitions the exported device (the QATK *central region*, not the semi-
infinite electrodes) into:

  [ left electrode extension | scattering region | right extension ]

Uses ``equivalent_electrode_lengths_angstrom`` from QATK metadata by default.
Marks the outer principal-layer orbitals where Σ_L / Σ_R attach.

Outputs under ``device_sims/diagnostics/``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from si_data import (
    device_central_region_partitions,
    load_pn_junction_data,
    permute_matrix_to_central_blocks,
)

DEFAULT_DATA = ROOT / "data" / "TB_pn_junction_2e19_Vbias_p0p1000V"
OUT = ROOT / "tests" / "diagnostics"


def _block_edges(parts) -> tuple[int, int]:
    nL, nC, _nR = parts.n_orbitals
    b0 = nL
    b1 = nL + nC
    return b0, b1


def spy_matrix(
    M: np.ndarray,
    parts,
    *,
    title: str,
    out_path: Path,
    max_abs: float | None = None,
) -> None:
    M_blk, _ = permute_matrix_to_central_blocks(M, parts)
    if max_abs is None:
        max_abs = float(np.max(np.abs(M_blk))) or 1.0
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.spy(
        np.abs(M_blk) > 0.01 * max_abs,
        markersize=0.35,
        color="k",
        marker="s",
    )
    n = M_blk.shape[0]
    b0, b1 = _block_edges(parts)
    ax.axhline(b0 - 0.5, color="C3", lw=1.0)
    ax.axvline(b0 - 0.5, color="C3", lw=1.0)
    ax.axhline(b1 - 0.5, color="C3", lw=1.0)
    ax.axvline(b1 - 0.5, color="C3", lw=1.0)
    n_sig = int(parts.sigma_L_orb.size)
    ax.axhline(n_sig - 0.5, color="C0", ls="--", lw=0.9)
    ax.axvline(n_sig - 0.5, color="C0", ls="--", lw=0.9)
    ax.axhline(n - n_sig - 0.5, color="C0", ls="--", lw=0.9)
    ax.axvline(n - n_sig - 0.5, color="C0", ls="--", lw=0.9)
    ax.set_xlabel("orbital index (L-ext | scattering | R-ext)")
    ax.set_ylabel("orbital index")
    nLa, nCa, nRa = parts.n_atoms
    nLo, nCo, nRo = parts.n_orbitals
    ax.set_title(
        f"{title}\n"
        f"L-ext {nLa} atoms ({nLo} orb) | "
        f"scattering {nCa} atoms ({nCo} orb) | "
        f"R-ext {nRa} atoms ({nRo} orb)\n"
        f"red = block boundaries; blue dashed = Σ surface PL")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def z_profile_figure(
    data,
    parts,
    *,
    out_path: Path,
) -> None:
    z = data.coords_all[:, data.contact_axis]
    atom_region = np.full(data.n_atoms, "scattering", dtype=object)
    atom_region[parts.left_extension_atoms] = "L extension"
    atom_region[parts.right_extension_atoms] = "R extension"
    colors = {"L extension": "C0", "scattering": "C2", "R extension": "C1"}
    fig, ax = plt.subplots(figsize=(9, 2.5))
    for label in ("L extension", "scattering", "R extension"):
        m = atom_region == label
        ax.scatter(z[m], np.zeros(m.sum()), c=colors[label], s=18, label=label)
    ax.axvline(z.min() + parts.L_left_A, color="C3", ls=":", alpha=0.7)
    ax.axvline(z.max() - parts.L_right_A, color="C3", ls=":", alpha=0.7)
    jz = float(data.metadata.get("junction_z_angstrom", np.nan))
    if np.isfinite(jz):
        ax.axvline(jz, color="k", ls="--", alpha=0.5, label="metallurgical junction")
    ax.set_xlabel("z (Å)")
    ax.set_yticks([])
    ax.set_title(
        f"Atom regions along z  "
        f"(QATK electrode lengths L/R = {parts.L_left_A:.2f} / "
        f"{parts.L_right_A:.2f} Å)")
    ax.legend(loc="upper center", ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument(
        "--method",
        choices=("electrode_length", "lead_pl"),
        default="electrode_length",
        help="Extension partition (default: QATK equivalent_electrode_lengths).")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    data = load_pn_junction_data(data_dir)
    parts = device_central_region_partitions(data, method=args.method)

    nLa, nCa, nRa = parts.n_atoms
    nLo, nCo, nRo = parts.n_orbitals
    z = data.coords_all[:, data.contact_axis]
    print(f"data   : {data_dir.name}")
    print(f"method : {parts.method}")
    print(f"atoms  : L-ext={nLa}  scattering={nCa}  R-ext={nRa}  (total {data.n_atoms})")
    print(f"orbitals: L-ext={nLo}  scattering={nCo}  R-ext={nRo}  (total {data.n_orbitals})")
    print(f"Σ PL   : {parts.sigma_L_orb.size} orbitals each contact face")
    print(f"L-ext z : [{z[parts.left_extension_atoms].min():.2f}, "
          f"{z[parts.left_extension_atoms].max():.2f}] Å")
    print(f"scatter z: [{z[parts.scattering_atoms].min():.2f}, "
          f"{z[parts.scattering_atoms].max():.2f}] Å")
    print(f"R-ext z : [{z[parts.right_extension_atoms].min():.2f}, "
          f"{z[parts.right_extension_atoms].max():.2f}] Å")

    tag = f"{data_dir.name}_{parts.method}"
    OUT.mkdir(parents=True, exist_ok=True)

    spy_matrix(
        np.asarray(data.H_device),
        parts,
        title=f"|H_device| spy  ({tag})",
        out_path=OUT / f"device_H_spy_{tag}.png",
    )
    spy_matrix(
        np.asarray(data.S_device),
        parts,
        title=f"|S_device| spy  ({tag})",
        out_path=OUT / f"device_S_spy_{tag}.png",
    )
    z_profile_figure(data, parts, out_path=OUT / f"device_z_regions_{tag}.png")

    np.savez(
        OUT / f"device_partitions_{tag}.npz",
        left_extension_atoms=parts.left_extension_atoms,
        scattering_atoms=parts.scattering_atoms,
        right_extension_atoms=parts.right_extension_atoms,
        left_extension_orb=parts.left_extension_orb,
        scattering_orb=parts.scattering_orb,
        right_extension_orb=parts.right_extension_orb,
        sigma_L_orb=parts.sigma_L_orb,
        sigma_R_orb=parts.sigma_R_orb,
        z_atom=z,
        method=parts.method,
        L_left_A=parts.L_left_A,
        L_right_A=parts.L_right_A,
    )
    print(f"\nWrote -> {OUT}/device_*_{tag}.*")


if __name__ == "__main__":
    main()
