#!/usr/bin/env python3
"""Frozen QATK-reference phi(z) and n(z) validation (no SCF).

One parallel Ozaki NEGF pass at QATK's converged ``phi_qatk(z)`` with the
same ingredients as the working bias/equilibrium driver (``vbi-source=qatk``,
``sigma-method=qatk_file``):

  * ``H_eff = H_bare`` at ``phi = phi_qatk`` (delta gauge: Hartree already
    in ``H_bare_kstack``; do **not** subtract ``phi_qatk`` again)
  * cached QATK Recursion ``Sigma`` (``qatk_sigma_*.npy``, absolute gauge)

Run::

    PYTHONPATH=. python tests/diagnostics/probe_frozen_qatk_reference_phin.py \\
        --skip-poisson --n-workers 16
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401

ROOT = tests._paths.ROOT

from bias_parallel_workers import kweighted_equilibrium_observables_pool
from energy_integration import OzakiContour
from negf_functions import KT
from qatk_density import load_qatk_mulliken_from_dm
from si_data import load_pn_junction_data

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
SHIFT_DIR = Path("/tmp/qatk_sigma_centered_shift/run")
PLOT_DIR = ROOT / "simulations" / "plots" / "pn_equilibrium"
ARCHIVE_DIR = PLOT_DIR / "archive"


def _region_masks(z_atom: np.ndarray, *, z_junction: float) -> dict[str, np.ndarray]:
    z = np.asarray(z_atom, dtype=float)
    jhw = 8.0
    return {
        "L ext (0-7)": z <= z[7] + 0.01,
        "L bulk": (z > z[7] + 0.01) & (z < z_junction - jhw),
        "junction": np.abs(z - z_junction) <= jhw,
        "R bulk": (z > z_junction + jhw) & (z < z[-8] - 0.01),
        "R ext (96-103)": z >= z[-8] - 0.01,
    }


def _print_n_errors(label: str, err_me: np.ndarray, masks: dict[str, np.ndarray]):
    print(f"  {label}")
    print(f"    max|dn| all   = {np.max(np.abs(err_me)):.3f} me/atom")
    for name, m in masks.items():
        if not np.any(m):
            continue
        e = err_me[m]
        print(f"    max|dn| {name:16s} = {np.max(np.abs(e)):.3f} me/atom  "
              f"(mean {np.mean(e):+.3f})")


def _phi_shift_orb(
    phi_q: np.ndarray,
    opa: int,
    *,
    gauge: str,
    Vbi: float,
) -> np.ndarray:
    """Orbital vector subtracted from ``H_bare`` diagonal (``H -= shift``)."""
    phi_orb = np.repeat(phi_q, opa).astype(np.complex128)
    g = str(gauge).lower()
    if g == "absolute":
        return phi_orb
    if g == "centered":
        return phi_orb - 0.5 * float(Vbi)
    if g == "delta":
        return np.zeros_like(phi_orb)
    raise ValueError(f"unknown phi gauge {gauge!r}")


def _load_qatk_sigma(
    *,
    data_dir: Path,
    fallback_dir: Path,
    cE: np.ndarray,
    Vbi_qatk: float,
) -> tuple[np.ndarray, np.ndarray, Path, str]:
    """Load QATK Ozaki Sigma (bias-driver order: data dir, then /tmp fallback)."""
    cE = np.asarray(cE, dtype=np.complex128)
    for base in (Path(data_dir), Path(fallback_dir)):
        qsigL_path = base / "qatk_sigma_L.npy"
        qsigR_path = base / "qatk_sigma_R.npy"
        qcE_path = base / "qatk_sigma_contour_E.npy"
        if not (qsigL_path.is_file() and qsigR_path.is_file()
                and qcE_path.is_file()):
            continue
        qsigL = np.load(qsigL_path)
        qsigR = np.load(qsigR_path)
        qcE = np.load(qcE_path)
        if np.allclose(qcE, cE, atol=1.0e-8):
            return qsigL, qsigR, base, "absolute"
        if np.allclose(qcE + 0.5 * float(Vbi_qatk), cE, atol=1.0e-8):
            return qsigL, qsigR, base, "centered"
    raise SystemExit(
        f"No compatible QATK Sigma cache in {data_dir} or {fallback_dir}")


def archive_old_plots(plot_dir: Path, archive_dir: Path) -> int:
    archive_dir.mkdir(parents=True, exist_ok=True)
    moved = 0
    for pat in ("scf_band_*.png", "scf_phin_*.png", "scf_data_*.npz"):
        for p in sorted(plot_dir.glob(pat)):
            dest = archive_dir / p.name
            if dest.exists():
                dest.unlink()
            p.rename(dest)
            moved += 1
    return moved


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-poisson", action="store_true",
        help="NEGF-only (~2 min @ 16 workers); skip FEM Poisson.")
    parser.add_argument("--n-workers", type=int, default=16)
    parser.add_argument(
        "--phi-gauge", default="delta",
        choices=("absolute", "centered", "delta"),
        help=("H_bare shift: delta=H_bare at phi_qatk (default, bias-driver "
              "converged H); absolute=H_bare-phi_qatk (wrong double-count); "
              "centered pairs centered Sigma cache"))
    parser.add_argument(
        "--qatk-ref", default="api",
        choices=("api", "dm", "both"),
        help="QATK n(z) reference: Mulliken API, DM stack, or both")
    parser.add_argument(
        "--sigma-dir", type=Path, default=None,
        help="Force QATK Sigma directory (default: auto data/ then /tmp/).")
    args = parser.parse_args()

    print("=" * 72)
    print("Frozen QATK: NEGF @ converged phi(z), QATK Sigma  (no SCF)")
    print("=" * 72)

    data = load_pn_junction_data(str(DATA_DIR))
    opa = int(data.orbs_per_atom or 10)
    phi_q = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    n_qatk_api = np.load(DATA_DIR / "mulliken_qatk_per_atom.npy")
    Vbi = float(phi_q[-8:].mean() - phi_q[:8].mean())
    z_atom = np.load(DATA_DIR / "central_coords_angstrom.npy")[:, 2]
    order = np.argsort(z_atom)
    slab_p = data.metadata["doping_slabs_angstrom"]["p_type"]
    slab_n = data.metadata["doping_slabs_angstrom"]["n_type"]
    z_junction = 0.5 * (float(slab_p[1]) + float(slab_n[0]))
    masks = _region_masks(z_atom, z_junction=z_junction)

    H_k = np.load(DATA_DIR / "H_bare_kstack.npy")
    S_k = np.load(DATA_DIR / "S_device_kstack.npy")
    kw = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    kw = kw / kw.sum()

    oc = OzakiContour(mu=float(data.fermi_level_eV), kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()

    if args.sigma_dir is not None:
        sigma_dir = Path(args.sigma_dir)
        qsigL = np.load(sigma_dir / "qatk_sigma_L.npy")
        qsigR = np.load(sigma_dir / "qatk_sigma_R.npy")
        qcE = np.load(sigma_dir / "qatk_sigma_contour_E.npy")
        if np.allclose(qcE, cE, atol=1.0e-8):
            sigma_gauge = "absolute"
        elif np.allclose(qcE + 0.5 * Vbi, cE, atol=1.0e-8):
            sigma_gauge = "centered"
        else:
            raise SystemExit(f"Sigma contour at {sigma_dir} incompatible with Ozaki")
    else:
        qsigL, qsigR, sigma_dir, sigma_gauge = _load_qatk_sigma(
            data_dir=DATA_DIR, fallback_dir=SHIFT_DIR, cE=cE, Vbi_qatk=Vbi)

    phi_gauge = str(args.phi_gauge).lower()
    if phi_gauge == "centered" and sigma_gauge != "centered":
        print("  NOTE: using centered phi; consider --sigma-dir "
              f"{SHIFT_DIR} if pairing mismatch.")
    if phi_gauge == "delta" and sigma_gauge != "absolute":
        print("  NOTE: delta phi pairs best with absolute Sigma in data/.")

    phi_shift = _phi_shift_orb(phi_q, opa, gauge=phi_gauge, Vbi=Vbi)

    h_desc = {
        "absolute": "H_bare - phi_qatk(z)  [double-counts Hartree]",
        "centered": "H_bare - (phi_qatk - Vbi/2)",
        "delta": "H_bare  (converged H at phi_qatk, delta gauge)",
    }[phi_gauge]

    print(f"  Vbi (QATK ext)    : {Vbi:+.4f} V")
    print(f"  H shift           : {h_desc}")
    print(f"  Sigma             : QATK Recursion from {sigma_dir} ({sigma_gauge})")
    print(f"  n reference       : {args.qatk_ref}")
    print(f"  workers           : {int(args.n_workers)}")

    t0 = time.perf_counter()
    n_orb, _P_kw = kweighted_equilibrium_observables_pool(
        H_k, S_k, kw, phi_shift, qsigL, qsigR, cE, cw,
        baseline_per_orbital=oc.baseline_per_orbital,
        n_workers=int(args.n_workers))
    n_atom_negf = 2.0 * n_orb.reshape(-1, opa).sum(axis=1)
    print(f"  NEGF pass         : {time.perf_counter() - t0:.1f} s")

    refs: dict[str, np.ndarray] = {}
    if args.qatk_ref in ("api", "both"):
        refs["QATK API Mulliken"] = n_qatk_api
    if args.qatk_ref in ("dm", "both"):
        n_qatk_dm, _ = load_qatk_mulliken_from_dm(DATA_DIR, orbs_per_atom=opa)
        refs["QATK DM Mulliken"] = n_qatk_dm

    err_negf = None
    for ref_name, n_ref in refs.items():
        err = (n_atom_negf - n_ref) * 1000.0
        _print_n_errors(f"vs {ref_name}", err, masks)
        if err_negf is None:
            err_negf = err
    if err_negf is None:
        err_negf = (n_atom_negf - n_qatk_api) * 1000.0
    n_qatk_plot = refs.get("QATK API Mulliken", next(iter(refs.values())))

    phi_slater = phi_q.copy()
    err_phi = np.zeros_like(phi_q)
    if not args.skip_poisson:
        from atom_fem_translator import AtomFEMTranslator
        from atomistic_device import atomistic_device_from_tb_data
        from doping import doping_profile_to_atoms
        from fem_mesh import build_device_box_spaces
        from negf_functions import V0
        from poisson_si import PoissonFE3D, alpha_from_density_scale
        from poisson_source import build_qatk_bond_charge_cells, ndna_cells_from_profile
        from si_data import doping_profile_from_tb_data

        device = atomistic_device_from_tb_data(data)
        atom_vol = float(data.metadata["atom_volume_angstrom3"]) * 1.0e-30
        ca = {"x": 0, "y": 1, "z": 2}.get(
            str(data.metadata.get("contact_axis", "z")), 2)
        fem = build_device_box_spaces(device.extent, (4, 4, 280))
        tr = AtomFEMTranslator(
            device.coords_mesh, fem.domain, device.n_orbitals,
            orbs_per_atom=opa, physical_atom_volume_m3=atom_vol, verbose=False)
        profile = doping_profile_from_tb_data(data, concentration_cm3=2.0e19)
        NdNa_cells = ndna_cells_from_profile(profile, tr, np.asarray(device.origin))
        NdNa_atom = doping_profile_to_atoms(
            profile, tr.coords + device.origin, atom_vol)
        n_neutral = 4.0 + NdNa_atom
        poisson = PoissonFE3D(
            fem.domain, fem.V, fem.Q, tr,
            eps_face=1e-6, anderson_depth=0, contact_axis=ca)
        poisson.make_problem(
            alpha_from_density_scale(), 11.7, 0.0, Vbi / V0, prefix="frozen_qatk_")
        bond = build_qatk_bond_charge_cells(
            tr, DATA_DIR, n_qatk_plot, n_neutral, smear="slater")
        n_cells = tr.atom_to_fem_density_slater(
            n_qatk_plot - n_neutral, signed=True, zeta_per_A=0.8, n_quantum=3)
        n_cells = n_cells + bond
        z = np.zeros(tr.n_cells)
        poisson.set_density_inputs(
            n_cells=n_cells, p_cells=z, J_cells=z, rho_fixed_cells=NdNa_cells)
        poisson.phi.x.array[:] = 0.0
        poisson.enforce_dirichlet_values()
        poisson.reset_anderson()
        tp = time.perf_counter()
        poisson.anderson_step(1.0, max_step=None)
        phi_slater = poisson.get_phi_atom() * V0
        print(f"  Poisson solve     : {time.perf_counter() - tp:.1f} s")
        err_phi = (phi_slater - phi_q) * 1000.0

    n_moved = archive_old_plots(PLOT_DIR, ARCHIVE_DIR)
    if n_moved:
        print(f"  Archived {n_moved} old plot(s) -> {ARCHIVE_DIR}")

    z = z_atom[order]
    n_q_ord = n_qatk_plot[order]
    n_b_ord = n_atom_negf[order]

    fig = plt.figure(figsize=(11, 9))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1.0, 1.0], hspace=0.32,
                          wspace=0.28)
    ax_phi = fig.add_subplot(gs[0, :])
    ax_n = fig.add_subplot(gs[1, :])
    ax_le = fig.add_subplot(gs[2, 0])
    ax_re = fig.add_subplot(gs[2, 1])

    tag = f"{phi_gauge}_{sigma_gauge}"
    title = (f"Frozen QATK $\\phi(z)$ + QATK $\\Sigma$  |  {h_desc}  "
             f"max|dn|={np.max(np.abs(err_negf)):.2f} me")
    ax_phi.plot(z, phi_q[order], "k-", lw=1.6, label="QATK $\\phi(z)$")
    ax_phi.set_ylabel(r"$\phi$ (V)")
    ax_phi.set_title(title)
    ax_phi.legend(fontsize=8)
    ax_phi.grid(alpha=0.3)

    ax_n.plot(z, n_q_ord, "k-", lw=1.6, label="QATK $n(z)$")
    ax_n.plot(z, n_b_ord, "C0.-", ms=3, label="Berkeley NEGF")
    ax_n.fill_between(z, n_q_ord - 0.001, n_q_ord + 0.001,
                      color="gray", alpha=0.12, label=r"$\pm 1$ me band")
    for name, m in masks.items():
        if "ext" in name:
            zm = z[m[order]]
            if zm.size:
                ax_n.axvspan(float(zm.min()), float(zm.max()),
                             color="C3", alpha=0.07)
    ax_n.set_ylabel(r"$n$ (e/atom)")
    ax_n.legend(fontsize=7, loc="best")
    ax_n.grid(alpha=0.3)

    ax_le.plot(z[:12], (n_b_ord - n_q_ord)[:12] * 1e3, "C0.-", ms=4)
    ax_le.axhline(0.0, color="k", lw=0.8, alpha=0.5)
    ax_le.set_xlabel("z (Å)")
    ax_le.set_ylabel(r"$\Delta n$ (me/atom)")
    ax_le.set_title(f"L contact  max={np.max(np.abs(err_negf[:8])):.2f} me")
    ax_le.grid(alpha=0.3)

    ax_re.plot(z[-12:], (n_b_ord - n_q_ord)[-12:] * 1e3, "C0.-", ms=4)
    ax_re.axhline(0.0, color="k", lw=0.8, alpha=0.5)
    ax_re.set_xlabel("z (Å)")
    ax_re.set_ylabel(r"$\Delta n$ (me/atom)")
    ax_re.set_title(f"R contact  max={np.max(np.abs(err_negf[-8:])):.2f} me")
    ax_re.grid(alpha=0.3)

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    out_png = PLOT_DIR / f"frozen_qatk_phin_{tag}.png"
    fig.savefig(out_png, dpi=140)
    fig.savefig(PLOT_DIR / "scf_final.png", dpi=140)
    plt.close(fig)
    meta = dict(
        phi_atom_V=phi_slater, n_atom=n_atom_negf,
        phi_qatk=phi_q, n_qatk=n_qatk_plot, z_atom=z_atom,
        err_phi_mV=err_phi, err_n_me=err_negf, frozen_reference=True,
        phi_gauge=phi_gauge, sigma_gauge=sigma_gauge, Vbi_V=Vbi,
        h_shift=h_desc,
    )
    np.savez(PLOT_DIR / f"frozen_qatk_phin_{tag}.npz", **meta)
    np.savez(PLOT_DIR / "scf_final.npz", **meta)
    print(f"  Plot -> {out_png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
