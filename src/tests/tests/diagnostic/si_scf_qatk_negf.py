#!/usr/bin/env python3
"""Stage 2b: live SCF with our Poisson + QATK NEGF as the density backend.

Drives the same Poisson FEM / mixing / Anderson stack as
``si_scf.self_consistent_solve_silicon_nw``, but at every SCF iteration
shells out to ``atkpython qatk_density_at_phi.py`` to get the density
instead of calling our own ``negf_density_si_contour``.

If this SCF converges to QATK's reference phi/n at 2e19 cm^-3, our
Poisson + mixing infrastructure is correct and the bug is in our NEGF.

Expected runtime: roughly 50 s/iter * 20-40 iters = 15-35 min.

Usage::

    python device_sims/si_scf_qatk_negf.py \
        [--data-suffix 2e19] [--max-iter 40] [--mix 0.1]

Output: device_sims/plots/si_scf_qatk_negf/{phi.png, summary.json,
        per-iter snapshots, result.npz}.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parents[2]
_SRC = _HERE.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from negf_functions import V0, KT
from si_data import (
    load_pn_junction_data,
    doping_profile_from_tb_data,
    ndna_atom_from_pn_tags,
    QuantumATKTBData,
)
from atomistic_device import atomistic_device_from_tb_data
from atom_fem_translator import AtomFEMTranslator
from poisson_si import PoissonFE3D, alpha_from_density_scale
from device_setup import DeviceSimulationSpec
from silicon_pn_equilibrium import _compute_lead_bulk_bcs
from scf import SCFConfig, run_negf_poisson_scf

ATKPYTHON_DEFAULT = (
    "/usr/eesww/synopsys/quantumatk/V-2023.12/bin/atkpython")


def _run_qatk_at_phi(phi_atom_V: np.ndarray, atkpython: str,
                     concentration_cm3: float,
                     work_dir: Path, iter_idx: int) -> np.ndarray:
    """Spawn atkpython qatk_density_at_phi.py and return n_atom (e/atom)."""
    iter_dir = work_dir / f"iter_{iter_idx:04d}"
    iter_dir.mkdir(parents=True, exist_ok=True)
    phi_path = iter_dir / "phi_in.npy"
    np.save(phi_path, phi_atom_V)

    cmd = [
        atkpython,
        str(_SRC / "qatk_scripts" / "qatk_density_at_phi.py"),
        str(phi_path),
        "--output-dir", str(iter_dir),
        "--concentration", str(concentration_cm3),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    if res.returncode != 0:
        sys.stderr.write(res.stderr[-4000:])
        raise RuntimeError(
            f"atkpython qatk_density_at_phi.py failed (rc={res.returncode}) "
            f"in iter {iter_idx}")
    n_path = iter_dir / "n_qatk_at_phi_atom.npy"
    if not n_path.exists():
        raise RuntimeError(f"missing output {n_path}")
    return np.load(n_path).astype(float)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-suffix", default="2e19")
    parser.add_argument("--concentration", type=float, default=2.0e19)
    parser.add_argument("--mesh-resolution", type=int, nargs=3,
                        default=[4, 4, 80])
    parser.add_argument("--max-iter", type=int, default=40)
    parser.add_argument("--mix", type=float, default=0.1)
    parser.add_argument("--density-mix", type=float, default=0.5)
    parser.add_argument("--max-phi-step", type=float, default=0.5)
    parser.add_argument("--anderson-depth", type=int, default=7)
    parser.add_argument("--j-floor-scale", type=float, default=5.0)
    parser.add_argument("--tol", type=float, default=1.0e-3)
    parser.add_argument("--atkpython", type=str, default=ATKPYTHON_DEFAULT)
    parser.add_argument("--output-dir", type=Path,
                        default=_HERE / "plots" / "si_scf_qatk_negf")
    parser.add_argument("--work-dir", type=Path, default=None,
                        help="working dir for QATK subprocess artifacts; "
                        "default is a tempdir")
    args = parser.parse_args()

    args.output_dir.mkdir(exist_ok=True, parents=True)
    if args.work_dir is None:
        work_dir = Path(tempfile.mkdtemp(prefix="si_scf_qatk_negf_"))
    else:
        work_dir = args.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)

    data_dir = (
        _SRC / "DFT_data" / f"TB_pn_junction_{args.data_suffix}").resolve()
    if not data_dir.exists():
        raise FileNotFoundError(f"Missing data dir: {data_dir}")
    print(f"  data_dir = {data_dir}")
    print(f"  work_dir = {work_dir}")

    data = load_pn_junction_data(data_dir)
    device = atomistic_device_from_tb_data(data)
    profile = doping_profile_from_tb_data(
        data, concentration_cm3=args.concentration)
    contact_axis = data.contact_axis
    ef = float(data.fermi_level_eV)

    setup = DeviceSimulationSpec(
        device=device,
        mesh_resolution=tuple(args.mesh_resolution),
        Ef=ef,
        V_bias=0.0,
        contact_axis=contact_axis,
        eps_r=11.7,
        poisson_bc="lead_bulk",
        doping=profile,
    )
    fem_mesh = setup.build_mesh()
    eps_r_cells = setup.eps_r_for_cells(fem_mesh.Q.tabulate_dof_coordinates())

    orbs_per_atom = data.orbs_per_atom or 10
    tr = AtomFEMTranslator(
        device.coords_mesh, fem_mesh.domain, device.n_orbitals,
        orbs_per_atom=orbs_per_atom, length_unit_m=1.0e-10,
        density_scale_m3=1.0e24, verbose=True)

    NdNa_doping = setup.doping_setup(tr.coords, tr.atom_volume_m3)
    if NdNa_doping is None:
        tag_data = QuantumATKTBData(
            H_device=device.H, S_device=device.require_overlap(),
            coords_all=device.coords,
            elements=(device.elements
                      if device.elements is not None else np.array([])),
            p_type_atom_indices=np.asarray(
                device.metadata["p_type_atom_indices"], dtype=int),
            n_type_atom_indices=np.asarray(
                device.metadata["n_type_atom_indices"], dtype=int),
            metadata=dict(device.metadata),
        )
        NdNa_doping = ndna_atom_from_pn_tags(tag_data)

    bcs, bulk_results = _compute_lead_bulk_bcs(
        data, profile, contact_axis, ef, n_kz=64)
    print(f"  V_bi (lead-bulk BCs): {(bcs[1].phi_V - bcs[0].phi_V):+.4f} V")

    alpha = alpha_from_density_scale(1.0e-10, 1.0e24)
    poisson = PoissonFE3D(
        fem_mesh.domain, fem_mesh.V, fem_mesh.Q, tr,
        anderson_depth=args.anderson_depth, contact_axis=contact_axis)
    BC_L = float(bcs[0].phi_V) / V0
    BC_R = float(bcs[1].phi_V) / V0
    poisson.make_problem(alpha, eps_r_cells, BC_L, BC_R)
    poisson.set_phi_pn_step(
        BC_L, BC_R,
        junction_pos=float(data.metadata["junction_z_angstrom"]),
        width=8.0, axis=contact_axis)

    iter_state = {"i": 0}

    def get_phi_orb():
        return poisson.get_phi_orb()

    def _phi_orb_to_atom_V(phi_orb):
        return tr.orbitals_to_atoms(phi_orb) / max(orbs_per_atom, 1) * V0

    def compute_density(phi_orb):
        # phi_orb is in V0 units; convert to per-atom V for QATK.
        # tr.orbitals_to_atoms sums over orbitals so a uniform phi_orb
        # of 1.0 maps to orbs_per_atom; divide back to per-atom value.
        phi_atom_V = (
            tr.orbitals_to_atoms(np.asarray(phi_orb, dtype=float))
            / max(orbs_per_atom, 1) * V0)
        n_atom = _run_qatk_at_phi(
            phi_atom_V, atkpython=args.atkpython,
            concentration_cm3=args.concentration,
            work_dir=work_dir, iter_idx=iter_state["i"])
        # Boltzmann reference for the Newton diagonal: J = max(n, 0).
        # This is just a trust-floor analogue; the SCF mixes it with
        # j_floor_scale. We do NOT have a true analytical NEGF Jacobian
        # here so the SCF leans heavily on the trust radius and Anderson.
        J_atom = (V0 / KT) * np.maximum(n_atom, 0.0)
        return {
            "n_atom": n_atom,
            "p_atom": np.zeros_like(n_atom),
            "J_atom": J_atom,
        }

    def set_poisson_inputs(density):
        n_atom = density["n_atom"]
        p_atom = density["p_atom"]
        J_atom = density["J_atom"]
        # Subtract the neutral 4 e/atom so n_excess feeds the Poisson
        # source as physical excess charge density.
        n_atom_excess = n_atom - 4.0
        # Combine doping with the reference-shifted electron count.
        if args.j_floor_scale > 0.0:
            J_atom = np.maximum(J_atom, float(args.j_floor_scale))
        poisson.set_inputs_from_atoms(
            n_atom_excess, p_atom, J_atom, NdNa_doping)
        rho_cells = (poisson.NdNa_fn.x.array - poisson.n_fn.x.array
                     + poisson.p_fn.x.array)
        return float(np.max(np.abs(rho_cells)))

    def solve_poisson_step(mix, max_step):
        return poisson.anderson_step(mix, max_step=max_step)[0]

    def iter_callback(state):
        # Update outer iter index used by compute_density's subprocess dirs.
        iter_state["i"] = int(state.get("iter", 0)) + 1
        # Lightweight per-iter print of |dphi|, charge metric, mix.
        print(f"    iter {state.get('iter', 0):3d}: "
              f"|dphi|={state.get('residual', float('nan')):.3e}  "
              f"|rho|={state.get('charge', float('nan')):.3e}  "
              f"mix={state.get('mix', float('nan')):.3f}  "
              f"max_step={state.get('max_step', float('nan'))}  "
              f"rejected={state.get('rejected', False)}")

    cfg = SCFConfig(
        mix=args.mix, max_iter=args.max_iter, tol=args.tol, verbose=True,
        adaptive_mix=True, min_mix=0.02,
        mix_shrink=0.5, mix_growth=1.25,
        density_mix=args.density_mix, density_min_mix=0.05,
        density_mix_shrink=0.5,
        max_phi_step=args.max_phi_step, min_phi_step=5.0e-3,
        trust_shrink=0.5, trust_growth=1.25, reject_grow_factor=1.5,
        on_reject=lambda: poisson.reset_anderson(),
    )

    print("=" * 72)
    print("Stage 2b: our Poisson + QATK NEGF live SCF")
    print("=" * 72)
    print(f"  max_iter        : {args.max_iter}")
    print(f"  mix             : {args.mix}")
    print(f"  density_mix     : {args.density_mix}")
    print(f"  max_phi_step    : {args.max_phi_step}")
    print(f"  j_floor_scale   : {args.j_floor_scale}")
    print(f"  Ef = {ef:.4f} eV")
    print()
    t_start = time.time()
    history = run_negf_poisson_scf(
        cfg, get_phi_orb, compute_density,
        set_poisson_inputs, solve_poisson_step,
        iter_callback=iter_callback)
    elapsed = time.time() - t_start
    converged = (history["residual"]
                  and history["residual"][-1] < args.tol)
    print(f"\n  SCF finished in {elapsed:.1f} s "
          f"({len(history['residual'])} iters, converged={bool(converged)})")

    phi_atom_V = poisson.get_phi_atom() * V0
    last_iter_dir = work_dir / f"iter_{iter_state['i']:04d}"
    n_atom_path = last_iter_dir / "n_qatk_at_phi_atom.npy"
    n_atom_final = (np.load(n_atom_path).astype(float)
                     if n_atom_path.exists() else None)

    # Reference comparison.
    phi_qatk = np.load(data_dir / "phi_qatk_atom_V.npy").astype(float)
    mulliken_qatk = np.load(
        data_dir / "mulliken_qatk_per_atom.npy").astype(float)

    diff_phi = phi_atom_V - phi_qatk
    print(f"\n  ||phi_us - phi_qatk||_inf = "
          f"{float(np.max(np.abs(diff_phi)))*1e3:.2f} mV")
    if n_atom_final is not None:
        diff_n = n_atom_final - mulliken_qatk
        print(f"  ||n_us  - mulliken_qatk||_inf = "
              f"{float(np.max(np.abs(diff_n))):.4f} e/atom")

    z_atom = tr.coords[:, contact_axis]
    z_order = np.argsort(z_atom)
    fig, axes = plt.subplots(
        2, 1, figsize=(9.0, 7.5), sharex=True, constrained_layout=True)
    ax_phi, ax_n = axes
    ax_phi.plot(z_atom[z_order], phi_atom_V[z_order], "C0.-", ms=3,
                label="phi_us (Stage 2b)")
    ax_phi.plot(z_atom[z_order], phi_qatk[z_order], "C3.-", ms=3, alpha=0.85,
                label="phi_qatk (reference)")
    ax_phi.set_ylabel("phi (V)")
    ax_phi.set_title("Stage 2b: our Poisson + QATK NEGF (live SCF)")
    ax_phi.grid(alpha=0.25)
    ax_phi.legend(loc="best", fontsize=9)

    if n_atom_final is not None:
        ax_n.plot(z_atom[z_order], n_atom_final[z_order], "C0.-", ms=3,
                  label="n_us (final QATK density)")
    ax_n.plot(z_atom[z_order], mulliken_qatk[z_order], "C3.-", ms=3,
              alpha=0.85, label="mulliken_qatk (reference)")
    ax_n.axhline(4.0, color="k", lw=0.5, alpha=0.3,
                 label="neutral Si (4 e/atom)")
    ax_n.set_ylabel("e/atom")
    ax_n.set_xlabel(f"axis {contact_axis} (A)")
    ax_n.grid(alpha=0.25)
    ax_n.legend(loc="best", fontsize=9)

    out_png = args.output_dir / "si_scf_qatk_negf.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"  saved figure to {out_png}")

    summary = {
        "data_dir": str(data_dir),
        "concentration_cm3": float(args.concentration),
        "max_iter": int(args.max_iter),
        "iters_run": int(len(history["residual"])),
        "converged": bool(converged),
        "elapsed_s": float(elapsed),
        "final_dphi": (float(history["residual"][-1])
                        if history["residual"] else None),
        "n_inf_diff_phi_mV": float(np.max(np.abs(diff_phi))) * 1e3,
        "Ef_eV": ef,
        "Vbi_V": float(bcs[1].phi_V - bcs[0].phi_V),
        "atkpython": args.atkpython,
        "work_dir": str(work_dir),
    }
    if n_atom_final is not None:
        summary["n_inf_diff_n_e_per_atom"] = float(np.max(np.abs(diff_n)))
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez(args.output_dir / "result.npz",
             phi_us_atom_V=phi_atom_V,
             phi_qatk_atom_V=phi_qatk,
             mulliken_qatk_per_atom=mulliken_qatk,
             n_atom_final=(n_atom_final if n_atom_final is not None
                            else np.array([])),
             coords_atom_A=tr.coords,
             contact_axis=int(contact_axis),
             history=np.asarray(history["residual"], dtype=float))


if __name__ == "__main__":
    sys.exit(main() or 0)
