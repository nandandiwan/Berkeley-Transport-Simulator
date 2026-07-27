"""
Discretization sweep for the 3D FEM Poisson solver, targeted at the
boundary spike at atom 0 / atom 103.

The "boundary goodness" metric is the |phi_Berkeley - phi_QATK| residual
at the extremal atoms in Case C of probe_inverse_n_to_phi.py
(source = bare NdNa, which is what the SCF converges to under the
doped-reference convention in bulk-LCN regions).

Discretization knobs:
  pad_z         -- buffer (Angstrom) added on each side of the device
                   along the transport axis.  The Dirichlet contacts are
                   placed on these extended faces, not on the atomic
                   surface.
  nz            -- number of z-cells in the FEM box.
  nxy           -- number of x/y-cells in the FEM box (transverse).
  sigma_factor  -- scale factor on the Gaussian smearing radius.

Each combination runs a single Picard solve (no SCF, no NEGF) and
reports residuals against QATK phi.  Results are tabulated and
emitted as a heat-map PNG.
"""

from __future__ import annotations

import sys
import time
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from atom_fem_translator import AtomFEMTranslator
from atomistic_device import atomistic_device_from_tb_data
from doping import doping_profile_to_atoms
from fem_mesh import build_device_box_spaces
from negf_functions import V0
from poisson_si import PoissonFE3D, alpha_from_density_scale
from si_data import (
    doping_profile_from_tb_data,
    load_pn_junction_data,
)

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
OUT_DIR = ROOT / "tests" / "diagnostics"


def run_one(data, *, pad_z, nz, nxy, sigma_factor, verbose=False):
    """Run Case C (rho = bare NdNa) at a given discretization."""
    Vbi = float(data.metadata["Vbi_qatk_V"])
    contact_axis = int(data.contact_axis)
    opa = int(data.orbs_per_atom or 10)

    n_qatk_atom = np.load(DATA_DIR / "mulliken_qatk_per_atom.npy")
    phi_qatk_atom_V = np.load(DATA_DIR / "phi_qatk_atom_V.npy")

    device = atomistic_device_from_tb_data(data)
    profile = doping_profile_from_tb_data(data, concentration_cm3=2.0e19)
    atom_volume_m3 = float(data.metadata["atom_volume_angstrom3"]) * 1.0e-30

    # --- build a possibly-padded FEM box ----------------------------
    # The atomistic device extends from z=0 to z=extent_z in mesh coords.
    # If pad_z > 0 we extend the FEM box to z in [-pad_z, extent_z+pad_z]
    # (offset so it starts at 0), shift the atom coords by +pad_z along
    # the contact axis, and place the Dirichlet contacts on the new
    # extended faces.  Transverse extent is unchanged.
    fem_extent = device.extent.copy().astype(float)
    fem_extent[contact_axis] += 2.0 * pad_z
    coords_mesh = device.coords_mesh.copy()
    coords_mesh[:, contact_axis] += pad_z

    resolution = list((nxy, nxy, nz))
    if contact_axis != 2:
        # we built (nxy, nxy, nz); rotate so that contact_axis index is nz
        resolution = [nxy] * 3
        resolution[contact_axis] = nz
    fem_mesh = build_device_box_spaces(fem_extent, tuple(resolution))
    domain = fem_mesh.domain
    Vspace = fem_mesh.V
    Qspace = fem_mesh.Q

    translator = AtomFEMTranslator(
        coords_mesh, domain, device.n_orbitals, orbs_per_atom=opa,
        physical_atom_volume_m3=atom_volume_m3, verbose=False)
    # Override sigma manually (it's set in __init__ to median NN distance)
    if sigma_factor != 1.0:
        translator.sigma = float(translator.sigma * sigma_factor)
    NdNa_atom = doping_profile_to_atoms(
        profile, translator.coords + device.origin, atom_volume_m3)

    # The PoissonFE3D constructor auto-detects x_lo/x_hi from the FEM
    # box, so the Dirichlet faces sit on the *padded* faces.
    poisson = PoissonFE3D(
        domain, Vspace, Qspace, translator,
        eps_face=1e-6, anderson_depth=0, contact_axis=contact_axis)
    alpha = alpha_from_density_scale(
        length_unit_m=1.0e-10, density_scale_m3=1.0e24)
    eps_r = 11.7
    BC_L = 0.0
    BC_R = Vbi / V0
    poisson.make_problem(alpha, eps_r, BC_L, BC_R, prefix="probe_disc_")

    # Case C: source = bare NdNa, n - 4 = 0 everywhere
    n_input = np.zeros_like(NdNa_atom)
    p_input = np.zeros_like(NdNa_atom)
    J_input = np.zeros_like(NdNa_atom)
    poisson.set_inputs_from_atoms(n_input, p_input, J_input, NdNa_atom)
    poisson.phi.x.array[:] = 0.0
    poisson.enforce_dirichlet_values()
    poisson.reset_anderson()
    t0 = time.time()
    poisson.anderson_step(1.0, max_step=None)
    elapsed = time.time() - t0
    phi_C = poisson.get_phi_atom() * V0

    z_atom = (translator.coords[:, contact_axis] + device.origin[contact_axis]
              - pad_z)  # back to original coords for QATK comparison
    delta = phi_C - phi_qatk_atom_V

    # boundary atoms: 0 and N-1 in the original ordering (sorted by z)
    order = np.argsort(z_atom)
    a_left = int(order[0])
    a_right = int(order[-1])
    n_atoms = len(z_atom)
    inner_mask = np.zeros(n_atoms, dtype=bool)
    inner_mask[order[2:-2]] = True

    summary = dict(
        pad_z=pad_z, nz=nz, nxy=nxy, sigma_factor=sigma_factor,
        sigma_used=float(translator.sigma),
        n_cells=translator.n_cells, elapsed_s=elapsed,
        delta_a0=float(delta[a_left]) * 1000.0,        # mV
        delta_aN=float(delta[a_right]) * 1000.0,       # mV
        delta_max=float(np.max(np.abs(delta))) * 1000.0,
        delta_max_inner=float(np.max(np.abs(delta[inner_mask]))) * 1000.0,
        phi_min=float(phi_C.min()),
        phi_max=float(phi_C.max()),
    )
    if verbose:
        print(f"  pad_z={pad_z:>5.1f} nz={nz:>5d} nxy={nxy:>3d} "
              f"sigma_x={sigma_factor:>4.2f}: "
              f"a0={summary['delta_a0']:+7.2f} mV  "
              f"aN={summary['delta_aN']:+7.2f} mV  "
              f"|d|_inner={summary['delta_max_inner']:>6.2f} mV  "
              f"({translator.n_cells:>7d} cells, {elapsed:5.2f}s)")
    return summary, phi_C, z_atom, phi_qatk_atom_V, NdNa_atom


def main():
    print("=" * 80)
    print("Poisson 3D FEM discretization sweep: targeting boundary atoms")
    print("=" * 80)
    data = load_pn_junction_data(str(DATA_DIR))

    # ----- baseline reproduces scf_qatk_sigma_centered.py defaults ----
    print("\nBaseline (current SCF default): pad=0, nz=280, nxy=4, sigma_x=1.0")
    base, *_ = run_one(data, pad_z=0.0, nz=280, nxy=4,
                       sigma_factor=1.0, verbose=True)
    print(f"  -> a0 = {base['delta_a0']:+.2f} mV, "
          f"a_last = {base['delta_aN']:+.2f} mV, "
          f"|d|_inner = {base['delta_max_inner']:.2f} mV")

    # ---- Sweep 1: pad_z (z-padding) at fixed nz_density ~0.5 A/cell ----
    print("\nSweep 1: vary pad_z, holding dz (cell size in z) constant ~0.5 A")
    pad_list = [0.0, 1.0, 2.0, 4.0, 7.0, 10.0]
    base_extent = float(data.coords_all[:, int(data.contact_axis)].max()
                        - data.coords_all[:, int(data.contact_axis)].min())
    print(f"  device base extent_z = {base_extent:.3f} A")
    sweep1 = []
    for pad in pad_list:
        ext = base_extent + 2 * pad
        nz = max(280, int(round(ext / 0.5)))   # ~0.5 A/cell, never below 280
        s, *_ = run_one(data, pad_z=pad, nz=nz, nxy=4,
                        sigma_factor=1.0, verbose=True)
        sweep1.append(s)

    # ---- Sweep 2: nz at fixed pad_z=7 A (a comfortable buffer) -----
    print("\nSweep 2: vary nz at pad_z=7 A, nxy=4, sigma_x=1.0")
    pad_fixed = 7.0
    sweep2 = []
    for nz in (140, 280, 560, 1120, 2240):
        s, *_ = run_one(data, pad_z=pad_fixed, nz=nz, nxy=4,
                        sigma_factor=1.0, verbose=True)
        sweep2.append(s)

    # ---- Sweep 3: nxy at fixed pad_z=7 A, nz=560 ------------------
    print("\nSweep 3: vary nxy at pad_z=7 A, nz=560, sigma_x=1.0")
    sweep3 = []
    for nxy in (4, 6, 8, 10):
        s, *_ = run_one(data, pad_z=pad_fixed, nz=560, nxy=nxy,
                        sigma_factor=1.0, verbose=True)
        sweep3.append(s)

    # ---- Sweep 4: sigma at fixed pad_z=7 A, nz=560, nxy=4 ---------
    print("\nSweep 4: vary sigma_factor at pad_z=7 A, nz=560, nxy=4")
    sweep4 = []
    for sf in (0.5, 0.75, 1.0, 1.5, 2.0):
        s, *_ = run_one(data, pad_z=pad_fixed, nz=560, nxy=4,
                        sigma_factor=sf, verbose=True)
        sweep4.append(s)

    # ---- Best from each sweep ---------------------------------------
    best = []
    for tag, sweep in (("pad", sweep1), ("nz", sweep2),
                        ("nxy", sweep3), ("sigma", sweep4)):
        best_i = int(np.argmin([s['delta_max_inner'] for s in sweep]))
        b = sweep[best_i]
        best.append((tag, b))
        print(f"\nBest in '{tag}' sweep: pad={b['pad_z']} nz={b['nz']} "
              f"nxy={b['nxy']} sx={b['sigma_factor']}: "
              f"a0={b['delta_a0']:+.2f}, aN={b['delta_aN']:+.2f}, "
              f"|d|_inner={b['delta_max_inner']:.2f} mV")

    # ---- 4-panel plot: each sweep -----------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    def _plot(ax, sweep, x_key, x_label, title):
        x = np.array([s[x_key] for s in sweep])
        a0 = np.array([s['delta_a0'] for s in sweep])
        aN = np.array([s['delta_aN'] for s in sweep])
        di = np.array([s['delta_max_inner'] for s in sweep])
        ax.plot(x, np.abs(a0), 'C0o-', label=r'$|\Delta\phi|$ atom 0')
        ax.plot(x, np.abs(aN), 'C3s-', label=r'$|\Delta\phi|$ atom -1')
        ax.plot(x, di, 'C2^-', label=r'$|\Delta\phi|$ inner')
        ax.set_xlabel(x_label)
        ax.set_ylabel(r'$|\phi_{\rm Berk} - \phi_{\rm QATK}|$ (mV)')
        ax.set_yscale('log')
        ax.set_title(title)
        ax.grid(alpha=0.3, which='both')
        ax.legend(loc='best', fontsize=9)

    _plot(axes[0, 0], sweep1, 'pad_z',
          'pad_z (A) [dz~0.5 A const, nxy=4, sx=1]',
          'Sweep 1: pad_z (z buffer) -- dominant fix')
    _plot(axes[0, 1], sweep2, 'nz', 'nz (z-cells) [pad=7, nxy=4, sx=1]',
          'Sweep 2: nz')
    _plot(axes[1, 0], sweep3, 'nxy',
          'nxy (transverse cells) [pad=7, nz=560, sx=1]',
          'Sweep 3: nxy')
    _plot(axes[1, 1], sweep4, 'sigma_factor',
          'sigma_factor [pad=7, nz=560, nxy=4]',
          'Sweep 4: smearing radius')
    fig.suptitle("Boundary-residual sweep: how each knob affects |dphi|")
    fig.tight_layout()
    out_path = OUT_DIR / "probe_poisson_discretization_sweeps.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"\nSweep plot -> {out_path}")

    # ---- Spatial residual for the best config ------------------------
    # rerun the best 'pad' config and the best overall to plot phi
    best_overall_idx = np.argmin([s['delta_max_inner']
                                   for s in (sweep1 + sweep2 + sweep3 + sweep4)])
    all_sweeps = sweep1 + sweep2 + sweep3 + sweep4
    best_overall = all_sweeps[best_overall_idx]
    print(f"\nBest overall config: {best_overall}")
    print("\nRerunning best for spatial residual plot ...")
    s_best, phi_best, z_atom, phi_qatk, NdNa_atom = run_one(
        data, pad_z=best_overall['pad_z'], nz=best_overall['nz'],
        nxy=best_overall['nxy'], sigma_factor=best_overall['sigma_factor'],
        verbose=True)
    s_base2, phi_base, _, _, _ = run_one(
        data, pad_z=0.0, nz=280, nxy=4, sigma_factor=1.0,
        verbose=True)

    order = np.argsort(z_atom)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.4, 1]))
    ax = axes[0]
    ax.plot(z_atom[order], phi_qatk[order], 'k-', lw=2.0,
            alpha=0.85, label='QATK phi (reference)')
    ax.plot(z_atom[order], phi_base[order], 'C3.-', ms=3,
            label=f'baseline (pad=0, nz=280, nxy=4)  |d|inner='
                  f'{s_base2["delta_max_inner"]:.2f} mV')
    ax.plot(z_atom[order], phi_best[order], 'C0.-', ms=3,
            label=f'best (pad={best_overall["pad_z"]:.0f}, '
                  f'nz={best_overall["nz"]}, nxy={best_overall["nxy"]}, '
                  f'sx={best_overall["sigma_factor"]:.2f})  '
                  f'|d|inner={s_best["delta_max_inner"]:.2f} mV')
    ax.set_ylabel(r'$\phi$ (V) at fixed source rho=NdNa')
    ax.set_title("Best discretization: phi(z) at rho = bare NdNa")
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=9)
    ax = axes[1]
    ax.plot(z_atom[order], (phi_base - phi_qatk)[order] * 1000,
            'C3.-', ms=3, label=f'baseline residual (mV)')
    ax.plot(z_atom[order], (phi_best - phi_qatk)[order] * 1000,
            'C0.-', ms=3, label=f'best residual (mV)')
    ax.axhline(0.0, color='k', ls=':', alpha=0.4)
    ax.set_xlabel('z (A)')
    ax.set_ylabel(r'$\phi - \phi_{\rm QATK}$ (mV)')
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=9)
    fig.tight_layout()
    out_path2 = OUT_DIR / "probe_poisson_discretization_best.png"
    fig.savefig(out_path2, dpi=120)
    plt.close(fig)
    print(f"Spatial plot -> {out_path2}")

    # ---- summary npz ---------------------------------------------------
    np.savez(
        OUT_DIR / "probe_poisson_discretization.npz",
        sweep1=np.array(sweep1, dtype=object),
        sweep2=np.array(sweep2, dtype=object),
        sweep3=np.array(sweep3, dtype=object),
        sweep4=np.array(sweep4, dtype=object),
        best=best_overall,
    )


if __name__ == "__main__":
    main()
