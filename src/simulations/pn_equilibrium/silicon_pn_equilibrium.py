#!/usr/bin/env python3
"""Equilibrium SCF for the QuantumATK Si PN-junction reference dataset.

Pipeline per iteration:

    phi (FEM, absolute gauge) -> eval@atoms -> delta orbital shift on H_bare
    (H -= phi - phi_qatk when absolute QATK Sigma is loaded; legacy centered
    cache uses H -= phi - V_bi/2) -> Berkeley Ozaki contour (M=64, mu=Ef)
    -> cached QATK Sigma (absolute gauge in data/TB_pn_junction_2e19/)
    -> Mulliken n_orb -> per-atom -> charge balance with NdNa
    -> 3D FEM Poisson solve -> Picard mix on phi
    -> repeat until |dphi| < tol AND |rho|_bulk < charge_tol.

Inputs
------
DFT_data/TB_pn_junction_2e19/
    H_device_kstack.npy, S_device_kstack.npy, kweights_xy.npy
    phi_qatk_atom_V.npy, mulliken_qatk_per_atom.npy   (overlay reference)
    metadata.json (atom_volume_angstrom3, n_lead_orbitals, ...)

data/TB_pn_junction_2e19/
    qatk_sigma_L.npy, qatk_sigma_R.npy, qatk_sigma_contour_E.npy  (absolute)

/tmp/qatk_sigma_centered_shift/run/  (legacy centered-shift fallback)

Outputs
-------
plots/iters/iter_NNNN.png   per-iteration overlay (phi(z), n(z) vs QATK)
plots/iters/latest_state.npz the most recent iterate
plots/scf_final.png         final phi(z), n(z) vs QATK
plots/scf_final.npz         numerical results

Run:
    PYTHONPATH=device_sims:. python device_sims/silicon_pn_equilibrium.py

    # Right face open (homogeneous Neumann) — right bulk phi floats:
    PYTHONPATH=device_sims:. python device_sims/silicon_pn_equilibrium.py \\
        --poisson-right-bc neumann --no-plot-iters
"""
from __future__ import annotations

import argparse
import datetime as _dt
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as _sla

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[1]
_SIM_ROOT = _HERE.parents[0]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(_SRC / "negf") not in sys.path:
    sys.path.insert(0, str(_SRC / "negf"))
if str(_SRC / "poisson") not in sys.path:
    sys.path.insert(0, str(_SRC / "poisson"))

from atom_fem_translator import AtomFEMTranslator
from atomistic_device import atomistic_device_from_tb_data
from bias_parallel_workers import (
    _init_negf_ozaki_k_worker,
    negf_ozaki_k_dm_worker,
    negf_ozaki_k_worker,
)
from doping import doping_profile_to_atoms, doping_profile_to_cells
from energy_integration import OzakiContour
from fem_mesh import build_device_box_spaces
from lead_bulk_scf import solve_lead_bulk_scf
from negf_functions import KT, V0
from negf_si import (
    kweighted_equilibrium_observables,
    upper_arc_equilibrium_population_recursive,
)
from parallel_pool import clamp_workers, default_n_workers
from pn_sigma_cache import build_recursion_sigma_cache, build_sigma_cache
from poisson_si import PoissonFE3D, alpha_from_density_scale
from scf import SCFConfig, bulk_rho_mask_atoms, run_negf_poisson_scf
from scf_electron_source import electron_cells_for_poisson_mode
from si_data import (
    doping_profile_from_tb_data,
    lead_principal_layer_blocks_kresolved,
    load_bare_hs_kstack,
    load_equilibrium_h_kstack,
    load_pn_junction_data,
    load_qatk_electrode_extension_phi,
    try_load_qatk_electrode_extension_phi,
)


# ----------------------------------------------------------------------
# Tunable knobs
# ----------------------------------------------------------------------
DATA_DIR = _SRC / "data" / "TB_pn_junction_2e19"
GEOMETRY_FALLBACK_DIR = _SRC / "data" / "TB_pn_junction_2e19"
OZAKI_DATA_DIR = _SRC / "data" / "TB_pn_junction_2e19_ozakiM64"
SHIFT_DIR = Path("/tmp/qatk_sigma_centered_shift/run")
QATK_SIGMA_FALLBACK_DIR = SHIFT_DIR
PURE = Path("/tmp/qatk_lead_principal")
QATK_ELECTRODE_DIR = Path("/tmp/qatk_electrode_reference/electrode")
QATK_WORKFLOW_DIR = Path("/tmp/qatk_workflow")
PLOT_DIR = _SIM_ROOT / "plots" / "pn_equilibrium"
ITER_DIR = PLOT_DIR / "iters"

CONCENTRATION_CM3 = 2.0e19
EPS_R = 11.7
MESH_RES = (4, 4, 280)            # FEM mesh (nx, ny, nz)
JUNCTION_HALF_WIDTH = 8.0         # angstrom; junction strip excluded from |rho|_bulk

# 2-atom-wide extension overwrite at each contact masks a residual
# numerical spike at atoms 0 / -1 from the FEM Dirichlet face + lead
# Sigma evanescent decay into the boundary cell. Reducing this mask
# (EXT_W=0) exposes a +/-1.5 me/atom cosmetic spike that does not
# decay with mesh refinement (see probe_poisson_discretization.py).
EXTENSION_OVERWRITE = False     # smooth-NdNa-on-cells FEM source: leave
                                #   boundary atoms exposed to verify spike fix
EXT_W = 2

# QATK equivalent_electrode_lengths = 2x4-atom cells = 8 atoms per contact.
# Clamp Poisson Dirichlet and adaptive-BC averaging over the same width.
PHI_EXTENSION_BC = False
PHI_EXT_W = 8
ADAPTIVE_BC_W_DEFAULT = 8


def _is_intrinsic_bulk(concentration_cm3: float, vbi_central_V: float) -> bool:
    """True when there is no intentional doping / built-in from QATK central φ."""
    return float(concentration_cm3) <= 0.0 or abs(float(vbi_central_V)) < 1.0e-3


def _load_qatk_ozaki_sigma(
    *,
    data_dir: Path,
    fallback_dir: Path,
    cE: np.ndarray,
    n_k: int,
    n_lead: int,
    Vbi_qatk: float,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Load QATK Recursion Σ if available.

    Tries ``data_dir`` first (``qE ≈ cE``, absolute gauge), then
    ``fallback_dir`` (``qE ≈ cE - Vbi/2``, centered-shift convention).
    Returns ``(qsigL, qsigR, sigma_centered_shift_V)`` or ``None``.
    """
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
        if qsigL.shape != (n_k, 64, n_lead, n_lead):
            continue
        if np.allclose(qcE, cE, atol=1.0e-9):
            print(f"  Sigma cache       : QATK Recursion from {base} "
                  f"{qsigL.shape}  (absolute gauge)")
            return qsigL, qsigR, 0.0
        if np.allclose(qcE + 0.5 * float(Vbi_qatk), cE, atol=1.0e-9):
            shift = 0.5 * float(Vbi_qatk)
            print(f"  Sigma cache       : QATK Recursion from {base} "
                  f"{qsigL.shape}  (centered shift -Vbi/2 = {-shift:+.4f} V)")
            return qsigL, qsigR, shift
    return None


# ----------------------------------------------------------------------
def _make_iter_callback(poisson, translator, contact_axis, NdNa_atom,
                        phi_qatk_atom_V, n_qatk_atom, Vbi,
                        phi_gauge_offset_V=0.0,
                        iter_dir: Path | None = None,
                        plot_every_iter: bool = True):
    """Build the per-iteration snapshot writer.

    ``phi_gauge_offset_V`` is subtracted from Berkeley's phi before
    overlaying onto the QATK curve, so both can be plotted in the
    QATK gauge (phi_L=0). For ``vbi-source=qatk`` this is 0; for
    ``vbi-source=lead_bulk_scf`` it is BC_L_V (= phi_bulk_L_V).

    ``Vbi`` may be either a float OR a zero-argument callable that
    returns the current Vbi (used by the adaptive-BC controller, which
    drifts BC_R - BC_L during the SCF until the right-extension
    Mulliken matches the doping target).
    """
    z_atom = translator.coords[:, contact_axis]
    order = np.argsort(z_atom)
    out_dir = Path(iter_dir or ITER_DIR)

    def _resolve_vbi():
        try:
            return float(Vbi() if callable(Vbi) else Vbi)
        except Exception:
            return 0.0

    def _cb(state):
        it = int(state["iter"])
        if not plot_every_iter:
            return
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            phi_atom_V = poisson.get_phi_atom() * V0
            n_used = (state["density"].get("n_atom")
                      if state.get("density") else None)
            np.savez(
                out_dir / "latest_state.npz",
                iter=it,
                residual=float(state.get("residual") or 0.0),
                charge=float(state.get("charge") or 0.0),
                phi_atom_V=phi_atom_V,
                n_atom=(np.asarray(n_used) if n_used is not None
                        else np.zeros_like(phi_atom_V)),
                NdNa_atom=NdNa_atom,
                z_atom=z_atom,
                phi_qatk=phi_qatk_atom_V,
                n_qatk=n_qatk_atom,
                phi_gauge_offset_V=float(phi_gauge_offset_V),
            )
        except Exception:
            pass
        try:
            phi_atom_V = poisson.get_phi_atom() * V0
            phi_atom_V_plot = phi_atom_V - float(phi_gauge_offset_V)
            n_used = (state["density"].get("n_atom")
                      if state.get("density") else None)
            fig, axes = plt.subplots(
                2, 1, figsize=(9.5, 6.5), sharex=True,
                gridspec_kw=dict(height_ratios=[1.4, 1]))
            ax = axes[0]
            ax.plot(z_atom[order], phi_qatk_atom_V[order], 'k-',
                    lw=1.5, alpha=0.6, label='QATK reference')
            ax.plot(z_atom[order], phi_atom_V_plot[order], 'C2.-', ms=3,
                    label=fr'iter {it} $\phi$ (QATK gauge)')
            Vbi_now = _resolve_vbi()
            ax.axhline(0.0, color='C0', ls=':', alpha=0.5,
                       label='phi_L=0.000 V')
            ax.axhline(Vbi_now, color='C3', ls=':', alpha=0.5,
                       label=f'phi_R={Vbi_now:.3f} V (Vbi_used)')
            ax.set_ylabel(r"$\phi$ (V)")
            ax.set_title(
                f"iter {it}  |dphi|={state['residual']:.2e}"
                f"  |rho|_inf={(state.get('charge') or 0.0):.2e} e/atom"
                f"  mix={state['mix']:.2e}")
            ax.grid(alpha=0.3)
            ax.legend(loc='best', fontsize=8)

            ax = axes[1]
            ax.plot(z_atom[order], n_qatk_atom[order], 'k-',
                    lw=1.5, alpha=0.6, label='QATK Mulliken')
            if n_used is not None:
                arr = np.asarray(n_used, dtype=float)
                ax.plot(z_atom[order], arr[order], 'C0.-', ms=3,
                        label=fr'iter {it} n')
                err_me = (arr - n_qatk_atom) * 1000.0
                ax.text(
                    0.02, 0.95,
                    f"max|n - n_QATK| = {np.max(np.abs(err_me)):.2f} me/atom",
                    transform=ax.transAxes, fontsize=9, va='top',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
            ax.set_xlabel("z (A)")
            ax.set_ylabel(r"$n$ (e/atom)")
            ax.grid(alpha=0.3)
            ax.legend(loc='best', fontsize=8)
            fig.tight_layout()
            png_path = out_dir / f"iter_{it:04d}.png"
            fig.savefig(png_path, dpi=110)
            plt.close(fig)
            print(f"    [plot] saved {png_path}")
        except Exception as exc:
            print(f"    [snapshot failed: {exc}]")

    return _cb


def _bulk_band_edges_from_lead(H00_k, H01_k, S00_k, S01_k, Ef, n_kz=64):
    """Sample bulk-lead bands across the full 3-D BZ and return E_V_max, E_C_min.

    The bulk Bloch Hamiltonian along the transport (kz) axis is
    ``H(k_perp, k_z) = H00(k_perp) + H01(k_perp) e^{i 2 pi k_z}
                        + H01^dagger(k_perp) e^{-i 2 pi k_z}``
    (and the same for S). Only the transverse k-grid (H00 alone) is
    sampled if the longitudinal Bloch sum is dropped, which gives the
    spectrum of an isolated principal-layer slab and a spuriously
    small gap (the slab has dangling-bond surface states inside the
    bulk gap). Sampling kz on a Monkhorst-Pack grid recovers the
    proper bulk band structure -- this is the same construction the
    lead-bulk SCF uses internally.

    Energies are in the lead-bulk gauge (phi=0 at the lead the H
    matrix was extracted from), the gauge used by Berkeley's NEGF +
    Poisson pipeline.
    """
    n_kperp = H00_k.shape[0]
    kz_frac = (np.arange(int(n_kz)) + 0.5) / int(n_kz) - 0.5
    all_eigs = []
    for ik in range(n_kperp):
        H00 = H00_k[ik].astype(np.complex128)
        H01 = H01_k[ik].astype(np.complex128)
        S00 = S00_k[ik].astype(np.complex128)
        S01 = S01_k[ik].astype(np.complex128)
        H10 = H01.conj().T
        S10 = S01.conj().T
        for kzf in kz_frac:
            phase = np.exp(2j * np.pi * float(kzf))
            Hk = H00 + H01 * phase + H10 * np.conj(phase)
            Sk = S00 + S01 * phase + S10 * np.conj(phase)
            w = _sla.eigh(Hk, Sk, eigvals_only=True)
            all_eigs.append(w.real)
    all_eigs = np.asarray(all_eigs)
    below = np.where(all_eigs < Ef, all_eigs, -np.inf)
    above = np.where(all_eigs > Ef, all_eigs, +np.inf)
    return float(below.max()), float(above.min())


def _save_unique_plots(tag, mode, label,
                       phi_atom_V, n_atom, n_qatk_atom,
                       phi_qatk_atom_V, NdNa_atom, z_atom,
                       Ef, Vbi, E_V_bulk, E_C_bulk,
                       residual_history, charge_history,
                       plot_dir):
    """Save band diagram + (phi(z), n(z)) plots with unique timestamped names.

    Files written:
      plots/scf_band_<label>_<tag>.png
      plots/scf_phin_<label>_<tag>.png
      plots/scf_data_<label>_<tag>.npz
    """
    order = np.argsort(z_atom)
    z_sorted = z_atom[order]
    phi_sorted = phi_atom_V[order]
    n_sorted = n_atom[order]
    n_qatk_sorted = n_qatk_atom[order]
    phi_qatk_sorted = phi_qatk_atom_V[order]

    # ------------------------------------------------------------------
    # Plot 1 : Band diagram (E_C(z), E_V(z), E_F)
    # ------------------------------------------------------------------
    # Berkeley convention: H_eff = H - phi*S, so eigenvalues shift by -phi.
    # ==> local band edges follow E_band(z) = E_band_bulk - phi(z).
    EC_z = E_C_bulk - phi_sorted
    EV_z = E_V_bulk - phi_sorted
    EC_z_qatk = E_C_bulk - phi_qatk_sorted
    EV_z_qatk = E_V_bulk - phi_qatk_sorted

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(z_sorted, EC_z_qatk, 'k-', lw=1.6, alpha=0.55,
            label='QATK $E_C(z)$')
    ax.plot(z_sorted, EV_z_qatk, 'k--', lw=1.6, alpha=0.55,
            label='QATK $E_V(z)$')
    ax.plot(z_sorted, EC_z, 'C3.-', ms=3, lw=1.2,
            label='Berkeley $E_C(z)$')
    ax.plot(z_sorted, EV_z, 'C0.-', ms=3, lw=1.2,
            label='Berkeley $E_V(z)$')
    ax.axhline(Ef, color='C2', ls=':', lw=1.5,
               label=f'$E_F$ = {Ef:+.4f} eV')
    ax.fill_between(z_sorted, EV_z, EC_z, color='gray', alpha=0.06)
    ax.set_xlabel("z (A)")
    ax.set_ylabel("Energy (eV)")
    ax.set_title(
        f"Band diagram, Berkeley {mode} SCF vs QATK   "
        f"$E_g$={E_C_bulk - E_V_bulk:.3f} eV, "
        f"$V_{{bi}}$={Vbi:.3f} V")
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=9, ncol=2)
    fig.tight_layout()
    band_path = plot_dir / f"scf_band_{label}_{tag}.png"
    fig.savefig(band_path, dpi=140)
    plt.close(fig)
    print(f"  Band diagram          -> {band_path}")

    # ------------------------------------------------------------------
    # Plot 2 : phi(z) and n(z)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.2, 1]))
    ax = axes[0]
    ax.plot(z_sorted, phi_qatk_sorted, 'k-', lw=1.6, alpha=0.7,
            label='QATK $\\phi(z)$')
    ax.plot(z_sorted, phi_sorted, 'C2.-', ms=3,
            label=f'Berkeley {mode} $\\phi(z)$')
    ax.axhline(0.0, color='C0', ls=':', alpha=0.6,
               label=f'$\\phi_L$=0 V')
    ax.axhline(Vbi, color='C3', ls=':', alpha=0.6,
               label=f'$\\phi_R$={Vbi:.4f} V')
    err_phi_mV = (phi_sorted - phi_qatk_sorted) * 1000.0
    bulk_mask = (np.abs(z_sorted - z_sorted.mean())
                 > 0.10 * (z_sorted.max() - z_sorted.min()))
    ax.text(
        0.02, 0.95,
        f"max|$\\phi$ - $\\phi_{{QATK}}$| (bulk) = "
        f"{np.max(np.abs(err_phi_mV[bulk_mask])):.2f} mV\n"
        f"max|$\\phi$ - $\\phi_{{QATK}}$| (all) = "
        f"{np.max(np.abs(err_phi_mV)):.2f} mV",
        transform=ax.transAxes, fontsize=9, va='top',
        bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
    ax.set_ylabel(r"$\phi$ (V)")
    ax.set_title(f"Final $\\phi(z)$ and $n(z)$, Berkeley {mode} SCF "
                 f"vs QATK reference")
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=8, ncol=2)

    ax = axes[1]
    ax.plot(z_sorted, n_qatk_sorted, 'k-', lw=1.6, alpha=0.7,
            label='QATK Mulliken')
    ax.plot(z_sorted, n_sorted, 'C0.-', ms=3,
            label=f'Berkeley {mode} Mulliken')
    err_me = (n_sorted - n_qatk_sorted) * 1000.0
    ax.text(0.02, 0.95,
            f"max|$n - n_{{QATK}}$| = {np.max(np.abs(err_me)):.2f} me/atom\n"
            f"$\\Sigma n$ = {n_sorted.sum():.4f} "
            f"(target {n_qatk_sorted.sum():.4f})",
            transform=ax.transAxes, fontsize=9, va='top',
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
    ax.set_xlabel("z (A)")
    ax.set_ylabel(r"$n$ (e/atom)")
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=9)
    fig.tight_layout()
    phin_path = plot_dir / f"scf_phin_{label}_{tag}.png"
    fig.savefig(phin_path, dpi=140)
    plt.close(fig)
    print(f"  phi(z),n(z) plot      -> {phin_path}")

    # ------------------------------------------------------------------
    # Raw data
    # ------------------------------------------------------------------
    npz_path = plot_dir / f"scf_data_{label}_{tag}.npz"
    np.savez(
        npz_path,
        mode=str(mode),
        label=str(label),
        tag=str(tag),
        phi_atom_V=phi_atom_V,
        n_atom=n_atom,
        phi_qatk=phi_qatk_atom_V,
        n_qatk=n_qatk_atom,
        NdNa_atom=NdNa_atom,
        z_atom=z_atom,
        Ef=Ef,
        Vbi=Vbi,
        E_V_bulk=E_V_bulk,
        E_C_bulk=E_C_bulk,
        residual_history=np.asarray(residual_history),
        charge_history=np.asarray(charge_history),
    )
    print(f"  raw data              -> {npz_path}")


def _electrode_poisson_mode(electrode_scf: str) -> str:
    """Map CLI ``--electrode-scf`` to ``run_isolated_electrode_scf`` mode."""
    tag = str(electrode_scf).lower()
    if tag in ("equivalent_bulk", "spatial_1d", "spatial"):
        return "equivalent_bulk"
    if tag in ("isolated", "isolated_poisson_negf"):
        return "bulk_uniform"
    return "bulk_uniform"


def _solve_lead_bulk_dirichlet(data, Ef, kweights,
                               n_neutral_per_atom_intrinsic=2.0,
                               density_method: str = "negf_ozaki",
                               electrode_scf: str = "isolated"):
    """Run Berkeley's *doped-lead* lead-bulk SCF on each electrode and
    return the Dirichlet-BC tuple (phi_bulk_L_V, phi_bulk_R_V,
    Vbi_self_V) plus the sliced principal-layer
    (H00, H01, H10, S00, S01, S10) k-stacks for each side.

    Critical fix vs. the legacy version
    -----------------------------------
    QATK exports H_left_kstack and H_right_kstack in *different gauges*:
    H_left lives at QATK's phi_L_bulk = 0 reference, while H_right
    already has phi_R_bulk = Vbi_intrinsic + V_bias baked into its
    diagonal. Feeding each into solve_lead_bulk_scf separately, with
    auto-calibrated n0_neutral, gave Vbi_self ~ +0.1 V (a meaningless
    "thermal-tail root") because the brentq integrand is nearly flat
    inside the gap on H_right and Brentq picks the lazy root.

    The fix is to (a) use the LEFT lead's bulk Hamiltonian as the
    *canonical intrinsic-Si reference* for BOTH leads, so the
    band-bending potentials phi_bulk_{L,R} emerge purely from the
    NdNa sign, and (b) pin ``n0_neutral_per_atom = 2.0`` for
    ``density_method='band_sum'`` (filled valence band of Si SP3D5*).
    For ``negf_ozaki`` / ``negf_semicircle`` omit n0 (self-calibrate at
    phi=0); hard-coding 2.0 collapses both electrode roots.
    With band_sum + n0=2.0 we recover Vbi_self ~ +1.196 V at equilibrium
    (vs. QATK's +1.109 V). NEGF contour density matches QATK Mulliken
    at fixed phi much better but the scalar phi brentq only splits Vbi
    by the tiny NdNa doping offset (~tens of mV).
    """
    kres = lead_principal_layer_blocks_kresolved(data)
    if kres is None:
        raise SystemExit(
            "lead_bulk_scf vbi-source needs k-resolved lead blocks; "
            "the dataset is missing the transverse-BZ k-grid.")
    blocks, kw = kres
    NdNa_L = float(data.metadata["doping_compensation_per_atom"]["p_type"])
    NdNa_R = float(data.metadata["doping_compensation_per_atom"]["n_type"])

    if str(electrode_scf).lower() in (
            "isolated", "isolated_poisson_negf",
            "equivalent_bulk", "spatial_1d", "spatial"):
        from isolated_electrode_scf import (
            default_electrode_density_method,
            solve_isolated_electrode_pair_vbi,
        )
        iso_density = str(density_method).lower()
        if iso_density in ("auto", "default"):
            iso_density = default_electrode_density_method()
        poisson_mode = _electrode_poisson_mode(electrode_scf)
        print("  electrode SCF     : isolated Poisson+NEGF (QATK RepeatedElectrode)")
        print(f"  electrode Poisson : {poisson_mode}")
        print(f"  electrode contour : {iso_density}")
        iso = solve_isolated_electrode_pair_vbi(
            data=data, Ef=Ef, blocks=blocks, kweights=kw,
            pure_bulk_dir=PURE if PURE.is_dir() else None,
            density_method=iso_density,
            poisson_mode=poisson_mode,
            ozaki_n_poles=64,
            tol_phi=1.0e-4,
            verbose=(poisson_mode != "bulk_uniform"),
        )
        phi_L_self = float(iso["phi_bulk_L_V"])
        phi_R_self = float(iso["phi_bulk_R_V"])
        Vbi_self = float(iso["Vbi_V"])
        res_R = iso["R"].to_lead_bulk_result()
        res_L = (iso["L"].to_lead_bulk_result() if iso["L"] is not None
                 else res_R)
        res_L.phi_bulk_V = phi_L_self
        res_R.phi_bulk_V = phi_R_self
        print(f"    phi_bulk_L = {phi_L_self:+.5f} V (QATK gauge pin)")
        print(f"    phi_bulk_R = {phi_R_self:+.5f} V "
              f"(isolated n-electrode, per-side pure-bulk H)")
        print(f"    Vbi_self   = {Vbi_self:+.5f} V")
        return {
            "phi_bulk_L_V": phi_L_self,
            "phi_bulk_R_V": phi_R_self,
            "Vbi_V": Vbi_self,
            "blocks_L": blocks["L"],
            "blocks_R": blocks["R"],
            "kweights": kw,
        }

    # Canonical lead H = LEFT lead at QATK gauge (phi_L = 0).
    H00_L, H01_L, H10_L, S00_L, S01_L, S10_L = blocks["L"]
    H00_R, H01_R, H10_R, S00_R, S01_R, S10_R = blocks["R"]
    # Use the L blocks for both brentq solves (canonical H, doped-lead).
    H00_c, H01_c, S00_c, S01_c = H00_L, H01_L, S00_L, S01_L

    method = str(density_method).lower()
    use_negf = method.startswith("negf")
    n0_pin = None if use_negf else float(n_neutral_per_atom_intrinsic)
    n0_label = "self-cal" if n0_pin is None else f"{n0_pin:.3f}"

    print(f"  lead-bulk SCF L (NdNa={NdNa_L:+.5e}/atom, mu={Ef:+.5f} eV, "
          f"{method}, doped-lead, n_neutral={n0_label}) ...")
    res_L = solve_lead_bulk_scf(
        H00=H00_c, S00=S00_c, H01=H01_c, S01=S01_c,
        NdNa_per_atom=NdNa_L, mu_lead_eV=Ef,
        kweights=kw, side="L",
        orbs_per_atom=10, phi_bracket=(-2.0, 2.0),
        n0_neutral_per_atom=n0_pin,
        density_method=method)
    print(f"    phi_bulk_L = {res_L.phi_bulk_V:+.5f} V "
          f"(brentq iters={res_L.iters}, "
          f"n_achieved={res_L.achieved_n_per_atom:.6f}, "
          f"n_target={res_L.target_n_per_atom:.6f})")

    print(f"  lead-bulk SCF R (NdNa={NdNa_R:+.5e}/atom, mu={Ef:+.5f} eV, "
          f"{method}, doped-lead, n_neutral={n0_label}) ...")
    res_R = solve_lead_bulk_scf(
        H00=H00_c, S00=S00_c, H01=H01_c, S01=S01_c,
        NdNa_per_atom=NdNa_R, mu_lead_eV=Ef,
        kweights=kw, side="R",
        orbs_per_atom=10, phi_bracket=(-2.0, 2.0),
        n0_neutral_per_atom=n0_pin,
        density_method=method)
    print(f"    phi_bulk_R = {res_R.phi_bulk_V:+.5f} V "
          f"(brentq iters={res_R.iters}, "
          f"n_achieved={res_R.achieved_n_per_atom:.6f}, "
          f"n_target={res_R.target_n_per_atom:.6f})")

    Vbi_self = float(res_R.phi_bulk_V) - float(res_L.phi_bulk_V)
    return {
        "phi_bulk_L_V": float(res_L.phi_bulk_V),
        "phi_bulk_R_V": float(res_R.phi_bulk_V),
        "Vbi_V": Vbi_self,
        # Return the original per-side blocks for downstream Sigma cache
        # construction (each lead still uses its OWN gauge to build the
        # surface Green's function; only the brentq neutrality
        # calibration uses the canonical L-Hamiltonian).
        "blocks_L": (H00_L, H01_L, H10_L, S00_L, S01_L, S10_L),
        "blocks_R": (H00_R, H01_R, H10_R, S00_R, S01_R, S10_R),
        "kweights": kw,
    }


def _build_qatk_bond_charge_field(translator, data_dir, n_qatk_atom,
                                  n_neutral_atom, *,
                                  smear="gaussian",
                                  slater_zeta=0.8, slater_n=3):
    """Static QATK bond-charge complement for Mulliken smear modes."""
    from poisson_source import build_qatk_bond_charge_cells

    bond_charge_cells = build_qatk_bond_charge_cells(
        translator, data_dir, n_qatk_atom, n_neutral_atom,
        smear=smear, slater_zeta_per_A=slater_zeta, slater_n_quantum=slater_n)
    print(f"  bond-charge field ({smear}) : range "
          f"[{bond_charge_cells.min():+.4e}, {bond_charge_cells.max():+.4e}], "
          f"||.||_2={np.linalg.norm(bond_charge_cells):.4e}")
    return bond_charge_cells


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["dm_spatial", "gaussian", "slater", "edd_injection"],
        default="slater",
        help=("Poisson electron source: "
              "'slater' = Mulliken-Slater smear + optional bond-charge (default); "
              "'dm_spatial' = QATK DM->spatial rho on FEM cells; "
              "'edd_injection' = Gaussian + static QATK bond-charge; "
              "'gaussian' = deprecated Mulliken-Gaussian smear."))
    parser.add_argument(
        "--dm-spatial-variant",
        choices=["calibrated", "hybrid", "full"],
        default="calibrated",
        help=("DM-spatial sub-mode when --mode=dm_spatial: "
              "'calibrated' = fitted Slater scales (default); "
              "'hybrid' = orbital DM smear + QATK bond residual; "
              "'full' = raw DM expansion without saved calibration."))
    parser.add_argument(
        "--slater-bond-charge", action=argparse.BooleanOptionalAction,
        default=True,
        help="Add static QATK bond-charge field when --mode=slater (default ON).")
    parser.add_argument(
        "--label", default=None,
        help="Tag included in unique output filenames "
             "(default: --mode value).")
    parser.add_argument(
        "--slater-zeta", type=float, default=0.8,
        help="Slater radial exponent (1/A) for --mode=slater. "
             "Si Clementi-Roetti 3sp ~ 1.4 a0^-1 ~ 0.74/A; we use 0.8.")
    parser.add_argument(
        "--slater-n", type=int, default=3,
        help="Slater principal quantum number for --mode=slater "
             "(Si is n=3, valence shell).")
    parser.add_argument(
        "--electrode-scf",
        choices=["isolated", "equivalent_bulk", "brentq"],
        default="isolated",
        help=("Electrode bulk solver for --vbi-source=lead_bulk_scf / qatk_ac: "
              "'isolated' = scalar phi brentq (infinite periodic bulk); "
              "'equivalent_bulk' = 8-atom PL spatial Poisson+NEGF Gummel "
              "(QATK _electrodeSCFLoopFunction); "
              "'brentq' = scalar phi brentq in lead_bulk_scf."))
    parser.add_argument(
        "--lead-bulk-density-method",
        choices=["band_sum", "negf_ozaki", "negf_semicircle"],
        default="negf_ozaki",
        help=("Density evaluator inside --vbi-source=lead_bulk_scf brentq: "
              "'band_sum' (fast, ~85 mV Vbi gap vs QATK); "
              "'negf_ozaki' (Ozaki contour + Sancho-Rubio Sigma, default); "
              "'negf_semicircle' (QATK SemiCircle dump)."))
    parser.add_argument(
        "--vbi-source",
        choices=["qatk", "qatk_extension", "lead_bulk_scf", "qatk_ac"],
        default="qatk",
        help=("Source for the Dirichlet potential at the contacts: "
              "'qatk' = pin to legacy central-contact QATK phi(z); "
              "'qatk_extension' = pin to QATK equivalent-bulk extension "
              "phi from /tmp/qatk_electrode_reference (1113 mV); "
              "'lead_bulk_scf' = isolated electrode brentq + adaptive "
              "Poisson BC (self-contained, default); "
              "'qatk_ac' = QATK step C only: load step_a.json from "
              "--qatk-workflow-dir (run qatk_workflow.py step A/B first); "
              "3D device Gummel with phi-coupled BCs."))
    parser.add_argument(
        "--qatk-workflow-dir", type=Path, default=QATK_WORKFLOW_DIR,
        help=("Cache dir with step_a.json / step_b.npz from qatk_workflow "
              "(default /tmp/qatk_workflow)."))
    parser.add_argument(
        "--sigma-method",
        choices=["recursion", "sancho", "qatk_file", "auto"],
        default="auto",
        help=("Lead Σ builder: recursion=QATK RecursionSelfEnergy defaults "
              "(tol=1e-13); sancho=legacy; qatk_file=load qatk_sigma_*.npy; "
              "auto=recursion for qatk_ac else sancho."))
    parser.add_argument(
        "--qatk-sigma-dir", type=Path, default=SHIFT_DIR,
        help=("Directory with qatk_sigma_{L,R}.npy for --sigma-method=qatk_file."))
    parser.add_argument(
        "--qatk-electrode-dir", type=Path, default=QATK_ELECTRODE_DIR,
        help=("Directory with phi_ext_{L,R}_atom_V.npy from "
              "qatk_extract_electrode_reference.py."))
    parser.add_argument(
        "--max-iter", type=int, default=40,
        help="SCF max iterations (default 40).")
    parser.add_argument(
        "--charge-tol", type=float, default=1.0e-3,
        help=("|rho|_bulk floor for SCF convergence (e/atom). "
              "Berkeley's Sancho-Rubio Sigma has a known ~1-2% method "
              "gap to QATK's RecursionSelfEnergy that floors |rho|_bulk "
              "at ~6e-4 e/atom, so the practical convergence threshold "
              "is ~1e-3 (default)."))
    # ------------------------------------------------------------------
    # Adaptive-BC controller (self-contained Vbi). See the long comment
    # in silicon_pn_bias.py for the physics motivation.
    # ------------------------------------------------------------------
    parser.add_argument(
        "--adaptive-bc", action=argparse.BooleanOptionalAction,
        default=True,
        help=("Drive BC_R adaptively during SCF so that the right-lead "
              "extension Mulliken matches the doping target. Yields a "
              "self-contained Vbi (no QATK input). On by default for "
              "--vbi-source=lead_bulk_scf; ignored otherwise."))
    parser.add_argument(
        "--adaptive-bc-tol", type=float, default=2.0e-4,
        help=("Tolerance on |n_R_ext - n_R_target| in e/atom (default "
              "2e-4 = 0.2 me/atom)."))
    parser.add_argument(
        "--adaptive-bc-gain", type=float, default=80.0,
        help=("P-control gain dBC_R / d(err_R) in V per (e/atom) "
              "(default 80)."))
    parser.add_argument(
        "--adaptive-bc-step-mV", type=float, default=30.0,
        help=("Hard cap on |dBC_R| per iter in mV (default 30)."))
    parser.add_argument(
        "--adaptive-bc-start-iter", type=int, default=2,
        help=("SCF iter at which to start BC adaptation (default 2)."))
    parser.add_argument(
        "--adaptive-bc-W", type=int, default=ADAPTIVE_BC_W_DEFAULT,
        help=("Number of right-extension atoms to average for n_R_ext "
              f"(default {ADAPTIVE_BC_W_DEFAULT}, QATK equivalent bulk)."))
    parser.add_argument(
        "--adaptive-bc-lock-iter", type=int, default=0,
        help=("Force the BC controller into permanent-lock mode at "
              "this SCF iter (overrides the sign-flip count). "
              "0 = use sign-flip count only (default)."))
    parser.add_argument(
        "--phi-coupled-bc", action=argparse.BooleanOptionalAction,
        default=None,
        help=("QATK device SCF (step C): each iter set BC_R from the "
              "mean FEM phi on the right extension (gauge phi_L=0). "
              "Rebuilds Sigma when BC_R moves. Default ON for "
              "--vbi-source=qatk_ac, OFF otherwise."))
    parser.add_argument(
        "--phi-coupled-bc-mix", type=float, default=0.35,
        help=("Relaxation on phi-coupled BC_R updates (default 0.35)."))
    parser.add_argument(
        "--phi-coupled-bc-rebuild-mV", type=float, default=2.0,
        help=("Rebuild right-lead Sigma when |dBC_R| exceeds this "
              "threshold in mV (default 2)."))
    parser.add_argument(
        "--plot-iters", action=argparse.BooleanOptionalAction,
        default=True,
        help=("Save phi(z), n(z) overlay PNG every SCF iter "
              "(default ON)."))
    parser.add_argument(
        "--data-dir", type=Path, default=None,
        help=("QATK TB export directory. Use "
              "data/TB_pn_junction_2e19_ozakiM64 for the self-consistent "
              "Ozaki M=64 reference (H_DM + centered Sigma). "
              "Default: TB_pn_junction_2e19 (legacy H_bare)."))
    parser.add_argument(
        "--geometry-fallback", type=Path, default=None,
        help=("Directory for missing geometry/tag files when using a slim "
              "Ozaki reference bundle (default: TB_pn_junction_2e19)."))
    parser.add_argument(
        "--concentration", type=float, default=None,
        help=("Doping concentration cm^-3 for Poisson NdNa slabs "
              "(0 = intrinsic bulk). Overrides module default."))
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help=("Directory for scf_final / iter plots "
              "(default: simulations/plots/pn_equilibrium)."))
    parser.add_argument(
        "--n-workers", type=int, default=None,
        help=("Parallel workers for k/energy NEGF (max 32; default 16 or "
              "NEGF_N_WORKERS)."))
    parser.add_argument(
        "--poisson-right-bc",
        choices=["dirichlet", "neumann"],
        default="dirichlet",
        help=("Right transport-face Poisson BC. ``dirichlet`` (default) pins "
              "phi_R = Vbi; ``neumann`` applies homogeneous Neumann "
              "(dphi/dn = 0) so the right bulk potential floats. Neumann "
              "disables --adaptive-bc and --phi-coupled-bc."))
    args = parser.parse_args()

    poisson_right_neumann = str(args.poisson_right_bc).lower() == "neumann"

    global DATA_DIR, CONCENTRATION_CM3, PLOT_DIR, GEOMETRY_FALLBACK_DIR
    if args.data_dir is not None:
        DATA_DIR = Path(args.data_dir).resolve()
    elif OZAKI_DATA_DIR.is_dir():
        DATA_DIR = OZAKI_DATA_DIR
    if args.geometry_fallback is not None:
        GEOMETRY_FALLBACK_DIR = Path(args.geometry_fallback).resolve()
    if args.concentration is not None:
        CONCENTRATION_CM3 = float(args.concentration)
    if args.output_dir is not None:
        PLOT_DIR = Path(args.output_dir).resolve()

    if args.phi_coupled_bc is None:
        args.phi_coupled_bc = (args.vbi_source == "qatk_ac")
    if args.vbi_source == "qatk_ac":
        args.adaptive_bc = False
    if poisson_right_neumann:
        if args.adaptive_bc:
            print("  NOTE: --poisson-right-bc=neumann disables --adaptive-bc")
        if args.phi_coupled_bc:
            print("  NOTE: --poisson-right-bc=neumann disables --phi-coupled-bc")
        args.adaptive_bc = False
        args.phi_coupled_bc = False

    sigma_method = str(args.sigma_method).lower()
    if sigma_method == "auto":
        sigma_method = ("recursion" if args.vbi_source == "qatk_ac"
                        else "sancho")

    mode = args.mode
    label = args.label or mode
    tag = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    n_workers = default_n_workers(args.n_workers)
    print(f"  parallel workers  : {n_workers}")

    print("=" * 72)
    print("Si PN-junction equilibrium SCF: 3D FEM Poisson + cached QATK Sigma")
    print("                                (absolute/delta gauge, Picard relaxation)")
    print(f"  mode = {mode}    label = {label}    tag = {tag}")
    if poisson_right_neumann:
        print("  Poisson right BC : homogeneous Neumann (dphi/dn = 0)")
    print("=" * 72)

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    iter_plot_dir = PLOT_DIR / f"iters_{label}"
    iter_plot_dir.mkdir(parents=True, exist_ok=True)
    if args.plot_iters:
        for f in iter_plot_dir.glob("iter_*.png"):
            f.unlink()
        for f in iter_plot_dir.glob("iter_*.npz"):
            f.unlink()
        latest = iter_plot_dir / "latest_state.npz"
        if latest.is_file():
            latest.unlink()
        print(f"  iter plots        : {iter_plot_dir}/iter_NNNN.png")
    else:
        print(f"  iter plots        : OFF")

    # ------------------------------------------------------------------
    # 1. Load device, doping, k-resolved Hamiltonians, QATK overlays
    # ------------------------------------------------------------------
    geom_fb = (GEOMETRY_FALLBACK_DIR
               if GEOMETRY_FALLBACK_DIR.is_dir()
               and not (DATA_DIR / "H_bare_kstack.npy").is_file()
               else None)
    data = load_pn_junction_data(DATA_DIR, geometry_fallback=geom_fb)
    device = atomistic_device_from_tb_data(data)
    contact_axis = int(data.contact_axis)
    Ef = float(data.fermi_level_eV)
    opa = int(data.orbs_per_atom or 10)
    n_lead = int(data.metadata["n_lead_orbitals"])
    n_atoms = int(data.H_device.shape[0]) // opa
    print(f"  data dir          : {DATA_DIR}")
    if geom_fb is not None:
        print(f"  geometry fallback : {geom_fb}")
    print(f"  N_orb={data.H_device.shape[0]}, n_atoms={n_atoms}, opa={opa}")
    print(f"  contact axis      : {('x', 'y', 'z')[contact_axis]} ({contact_axis})")
    print(f"  Fermi level       : {Ef:+.6f} eV")

    phi_qatk_atom_V = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    n_qatk_atom = np.load(DATA_DIR / "mulliken_qatk_per_atom.npy")
    Vbi_qatk_central = float(
        phi_qatk_atom_V[-8:].mean() - phi_qatk_atom_V[:8].mean())

    H_bare_k, S_dev_k, h_info = load_equilibrium_h_kstack(
        DATA_DIR, vbi_V=Vbi_qatk_central)
    kweights = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    n_k = H_bare_k.shape[0]
    h_source = str(h_info.get("source", "bare_tb"))
    if h_source == "ozaki_dm":
        print(f"  H(k) source        : ozaki_dm "
              f"(H_device_kstack_DM + {h_info['vbi_offset_V']:.4f} V diag)")
    else:
        print(f"  H(k) source        : bare TB (H_bare_kstack.npy)")
    print(f"  k-resolved        : {n_k} k-points")
    atom_coords_ang = np.load(
        DATA_DIR / "central_coords_angstrom.npy"
        if (DATA_DIR / "central_coords_angstrom.npy").is_file()
        else geom_fb / "central_coords_angstrom.npy")
    intrinsic_bulk = _is_intrinsic_bulk(CONCENTRATION_CM3, Vbi_qatk_central)
    ext_phi = (None if intrinsic_bulk else
               try_load_qatk_electrode_extension_phi(args.qatk_electrode_dir))
    if intrinsic_bulk:
        Vbi_qatk = Vbi_qatk_central
        print(f"  intrinsic bulk    : ON (conc={CONCENTRATION_CM3:g} cm^-3, "
              f"Vbi_central={Vbi_qatk_central:+.6f} V)")
        print(f"  V_bi (QATK data)  : {Vbi_qatk:+.6f} V "
              f"(central φ; ignoring extension electrode cache)")
    elif ext_phi is not None:
        Vbi_qatk = float(ext_phi["Vbi_extension_V"])
        print(f"  V_bi (QATK ext)   : {Vbi_qatk:+.6f} V "
              f"(from {ext_phi['electrode_dir']})")
        print(f"  V_bi (central)    : {Vbi_qatk_central:+.6f} V (legacy ref)")
    else:
        Vbi_qatk = Vbi_qatk_central
        print(f"  V_bi (from QATK)  : {Vbi_qatk:+.6f} V "
              f"(central contact; no extension dump)")

    # ------------------------------------------------------------------
    # 2. Ozaki contour + lead Sigma cache
    # ------------------------------------------------------------------
    oc = OzakiContour(mu=Ef, kT=KT, n_poles=64)
    cE, cw = oc.points_and_weights()
    print(f"  Ozaki M=64        : Im range "
          f"[{cE.imag.min():.4f}, {cE.imag.max():.4f}] eV, "
          f"baseline/orb={oc.baseline_per_orbital:.4f}")
    print(f"  sigma method      : {sigma_method}")

    def _build_sigma(blocks, phi_V, *, side="L"):
        return build_sigma_cache(
            blocks, phi_V, cE,
            method=sigma_method,
            qatk_cache_dir=args.qatk_sigma_dir,
            side=side,
        )

    vbi_source = args.vbi_source
    phi_H_ref_orb: np.ndarray | float = 0.0
    if vbi_source == "qatk":
        # QATK Poisson: Dirichlet on the FEM transport face only (phi_L=0).
        W_bc = ADAPTIVE_BC_W_DEFAULT
        BC_L_V = float(phi_qatk_atom_V[:W_bc].mean())
        BC_R_V = float(phi_qatk_atom_V[-W_bc:].mean())
        Vbi = BC_R_V - BC_L_V
        sigma_centered_shift = 0.0
        print(f"  vbi-source        : qatk (face Dirichlet, no extension clamp)")
        print(f"  Dirichlet (V)     : phi_L={BC_L_V:+.5f}, "
              f"phi_R={BC_R_V:+.5f}  (Vbi={Vbi:+.5f} V)")
        if intrinsic_bulk or abs(Vbi_qatk) < 1.0e-3:
            kres = lead_principal_layer_blocks_kresolved(data)
            if kres is None:
                raise SystemExit(
                    "intrinsic/qatk mode needs k-resolved lead blocks")
            blocks, _kw = kres
            print(f"  rebuilding Sigma at intrinsic QATK gauge "
                  f"(phi_L=0, phi_R={BC_R_V:+.6f} V)...")
            t0 = time.time()
            qsigL = _build_sigma(blocks["L"], BC_L_V, side="L")
            qsigR = _build_sigma(blocks["R"], BC_R_V, side="R")
            phi_H_ref_orb = 0.0
            print(f"  Sigma cache       : {sigma_method} "
                  f"{qsigL.shape}  ({time.time()-t0:.1f}s)")
        else:
            loaded = _load_qatk_ozaki_sigma(
                data_dir=DATA_DIR,
                fallback_dir=QATK_SIGMA_FALLBACK_DIR,
                cE=cE,
                n_k=n_k,
                n_lead=n_lead,
                Vbi_qatk=Vbi,
            )
            if loaded is None:
                raise SystemExit(
                    "QATK Sigma cache not found in "
                    f"{DATA_DIR} or {QATK_SIGMA_FALLBACK_DIR}. "
                    "Run qatk_scripts/qatk_compute_sigma.py first.")
            qsigL, qsigR, sigma_centered_shift = loaded
            if h_source == "ozaki_dm":
                phi_H_ref_orb = np.repeat(
                    np.asarray(phi_qatk_atom_V, dtype=np.float64), opa)
                print("  H shift gauge      : ozaki_dm "
                      f"(H_DM+{h_info['vbi_offset_V']:.4f} V, "
                      "delta ref=phi_qatk, centered Sigma)")
            elif sigma_centered_shift == 0.0:
                phi_H_ref_orb = np.repeat(
                    np.asarray(phi_qatk_atom_V, dtype=np.float64), opa)
                print(f"  H shift gauge      : delta (H -= phi - phi_qatk)")
            else:
                phi_H_ref_orb = float(sigma_centered_shift)
                print(f"  H shift gauge      : centered (H -= phi - Vbi/2)")
    elif vbi_source == "qatk_extension":
        ext = load_qatk_electrode_extension_phi(args.qatk_electrode_dir)
        BC_L_V = float(ext["phi_bulk_L_extension_V"])
        BC_R_V = float(ext["phi_bulk_R_extension_V"])
        Vbi = float(ext["Vbi_extension_V"])
        sigma_centered_shift = 0.0
        print(f"  vbi-source        : qatk_extension (QATK equiv.-bulk phi)")
        print(f"  Dirichlet (V)     : phi_L={BC_L_V:+.5f}, "
              f"phi_R={BC_R_V:+.5f}  (Vbi={Vbi:+.5f} V)")
        kres = lead_principal_layer_blocks_kresolved(data)
        if kres is None:
            raise SystemExit("k-resolved lead blocks required")
        blocks, _kw = kres
        print(f"  rebuilding Sancho-Rubio Sigma at QATK extension gauge...")
        t0 = time.time()
        qsigL = _build_sigma(blocks["L"], BC_L_V, side="L")
        qsigR = _build_sigma(blocks["R"], BC_R_V, side="R")
        lb = {"blocks_L": blocks["L"], "blocks_R": blocks["R"]}
        print(f"  Sigma cache       : Berkeley Sancho-Rubio "
              f"{qsigL.shape}  ({time.time()-t0:.1f}s)")
    elif vbi_source == "qatk_ac":
        from qatk_step_b import load_step_a_cache

        step_a_path = Path(args.qatk_workflow_dir) / "step_a.json"
        step_a = load_step_a_cache(step_a_path)
        print(f"  vbi-source        : qatk_ac (step C; step A from cache)")
        print(f"  step A cache      : {step_a_path}")
        print(f"  step A mode       : {step_a.get('poisson_mode', '?')}")
        print(f"  phi-coupled BC    : {'ON' if args.phi_coupled_bc else 'OFF'}")
        kres = lead_principal_layer_blocks_kresolved(data)
        if kres is None:
            raise SystemExit("k-resolved lead blocks required for qatk_ac")
        blocks, _kw = kres
        phi_L_self = float(step_a["phi_bulk_L_V"])
        phi_R_self = float(step_a["phi_bulk_R_V"])
        Vbi_self = float(step_a["Vbi_step_A_V"])
        if Vbi_self < 0.5:
            raise SystemExit(
                f"step_a.json has Vbi_A={Vbi_self:+.4f} V (invalid). "
                f"Re-run step A with bulk_uniform:\n"
                f"  python -u device_sims/qatk_workflow.py --step-a-only "
                f"--electrode-poisson bulk_uniform")
        Vbi_gap_mV = (Vbi_self - Vbi_qatk) * 1000.0
        sigma_centered_shift = 0.0
        print(f"  step A (cached)   : phi_L={phi_L_self:+.5f} V, "
              f"phi_R={phi_R_self:+.5f} V, Vbi_A={Vbi_self:+.5f} V")
        print(f"  Vbi-gap vs QATK   : {Vbi_gap_mV:+.2f} mV (after step A only)")
        BC_L_V = phi_L_self
        BC_R_V = phi_R_self
        Vbi = Vbi_self
        print(f"  Dirichlet (V)     : phi_L={BC_L_V:+.5f}, "
              f"phi_R={BC_R_V:+.5f}  (initial; phi-coupled in step C)")
        lb = {"blocks_L": blocks["L"], "blocks_R": blocks["R"]}
        print(f"  rebuilding Sancho-Rubio Sigma cache at step-A gauge...")
        t0 = time.time()
        qsigL = _build_sigma(lb["blocks_L"], BC_L_V, side="L")
        qsigR = _build_sigma(lb["blocks_R"], BC_R_V, side="R")
        print(f"  Sigma cache       : Berkeley Sancho-Rubio "
              f"{qsigL.shape}  ({time.time()-t0:.1f}s)")
    else:
        # Solve Berkeley's bulk-lead charge-neutrality SCF on each side
        # and rebuild the Sigma cache via Sancho-Rubio at the same
        # phi-shifted lead Hamiltonian. Device gauge is *absolute*
        # (phi_orb shifted by phi_atom directly, no centered-gauge offset).
        print(f"  vbi-source        : lead_bulk_scf "
              f"(electrode-scf={args.electrode_scf})")
        lb = _solve_lead_bulk_dirichlet(
            data, Ef, kweights,
            density_method=args.lead_bulk_density_method,
            electrode_scf=args.electrode_scf)
        phi_L_self = lb["phi_bulk_L_V"]
        phi_R_self = lb["phi_bulk_R_V"]
        Vbi_self = lb["Vbi_V"]
        Vbi_gap_mV = (Vbi_self - Vbi_qatk) * 1000.0
        sigma_centered_shift = 0.0     # absolute gauge
        print(f"  brentq result     : phi_L_self={phi_L_self:+.5f} V, "
              f"phi_R_self={phi_R_self:+.5f} V, "
              f"Vbi_self={Vbi_self:+.5f} V")
        print(f"  Vbi-gap vs QATK   : {Vbi_gap_mV:+.2f} mV "
              f"(QATK ref {Vbi_qatk:+.5f} V)")
        # ----------------------------------------------------------------
        # Self-contained Dirichlet BCs: adaptive controller on BC_R.
        # ----------------------------------------------------------------
        # See silicon_pn_bias.py for the long-form motivation. Briefly:
        # Berkeley's per-lead brentq enforces BULK-Mulliken charge
        # neutrality (isolated periodic lead) and overshoots QATK's Vbi
        # by a consistent ~85 mV. Plugging that straight into the
        # device Poisson causes a right-contact spike. With
        # --adaptive-bc, the SCF drives BC_R via P-control on (n_R_ext
        # - n_R_target) until the right lead-extension Mulliken matches
        # the doping target -- which is what QATK's 3D-Poisson Vbi also
        # enforces, so Berkeley's converged Vbi ends up matching QATK
        # without using Vbi_qatk as input.
        BC_L_V = phi_L_self
        if args.adaptive_bc:
            BC_R_V = phi_R_self
            Vbi = phi_R_self - phi_L_self    # initial; will adapt
            print(f"  Dirichlet (V)     : phi_L={BC_L_V:+.5f}, "
                  f"phi_R={BC_R_V:+.5f}  (initial Vbi={Vbi:+.5f} V; "
                  f"will adapt)")
            print(f"  adaptive BC       : ON  (target n_R_ext from "
                  f"doping; K={args.adaptive_bc_gain:.0f} V/(e/atom), "
                  f"|dBC|<= {args.adaptive_bc_step_mV:.0f} mV/iter, "
                  f"start @ iter {args.adaptive_bc_start_iter}, "
                  f"tol={args.adaptive_bc_tol*1000:.2f} me/atom)")
        else:
            if intrinsic_bulk:
                BC_R_V = phi_R_self
                Vbi = phi_R_self - phi_L_self
                print(f"  Dirichlet (V)     : phi_L={BC_L_V:+.5f}, "
                      f"phi_R={BC_R_V:+.5f}  (Vbi_self={Vbi:+.5f} V; "
                      f"intrinsic — no extension Vbi)")
            else:
                BC_R_V = phi_L_self + Vbi_qatk
                Vbi = BC_R_V - BC_L_V
                print(f"  Dirichlet (V)     : phi_L={BC_L_V:+.5f}, "
                      f"phi_R={BC_R_V:+.5f}  (Vbi_used={Vbi:+.5f} V)")
                print(f"  Vbi calibration   : absorbed {Vbi_gap_mV:+.2f} "
                      f"mV of per-lead-vs-3D-Poisson gap into the gauge "
                      f"(legacy --no-adaptive-bc; uses Vbi_qatk as input).")
        print(f"  rebuilding Sancho-Rubio Sigma cache at lead-bulk gauge...")
        t0 = time.time()
        qsigL = _build_sigma(
            lb["blocks_L"], BC_L_V, side="L")
        qsigR = _build_sigma(
            lb["blocks_R"], BC_R_V, side="R")
        print(f"  Sigma cache       : {sigma_method} "
              f"{qsigL.shape}  ({time.time()-t0:.1f}s)")

    # ------------------------------------------------------------------
    # 3. Doping profile + AtomFEMTranslator + Poisson stack
    # ------------------------------------------------------------------
    profile = doping_profile_from_tb_data(
        data, concentration_cm3=CONCENTRATION_CM3)
    meta_vol_A3 = data.metadata.get("atom_volume_angstrom3")
    if meta_vol_A3 is None or float(meta_vol_A3) <= 0.0:
        raise SystemExit("metadata is missing atom_volume_angstrom3")
    atom_volume_m3 = float(meta_vol_A3) * 1.0e-30
    print(f"  atom volume       : {meta_vol_A3:.4f} A^3/atom")

    doping_per_atom = float(
        data.metadata["doping_compensation_per_atom"]["n_type"])
    n_lead_L_bulk = 4.0 - doping_per_atom    # p-type L
    n_lead_R_bulk = 4.0 + doping_per_atom    # n-type R
    print(f"  doping/atom       : {doping_per_atom:+.6f} e/atom "
          f"(=> n_lead_p={n_lead_L_bulk:.7f}, n_lead_n={n_lead_R_bulk:.7f})")
    print(f"  extension overwrite: {'ON' if EXTENSION_OVERWRITE else 'OFF'} "
          f"(W={EXT_W} atoms each side)")

    fem_mesh = build_device_box_spaces(device.extent, MESH_RES)
    domain = fem_mesh.domain
    Vspace = fem_mesh.V
    Qspace = fem_mesh.Q
    translator = AtomFEMTranslator(
        device.coords_mesh, domain, device.n_orbitals,
        orbs_per_atom=opa, physical_atom_volume_m3=atom_volume_m3,
        verbose=True)
    NdNa_atom = doping_profile_to_atoms(
        profile, translator.coords + device.origin, atom_volume_m3)
    print(f"  NdNa range        : [{NdNa_atom.min():+.4e}, "
          f"{NdNa_atom.max():+.4e}] e/atom")

    # QATK-style FEM doping source: evaluate the smooth step-function
    # NdNa(r) directly on FEM cell centres instead of going through
    # per-atom Mulliken counts smeared by a Gaussian. The per-atom path
    # smears the metallurgical-junction step over ~sigma~2 A and gave a
    # systematic ~26 mV bulk phi error vs QATK in single-shot tests
    # (probe_fem_qatk_source.py); the sharp on-cell evaluation cuts that
    # to ~18 mV, which is the depletion-approximation residual.
    cell_coords_dev = translator.cell_mids + np.asarray(device.origin)
    NdNa_cells = doping_profile_to_cells(
        profile, cell_coords_dev, density_scale_m3=1.0e24)
    print(f"  NdNa(cell) range  : [{NdNa_cells.min():+.4e}, "
          f"{NdNa_cells.max():+.4e}] (FEM-normalized)")

    # Doped-reference Poisson convention (see probe_inverse_n_to_phi.py).
    # Source = NdNa - (n - (4 + NdNa)) so bulk-LCN gives rho = NdNa exactly.
    n_neutral_atom = 4.0 + NdNa_atom.astype(np.float64)

    atom_z_coords = (translator.coords[:, contact_axis]
                     + device.origin[contact_axis])
    slab_p = data.metadata["doping_slabs_angstrom"]["p_type"]
    slab_n = data.metadata["doping_slabs_angstrom"]["n_type"]
    z_junction = 0.5 * (float(slab_p[1]) + float(slab_n[0]))
    contact_excl = 8
    if getattr(args, "edge_pin_qatk", False):
        contact_excl = max(contact_excl, int(getattr(args, "edge_pin_W", 2)) + 2)
    bulk_mask_atoms = bulk_rho_mask_atoms(
        atom_z_coords, z_junction,
        junction_half_width=JUNCTION_HALF_WIDTH,
        contact_exclude_atoms=contact_excl,
    )
    print(f"  bulk-rho mask     : z_junction={z_junction:.2f} A, "
          f"strip half-width={JUNCTION_HALF_WIDTH:.1f} A, "
          f"contact exclude={contact_excl} atoms/side "
          f"(bulk atoms={int(bulk_mask_atoms.sum())} / "
          f"{int(bulk_mask_atoms.size)})")

    # Anderson mixing on phi (depth 5) breaks the small Picard limit-cycle
    # observed at the SCF fixed point and reduces the iteration count.
    poisson = PoissonFE3D(
        domain, Vspace, Qspace, translator,
        eps_face=1e-6, anderson_depth=5, contact_axis=contact_axis)
    alpha = alpha_from_density_scale(
        length_unit_m=1.0e-10, density_scale_m3=1.0e24)
    BC_L = BC_L_V / V0
    BC_R = None if poisson_right_neumann else BC_R_V / V0

    extra_dirichlet_bcs = ()
    if PHI_EXTENSION_BC:
        z_atoms_sorted = np.sort(translator.coords[:, contact_axis])
        # midpoint between atom (PHI_EXT_W - 1) and atom PHI_EXT_W
        # (works in mesh coordinates because translator.coords is mesh-local;
        #  the FEM domain is built in those same coordinates)
        z_clamp_L = 0.5 * (float(z_atoms_sorted[PHI_EXT_W - 1])
                           + float(z_atoms_sorted[PHI_EXT_W]))
        z_clamp_R = 0.5 * (float(z_atoms_sorted[-PHI_EXT_W])
                           + float(z_atoms_sorted[-PHI_EXT_W - 1]))
        ax = int(contact_axis)
        extra_dirichlet_bcs = (
            (lambda x, _ax=ax, _zL=z_clamp_L: x[_ax] <= _zL, BC_L),
        )
        if BC_R is not None:
            extra_dirichlet_bcs = extra_dirichlet_bcs + (
                (lambda x, _ax=ax, _zR=z_clamp_R: x[_ax] >= _zR, BC_R),
            )
        print(f"  PHI_EXTENSION_BC  : ON (W={PHI_EXT_W} atoms each side)")
        print(f"    clamp phi=BC_L for z<= {z_clamp_L:.3f}", end="")
        if BC_R is not None:
            print(f", clamp phi=BC_R for z>= {z_clamp_R:.3f}")
        else:
            print("  (right extension clamp OFF — Neumann face)")

    poisson.make_problem(alpha, EPS_R, BC_L, BC_R, prefix="pn_eq_",
                         extra_dirichlet_bcs=extra_dirichlet_bcs)
    if poisson_right_neumann:
        print(f"  Poisson BCs (V0)  : phi_L={BC_L:+.3f}, right=Neumann "
              f"(initial Vbi ref {Vbi:+.4f} V from contacts)")
    else:
        print(f"  Poisson BCs (V0)  : phi_L={BC_L:+.3f}, phi_R={BC_R:+.3f} "
              f"(={Vbi:+.4f} V)")
    print(f"  alpha             : {alpha:.4e}")

    poisson_data_dir = (
        DATA_DIR if (DATA_DIR / "rho_qatk_grid_eA3.npy").is_file()
        else (geom_fb if geom_fb is not None else DATA_DIR))

    # ------------------------------------------------------------------
    # 4. Initial guess
    # ------------------------------------------------------------------
    n_zero = np.zeros_like(NdNa_atom)
    n_zero_cells = np.zeros(translator.n_cells, dtype=np.float64)
    poisson.set_density_inputs(
        n_cells=n_zero_cells, p_cells=n_zero_cells, J_cells=n_zero_cells,
        rho_fixed_cells=NdNa_cells)
    if h_source == "ozaki_dm":
        poisson.set_phi_from_atom(
            phi_qatk_atom_V,
            atom_coords_ang + device.origin,
            axis=contact_axis,
            BC_L=BC_L,
            BC_R=BC_R,
        )
        poisson.enforce_dirichlet_values()
        poisson.reset_anderson()
        phi_atom_V_init = poisson.get_phi_atom() * V0
        print(f"  phi init          : QATK Ozaki warm-start, range "
              f"[{phi_atom_V_init.min():+.4f}, {phi_atom_V_init.max():+.4f}] V")
    else:
        poisson.phi.x.array[:] = 0.0
        poisson.enforce_dirichlet_values()
        poisson.reset_anderson()
        poisson.anderson_step(1.0, max_step=None)
        phi_atom_V_init = poisson.get_phi_atom() * V0
        print(f"  phi init          : Poisson(rho=NdNa) bootstrap, range "
              f"[{phi_atom_V_init.min():+.4f}, {phi_atom_V_init.max():+.4f}] V")

    # ------------------------------------------------------------------
    # 5. NEGF density callback (cached QATK Sigma, centered gauge)
    # ------------------------------------------------------------------
    sigma_bufs = {"L": qsigL, "R": qsigR}
    negf_pool = None

    def _restart_negf_pool():
        nonlocal negf_pool
        nw = clamp_workers(n_workers, n_k)
        if nw <= 1:
            if negf_pool is not None:
                negf_pool.shutdown(wait=True)
                negf_pool = None
            return
        if negf_pool is not None:
            negf_pool.shutdown(wait=True)
        negf_init = (
            H_bare_k, S_dev_k, sigma_bufs["L"], sigma_bufs["R"], cE, cw,
            oc.baseline_per_orbital, kweights,
        )
        negf_pool = ProcessPoolExecutor(
            max_workers=nw,
            initializer=_init_negf_ozaki_k_worker,
            initargs=negf_init,
        )

    _restart_negf_pool()

    def compute_density_negf(phi_orb_V):
        # Absolute QATK Sigma + delta gauge: H -= (phi - phi_qatk).
        # Legacy centered cache: H -= (phi - Vbi/2).
        # lead_bulk_scf / rebuilt Sancho: H -= phi (phi_H_ref_orb = 0).
        p = np.asarray(phi_orb_V, dtype=np.float64)
        ref = phi_H_ref_orb
        if isinstance(ref, np.ndarray):
            phi_orb_shift = (p - ref).astype(np.complex128)
        else:
            phi_orb_shift = (p - float(ref)).astype(np.complex128)
        n_orb = H_bare_k.shape[1]
        n_orb_acc = np.zeros(n_orb, dtype=np.float64)
        P_acc = (np.zeros((n_orb, n_orb), dtype=np.complex128)
                 if mode == "dm_spatial" else None)
        tasks = [(ik, phi_orb_shift) for ik in range(n_k)]
        if negf_pool is not None:
            worker = (negf_ozaki_k_dm_worker if mode == "dm_spatial"
                      else negf_ozaki_k_worker)
            for part in negf_pool.map(worker, tasks, chunksize=1):
                if mode == "dm_spatial":
                    n_part, P_part = part
                    n_orb_acc += n_part
                    P_acc += P_part
                else:
                    n_orb_acc += part
        elif mode == "dm_spatial":
            n_orb_acc, P_acc = kweighted_equilibrium_observables(
                H_bare_k, S_dev_k, kweights, phi_orb_shift,
                sigma_bufs["L"], sigma_bufs["R"], cE, cw,
                baseline_per_orbital=oc.baseline_per_orbital)
        else:
            for ik in range(n_k):
                H = H_bare_k[ik].astype(np.complex128).copy()
                diag = np.arange(H.shape[0])
                H[diag, diag] -= phi_orb_shift
                S = np.asarray(S_dev_k[ik], dtype=np.complex128)
                n_orb_k = upper_arc_equilibrium_population_recursive(
                    H, S,
                    sigma_fn=lambda *a, **kw_: (
                        _ for _ in ()).throw(RuntimeError("cache only")),
                    contour_E=cE,
                    contour_weights=cw,
                    eta=0.0,
                    population_model="mulliken",
                    SL_arc_cache=sigma_bufs["L"][ik],
                    SR_arc_cache=sigma_bufs["R"][ik],
                    hermitise=True,
                    baseline_per_orbital=oc.baseline_per_orbital,
                )
                n_orb_acc += float(kweights[ik]) * n_orb_k
        n_atom = 2.0 * n_orb_acc.reshape(n_atoms, opa).sum(axis=1)
        if EXTENSION_OVERWRITE:
            n_atom[:EXT_W] = n_lead_L_bulk
            n_atom[-EXT_W:] = n_lead_R_bulk
        out = {
            "n_atom": n_atom,
            "p_atom": np.zeros_like(n_atom),
            "J_atom": np.zeros_like(n_atom),
        }
        if mode == "dm_spatial":
            out["P_kw"] = P_acc
        return out

    # ------------------------------------------------------------------
    # 6. Poisson glue
    # ------------------------------------------------------------------
    history_density = {"n": []}

    def get_phi_orb():
        phi_atom_V = poisson.get_phi_atom() * V0
        return translator.atoms_to_orbitals(phi_atom_V)

    # ------------------------------------------------------------------
    # Mode-specific Poisson source builders
    # ------------------------------------------------------------------
    slater_zeta = float(args.slater_zeta)
    slater_n = int(args.slater_n)
    if mode == "slater":
        print(f"  Slater smear params  : zeta={slater_zeta:.3f} 1/A, "
              f"n_quantum={slater_n}")
        if args.slater_bond_charge:
            print("  Slater bond-charge  : ON (static QATK EDD residual)")

    if mode == "edd_injection":
        bond_charge_cells = _build_qatk_bond_charge_field(
            translator, poisson_data_dir, n_qatk_atom, n_neutral_atom,
            smear="gaussian")
    elif mode == "slater" and args.slater_bond_charge:
        bond_charge_cells = _build_qatk_bond_charge_field(
            translator, poisson_data_dir, n_qatk_atom, n_neutral_atom,
            smear="slater", slater_zeta=slater_zeta, slater_n=slater_n)
    else:
        bond_charge_cells = None

    dm_orb_weights = None
    dm_basis = None
    dm_mesh_cache = None
    if mode == "dm_spatial":
        from dm_spatial_rho import (
            DMSpatialMeshCache,
            default_slater_basis_params,
            load_calibration,
            _mesh_orbital_weights,
        )
        calib = load_calibration()
        dm_basis = (calib.scaled_basis(default_slater_basis_params())
                    if calib is not None else default_slater_basis_params())
        dm_orb_weights = _mesh_orbital_weights(
            translator, atom_coords_ang, basis=dm_basis, orbs_per_atom=opa)
        dm_mesh_cache = DMSpatialMeshCache.from_coords(atom_coords_ang)
        print(f"  DM spatial source   : variant={args.dm_spatial_variant} "
              f"(calibrated={calib is not None})")

    def set_poisson_inputs(density_dict):
        n_atom = np.asarray(density_dict["n_atom"], dtype=np.float64)
        n_input = n_atom - n_neutral_atom
        z = np.zeros_like(n_atom)
        poisson_mode = "gaussian" if mode == "edd_injection" else mode
        n_input_cells = electron_cells_for_poisson_mode(
            poisson_mode, translator, density_dict,
            n_neutral_atom=n_neutral_atom,
            data_dir=poisson_data_dir,
            atom_coords=atom_coords_ang,
            device_origin=device.origin,
            orbs_per_atom=opa,
            bond_charge_cells=bond_charge_cells,
            slater_zeta_per_A=slater_zeta,
            slater_n_quantum=slater_n,
            dm_orb_weights=dm_orb_weights,
            dm_basis=dm_basis,
            dm_mesh_cache=dm_mesh_cache,
            dm_spatial_variant=str(args.dm_spatial_variant),
        )
        z_cells = translator.atom_to_fem_density(z)
        poisson.set_density_inputs(
            n_cells=n_input_cells, p_cells=z_cells, J_cells=z_cells,
            rho_fixed_cells=NdNa_cells)
        history_density["n"].append(n_atom.copy())
        return float(np.max(np.abs(n_input[bulk_mask_atoms])))

    def solve_poisson_step(mix, max_step):
        residual, _ = poisson.anderson_step(mix, max_step=max_step)
        return float(residual)

    # ------------------------------------------------------------------
    # Adaptive-BC controller (self-contained Vbi).
    # ------------------------------------------------------------------
    # See silicon_pn_bias.py for the long-form motivation. Active only
    # when --vbi-source=lead_bulk_scf and --adaptive-bc.
    #
    # IMPORTANT (eq vs bias): the equilibrium driver builds qsigL/qsigR
    # via Sancho-Rubio at the INITIAL (BC_L_V, BC_R_V), and uses an
    # absolute-gauge (H -= phi*I, no delta convention). When BC_R adapts
    # we therefore have to rebuild qsigR at the new BC_R_V each time,
    # otherwise the right-lead self-energy stays at the old gauge and
    # the n_R_ext sensitivity is off by ~dBC. The rebuild is ~30 s and
    # we expect <10 BC updates per SCF.
    adapt_W_R = max(1, int(args.adaptive_bc_W))
    adapt_W_L = adapt_W_R
    adaptive_state = {
        "enabled": (vbi_source == "lead_bulk_scf"
                    and bool(args.adaptive_bc)),
        "BC_L_V": float(BC_L_V),
        "BC_R_V": float(BC_R_V),
        "BC_R_history": [float(BC_R_V)],
        "n_R_target": float(4.0 + NdNa_atom[-adapt_W_R:].mean()),
        "n_L_target": float(4.0 + NdNa_atom[:adapt_W_L].mean()),
        "tol_e_per_atom": float(args.adaptive_bc_tol),
        "K_gain_V_per_e": float(args.adaptive_bc_gain),
        "max_step_V_init": float(args.adaptive_bc_step_mV) * 1.0e-3,
        "max_step_V": float(args.adaptive_bc_step_mV) * 1.0e-3,
        "max_step_V_floor": 1.0e-3,
        "step_shrink_on_flip": 0.5,
        "prev_err_R": 0.0,
        "n_sign_flips": 0,
        # Limit-cycle lock; see silicon_pn_bias.py for details.
            # See silicon_pn_bias.py for rationale; allow more steps before
            # secant lock when closing the ~100 mV isolated-bulk gap.
            "lock_after_n_flips": 5,
        "lock_after_iter": int(args.adaptive_bc_lock_iter or 99999),
        "locked": False,
        "bracket_pos": None,
        "bracket_neg": None,
        "start_iter": int(args.adaptive_bc_start_iter),
        "W_R": adapt_W_R,
        "W_L": adapt_W_L,
    }
    if adaptive_state["enabled"]:
        print(f"  adaptive BC tgts  : "
              f"n_L_target={adaptive_state['n_L_target']:.6f}, "
              f"n_R_target={adaptive_state['n_R_target']:.6f}  e/atom")

    phi_coupled_W = max(1, int(args.adaptive_bc_W))
    phi_coupled_state = {
        "enabled": bool(args.phi_coupled_bc) and vbi_source == "qatk_ac",
        "BC_L_V": float(BC_L_V),
        "BC_R_V": float(BC_R_V),
        "W": phi_coupled_W,
        "mix": float(args.phi_coupled_bc_mix),
        "rebuild_thr_V": float(args.phi_coupled_bc_rebuild_mV) * 1.0e-3,
        "BC_R_history": [float(BC_R_V)],
    }
    if phi_coupled_state["enabled"]:
        print(f"  phi-coupled BC    : ON  (W={phi_coupled_W}, "
              f"mix={phi_coupled_state['mix']:.2f}, "
              f"Σ rebuild if |dBC|>="
              f"{phi_coupled_state['rebuild_thr_V']*1000:.1f} mV)")

    _clamp_axis = int(contact_axis)

    def _extension_bcs(bc_l_v0, bc_r_v0):
        extra_local = (
            (lambda x, _ax=_clamp_axis, _zL=z_clamp_L:
                x[_ax] <= _zL, bc_l_v0),
        )
        if bc_r_v0 is not None:
            extra_local = extra_local + (
                (lambda x, _ax=_clamp_axis, _zR=z_clamp_R:
                    x[_ax] >= _zR, bc_r_v0),
            )
        return extra_local

    def _update_poisson_bcs(new_BC_L_V, new_BC_R_V):
        new_BC_L = new_BC_L_V / V0
        new_BC_R = None if poisson_right_neumann else new_BC_R_V / V0
        extra_local = ()
        if PHI_EXTENSION_BC:
            extra_local = _extension_bcs(new_BC_L, new_BC_R)
        poisson.make_problem(
            alpha, EPS_R, new_BC_L, new_BC_R, prefix="pn_eq_",
            extra_dirichlet_bcs=extra_local)
        poisson.enforce_dirichlet_values()
        poisson.reset_anderson()

    def _measured_vbi_from_phi(W=None):
        W = max(1, int(W or adapt_W_R))
        phi_atom_V = poisson.get_phi_atom() * V0
        return float(np.mean(phi_atom_V[-W:]) - np.mean(phi_atom_V[:W]))

    def _live_vbi():
        if poisson_right_neumann:
            return _measured_vbi_from_phi()
        if adaptive_state["enabled"]:
            return float(adaptive_state["BC_R_V"] - adaptive_state["BC_L_V"])
        if phi_coupled_state["enabled"]:
            return float(phi_coupled_state["BC_R_V"] - phi_coupled_state["BC_L_V"])
        return float(Vbi)

    base_iter_cb = _make_iter_callback(
        poisson, translator, contact_axis, NdNa_atom,
        phi_qatk_atom_V, n_qatk_atom,
        _live_vbi if (adaptive_state["enabled"]
                      or phi_coupled_state["enabled"]
                      or poisson_right_neumann) else Vbi,
        phi_gauge_offset_V=BC_L_V,
        iter_dir=iter_plot_dir,
        plot_every_iter=bool(args.plot_iters))

    def iter_cb(state):
        nonlocal qsigR, BC_R_V, Vbi
        base_iter_cb(state)
        it = int(state.get("iter") or 0)

        if phi_coupled_state["enabled"]:
            phi_atom_V = poisson.get_phi_atom() * V0
            W = phi_coupled_state["W"]
            phi_L_ext = float(np.mean(phi_atom_V[:W]))
            phi_R_ext = float(np.mean(phi_atom_V[-W:]))
            BC_R_meas = phi_R_ext - phi_L_ext
            mix = phi_coupled_state["mix"]
            BC_R_old = phi_coupled_state["BC_R_V"]
            BC_R_new = (1.0 - mix) * BC_R_old + mix * BC_R_meas
            dBC = BC_R_new - BC_R_old
            if abs(dBC) >= 1.0e-6:
                print(f"    [phi-coupled BC] iter {it}: "
                      f"phi_ext L={phi_L_ext:+.4f} R={phi_R_ext:+.4f} V  "
                      f"BC_R: {BC_R_old:+.5f} -> {BC_R_new:+.5f} V  "
                      f"(Vbi {_live_vbi():+.5f} -> "
                      f"{(BC_R_new - phi_coupled_state['BC_L_V']):+.5f} V)")
                _update_poisson_bcs(phi_coupled_state["BC_L_V"], BC_R_new)
                if abs(dBC) >= phi_coupled_state["rebuild_thr_V"]:
                    t_sig = time.time()
                    qsigR = _build_sigma(
                        lb["blocks_R"], BC_R_new, side="R")
                    sigma_bufs["R"] = qsigR
                    _restart_negf_pool()
                    print(f"    [phi-coupled BC]   rebuilt Σ_R "
                          f"({time.time()-t_sig:.1f} s)")
                phi_coupled_state["BC_R_V"] = BC_R_new
                phi_coupled_state["BC_R_history"].append(BC_R_new)
                BC_R_V = BC_R_new
                Vbi = BC_R_new - phi_coupled_state["BC_L_V"]
            return

        if not adaptive_state["enabled"]:
            return
        if it < adaptive_state["start_iter"]:
            return
        if adaptive_state["locked"]:
            return
        density = state.get("density")
        n_arr = (np.asarray(density.get("n_atom"), dtype=float)
                 if density and density.get("n_atom") is not None
                 else None)
        if n_arr is None:
            return
        W_R = adaptive_state["W_R"]
        n_R_ext = float(n_arr[-W_R:].mean())
        err_R = n_R_ext - adaptive_state["n_R_target"]
        W_L = adaptive_state["W_L"]
        n_L_ext = float(n_arr[:W_L].mean())
        err_L = n_L_ext - adaptive_state["n_L_target"]
        cur_BC = adaptive_state["BC_R_V"]
        if err_R > 0.0:
            adaptive_state["bracket_pos"] = (cur_BC, err_R)
        elif err_R < 0.0:
            adaptive_state["bracket_neg"] = (cur_BC, err_R)
        if abs(err_R) < adaptive_state["tol_e_per_atom"]:
            print(f"    [adaptive BC] iter {it}: |err_R|="
                  f"{abs(err_R)*1000:.3f} me/atom  <= tol "
                  f"{adaptive_state['tol_e_per_atom']*1000:.3f} -> "
                  f"BC_R FROZEN at {adaptive_state['BC_R_V']:+.5f} V "
                  f"(Vbi={_live_vbi():+.5f} V)")
            adaptive_state["prev_err_R"] = err_R
            return
        # Sign-flip detection: see silicon_pn_bias.py for rationale.
        prev = float(adaptive_state.get("prev_err_R") or 0.0)
        if (prev != 0.0) and (np.sign(err_R) != np.sign(prev)):
            new_cap = max(
                adaptive_state["max_step_V"]
                * adaptive_state["step_shrink_on_flip"],
                adaptive_state["max_step_V_floor"])
            adaptive_state["max_step_V"] = new_cap
            adaptive_state["n_sign_flips"] = (
                int(adaptive_state.get("n_sign_flips") or 0) + 1)
            print(f"    [adaptive BC]   sign flip #"
                  f"{adaptive_state['n_sign_flips']} -> "
                  f"shrink cap to {new_cap*1000:.2f} mV")
        # Limit-cycle lock via secant interpolation.
        if (adaptive_state["n_sign_flips"]
                >= adaptive_state["lock_after_n_flips"]
                or it >= adaptive_state["lock_after_iter"]) \
           and (adaptive_state["bracket_pos"] is not None
                and adaptive_state["bracket_neg"] is not None):
            BC_p, err_p = adaptive_state["bracket_pos"]
            BC_n, err_n = adaptive_state["bracket_neg"]
            BC_lock = float(
                BC_p + (0.0 - err_p) * (BC_n - BC_p) / (err_n - err_p))
            BC_R_old = cur_BC
            print(f"    [adaptive BC] iter {it}: LIMIT-CYCLE LOCK after "
                  f"{adaptive_state['n_sign_flips']} sign flips -> "
                  f"secant BC_R = {BC_lock:+.5f} V "
                  f"(brackets: BC_p={BC_p:+.5f}, err_p={err_p*1000:+.3f}; "
                  f"BC_n={BC_n:+.5f}, err_n={err_n*1000:+.3f})")
            print(f"    [adaptive BC]   BC_R: {BC_R_old:+.5f} -> "
                  f"{BC_lock:+.5f} V "
                  f"(Vbi locked at "
                  f"{(BC_lock - adaptive_state['BC_L_V']):+.5f} V)")
            _update_poisson_bcs(adaptive_state["BC_L_V"], BC_lock)
            t_sig = time.time()
            qsigR = _build_sigma(lb["blocks_R"], BC_lock, side="R")
            sigma_bufs["R"] = qsigR
            _restart_negf_pool()
            print(f"    [adaptive BC]   rebuilt Σ_R at locked BC_R "
                  f"({time.time()-t_sig:.1f} s)")
            adaptive_state["BC_R_V"] = BC_lock
            adaptive_state["BC_R_history"].append(BC_lock)
            adaptive_state["prev_err_R"] = err_R
            adaptive_state["locked"] = True
            return
        K = adaptive_state["K_gain_V_per_e"]
        cap = adaptive_state["max_step_V"]
        dBC = -K * err_R
        dBC = float(max(min(dBC, cap), -cap))
        BC_R_old = adaptive_state["BC_R_V"]
        BC_R_new = BC_R_old + dBC
        print(f"    [adaptive BC] iter {it}: "
              f"n_R_ext={n_R_ext:.6f}  tgt={adaptive_state['n_R_target']:.6f}  "
              f"err_R={err_R*1000:+.3f} me/atom  "
              f"(diag err_L={err_L*1000:+.3f})  "
              f"cap={cap*1000:.1f} mV  "
              f"dBC_R={dBC*1000:+.2f} mV  "
              f"BC_R: {BC_R_old:+.5f} -> {BC_R_new:+.5f} V  "
              f"(Vbi: {(BC_R_old - adaptive_state['BC_L_V']):+.4f} -> "
              f"{(BC_R_new - adaptive_state['BC_L_V']):+.4f} V)")
        _update_poisson_bcs(adaptive_state["BC_L_V"], BC_R_new)
        # Rebuild the right-lead Sancho-Rubio Sigma at the new gauge.
        # qsigL stays valid because BC_L is frozen (defines the gauge).
        t_sig = time.time()
        qsigR = _build_sigma(lb["blocks_R"], BC_R_new, side="R")
        sigma_bufs["R"] = qsigR
        _restart_negf_pool()
        print(f"    [adaptive BC]   rebuilt Σ_R at new BC_R "
              f"({time.time()-t_sig:.1f} s)")
        adaptive_state["BC_R_V"] = BC_R_new
        adaptive_state["BC_R_history"].append(BC_R_new)
        adaptive_state["prev_err_R"] = err_R

    # ------------------------------------------------------------------
    # 7. SCF
    # ------------------------------------------------------------------
    # |rho|_bulk plateaus at ~2e-4 e/atom (the intrinsic NEGF systematic
    # offset of the cached QATK Sigma, measured in
    # diagnostics/probe_boundary_artifact.py Test A).  A tighter
    # charge_tol than that would never trigger and is unphysical here.
    config = SCFConfig(
        mix=0.2,
        max_iter=int(args.max_iter),
        tol=1.0e-3,
        charge_tol=float(args.charge_tol),
        verbose=True,
        adaptive_mix=False,
        density_mix=0.3,
        density_min_mix=0.05,
        density_mix_shrink=1.0,
        max_phi_step=2.0,
        min_phi_step=1.0e-3,
        trust_shrink=1.0,
        trust_growth=1.0,
        reject_grow_factor=1.0e9,
    )
    print(
        f"\n  SCF settings      : mix={config.mix:.2f}, "
        f"density_mix={config.density_mix:.2f}, max_iter={config.max_iter}, "
        f"tol={config.tol:.0e}, charge_tol={config.charge_tol:.0e}, "
        f"max_phi_step={config.max_phi_step}, anderson_depth=0\n")

    t0 = time.time()
    history = run_negf_poisson_scf(
        config,
        get_phi_orb=get_phi_orb,
        compute_density=compute_density_negf,
        set_poisson_inputs=set_poisson_inputs,
        solve_poisson_step=solve_poisson_step,
        apply_density=None,
        iter_callback=iter_cb,
    )
    elapsed = time.time() - t0
    print(f"\n  SCF total time    : {elapsed:.1f}s "
          f"({len(history['residual'])} iters)")

    # Fold the converged adaptive-BC value into the diagnostic Vbi.
    if adaptive_state["enabled"]:
        Vbi = float(adaptive_state["BC_R_V"] - adaptive_state["BC_L_V"])
        BC_R_V = float(adaptive_state["BC_R_V"])
        bc_hist = adaptive_state["BC_R_history"]
        n_iter_BC = len(bc_hist)
        net_dBC_mV = (bc_hist[-1] - bc_hist[0]) * 1000.0
        gap_mV = (Vbi - Vbi_qatk) * 1000.0
        print(f"\n  adaptive BC final : "
              f"BC_R_V = {BC_R_V:+.5f} V   "
              f"Vbi_adapted = {Vbi:+.5f} V")
        print(f"                      "
              f"BC_R history ({n_iter_BC} updates incl. init): "
              f"{bc_hist[0]:+.4f} -> {bc_hist[-1]:+.4f} V "
              f"(net dBC = {net_dBC_mV:+.2f} mV)")
        print(f"                      "
              f"Vbi_adapted - Vbi_qatk = {gap_mV:+.2f} mV "
              f"(target: ~0 mV)")
    elif phi_coupled_state["enabled"]:
        Vbi = float(phi_coupled_state["BC_R_V"] - phi_coupled_state["BC_L_V"])
        BC_R_V = float(phi_coupled_state["BC_R_V"])
        bc_hist = phi_coupled_state["BC_R_history"]
        net_dBC_mV = (bc_hist[-1] - bc_hist[0]) * 1000.0
        gap_mV = (Vbi - Vbi_qatk) * 1000.0
        print(f"\n  phi-coupled final : "
              f"BC_R_V = {BC_R_V:+.5f} V   Vbi_C = {Vbi:+.5f} V")
        print(f"                      "
              f"BC_R history ({len(bc_hist)} updates incl. init): "
              f"{bc_hist[0]:+.4f} -> {bc_hist[-1]:+.4f} V "
              f"(net dBC = {net_dBC_mV:+.2f} mV)")
        print(f"                      "
              f"Vbi_C - Vbi_qatk = {gap_mV:+.2f} mV "
              f"(QATK step C target)")
    elif poisson_right_neumann:
        Vbi = _measured_vbi_from_phi()
        phi_atom_V_meas = poisson.get_phi_atom() * V0
        W = adapt_W_R
        phi_R_ext = float(np.mean(phi_atom_V_meas[-W:]))
        gap_mV = (Vbi - Vbi_qatk) * 1000.0
        print(f"\n  Neumann right final: phi_R_ext = {phi_R_ext:+.5f} V  "
              f"Vbi_measured = {Vbi:+.5f} V")
        print(f"                      "
              f"Vbi_measured - Vbi_qatk = {gap_mV:+.2f} mV")

    # ------------------------------------------------------------------
    # 8. Final comparison plot + npz
    # ------------------------------------------------------------------
    phi_atom_V = poisson.get_phi_atom() * V0
    n_atom_final = (history_density["n"][-1]
                    if history_density["n"] else None)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.4, 1]))
    z_atom = translator.coords[:, contact_axis]
    order = np.argsort(z_atom)

    # Plot Berkeley's phi shifted to QATK's phi_L=0 gauge for overlay.
    phi_plot_legacy = phi_atom_V - float(BC_L_V)

    ax = axes[0]
    ax.plot(z_atom[order], phi_qatk_atom_V[order], 'k-', lw=1.6,
            alpha=0.7, label='QATK')
    ax.plot(z_atom[order], phi_plot_legacy[order], 'C2.-', ms=3,
            label=f'Berkeley SCF (shifted by {-BC_L_V*1000:+.1f} mV '
                  f'to QATK gauge)')
    ax.axhline(0.0, color='C0', ls=':', alpha=0.5)
    ax.axhline(Vbi, color='C3', ls=':', alpha=0.5,
               label=f'Berkeley Vbi={Vbi:.4f} V')
    ax.axhline(Vbi_qatk, color='C7', ls=':', alpha=0.5,
               label=f'QATK Vbi={Vbi_qatk:.4f} V')
    ax.set_ylabel(r"$\phi$ (V)")
    ax.set_title(f"Final phi(z): Berkeley equilibrium SCF vs QATK "
                 f"(vbi-source={vbi_source}, mode={mode})")
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=8)

    if n_atom_final is not None:
        ax = axes[1]
        ax.plot(z_atom[order], n_qatk_atom[order], 'k-', lw=1.6,
                alpha=0.7, label='QATK Mulliken')
        ax.plot(z_atom[order], n_atom_final[order], 'C0.-', ms=3,
                label='Berkeley SCF Mulliken')
        err_me = (n_atom_final - n_qatk_atom) * 1000.0
        ax.text(0.02, 0.95,
                f"max|n - n_QATK| = {np.max(np.abs(err_me)):.2f} me/atom\n"
                f"sum n = {n_atom_final.sum():.4f} "
                f"(target {n_qatk_atom.sum():.4f})",
                transform=ax.transAxes, fontsize=9, va='top',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
        ax.set_xlabel("z (A)")
        ax.set_ylabel(r"$n$ (e/atom)")
        ax.grid(alpha=0.3)
        ax.legend(loc='best', fontsize=9)
    fig.tight_layout()
    final_png = PLOT_DIR / "scf_final.png"
    fig.savefig(final_png, dpi=140)
    plt.close(fig)
    print(f"  Final comparison plot -> {final_png}")

    final_npz = PLOT_DIR / "scf_final.npz"
    np.savez(
        final_npz,
        phi_atom_V=phi_atom_V,
        n_atom=(n_atom_final if n_atom_final is not None
                else np.zeros_like(phi_atom_V)),
        phi_qatk=phi_qatk_atom_V,
        n_qatk=n_qatk_atom,
        NdNa_atom=NdNa_atom,
        z_atom=z_atom,
        residual_history=np.asarray(history["residual"]),
        charge_history=np.asarray(history.get("charge", [])),
        poisson_right_bc=str(args.poisson_right_bc),
    )
    print(f"  Final npz             -> {final_npz}")

    # ------------------------------------------------------------------
    # 9. Unique-name persistent plots: band diagram + phi(z),n(z)
    # ------------------------------------------------------------------
    kres_for_bands = lead_principal_layer_blocks_kresolved(data)
    if kres_for_bands is None:
        raise SystemExit(
            "bulk-band-edge plot needs k-resolved lead blocks; the "
            "dataset is missing the transverse-BZ k-grid.")
    blocks_dict, _ = kres_for_bands
    H00_L_k, H01_L_k, _H10_L_k, S00_L_k, S01_L_k, _S10_L_k = blocks_dict["L"]
    E_V_bulk, E_C_bulk = _bulk_band_edges_from_lead(
        H00_L_k, H01_L_k, S00_L_k, S01_L_k, Ef, n_kz=64)
    print(f"\n  Bulk band edges (lead-bulk gauge, full 3-D BZ scan, "
          f"n_kz=64):")
    print(f"    E_V_bulk = {E_V_bulk:+.4f} eV")
    print(f"    E_C_bulk = {E_C_bulk:+.4f} eV")
    print(f"    E_g      = {E_C_bulk - E_V_bulk:.4f} eV "
          f"(transverse k-grid set by QATK export)")

    n_for_save = (n_atom_final if n_atom_final is not None
                  else np.zeros_like(phi_atom_V))
    # In lead_bulk_scf mode Berkeley's phi runs in the absolute gauge with
    # phi(L) = BC_L_V (~ -0.6 V for p-type bulk-LCN). To overlay against
    # QATK (which is in the phi_L=0 gauge), shift Berkeley's phi by
    # -BC_L_V before plotting -- the *shape* is what we want to compare.
    # In qatk mode BC_L_V = 0, so this is a no-op.
    phi_atom_V_qatk_gauge = phi_atom_V - float(BC_L_V)
    _save_unique_plots(
        tag=tag, mode=f"{mode} | vbi={vbi_source}", label=label,
        phi_atom_V=phi_atom_V_qatk_gauge, n_atom=n_for_save,
        n_qatk_atom=n_qatk_atom, phi_qatk_atom_V=phi_qatk_atom_V,
        NdNa_atom=NdNa_atom, z_atom=z_atom,
        Ef=Ef, Vbi=Vbi, E_V_bulk=E_V_bulk, E_C_bulk=E_C_bulk,
        residual_history=history["residual"],
        charge_history=history.get("charge", []),
        plot_dir=PLOT_DIR,
    )
    if vbi_source == "lead_bulk_scf":
        print(f"\n  NOTE: Berkeley's lead-bulk SCF gives "
              f"Vbi_self = {Vbi:+.4f} V vs QATK Vbi = {Vbi_qatk:+.4f} V "
              f"(diff = {(Vbi - Vbi_qatk)*1000:+.1f} mV).")
        print(f"        The phi(z) plot shows Berkeley shifted to the "
              f"phi_L=0 gauge for visual overlay; the shape and the "
              f"larger Vbi_self are Berkeley's standalone result.")


if __name__ == "__main__":
    main()
