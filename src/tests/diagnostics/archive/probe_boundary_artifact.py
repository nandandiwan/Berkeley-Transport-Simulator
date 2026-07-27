"""
Boundary-artifact root-cause probes (Tests A and D from the plan).

We run NEGF at QATK's converged phi (so SCF noise is excluded) for:

  Test A: Berkeley Sancho-Rubio Sigma vs cached QATK Sigma
          -- isolates whether the spike on atom 0 / atom -1 is a
          property of the cached QATK Sigma or of Berkeley's NEGF
          machinery (RGF, Mulliken, contour).

  Test D: per-orbital n_orb breakdown for the first/last 16 atoms
          -- shows whether the spike lives in s-orbitals,
          p-orbitals, or d-orbitals, narrowing the source.

Results: two PNGs in device_sims/diagnostics/.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import tests._paths  # noqa: F401
ROOT = tests._paths.ROOT
# path: tests._paths

from energy_integration import OzakiContour
from lead_self_energy import SanchoRubioLead
from negf_functions import KT
from negf_si import upper_arc_equilibrium_population_recursive
from si_data import (
    lead_principal_layer_blocks_kresolved,
    load_pn_junction_data,
)

DATA_DIR = ROOT / "data" / "TB_pn_junction_2e19"
SHIFT_DIR = Path("/tmp/qatk_sigma_centered_shift/run")
OUT_DIR = ROOT / "tests" / "diagnostics"


def compute_density(H_dev_k, S_dev_k, kweights, sigma_L_per_k_or_fn,
                    sigma_R_per_k_or_fn, contour_E, contour_weights,
                    phi_orb_cen, baseline_per_orbital, *, mode="cache",
                    side_L="left", side_R="right", n_lead=80,
                    return_per_orb=False):
    """Compute per-atom (and optionally per-orbital) Mulliken n.

    mode="cache"   -> sigma_*_per_k_or_fn is shape (n_k, n_pts, n_lead, n_lead)
    mode="sancho"  -> sigma_*_per_k_or_fn is a list of SanchoRubioLead objects
    """
    n_k = H_dev_k.shape[0]
    n_orb_dev = H_dev_k.shape[1]
    n_orb_acc = np.zeros(n_orb_dev, dtype=np.float64)

    for ik in range(n_k):
        H = H_dev_k[ik].astype(np.complex128).copy()
        diag = np.arange(H.shape[0])
        H[diag, diag] -= phi_orb_cen
        S = np.asarray(S_dev_k[ik], dtype=np.complex128)
        if mode == "cache":
            SL_arc = sigma_L_per_k_or_fn[ik]
            SR_arc = sigma_R_per_k_or_fn[ik]
        else:
            slL = sigma_L_per_k_or_fn[ik]
            slR = sigma_R_per_k_or_fn[ik]
            SL_arc = np.array(
                [slL.self_energy(z, side=side_L) for z in contour_E])
            SR_arc = np.array(
                [slR.self_energy(z, side=side_R) for z in contour_E])
        n_orb_k = upper_arc_equilibrium_population_recursive(
            H, S,
            sigma_fn=lambda *a, **kw_: (
                _ for _ in ()).throw(RuntimeError("cache only")),
            contour_E=contour_E,
            contour_weights=contour_weights,
            eta=0.0,
            population_model="mulliken",
            SL_arc_cache=SL_arc,
            SR_arc_cache=SR_arc,
            hermitise=True,
            baseline_per_orbital=baseline_per_orbital,
        )
        n_orb_acc += float(kweights[ik]) * n_orb_k

    n_orb_full = 2.0 * n_orb_acc
    n_atom = n_orb_full.reshape(-1, 10).sum(axis=1)
    if return_per_orb:
        return n_atom, n_orb_full
    return n_atom


def main():
    print("=" * 72)
    print("Boundary-artifact root-cause probes (Tests A + D)")
    print("=" * 72)

    data = load_pn_junction_data(str(DATA_DIR))
    Vbi = float(data.metadata["Vbi_qatk_V"])
    Ef = float(data.metadata["fermi_level_eV"])
    n_lead = int(data.metadata["n_lead_orbitals"])
    opa = int(data.orbs_per_atom or 10)

    H_dev_k = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev_k = np.load(DATA_DIR / "S_device_kstack.npy")
    kweights = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    n_atoms = H_dev_k.shape[1] // opa
    n_k = H_dev_k.shape[0]
    print(f"  N_orb={H_dev_k.shape[1]}, n_atoms={n_atoms}, opa={opa}, "
          f"n_lead={n_lead}, n_k={n_k}")
    print(f"  Vbi={Vbi:+.4f} V, Ef={Ef:+.4f} eV, kT={KT*1e3:.4f} meV")

    n_qatk_atom = np.load(DATA_DIR / "mulliken_qatk_per_atom.npy")
    phi_qatk_atom_V = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    phi_orb_qatk = np.repeat(phi_qatk_atom_V, opa)
    phi_orb_cen = (phi_orb_qatk - 0.5 * Vbi).astype(np.complex128)

    # --- Cached QATK Sigma -------------------------------------------
    qsigL = np.load(SHIFT_DIR / "qatk_sigma_L.npy")
    qsigR = np.load(SHIFT_DIR / "qatk_sigma_R.npy")
    qsig_E = np.load(SHIFT_DIR / "qatk_sigma_contour_E.npy")
    print(f"  cached QATK Sigma : qsigL={qsigL.shape}, "
          f"contour_E[0]={qsig_E[0]:.3f}+{qsig_E[0].imag:.3f}j")

    # --- Build Ozaki contour matching the cache ----------------------
    # NB: the SCF uses mu=Ef (absolute) for the contour, while the
    # cache was computed at gauge-shifted poles qE_shift = cE - Vbi/2.
    # NEGF is evaluated at z=cE[i] but reads Sigma from the cache
    # entry at index i (which was computed at z'=qE_shift[i]); the
    # gauge shift sits inside the Sigma evaluation, not in cE.
    n_poles = qsigL.shape[1]
    oc = OzakiContour(mu=Ef, kT=KT, n_poles=n_poles)
    cE, cw = oc.points_and_weights()
    # sanity: cache poles must be cE - Vbi/2 (matches the SCF check).
    delta = np.max(np.abs((cE - 0.5 * Vbi) - qsig_E))
    print(f"  Ozaki M={n_poles}, mu={Ef:.4f}, "
          f"|cE - Vbi/2 - qsig_E|max = {delta:.3e}")

    # --- Berkeley Sancho-Rubio leads ---------------------------------
    kres = lead_principal_layer_blocks_kresolved(data)
    if kres is None:
        raise SystemExit("metadata missing k-resolved lead PL blocks")
    kres_blocks, kw_lead = kres
    H00_L, H01_L, H10_L, S00_L, S01_L, S10_L = kres_blocks["L"]
    H00_R, H01_R, H10_R, S00_R, S01_R, S10_R = kres_blocks["R"]
    print(f"  lead PL blocks    : H00_L={H00_L.shape}, H01_L={H01_L.shape}")
    if not np.allclose(kweights, kw_lead):
        print("    WARNING: kweights from device vs lead disagree")

    # Apply gauge shift to the lead H00/H01 (centered gauge: lead bulks
    # at -Vbi/2, +Vbi/2).
    sL_objs = []
    sR_objs = []
    for ik in range(n_k):
        H00L = H00_L[ik].astype(np.complex128).copy()
        H00L[np.arange(H00L.shape[0]), np.arange(H00L.shape[0])] += 0.5 * Vbi
        H00R = H00_R[ik].astype(np.complex128).copy()
        H00R[np.arange(H00R.shape[0]), np.arange(H00R.shape[0])] -= 0.5 * Vbi
        sL_objs.append(SanchoRubioLead(
            H00=H00L, H01=H01_L[ik],
            S00=S00_L[ik], S01=S01_L[ik]))
        sR_objs.append(SanchoRubioLead(
            H00=H00R, H01=H01_R[ik],
            S00=S00_R[ik], S01=S01_R[ik]))

    # --- Test A: cache vs Sancho ------------------------------------
    print("\nTest A: NEGF at QATK phi with cached QATK Sigma vs Berkeley SR")
    t0 = time.time()
    n_cache = compute_density(
        H_dev_k, S_dev_k, kweights, qsigL, qsigR, cE, cw,
        phi_orb_cen, oc.baseline_per_orbital, mode="cache")
    print(f"  cached QATK Sigma : {time.time() - t0:5.1f}s  "
          f"sum={n_cache.sum():.4f}")

    t0 = time.time()
    n_sr, n_orb_sr = compute_density(
        H_dev_k, S_dev_k, kweights, sL_objs, sR_objs, cE, cw,
        phi_orb_cen, oc.baseline_per_orbital,
        mode="sancho", side_L="left", side_R="right",
        n_lead=n_lead, return_per_orb=True)
    print(f"  Berkeley SR Sigma : {time.time() - t0:5.1f}s  "
          f"sum={n_sr.sum():.4f}")

    # --- Plot Test A -------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.4, 1]))
    z = np.arange(n_atoms)
    ax = axes[0]
    ax.plot(z, (n_qatk_atom - 4) * 1000, 'k-', lw=2.0, alpha=0.8,
            label='QATK reference (n - 4)')
    ax.plot(z, (n_cache - 4) * 1000, 'C2.-', ms=4,
            label='cached QATK Sigma (Berkeley NEGF)')
    ax.plot(z, (n_sr - 4) * 1000, 'C0.-', ms=4,
            label='Berkeley SR Sigma (Berkeley NEGF)')
    ax.set_ylabel(r'$n - 4$ (me/atom)')
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=9)
    ax.set_title("Test A: at QATK phi, does the boundary spike depend "
                 "on Sigma source?")
    # left zoom
    ax2 = axes[1]
    err_cache = (n_cache - n_qatk_atom) * 1000
    err_sr = (n_sr - n_qatk_atom) * 1000
    ax2.plot(z, err_cache, 'C2.-', ms=4, label='cache - QATK ref')
    ax2.plot(z, err_sr, 'C0.-', ms=4, label='SR    - QATK ref')
    ax2.axhline(0.0, color='k', ls=':', alpha=0.4)
    ax2.set_xlabel('atom index')
    ax2.set_ylabel(r'$n_{\rm Berk} - n_{\rm QATK}$ (me/atom)')
    ax2.grid(alpha=0.3)
    ax2.legend(loc='best', fontsize=9)
    fig.tight_layout()
    out_A = OUT_DIR / "probe_boundary_testA_sigma_source.png"
    fig.savefig(out_A, dpi=120)
    plt.close(fig)
    print(f"  saved -> {out_A}")

    # --- Print numerical summary for boundary atoms -----------------
    edge_atoms = list(range(8)) + list(range(n_atoms - 8, n_atoms))
    print(f"\n  Edge-atom Mulliken (me/atom = (n - 4) * 1000):")
    print(f"  {'a':>4s} {'QATK':>10s} {'cache':>10s} {'SR':>10s} "
          f"{'cache_err':>11s} {'SR_err':>11s}")
    for a in edge_atoms:
        print(f"  {a:>4d} {(n_qatk_atom[a]-4)*1e3:>10.3f} "
              f"{(n_cache[a]-4)*1e3:>10.3f} {(n_sr[a]-4)*1e3:>10.3f} "
              f"{(n_cache[a]-n_qatk_atom[a])*1e3:>+11.3f} "
              f"{(n_sr[a]-n_qatk_atom[a])*1e3:>+11.3f}")

    # --- Test D: per-orbital n_orb for first/last 16 atoms ---------
    print("\nTest D: per-orbital n_orb decomposition (Berkeley SR Sigma)")
    # shape (n_atoms, opa). orb 0 = s, orbs 1-3 = p, orbs 4-8 = d, orb 9 = s*
    n_orb_per_atom = n_orb_sr.reshape(n_atoms, opa)

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=False)
    ax = axes[0]
    edge_L = np.arange(16)
    labels = ['s', 'px', 'py', 'pz', 'dxy', 'dyz', 'dzx', 'dx2y2', 'dz2', 's*']
    bottom = np.zeros(16)
    for io in range(opa):
        ax.bar(edge_L, n_orb_per_atom[edge_L, io], bottom=bottom,
               label=f'orb {io} ({labels[io]})')
        bottom += n_orb_per_atom[edge_L, io]
    ax.axhline(2.0, color='k', ls='--', alpha=0.5, label='neutral (2 e/spin)')
    ax.set_xlabel('atom index (L edge)')
    ax.set_ylabel(r'$n_{\rm orb}$ (per spin) summed up to orb $i$')
    ax.set_title('Test D: per-orbital Mulliken stack, atoms 0-15 (L edge)')
    ax.legend(loc='upper right', fontsize=7, ncol=2)
    ax.grid(alpha=0.3)

    ax = axes[1]
    edge_R = np.arange(n_atoms - 16, n_atoms)
    bottom = np.zeros(16)
    for io in range(opa):
        ax.bar(np.arange(16), n_orb_per_atom[edge_R, io], bottom=bottom,
               label=f'orb {io} ({labels[io]})')
        bottom += n_orb_per_atom[edge_R, io]
    ax.axhline(2.0, color='k', ls='--', alpha=0.5)
    ax.set_xlabel('atom index (R edge, last 16)')
    ax.set_ylabel(r'$n_{\rm orb}$ (per spin) cumulative')
    ax.set_xticks(np.arange(16))
    ax.set_xticklabels([str(i) for i in edge_R], rotation=0, fontsize=8)
    ax.set_title('Test D: per-orbital Mulliken stack, last 16 atoms (R edge)')
    ax.legend(loc='upper right', fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_D = OUT_DIR / "probe_boundary_testD_per_orbital.png"
    fig.savefig(out_D, dpi=120)
    plt.close(fig)
    print(f"  saved -> {out_D}")

    # Diff plot of per-orbital deviation from atom-7 (clean interior reference)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    n_ref_L = n_orb_per_atom[7]   # atom 7 (clean interior, L lead extension)
    n_ref_R = n_orb_per_atom[n_atoms - 8]  # symmetric on R
    width = 0.16
    x = np.arange(opa)
    ax = axes[0]
    for j, a in enumerate([0, 1, 2, 3, 7]):
        ax.bar(x + j * width,
               (n_orb_per_atom[a] - n_ref_L) * 1000,
               width=width, label=f'atom {a}')
    ax.axhline(0.0, color='k', ls=':', alpha=0.5)
    ax.set_xlabel('orbital index')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20)
    ax.set_ylabel(r'$n_{\rm orb}({\rm atom}) - n_{\rm orb}(7)$ (me / spin)')
    ax.set_title('L edge: deviation from interior atom 7')
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=8)

    ax = axes[1]
    R_atoms_pick = [n_atoms - 1, n_atoms - 2, n_atoms - 3, n_atoms - 4,
                    n_atoms - 8]
    for j, a in enumerate(R_atoms_pick):
        ax.bar(x + j * width,
               (n_orb_per_atom[a] - n_ref_R) * 1000,
               width=width, label=f'atom {a}')
    ax.axhline(0.0, color='k', ls=':', alpha=0.5)
    ax.set_xlabel('orbital index')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20)
    ax.set_ylabel(r'$n_{\rm orb}({\rm atom}) - n_{\rm orb}(96)$ (me / spin)')
    ax.set_title('R edge: deviation from interior atom 96')
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=8)
    fig.tight_layout()
    out_D2 = OUT_DIR / "probe_boundary_testD_per_orbital_diff.png"
    fig.savefig(out_D2, dpi=120)
    plt.close(fig)
    print(f"  saved -> {out_D2}")

    # numerical: per-orbital edge-atom deviation summary
    print(f"\n  Per-orbital deviation atom 0 vs atom 7 (me/spin):")
    print(f"    {'orb':>4s} {'label':>8s} {'a0':>10s} {'a7':>10s} "
          f"{'delta':>10s}")
    for io in range(opa):
        d = (n_orb_per_atom[0, io] - n_orb_per_atom[7, io]) * 1000
        print(f"    {io:>4d} {labels[io]:>8s} "
              f"{n_orb_per_atom[0, io] * 1000:>10.4f} "
              f"{n_orb_per_atom[7, io] * 1000:>10.4f} {d:>+10.4f}")

    print(f"\n  Per-orbital deviation atom -1 vs atom -8 (me/spin):")
    print(f"    {'orb':>4s} {'label':>8s} {'aN':>10s} {'aN-7':>10s} "
          f"{'delta':>10s}")
    for io in range(opa):
        d = (n_orb_per_atom[n_atoms - 1, io]
             - n_orb_per_atom[n_atoms - 8, io]) * 1000
        print(f"    {io:>4d} {labels[io]:>8s} "
              f"{n_orb_per_atom[n_atoms - 1, io] * 1000:>10.4f} "
              f"{n_orb_per_atom[n_atoms - 8, io] * 1000:>10.4f} {d:>+10.4f}")

    np.savez(OUT_DIR / "probe_boundary_testAD.npz",
             n_qatk=n_qatk_atom, n_cache=n_cache, n_sr=n_sr,
             n_orb_sr=n_orb_sr.reshape(n_atoms, opa))


if __name__ == "__main__":
    main()
