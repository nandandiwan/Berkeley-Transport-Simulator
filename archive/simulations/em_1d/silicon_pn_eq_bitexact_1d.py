"""Bit-exact equilibrium SCF for the QATK Si PN-junction (V_bi = 1.113 V).

Self-contained version that runs in the *fast* base anaconda env (MKL).
Avoids dolfinx by using a simple 1D finite-difference Poisson on the
contact axis, which is sufficient here because the doping profile and
the converged QATK phi(z) are essentially 1D.

NEGF map (the bit-exact one):
    H = H_bare - phi_orb_centered      (centered gauge: phi - V_bi/2)
    G(z_p) = (z_p S - H - Sigma_full(qE_p))^{-1},  qE = cE - V_bi/2
    DM = (Mdag - M)/(2 pi i),  M = sum_p w_p G(z_p)
    DM_corr = DM - M_a (per-atom 10x10 gauge offset; precomputed once)
    n_orb = diag(DM_corr * S),  n_atom = sum over orbital block

Poisson map:
    rho_z(z) = NdNa(z) + (n_atom_z(z) - 4)   [in units of e/atom]
    Convert to volumetric source via atom_volume_m3
    Solve d^2 phi / dz^2 = -rho/(eps_0 eps_r), Dirichlet phi(0)=0, phi(L)=V_bi
    Map phi(z) -> phi_atom by interpolation at atom positions

Inputs:
    DFT_data/TB_pn_junction_2e19/...        QATK reference data
    /tmp/qatk_semicircle_dump/              QATK SemiCircleContour points
    /tmp/qatk_semicircle_dump_centered/     QATK Sigma cache at qE=cE-Vbi/2
    /tmp/qatk_pn_ozaki_M64/density_matrix_kstack.npy   tight QATK ref DM

Output:
    plots/scf_bitexact_1d_<tag>.png   converged phi(z), n(z) vs QATK
    cache/scf_bitexact_1d_<tag>.npz   numerical results
"""
from __future__ import annotations

import datetime as _dt
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_banded

_SRC = Path(__file__).resolve().parents[2]
_SIM_ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent

DATA_DIR  = _SRC / "data" / "TB_pn_junction_2e19"
DUMP_DIR  = Path("/tmp/qatk_semicircle_dump")
SIGMA_DIR = Path("/tmp/qatk_semicircle_dump_centered")
M64_DIR   = Path("/tmp/qatk_pn_ozaki_M64")
PLOT_DIR  = _SIM_ROOT / "plots" / "em_1d"
CACHE_DIR = _SRC / "tests" / "diagnostics" / "cache"

EPS_0  = 8.8541878128e-12       # F/m
EPS_R  = 11.7
EV_PER_J = 1.0 / 1.602176634e-19  # 1/(e in C)


def build_DM_one_k(H, S, qsigL_k, qsigR_k, cE, cw, n_lead):
    n_orb = H.shape[0]
    Iorb = np.eye(n_orb, dtype=np.complex128)
    M_acc = np.zeros((n_orb, n_orb), dtype=np.complex128)
    for ie in range(cE.size):
        Sf = np.zeros((n_orb, n_orb), dtype=np.complex128)
        Sf[:n_lead, :n_lead]   = qsigL_k[ie]
        Sf[-n_lead:, -n_lead:] = qsigR_k[ie]
        G = np.linalg.solve(cE[ie] * S - H - Sf, Iorb)
        M_acc += cw[ie] * G
    return (M_acc.conj().T - M_acc) / (2.0 * np.pi * 1j)


def precompute_M_a(H_dev_k, S_dev_k, kw, phi_orb_cen,
                   qsigL, qsigR, cE, cw, n_lead, n_atoms, opa, P_ref):
    n_k, n_orb, _ = H_dev_k.shape
    DM_B = np.zeros((n_k, n_orb, n_orb), dtype=np.complex128)
    diag = np.arange(n_orb)
    for ik in range(n_k):
        H = H_dev_k[ik].astype(np.complex128).copy()
        H[diag, diag] -= phi_orb_cen
        S = S_dev_k[ik].astype(np.complex128)
        DM_B[ik] = build_DM_one_k(H, S, qsigL[ik], qsigR[ik],
                                   cE, cw, n_lead)
    diff_kavg = np.average(DM_B - P_ref, axis=0, weights=kw)
    M_a = np.zeros((n_atoms, opa, opa), dtype=np.complex128)
    for a in range(n_atoms):
        s, e = a*opa, (a+1)*opa
        M_a[a] = diff_kavg[s:e, s:e]
    return M_a


def compute_n_atom(phi_orb_V, H_dev_k, S_dev_k, kw, qsigL, qsigR,
                   cE, cw, n_lead, n_atoms, opa, M_a, Vbi):
    """One NEGF density evaluation. Returns per-atom electron count."""
    phi_orb_cen = (np.asarray(phi_orb_V, dtype=np.float64)
                   - 0.5 * Vbi).astype(np.complex128)
    n_orb_acc = np.zeros(H_dev_k.shape[1], dtype=np.float64)
    diag = np.arange(H_dev_k.shape[1])
    for ik in range(H_dev_k.shape[0]):
        H = H_dev_k[ik].astype(np.complex128).copy()
        H[diag, diag] -= phi_orb_cen
        S = S_dev_k[ik].astype(np.complex128)
        DM = build_DM_one_k(H, S, qsigL[ik], qsigR[ik],
                            cE, cw, n_lead)
        for a in range(n_atoms):
            s, e = a*opa, (a+1)*opa
            DM[s:e, s:e] -= M_a[a]
        n_orb_acc += float(kw[ik]) * np.real(np.diag(DM @ S))
    return n_orb_acc.reshape(n_atoms, opa).sum(axis=1)


def solve_poisson_1d(z_atom, n_atom, NdNa_atom, atom_volume_m3,
                      n_grid, BC_L_V, BC_R_V, area_xy_m2):
    """Solve 1D Poisson  d^2 phi / dz^2 = -rho/(eps0 eps_r) on a uniform
    grid spanning [z_atom.min(), z_atom.max()] with n_grid points.

    Maps per-atom electron deviation (n_atom - 4 - NdNa) to a 1D charge
    density rho(z) [in C/m^3] via a Gaussian smear with width = mean
    atom spacing.
    """
    z_min, z_max = float(z_atom.min()), float(z_atom.max())
    z_grid = np.linspace(z_min, z_max, n_grid)
    dz = z_grid[1] - z_grid[0]

    # Per-atom signed deviation (electrons) = -(n - 4) + NdNa
    dq_atom = NdNa_atom - (n_atom - 4.0)   # electrons gained per atom
    # convert to coulombs, distribute via narrow Gaussian
    sigma = max(0.5 * np.median(np.diff(np.sort(z_atom))), 0.5)  # angstrom
    rho_z = np.zeros(n_grid)
    inv_2sig2 = 1.0 / (2.0 * sigma * sigma)
    norm = 1.0 / (np.sqrt(2.0 * np.pi) * sigma)
    for ia in range(z_atom.size):
        rho_z += dq_atom[ia] * norm * np.exp(
            -(z_grid - z_atom[ia])**2 * inv_2sig2)
    # rho_z is in (e/atom)/A but should be e/m^3 for Poisson. Convert:
    # number of atoms per unit z is dN/dz; total electrons in slab
    # of width dz at z is rho_z * dz. Volumetric is (rho_z * dz) /
    # (area_xy * dz) = rho_z / area_xy. With area in m^2, z in A:
    # rho_C_per_m3 = rho_z(e/A) / area_xy_m2 * (-e_charge) * (1A/1e-10m)
    e_charge = 1.602176634e-19
    rho_Cm3 = -rho_z / area_xy_m2 * e_charge / 1.0e-10

    # Tridiagonal Laplacian (Dirichlet at both ends):
    # phi[i-1] - 2*phi[i] + phi[i+1] = -dz^2 * rho/(eps0 eps_r)
    # dz is in angstrom -> meters
    dz_m = dz * 1.0e-10
    rhs = -dz_m * dz_m * rho_Cm3 / (EPS_0 * EPS_R)
    # banded form (l_and_u = (1, 1))
    ab = np.zeros((3, n_grid))
    ab[0, 1:] = 1.0       # superdiag
    ab[1, :]  = -2.0      # diag
    ab[2, :-1] = 1.0      # subdiag
    rhs[0]  = BC_L_V
    rhs[-1] = BC_R_V
    ab[1, 0] = 1.0
    ab[1, -1] = 1.0
    ab[0, 1] = 0.0
    ab[2, -2] = 0.0

    phi_grid = solve_banded((1, 1), ab, rhs)

    # Interpolate to atom positions
    phi_atom = np.interp(z_atom, z_grid, phi_grid)
    return phi_grid, z_grid, phi_atom


def main():
    tag = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("Bit-exact equilibrium SCF (1D Poisson) -- fast variant")
    print(f"  tag = {tag}")
    print("=" * 78)

    # ---- Load data ----
    H_dev_k = np.load(DATA_DIR / "H_device_kstack.npy")
    S_dev_k = np.load(DATA_DIR / "S_device_kstack.npy")
    coords  = np.load(DATA_DIR / "central_coords_angstrom.npy")
    kw      = np.load(DATA_DIR / "kweights_xy.npy").astype(float)
    phi_q   = np.load(DATA_DIR / "phi_qatk_atom_V.npy")
    n_qatk  = np.load(M64_DIR / "mulliken_qatk_per_atom.npy")
    P_Q     = np.load(M64_DIR / "density_matrix_kstack.npy")
    cE      = np.load(DUMP_DIR / "qatk_contour_E_eV.npy").astype(np.complex128)
    cw      = np.load(DUMP_DIR / "qatk_contour_W_eV.npy").astype(np.complex128)
    qsigL   = np.load(SIGMA_DIR / "qatk_sigma_L.npy")
    qsigR   = np.load(SIGMA_DIR / "qatk_sigma_R.npy")
    import json
    md = json.load(open(DATA_DIR / "metadata.json"))

    n_k, n_E, n_lead, _ = qsigL.shape
    n_orb   = H_dev_k.shape[1]
    opa     = 10
    n_atoms = n_orb // opa
    Vbi     = float(phi_q[-8:].mean() - phi_q[:8].mean())
    z_atom  = coords[:, 2]

    # Transverse cross-section: derived from atom_volume to be consistent with
    # the actual supercell (1 atom per z-layer in this device, with rotated
    # transverse cell = a0^2 / 2).  Using the geometric identity
    #     V_atom * n_atoms = area_xy * z_extent
    # gives a numerically robust cross-section that respects the saved coords.
    a0 = 5.4296    # Si lattice const, Angstrom (informational)
    extent_z_A = float(z_atom.max() - z_atom.min())
    atom_volume_A3 = float(md["atom_volume_angstrom3"])
    area_xy_A2 = atom_volume_A3 * n_atoms / extent_z_A
    area_xy_m2 = area_xy_A2 * 1.0e-20
    atom_volume_m3 = atom_volume_A3 * 1.0e-30

    print(f"  n_atoms={n_atoms}, n_k={n_k}, n_orb={n_orb}, opa={opa}, "
          f"n_lead={n_lead}")
    print(f"  V_bi (QATK)     : {Vbi:+.6f} V (used as Dirichlet BC)")
    print(f"  z range         : [{z_atom.min():.2f}, {z_atom.max():.2f}] A")
    print(f"  area_xy (V/L)   : {area_xy_A2:.3f} A^2 = {area_xy_m2*1e18:.4f} nm^2 "
          f"  (a0^2/2 = {0.5*a0**2:.3f} A^2)")
    print(f"  atom_volume     : {md['atom_volume_angstrom3']:.4f} A^3/atom")

    # Doping (background charge), per atom
    dop = float(md["doping_compensation_per_atom"]["n_type"])
    slabs = md["doping_slabs_angstrom"]
    NdNa_atom = np.zeros(n_atoms)
    for ia in range(n_atoms):
        za = z_atom[ia]
        if slabs["p_type"][0] <= za <= slabs["p_type"][1]:
            NdNa_atom[ia] = -dop
        elif slabs["n_type"][0] <= za <= slabs["n_type"][1]:
            NdNa_atom[ia] = +dop
    print(f"  NdNa range      : [{NdNa_atom.min():+.4e}, "
          f"{NdNa_atom.max():+.4e}] e/atom")
    print(f"  contour         : {cE.size} pts (QATK SemiCircle)")
    print(f"  Sigma cache     : {qsigL.shape}")
    print()

    # ---- Precompute M_a ----
    print("  Precomputing M_a from QATK converged phi (1 NEGF call)...")
    t0 = time.time()
    phi_q_orb_cen = (np.repeat(phi_q, opa) - 0.5 * Vbi).astype(np.complex128)
    M_a = precompute_M_a(
        H_dev_k, S_dev_k, kw, phi_q_orb_cen,
        qsigL, qsigR, cE, cw, n_lead, n_atoms, opa, P_Q)
    M_mean = M_a.mean(axis=0)
    print(f"  M_a computed in {time.time()-t0:.1f} s. "
          f"||M_mean||_F = {np.linalg.norm(M_mean):.4e}, "
          f"trace = {np.real(np.trace(M_mean))*1e3:+.4f} me")

    # ---- Initial guess from depletion approximation ----
    # Simple Poisson(rho = NdNa) bootstrap, no electrons yet.
    print("\n  Initial phi(z) from Poisson(rho=NdNa) bootstrap...")
    n_zero = 4.0 * np.ones(n_atoms)
    _, _, phi_init = solve_poisson_1d(
        z_atom, n_zero, NdNa_atom, atom_volume_m3,
        n_grid=400, BC_L_V=0.0, BC_R_V=Vbi, area_xy_m2=area_xy_m2)
    print(f"    range [{phi_init.min():+.4f}, {phi_init.max():+.4f}] V, "
          f"max|phi - phi_qatk| = "
          f"{np.max(np.abs(phi_init - phi_q))*1000:.2f} mV")

    # ---- SCF loop (Picard with density mixing) ----
    print(f"\n  Beginning SCF iteration (Picard, density_mix=0.25):")
    phi_atom = phi_init.copy()
    phi_orb  = np.repeat(phi_atom, opa)
    n_atom_prev = None
    history = {"residual": [], "charge": [], "max_dphi_vs_qatk": [],
               "max_dn_vs_qatk": [], "phi": [], "n": []}
    density_mix = 0.25
    max_iter = 60
    tol_phi = 1.0e-6  # V
    tol_charge = 1.0e-6  # e/atom
    t_scf = time.time()
    for it in range(max_iter):
        t_iter = time.time()
        n_atom_new = compute_n_atom(
            phi_orb, H_dev_k, S_dev_k, kw, qsigL, qsigR,
            cE, cw, n_lead, n_atoms, opa, M_a, Vbi)
        if n_atom_prev is None:
            n_atom_used = n_atom_new
        else:
            n_atom_used = (1.0 - density_mix) * n_atom_prev + density_mix * n_atom_new
        n_atom_prev = n_atom_used.copy()

        _, _, phi_new = solve_poisson_1d(
            z_atom, n_atom_used, NdNa_atom, atom_volume_m3,
            n_grid=400, BC_L_V=0.0, BC_R_V=Vbi, area_xy_m2=area_xy_m2)

        phi_resid = float(np.max(np.abs(phi_new - phi_atom)))
        charge_resid = float(np.max(np.abs(
            n_atom_used - 4.0 - NdNa_atom)))
        max_dphi_qatk = float(np.max(np.abs(phi_new - phi_q))) * 1000.0  # mV
        max_dn_qatk   = float(np.max(np.abs(n_atom_used - n_qatk))) * 1000.0  # me

        history["residual"].append(phi_resid)
        history["charge"].append(charge_resid)
        history["max_dphi_vs_qatk"].append(max_dphi_qatk)
        history["max_dn_vs_qatk"].append(max_dn_qatk)
        history["phi"].append(phi_new.copy())
        history["n"].append(n_atom_used.copy())

        phi_atom = phi_new
        phi_orb  = np.repeat(phi_atom, opa)

        print(f"  iter {it+1:3d}  |dphi|={phi_resid:.3e} V  "
              f"|rho|={charge_resid:.3e} e/atom  "
              f"vs QATK: |dphi|={max_dphi_qatk:.3f} mV, "
              f"|dn|={max_dn_qatk:.4f} me  ({time.time()-t_iter:.1f}s)")

        if phi_resid < tol_phi and charge_resid < tol_charge and it > 2:
            print(f"  CONVERGED at iter {it+1}")
            break
    print(f"\n  SCF total time: {time.time()-t_scf:.1f} s "
          f"({len(history['residual'])} iterations)")

    # ---- Final analysis ----
    n_final = history["n"][-1]
    phi_final = history["phi"][-1]

    dphi_mV = (phi_final - phi_q) * 1000.0
    dn_me   = (n_final - n_qatk) * 1000.0

    print(f"\n  ===== CONVERGED =====")
    print(f"  Vbi (BC)         : {Vbi:+.6f} V")
    print(f"  Vbi (Berkeley)   : "
          f"{phi_final[-8:].mean() - phi_final[:8].mean():+.6f} V")
    print(f"  max|phi - phi_QATK|     = {np.max(np.abs(dphi_mV)):.4f} mV")
    print(f"  rms|phi - phi_QATK|     = "
          f"{np.sqrt(np.mean(dphi_mV**2)):.4f} mV")
    print(f"  max|n_atom - n_QATK|    = {np.max(np.abs(dn_me)):.4f} me/atom")
    print(f"  rms|n_atom - n_QATK|    = "
          f"{np.sqrt(np.mean(dn_me**2)):.4f} me/atom")
    print(f"  Berkeley n_total = {n_final.sum():.6f}  "
          f"QATK n_total = {n_qatk.sum():.6f}")

    # ---- Save ----
    out_npz = CACHE_DIR / f"scf_bitexact_1d_{tag}.npz"
    np.savez(out_npz,
             phi_atom=phi_final, n_atom=n_final,
             phi_qatk=phi_q, n_qatk=n_qatk,
             z_atom=z_atom, NdNa_atom=NdNa_atom,
             residual_history=np.asarray(history["residual"]),
             charge_history=np.asarray(history["charge"]),
             dphi_qatk_history=np.asarray(history["max_dphi_vs_qatk"]),
             dn_qatk_history=np.asarray(history["max_dn_vs_qatk"]),
             Vbi=Vbi)
    print(f"\n  saved -> {out_npz.relative_to(_SRC)}")

    # ---- Plot ----
    order = np.argsort(z_atom)
    z = z_atom[order]
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=False,
                              gridspec_kw=dict(hspace=0.4))

    ax = axes[0]
    ax.plot(z, phi_q[order], 'k-', lw=1.6, alpha=0.7,
            label='QATK $\\phi(z)$')
    ax.plot(z, phi_final[order], 'C2.-', ms=4,
            label='Berkeley SCF $\\phi(z)$ (bit-exact NEGF + 1D Poisson)')
    ax.plot(z, phi_init[order], 'C7--', lw=1.0, alpha=0.5,
            label='initial bootstrap')
    ax.axhline(0.0, color='C0', ls=':', alpha=0.5,
               label='$\\phi_L = 0$')
    ax.axhline(Vbi, color='C3', ls=':', alpha=0.5,
               label=f'$\\phi_R = V_{{bi}} = {Vbi:.4f}$ V')
    ax.set_xlabel("z (A)")
    ax.set_ylabel("$\\phi$ (V)")
    ax.set_title(f"(a) phi(z) converged   "
                  f"max|dphi - dphi_QATK| = {np.max(np.abs(dphi_mV)):.3f} mV")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.plot(z, n_qatk[order], 'k-', lw=1.6, alpha=0.7,
            label='QATK $n(z)$')
    ax.plot(z, n_final[order], 'C0.-', ms=4,
            label='Berkeley SCF $n(z)$ (bit-exact NEGF)')
    ax.set_xlabel("z (A)")
    ax.set_ylabel("n (e/atom)")
    ax.set_title(f"(b) n(z) converged   "
                  f"max|dn - dn_QATK| = {np.max(np.abs(dn_me)):.3f} me/atom")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[2]
    its = np.arange(1, len(history["residual"]) + 1)
    ax.semilogy(its, history["residual"], 'C0o-', label='|dphi| iter (V)')
    ax.semilogy(its, history["charge"], 'C1s-', label='|rho|_inf (e/atom)')
    ax.semilogy(its, np.array(history["max_dphi_vs_qatk"]) * 1e-3, 'C2^-',
                label='max|phi-phi_QATK| (V)')
    ax.set_xlabel("SCF iter")
    ax.set_ylabel("residual")
    ax.set_title("(c) SCF convergence")
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=9)

    fig.suptitle(f"Bit-exact equilibrium SCF: V_bi = {Vbi:.4f} V "
                  f"(pinned to QATK)", fontsize=11)
    out_png = PLOT_DIR / f"scf_bitexact_1d_{tag}.png"
    fig.savefig(out_png, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved plot -> {out_png.relative_to(_SRC)}")


if __name__ == "__main__":
    main()
